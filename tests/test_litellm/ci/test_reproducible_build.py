"""Tests for the reproducible build of the gateway overlay image.

The same commit must give the same image digest, so that anyone can rebuild a
release and compare it with the published one (overlay README, "Rebuild a
release and compare its digest"). The build workflow proves it on every run by
building twice. These tests pin what makes that hold, so a later edit cannot
quietly bring back a build input that changes between two builds:

- the Dockerfile: file modes set by COPY, no uv cache in the layer, every
  image and wheel pinned;
- ``build-image.sh``: the pinned BuildKit and the exporter options;
- the workflow: one build definition, two builds compared before any push;
- ``check_install.py``: the build-time refusal of install-order dependent
  paths;
- ``kubetee_oci_diff.py``: the tool that names the differing layer and files.

Runnable standalone (stdlib only, no pytest needed on the runner):

    python3 tests/test_litellm/ci/test_reproducible_build.py
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Final

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_OVERLAY: Final = _REPO_ROOT / "tools" / "kubetee-litellm-overlay"
_DOCKERFILE: Final = _OVERLAY / "Dockerfile"
_BUILD_SCRIPT: Final = _OVERLAY / "build-image.sh"
_README: Final = _OVERLAY / "README.md"
_WORKFLOW: Final = _REPO_ROOT / ".github" / "workflows" / "build-litellm-overlay.yaml"
_SHA256: Final = re.compile(r"sha256:[0-9a-f]{64}")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


check_install: Final = _load("kubetee_check_install", _OVERLAY / "gamma_hotkey_sdk" / "check_install.py")
oci_diff: Final = _load("kubetee_oci_diff", _REPO_ROOT / ".github" / "scripts" / "kubetee_oci_diff.py")


def _instructions(dockerfile: str) -> list[str]:
    """Dockerfile instructions, comments dropped and continuation lines joined."""
    joined: list[str] = []
    current = ""
    for line in dockerfile.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
            continue
        joined.append(current + stripped)
        current = ""
    assert not current, "the Dockerfile ends in a continuation line"
    return joined


def _step(workflow: str, name: str) -> str:
    """The text of one workflow step, up to the next step."""
    assert workflow.count(f"- name: {name}\n") == 1, name
    return workflow.split(f"- name: {name}\n", 1)[1].split("\n      - name: ", 1)[0]


class DockerfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.instructions = _instructions(_DOCKERFILE.read_text(encoding="utf-8"))

    def _all(self, keyword: str) -> list[str]:
        return [line for line in self.instructions if line.split(None, 1)[0] == keyword]

    def test_every_copy_sets_the_file_mode(self) -> None:
        copies = self._all("COPY")
        self.assertGreaterEqual(len(copies), 4)
        for copy in copies:
            self.assertRegex(copy, r"^COPY --chmod=0(644|755) ", copy)

    def test_no_file_is_added_by_url_or_archive(self) -> None:
        self.assertEqual(self._all("ADD"), [])

    def test_the_file_mode_is_never_set_by_a_run_step(self) -> None:
        for run in self._all("RUN"):
            self.assertNotRegex(run, r"\bchmod\b", run)

    def test_the_base_image_is_pinned_by_digest(self) -> None:
        froms = self._all("FROM")
        self.assertEqual(froms, ["FROM ghcr.io/berriai/litellm@${BASE_DIGEST}"])
        digests = [line for line in self._all("ARG") if line.startswith("ARG BASE_DIGEST=")]
        self.assertEqual(len(digests), 1)
        self.assertRegex(digests[0], r"^ARG BASE_DIGEST=sha256:[0-9a-f]{64}$")

    def test_every_image_mounted_into_a_run_step_is_pinned_by_digest(self) -> None:
        mounts = [
            mount for run in self._all("RUN") for mount in re.findall(r"--mount=(\S+)", run) if "from=" in mount
        ]
        self.assertEqual(len(mounts), 1, mounts)
        for mount in mounts:
            source = re.search(r"from=([^,]+)", mount).group(1)
            self.assertRegex(source, r"^ghcr\.io/astral-sh/uv:[0-9.]+@sha256:[0-9a-f]{64}$")

    def test_the_only_run_step_is_the_hash_locked_install(self) -> None:
        runs = self._all("RUN")
        self.assertEqual(len(runs), 1, runs)
        install = runs[0]
        self.assertIn("uv pip install --target /opt/kubetee-gamma-sdk", install)
        # No uv cache in the layer: its directory names are random and the
        # index responses it keeps change over time.
        self.assertIn(" --no-cache ", install)
        self.assertIn("--require-hashes", install)
        self.assertIn("--no-deps", install)
        # The one path three wheels install with different content goes, and
        # the build refuses any other.
        self.assertIn("rm -rf /opt/kubetee-gamma-sdk/docs", install)
        self.assertRegex(install, r"python -B /usr/local/bin/kubetee-check-install\.py /opt/kubetee-gamma-sdk$")
        self.assertIn(
            "--mount=type=bind,source=gamma_hotkey_sdk/check_install.py,target=/usr/local/bin/kubetee-check-install.py",
            install,
        )
        # The check runs without writing bytecode, and the install does not
        # read the clock or fetch anything that is not hash-pinned.
        for word in ("date", "curl", "wget", "apk ", "git "):
            self.assertNotIn(word, install.replace("--require-hashes", ""))

    def test_requirements_pin_every_wheel_by_hash(self) -> None:
        requirements = (_OVERLAY / "gamma_hotkey_sdk" / "requirements.txt").read_text(encoding="utf-8")
        pinned = [line for line in requirements.splitlines() if re.match(r"^[A-Za-z0-9_.-]+==", line)]
        self.assertGreater(len(pinned), 0)
        blocks = re.split(r"(?m)^(?=[A-Za-z0-9_.-]+==)", requirements)
        for block in blocks:
            if re.match(r"^[A-Za-z0-9_.-]+==", block):
                self.assertIn("--hash=sha256:", block, block.splitlines()[0])


class BuildScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.script = _BUILD_SCRIPT.read_text(encoding="utf-8")

    def test_the_script_is_executable(self) -> None:
        self.assertTrue(os.access(_BUILD_SCRIPT, os.X_OK))
        self.assertTrue(self.script.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", self.script)

    def test_buildkit_is_pinned_by_version_and_digest(self) -> None:
        match = re.search(r'^BUILDKIT_IMAGE="(.+)"$', self.script, re.MULTILINE)
        self.assertIsNotNone(match)
        self.assertRegex(match.group(1), r"^moby/buildkit:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$")
        # The builder is created on that image, and a builder of the same name
        # on another BuildKit is refused.
        self.assertIn('--driver-opt "image=${BUILDKIT_IMAGE}"', self.script)
        self.assertIn('grep -qF "image=\\"${BUILDKIT_IMAGE}\\""', self.script)

    def test_exporter_options_fix_times_media_types_and_assembly(self) -> None:
        match = re.search(r'^EXPORT_OPTIONS="(.+)"$', self.script, re.MULTILINE)
        self.assertIsNotNone(match)
        options = match.group(1).split(",")
        self.assertEqual(
            options,
            [
                "rewrite-timestamp=true",
                "oci-mediatypes=true",
                "compression=gzip",
                "compatibility-version=${COMPATIBILITY_VERSION}",
            ],
        )
        self.assertRegex(self.script, r"(?m)^COMPATIBILITY_VERSION=\d+$")
        for mode in ("oci", "load", "push", "compare"):
            line = next(line for line in self.script.splitlines() if line.strip().startswith(f"{mode})"))
            self.assertIn("${EXPORT_OPTIONS}", line, mode)

    def test_no_attestation_is_added_and_the_time_is_passed_in(self) -> None:
        self.assertIn("--provenance=false --sbom=false", self.script)
        self.assertIn('--build-arg "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}"', self.script)
        self.assertIn('SOURCE_DATE_EPOCH="$(git -C "$here" log -1 --pretty=%ct)"', self.script)
        self.assertRegex(self.script, r"(?m)^PLATFORM=linux/amd64$")
        self.assertIn('--platform "$PLATFORM"', self.script)

    def test_there_is_one_build_command(self) -> None:
        self.assertEqual(len(re.findall(r"(?m)^\s*docker buildx build ", self.script)), 1)

    def test_compare_fails_on_a_different_digest(self) -> None:
        compare = self.script.split('if [ "$mode" = "compare" ]; then', 1)[1].split("\nfi\n", 1)[0]
        self.assertIn("docker buildx imagetools inspect \"$target\" --format '{{.Manifest.Digest}}'", compare)
        self.assertIn('if [ "$digest" != "$published" ]; then', compare)
        self.assertIn("exit 1", compare)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workflow = _WORKFLOW.read_text(encoding="utf-8")

    def test_the_image_is_built_only_through_the_build_script(self) -> None:
        self.assertNotRegex(self.workflow, r"docker\s+(buildx\s+)?build\b")
        self.assertNotIn("docker/build-push-action", self.workflow)
        self.assertIn("tools/kubetee-litellm-overlay/build-image.sh", self.workflow)

    def test_two_builds_are_compared_before_anything_is_pushed(self) -> None:
        twice = "Build the overlay image twice and require one digest"
        publish = "Build and push overlay image (publish only from kubetee-prod)"
        sign = "Record and sign immutable digest"
        positions = [self.workflow.index(f"- name: {name}\n") for name in (twice, publish, sign)]
        self.assertEqual(positions, sorted(positions))

        step = _step(self.workflow, twice)
        self.assertNotIn("if:", step)
        self.assertNotIn("continue-on-error", step)
        self.assertIn("set -euo pipefail", step)
        self.assertIn('SOURCE_DATE_EPOCH="$(git log -1 --pretty=%ct)"', step)
        self.assertIn('FIRST="$("$BUILD" oci /tmp/kubetee-image-first.tar)"', step)
        # The second build does not use the build cache: a cached step would
        # compare a layer with itself.
        self.assertIn('SECOND="$(NO_CACHE=1 "$BUILD" oci /tmp/kubetee-image-second.tar)"', step)
        failure = step.split('if [ "$FIRST" != "$SECOND" ]; then', 1)[1].split("\n          fi\n", 1)[0]
        self.assertIn("kubetee_oci_diff.py", failure)
        self.assertIn("exit 1", failure)
        self.assertIn('echo "REPRODUCIBLE_DIGEST=${FIRST}" >> "$GITHUB_ENV"', step)

    def test_the_published_image_is_the_one_the_two_builds_agreed_on(self) -> None:
        step = _step(self.workflow, "Build and push overlay image (publish only from kubetee-prod)")
        self.assertIn("set -euo pipefail", step)
        self.assertIn('build-image.sh "$MODE" "${REGISTRY}/${IMAGE_NAME}:${TAG}"', step)
        self.assertIn('test "$IMAGE_DIGEST" = "$REPRODUCIBLE_DIGEST"', step)
        self.assertLess(
            step.index('test "$IMAGE_DIGEST" = "$REPRODUCIBLE_DIGEST"'),
            step.index('echo "IMAGE_DIGEST=$IMAGE_DIGEST" >> "$GITHUB_ENV"'),
        )

    def test_the_buildx_client_is_pinned(self) -> None:
        step = _step(self.workflow, "Set up Docker Buildx")
        self.assertRegex(step, r"uses: docker/setup-buildx-action@[0-9a-f]{40} # v\d+\.\d+\.\d+\n")
        self.assertRegex(step, r"\n\s+version: v\d+\.\d+\.\d+\n")
        # The action installs the client only; the script owns the builder.
        self.assertRegex(step, r"\n\s+driver: docker\n")

    def test_the_built_image_is_checked_for_leftovers(self) -> None:
        check = _step(self.workflow, "Verify built image and published registry reference")
        for path in ("/app/.cache/uv", "/root/.cache/uv", "/opt/kubetee-gamma-sdk/docs"):
            self.assertIn(f"test ! -e {path}", check)

    def test_this_test_runs_in_the_workflow(self) -> None:
        self.assertIn("python3 tests/test_litellm/ci/test_reproducible_build.py", self.workflow)

    def test_the_diagnostic_tool_does_not_start_a_release(self) -> None:
        paths = self.workflow.split("    paths:\n", 1)[1].split("\n\n", 1)[0]
        self.assertNotIn("kubetee_oci_diff.py", paths)

    def test_the_readme_gives_the_rebuild_command(self) -> None:
        readme = _README.read_text(encoding="utf-8")
        section = readme.split("## Rebuild a release and compare its digest\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn('tools/kubetee-litellm-overlay/build-image.sh compare "$IMAGE"', section)
        self.assertIn("cosign verify-attestation --type slsaprovenance", section)
        self.assertIn("kubetee_oci_diff.py", section)


class CheckInstallTests(unittest.TestCase):
    def _target(self, records: dict[str, list[tuple[str, str]]], files: list[str]) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        target = Path(directory.name)
        for distribution, rows in records.items():
            info = target / f"{distribution}.dist-info"
            info.mkdir()
            (info / "RECORD").write_text(
                "".join(f"{path},{digest},1\n" for path, digest in rows), encoding="utf-8"
            )
        for name in files:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        return target

    def _run(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = check_install.main(["check_install.py", *arguments])
        return status, out.getvalue(), err.getvalue()

    def test_distinct_paths_pass(self) -> None:
        target = self._target(
            {"one-1.0": [("one/__init__.py", "sha256=a")], "two-1.0": [("two/__init__.py", "sha256=b")]},
            ["one/__init__.py", "two/__init__.py"],
        )
        self.assertEqual(check_install.conflicts(target), [])
        status, out, _ = self._run(str(target))
        self.assertEqual(status, 0)
        self.assertIn("does not depend on install order", out)

    def test_a_shared_path_with_one_content_passes(self) -> None:
        target = self._target(
            {"one-1.0": [("shared/py.typed", "sha256=a")], "two-1.0": [("shared/py.typed", "sha256=a")]},
            ["shared/py.typed"],
        )
        self.assertEqual(check_install.conflicts(target), [])

    def test_a_shared_path_with_different_content_fails_and_is_named(self) -> None:
        target = self._target(
            {"one-1.0": [("docs/conf.py", "sha256=a")], "two-1.0": [("docs/conf.py", "sha256=b")]},
            ["docs/conf.py"],
        )
        self.assertEqual(check_install.conflicts(target), ["docs/conf.py: one-1.0.dist-info, two-1.0.dist-info"])
        status, _, err = self._run(str(target))
        self.assertEqual(status, 1)
        self.assertIn("docs/conf.py", err)

    def test_a_conflicting_path_that_was_removed_passes(self) -> None:
        target = self._target(
            {"one-1.0": [("docs/conf.py", "sha256=a")], "two-1.0": [("docs/conf.py", "sha256=b")]},
            [],
        )
        self.assertEqual(check_install.conflicts(target), [])

    def test_an_empty_target_fails(self) -> None:
        target = self._target({}, [])
        status, _, err = self._run(str(target))
        self.assertEqual(status, 1)
        self.assertIn("no installed distribution", err)

    def test_wrong_usage_fails(self) -> None:
        self.assertEqual(self._run()[0], 2)


def _tar(members: list[tuple[str, bytes, int, int]]) -> bytes:
    """An uncompressed tar of (name, content, mode, mtime) members."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, content, mode, mtime in members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = mode
            info.mtime = mtime
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _oci_archive(path: Path, layers: list[bytes], created: str) -> str:
    """Write a one-image OCI layout archive; returns the manifest digest."""
    blobs: dict[str, bytes] = {}

    def add(content: bytes) -> dict[str, Any]:
        digest = "sha256:" + hashlib.sha256(content).hexdigest()
        blobs[digest] = content
        return {"digest": digest, "size": len(content)}

    layer_descriptors = [{"mediaType": "application/vnd.oci.image.layer.v1.tar", **add(layer)} for layer in layers]
    config = json.dumps(
        {
            "created": created,
            "config": {"User": "root"},
            "rootfs": {"type": "layers", "diff_ids": [d["digest"] for d in layer_descriptors]},
        }
    ).encode()
    manifest = json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"mediaType": "application/vnd.oci.image.config.v1+json", **add(config)},
            "layers": layer_descriptors,
        }
    ).encode()
    manifest_descriptor = add(manifest)
    index = json.dumps({"schemaVersion": 2, "manifests": [manifest_descriptor]}).encode()
    with tarfile.open(path, "w") as archive:
        for name, content in [("index.json", index)] + [
            (f"blobs/sha256/{digest.split(':', 1)[1]}", content) for digest, content in blobs.items()
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return manifest_descriptor["digest"]


class OciDiffTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.base = _tar([("etc/os-release", b"base\n", 0o644, 1)])

    def _archive(self, name: str, members: list[tuple[str, bytes, int, int]], created: str = "t0") -> Path:
        path = self.directory / name
        _oci_archive(path, [self.base, _tar(members)], created)
        return path

    def _diff(self, first: Path, second: Path) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = oci_diff.main(["kubetee_oci_diff.py", str(first), str(second)])
        return status, out.getvalue()

    def test_two_identical_builds_are_the_same(self) -> None:
        members = [("app/module.py", b"x = 1\n", 0o644, 100)]
        status, out = self._diff(self._archive("a.tar", members), self._archive("b.tar", members))
        self.assertEqual(status, 0)
        self.assertIn("SAME", out)

    def test_a_changed_file_time_names_the_layer_and_the_file(self) -> None:
        status, out = self._diff(
            self._archive("a.tar", [("app/module.py", b"x = 1\n", 0o644, 100)]),
            self._archive("b.tar", [("app/module.py", b"x = 1\n", 0o644, 200)]),
        )
        self.assertEqual(status, 1)
        self.assertIn("layer 1 differs", out)
        self.assertNotIn("layer 0 differs", out)
        self.assertIn("files that differ: 1", out)
        self.assertIn("app/module.py", out)

    def test_a_changed_mode_and_content_are_reported(self) -> None:
        status, out = self._diff(
            self._archive("a.tar", [("app/run.sh", b"one\n", 0o755, 100)]),
            self._archive("b.tar", [("app/run.sh", b"two\n", 0o644, 100)]),
        )
        self.assertEqual(status, 1)
        self.assertIn("0o755", out)
        self.assertIn("0o644", out)
        self.assertIn(hashlib.sha256(b"one\n").hexdigest(), out)
        self.assertIn(hashlib.sha256(b"two\n").hexdigest(), out)

    def test_files_in_only_one_build_are_listed(self) -> None:
        status, out = self._diff(
            self._archive("a.tar", [("app/.cache/uv/archive-v0/abc/x", b"", 0o644, 100)]),
            self._archive("b.tar", [("app/.cache/uv/archive-v0/def/x", b"", 0o644, 100)]),
        )
        self.assertEqual(status, 1)
        self.assertIn("only in the first build: 1", out)
        self.assertIn("app/.cache/uv/archive-v0/abc/x", out)
        self.assertIn("only in the second build: 1", out)
        self.assertIn("app/.cache/uv/archive-v0/def/x", out)

    def test_a_changed_config_field_is_named(self) -> None:
        members = [("app/module.py", b"x = 1\n", 0o644, 100)]
        status, out = self._diff(
            self._archive("a.tar", members, created="2026-01-01T00:00:00Z"),
            self._archive("b.tar", members, created="2026-01-02T00:00:00Z"),
        )
        self.assertEqual(status, 1)
        self.assertIn("config differs in 'created'", out)
        self.assertNotIn("layer 1 differs", out)

    def test_wrong_usage_fails(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(oci_diff.main(["kubetee_oci_diff.py"]), 2)


if __name__ == "__main__":
    unittest.main()
