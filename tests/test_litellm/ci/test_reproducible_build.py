"""Tests for the reproducible build of the gateway overlay image.

The same commit must give the same image digest, so that anyone can rebuild a
release and compare it with the published one (overlay README, "Rebuild a
release and compare its digest"). The build workflow proves it on every run by
building twice. These tests pin what makes that hold, so a later edit cannot
quietly bring back a build input that changes between two builds:

- the Dockerfile: file modes set by COPY, no uv cache in the layer, every
  image and wheel pinned;
- ``build-image.sh``: the pinned BuildKit and the exporter options; the build
  context taken from the commit, not from the files in the checkout; no build
  cache; a tag only after the digest was checked. The script is also run here,
  in a throwaway repository with a stand-in for ``docker``;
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
import shutil
import subprocess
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
check_apk_pins: Final = _load("kubetee_check_apk_pins", _OVERLAY / "apk_pins" / "check_apk_pins.py")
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

    def test_the_apk_step_installs_only_pinned_packages_and_checks_their_checksums(self) -> None:
        runs = self._all("RUN")
        apk_steps = [run for run in runs if "apk " in run]
        self.assertEqual(len(apk_steps), 1, apk_steps)
        step = apk_steps[0]
        self.assertEqual(runs.index(step), 0, "the package upgrade runs before the wheel install")
        self.assertIn("apk add --no-cache ", step)
        added = step.split("apk add --no-cache ", 1)[1].split(" && ", 1)[0].split()
        self.assertGreater(len(added), 0)
        # Every package names an exact version; nothing floats to "latest".
        for package in added:
            self.assertRegex(package, r"^[a-z0-9.+_-]+=[0-9][0-9a-z._+-]*-r[0-9]+$", package)
        # The checksum check covers exactly the packages added, at the same versions.
        self.assertIn(
            "--mount=type=bind,source=apk_pins/check_apk_pins.py,target=/usr/local/bin/kubetee-check-apk-pins.py",
            step,
        )
        check = step.split(
            "/app/.venv/bin/python -I -B /usr/local/bin/kubetee-check-apk-pins.py /usr/lib/apk/db/installed ", 1
        )
        self.assertEqual(len(check), 2, "the checksum check runs after apk add")
        pins = check[1].split()
        self.assertEqual(sorted("=".join(check_apk_pins.parse_pin(pin)[:2]) for pin in pins), sorted(added))
        for pin in pins:
            self.assertRegex(check_apk_pins.parse_pin(pin)[2], r"^Q1[A-Za-z0-9+/]{27}=$", pin)
        # ldconfig's aux-cache records inodes and times and differs on every run.
        self.assertIn("rm -f /var/cache/ldconfig/aux-cache", step)
        for word in ("apk upgrade", "apk update", "curl", "wget", "date"):
            self.assertNotIn(word, step)

    def test_the_other_run_step_is_the_hash_locked_install(self) -> None:
        runs = [run for run in self._all("RUN") if "apk " not in run]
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

    def test_the_pypdf_pin_replaces_the_copy_in_the_base(self) -> None:
        install = next(run for run in self._all("RUN") if "pypdf-pin-requirements" in run)
        self.assertIn(
            "--mount=type=bind,source=pypdf_pin/check_install.py,target=/usr/local/bin/kubetee-check-pypdf.py", install
        )
        # Into the venv, not into a --target the base's own copy would shadow.
        step, _, rest = install.partition(" && ")
        self.assertIn("uv pip install --python /app/.venv/bin/python --no-cache --require-hashes --no-deps", re.sub(r"\s+", " ", step))
        self.assertNotIn("--target", step)
        self.assertRegex(
            re.sub(r"\s+", " ", rest),
            r"^/app/\.venv/bin/python -I -B /usr/local/bin/kubetee-check-pypdf\.py "
            r"/app/\.venv/lib/python3\.13/site-packages /tmp/pypdf-pin-requirements\.txt && ",
        )

    def test_only_litellm_itself_depends_on_pypdf(self) -> None:
        # Another library in the base that needs pypdf would meet the pinned release untested.
        packages = (_REPO_ROOT / "uv.lock").read_text(encoding="utf-8").split("[[package]]")
        users = {re.search(r'(?m)^name = "(.+)"', block).group(1) for block in packages if '{ name = "pypdf"' in block}
        self.assertEqual(users, {"litellm"})

    def test_requirements_pin_every_wheel_by_hash(self) -> None:
        for name in ("gamma_hotkey_sdk", "backend_pin", "release_pin", "pypdf_pin"):
            with self.subTest(name):
                self._assert_every_wheel_is_pinned_by_hash(_OVERLAY / name / "requirements.txt")

    def _assert_every_wheel_is_pinned_by_hash(self, path: Path) -> None:
        requirements = path.read_text(encoding="utf-8")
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
        self.assertIn('commit_time="$(git -C "$repository" log -1 --pretty=%ct HEAD)"', self.script)
        self.assertIn('SOURCE_DATE_EPOCH="$commit_time"', self.script)
        self.assertRegex(self.script, r"(?m)^PLATFORM=linux/amd64$")
        self.assertIn('--platform "$PLATFORM"', self.script)

    def test_the_context_is_the_commit_and_the_cache_is_never_used(self) -> None:
        # `archive <commit> -- <path>` stamps every entry with the commit time.
        # (`archive <commit>:<path>` names a tree, and git then stamps the
        # current time.)
        self.assertIn('archive --format=tar "$commit" -- "$OVERLAY_PATH"', self.script)
        self.assertNotRegex(self.script, r'archive[^\n]*"?\$commit"?:')
        self.assertIn("-c core.autocrlf=false -c core.eol=lf", self.script)
        self.assertIn('docker buildx build "$@" "$context" >&2', self.script)
        self.assertNotIn('"$here" >&2', self.script)
        # A cached step keeps the file times of the build that made it.
        self.assertRegex(self.script, r"(?m)^  --no-cache \\$")
        self.assertNotIn("NO_CACHE", self.script)
        attributes = (_OVERLAY / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("* -text\n", attributes)

    def test_push_is_by_digest_and_the_tag_comes_after_the_check(self) -> None:
        push = next(line for line in self.script.splitlines() if line.strip().startswith("push)"))
        self.assertIn("name=${image_repository},push-by-digest=true,push=true", push)
        self.assertNotIn("${target}", push)
        check = self.script.index('if [ -n "${EXPECT_DIGEST:-}" ] && [ "$digest" != "$EXPECT_DIGEST" ]; then')
        dry_run = self.script.index(
            'imagetools create --builder "$builder" --prefer-index=false --dry-run --tag "$target" "$pushed_ref"'
        )
        tag = self.script.index('imagetools create --builder "$builder" --prefer-index=false --tag "$target" "$pushed_ref"')
        self.assertLess(self.script.index('docker buildx build "$@"'), check)
        self.assertLess(check, dry_run)
        self.assertLess(dry_run, tag)
        # Never the default, which tags a new index with another digest.
        for line in self.script.splitlines():
            if "imagetools create" in line and not line.lstrip().startswith("#"):
                self.assertIn("--prefer-index=false", line)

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
        # The script takes the time from the commit; the workflow sets none.
        self.assertNotIn("SOURCE_DATE_EPOCH", self.workflow)
        first = 'FIRST="$("$BUILD" oci /tmp/kubetee-image-first.tar)"'
        age = "find tools/kubetee-litellm-overlay -type f -exec touch -d @978307200 {} +"
        second = 'SECOND="$("$BUILD" oci /tmp/kubetee-image-second.tar)"'
        # Between the two builds the checkout's files get an old time, so a
        # build that read the checkout instead of the commit would differ.
        positions = [step.index(text) for text in (first, age, second)]
        self.assertEqual(positions, sorted(positions))
        failure = step.split('if [ "$FIRST" != "$SECOND" ]; then', 1)[1].split("\n          fi\n", 1)[0]
        self.assertIn("kubetee_oci_diff.py", failure)
        self.assertIn("exit 1", failure)
        self.assertIn('echo "REPRODUCIBLE_DIGEST=${FIRST}" >> "$GITHUB_ENV"', step)

    def test_the_published_image_is_the_one_the_two_builds_agreed_on(self) -> None:
        step = _step(self.workflow, "Build and push overlay image (publish only from kubetee-prod)")
        self.assertIn("set -euo pipefail", step)
        self.assertIn('build-image.sh "$MODE" "${REGISTRY}/${IMAGE_NAME}:${TAG}"', step)
        # The script gets the agreed digest and tags nothing else.
        self.assertIn('IMAGE_DIGEST="$(EXPECT_DIGEST="$REPRODUCIBLE_DIGEST" ', step)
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
        # And the client never comes from the Actions cache.
        self.assertRegex(step, r"\n\s+cache-binary: false\n")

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
        self.assertIn("| sort -u", section)
        self.assertIn("unset SOURCE_DATE_EPOCH", section)
        self.assertIn("kubetee_oci_diff.py", section)
        self.assertNotIn("NO_CACHE", readme)


_FAKE_DOCKER: Final = r"""#!/usr/bin/env python3
# A stand-in for docker in the build-image.sh tests: records each call and
# answers the few subcommands the script uses. It builds nothing.
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\n")
if args[:2] == ["buildx", "inspect"]:
    print('Driver Options:  image="%s"' % os.environ["FAKE_BUILDKIT_IMAGE"])
elif args[:2] == ["buildx", "build"]:
    context = args[-1]
    files = {}
    for root, _, names in os.walk(context):
        for name in names:
            path = os.path.join(root, name)
            status = os.stat(path)
            with open(path, "rb") as handle:
                content = handle.read().decode("latin-1")
            files[os.path.relpath(path, context)] = [int(status.st_mtime), status.st_mode & 0o777, content]
    output = args[args.index("--output") + 1]
    with open(os.environ["FAKE_BUILD_RECORD"], "w", encoding="utf-8") as record:
        json.dump({"context": context, "files": files, "output": output}, record)
    with open(args[args.index("--metadata-file") + 1], "w", encoding="utf-8") as metadata:
        json.dump({"containerimage.digest": os.environ["FAKE_DIGEST"]}, metadata)
elif args[:3] == ["buildx", "imagetools", "inspect"]:
    # --raw: the pushed manifest; otherwise: the digest a tag resolves to.
    print(os.environ["FAKE_MANIFEST"] if "--raw" in args else os.environ["FAKE_TAG_DIGEST"])
elif args[:3] == ["buildx", "imagetools", "create"] and "--dry-run" in args:
    print(os.environ["FAKE_PLANNED"])
"""

_COMMIT_TIME: Final = 1700000000
_DIGEST_A: Final = "sha256:" + "a" * 64
_DIGEST_B: Final = "sha256:" + "b" * 64
_MANIFEST: Final = json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "layers": []})
# What buildx tags by default for a single image: a new index around it.
_INDEX: Final = json.dumps(
    {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json", "manifests": [{"digest": _DIGEST_A}]}
)


class BuildScriptRunTests(unittest.TestCase):
    """build-image.sh, run in a throwaway repository with a stand-in for docker."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.repository = self.root / "repository"
        self.overlay = self.repository / "tools" / "kubetee-litellm-overlay"
        (self.overlay / "gamma_hotkey_sdk").mkdir(parents=True)
        self.script = self.overlay / "build-image.sh"
        shutil.copyfile(_BUILD_SCRIPT, self.script)
        self.script.chmod(0o755)
        (self.overlay / "Dockerfile").write_bytes(b"FROM scratch\n")
        (self.overlay / "module.py").write_bytes(b"x = 1\n")
        (self.overlay / "gamma_hotkey_sdk" / "requirements.txt").write_bytes(b"one==1.0\n")
        (self.overlay / "entrypoint.sh").write_bytes(b"#!/bin/sh\n")
        (self.overlay / "entrypoint.sh").chmod(0o755)
        (self.repository / "outside.txt").write_bytes(b"not part of the image\n")

        self.git_environment = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.root),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "GIT_AUTHOR_DATE": f"{_COMMIT_TIME} +0000",
            "GIT_COMMITTER_DATE": f"{_COMMIT_TIME} +0000",
        }
        self._git("init", "-q")
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "release")
        self.commit = self._git("rev-parse", "HEAD").strip()

        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        (fake_bin / "docker").write_text(_FAKE_DOCKER, encoding="utf-8")
        (fake_bin / "docker").chmod(0o755)
        self.log = self.root / "docker.log"
        self.record = self.root / "build.json"
        buildkit = re.search(r'^BUILDKIT_IMAGE="(.+)"$', _BUILD_SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)
        assert buildkit is not None
        self.environment = {
            **self.git_environment,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(self.root),
            "FAKE_DOCKER_LOG": str(self.log),
            "FAKE_BUILD_RECORD": str(self.record),
            "FAKE_BUILDKIT_IMAGE": buildkit.group(1),
            "FAKE_DIGEST": _DIGEST_A,
            "FAKE_TAG_DIGEST": _DIGEST_A,
            "FAKE_MANIFEST": _MANIFEST,
            # The dry run prints the same manifest, formatted differently.
            "FAKE_PLANNED": json.dumps(json.loads(_MANIFEST), indent=2),
        }

    def _git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repository), *arguments],
            check=True, capture_output=True, text=True, env=self.git_environment,
        ).stdout

    def _run(self, mode: str, target: str, **environment: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.script), mode, target],
            capture_output=True, text=True, cwd=self.root, env={**self.environment, **environment},
        )

    def _calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def _build(self) -> dict[str, Any]:
        return json.loads(self.record.read_text(encoding="utf-8"))

    def _build_arguments(self) -> list[str]:
        builds = [call for call in self._calls() if call[:2] == ["buildx", "build"]]
        self.assertEqual(len(builds), 1)
        return builds[0]

    def _age_the_checkout(self) -> None:
        """Old and future file times, an uncommitted edit, an untracked file, other modes."""
        os.utime(self.overlay / "Dockerfile", (978307200, 978307200))
        os.utime(self.overlay / "module.py", (_COMMIT_TIME + 86400, _COMMIT_TIME + 86400))
        (self.overlay / "module.py").write_bytes(b"x = 2  # not committed\n")
        (self.overlay / "untracked.py").write_bytes(b"y = 1\n")
        (self.overlay / "gamma_hotkey_sdk" / "requirements.txt").chmod(0o600)

    def test_the_context_is_the_commit_whatever_the_checkout_looks_like(self) -> None:
        self._age_the_checkout()
        done = self._run("oci", str(self.root / "image.tar"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip().splitlines()[-1], _DIGEST_A)
        self.assertIn("uncommitted changes", done.stderr)
        build = self._build()
        self.assertEqual(
            sorted(build["files"]),
            ["Dockerfile", "build-image.sh", "entrypoint.sh", "gamma_hotkey_sdk/requirements.txt", "module.py"],
        )
        # Every file has the commit time and the committed content and mode.
        self.assertEqual({time for time, _, _ in build["files"].values()}, {_COMMIT_TIME})
        self.assertEqual(build["files"]["module.py"][2], "x = 1\n")
        self.assertEqual(build["files"]["gamma_hotkey_sdk/requirements.txt"][1], 0o644)
        self.assertEqual(build["files"]["entrypoint.sh"][1], 0o755)
        # The context is a temporary directory, not the checkout, and it is
        # gone when the script ends.
        self.assertNotEqual(Path(build["context"]).resolve(), self.overlay)
        self.assertFalse(Path(build["context"]).exists())
        arguments = self._build_arguments()
        self.assertEqual(arguments[arguments.index("-f") + 1], f"{build['context']}/Dockerfile")
        self.assertIn("--no-cache", arguments)
        self.assertIn(f"SOURCE_DATE_EPOCH={_COMMIT_TIME}", arguments)

    def test_line_endings_are_not_converted(self) -> None:
        # A machine set to check files out with CRLF still builds the bytes
        # the commit has.
        self._git("config", "core.autocrlf", "true")
        self._git("config", "core.eol", "crlf")
        done = self._run("oci", str(self.root / "image.tar"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self._build()["files"]["module.py"][2], "x = 1\n")

    def test_the_context_mode_writes_the_same_files(self) -> None:
        self._age_the_checkout()
        target = self.root / "context"
        done = self._run("context", str(target))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), self.commit)
        self.assertEqual((target / "module.py").read_bytes(), b"x = 1\n")
        self.assertFalse((target / "untracked.py").exists())
        self.assertEqual(int((target / "Dockerfile").stat().st_mtime), _COMMIT_TIME)
        self.assertEqual(self._calls(), [])
        # A directory with something in it is left alone.
        again = self._run("context", str(target))
        self.assertEqual(again.returncode, 1)
        self.assertIn("not empty", again.stderr)

    def test_another_source_date_epoch_is_refused_unless_forced(self) -> None:
        for value, message in (
            ("1", "is not the commit time of HEAD"),
            (str(_COMMIT_TIME + 1), "is not the commit time of HEAD"),
            ("yesterday", "must be a Unix time in seconds"),
        ):
            done = self._run("oci", str(self.root / "image.tar"), SOURCE_DATE_EPOCH=value)
            self.assertEqual(done.returncode, 1, value)
            self.assertEqual(done.stdout, "")
            self.assertIn(message, done.stderr)
        self.assertEqual(self._calls(), [], "nothing may be built with a refused time")

        same = self._run("oci", str(self.root / "image.tar"), SOURCE_DATE_EPOCH=str(_COMMIT_TIME))
        self.assertEqual(same.returncode, 0, same.stderr)
        self.log.unlink()
        forced = self._run(
            "oci", str(self.root / "image.tar"), SOURCE_DATE_EPOCH="1", ALLOW_OTHER_SOURCE_DATE_EPOCH="1"
        )
        self.assertEqual(forced.returncode, 0, forced.stderr)
        self.assertIn("SOURCE_DATE_EPOCH=1", self._build_arguments())

    def test_push_tags_the_manifest_only_after_the_digest_was_checked(self) -> None:
        target = "registry.example/kubetee/gateway:1.2.3-kubetee.4"
        done = self._run("push", target, EXPECT_DIGEST=_DIGEST_A)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip().splitlines()[-1], _DIGEST_A)
        output = self._build()["output"]
        # Pushed by digest: the build names the repository and no tag.
        self.assertTrue(output.startswith("type=image,name=registry.example/kubetee/gateway,push-by-digest=true,push=true,"))
        self.assertNotIn("1.2.3-kubetee.4", output)
        calls = self._calls()
        create = [call for call in calls if call[:3] == ["buildx", "imagetools", "create"]]
        # A dry run first, then the tag; both copy the image as it is.
        self.assertEqual([("--dry-run" in call) for call in create], [True, False])
        for call in create:
            self.assertIn("--prefer-index=false", call)
            self.assertEqual(call[-3:], ["--tag", target, f"registry.example/kubetee/gateway@{_DIGEST_A}"])
        self.assertLess(calls.index(self._build_arguments()), calls.index(create[0]))

    def test_push_leaves_no_tag_when_the_tag_would_be_a_new_index(self) -> None:
        done = self._run(
            "push", "registry.example/kubetee/gateway:1.2.3-kubetee.4", EXPECT_DIGEST=_DIGEST_A, FAKE_PLANNED=_INDEX
        )
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout, "")
        self.assertIn("nothing was tagged", done.stderr)
        create = [call for call in self._calls() if call[:3] == ["buildx", "imagetools", "create"]]
        self.assertEqual([("--dry-run" in call) for call in create], [True])

    def test_push_leaves_no_tag_when_the_build_differs(self) -> None:
        target = "registry.example/kubetee/gateway:1.2.3-kubetee.4"
        done = self._run("push", target, EXPECT_DIGEST=_DIGEST_B)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout, "")
        self.assertIn(f"built {_DIGEST_A}, expected {_DIGEST_B}", done.stderr)
        self.assertIn("nothing was tagged", done.stderr)
        self.assertEqual([call for call in self._calls() if "imagetools" in call], [])

    def test_push_fails_when_the_tag_does_not_resolve_to_the_pushed_manifest(self) -> None:
        done = self._run(
            "push", "registry.example/kubetee/gateway:1.2.3-kubetee.4",
            EXPECT_DIGEST=_DIGEST_A, FAKE_TAG_DIGEST=_DIGEST_B,
        )
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout, "")
        self.assertIn(f"resolves to {_DIGEST_B}", done.stderr)

    def test_push_needs_a_tag_and_the_expected_digest(self) -> None:
        for target, environment in (
            ("registry.example/kubetee/gateway:1.2.3", {}),
            ("registry.example/kubetee/gateway:1.2.3", {"EXPECT_DIGEST": "sha256:abc"}),
            ("registry.example/kubetee/gateway", {"EXPECT_DIGEST": _DIGEST_A}),
            ("registry.example:5000/kubetee/gateway", {"EXPECT_DIGEST": _DIGEST_A}),
        ):
            done = self._run("push", target, **environment)
            self.assertEqual(done.returncode, 1, (target, environment))
            self.assertIn("push needs", done.stderr)
        self.assertEqual(self._calls(), [], "nothing may be built or pushed")

    def test_load_checks_an_expected_digest(self) -> None:
        done = self._run("load", "gateway:test", EXPECT_DIGEST=_DIGEST_B)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout, "")
        self.assertEqual(self._run("load", "gateway:test", EXPECT_DIGEST=_DIGEST_A).returncode, 0)
        self.assertEqual(self._run("load", "gateway:test").returncode, 0)

    def test_compare_says_same_or_different_and_leaves_nothing_behind(self) -> None:
        same = self._run("compare", "registry.example/kubetee/gateway:1.2.3")
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertIn(f"SAME: the published image is commit {self.commit}", same.stderr)
        archive = self._build()["output"].split("dest=", 1)[1].split(",", 1)[0]
        self.assertFalse(Path(archive).exists())

        different = self._run("compare", "registry.example/kubetee/gateway:1.2.3", FAKE_TAG_DIGEST=_DIGEST_B)
        self.assertEqual(different.returncode, 1)
        self.assertEqual(different.stdout, "")
        self.assertIn("DIFFERENT", different.stderr)
        archive = self._build()["output"].split("dest=", 1)[1].split(",", 1)[0]
        self.assertFalse(Path(archive).exists())
        # Only the repository, the stand-in and its two records are left in
        # the temporary directory: no context, archive or metadata file.
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["bin", "build.json", "docker.log", "repository"])

    def test_a_builder_on_another_buildkit_is_refused(self) -> None:
        done = self._run("oci", str(self.root / "image.tar"), FAKE_BUILDKIT_IMAGE="moby/buildkit:latest")
        self.assertEqual(done.returncode, 1)
        self.assertIn("does not run", done.stderr)
        self.assertEqual([call for call in self._calls() if call[:2] == ["buildx", "build"]], [])

    def test_outside_a_git_clone_the_script_says_so(self) -> None:
        copy = self.root / "plain" / "build-image.sh"
        copy.parent.mkdir()
        shutil.copyfile(_BUILD_SCRIPT, copy)
        copy.chmod(0o755)
        done = subprocess.run(
            [str(copy), "oci", str(self.root / "image.tar")],
            capture_output=True, text=True, cwd=self.root,
            env={**self.environment, "GIT_CEILING_DIRECTORIES": str(self.root)},
        )
        self.assertEqual(done.returncode, 1)
        self.assertIn("run it from a git clone", done.stderr)


class CheckApkPinsTests(unittest.TestCase):
    DATABASE = (
        "C:Q1aaaaaaaaaaaaaaaaaaaaaaaaaaaa=\nP:glibc-2.44\nV:2.44-r38\nA:x86_64\n\n"
        "C:Q1bbbbbbbbbbbbbbbbbbbbbbbbbbbb=\nP:glibc-2.44-locale-posix\nV:2.44-r38\nA:x86_64\n\n"
    )

    def _run(self, *pins: str) -> tuple[int, str, str]:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = Path(directory.name) / "installed"
        database.write_text(self.DATABASE, encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = check_apk_pins.main(["check_apk_pins.py", str(database), *pins])
        return status, out.getvalue(), err.getvalue()

    def test_matching_pins_pass(self) -> None:
        status, out, _ = self._run(
            "glibc-2.44=2.44-r38=Q1aaaaaaaaaaaaaaaaaaaaaaaaaaaa=",
            "glibc-2.44-locale-posix=2.44-r38=Q1bbbbbbbbbbbbbbbbbbbbbbbbbbbb=",
        )
        self.assertEqual(status, 0)
        self.assertIn("apk pin ok: glibc-2.44 2.44-r38", out)

    def test_a_package_name_is_matched_exactly(self) -> None:
        # glibc-2.44 must not be satisfied by the glibc-2.44-locale-posix record.
        records = check_apk_pins.installed(self.DATABASE)
        self.assertEqual(
            check_apk_pins.mismatches(records, [("glibc-2.44-locale", "2.44-r38", "Q1x")]),
            ["glibc-2.44-locale: 0 installed records, expected 1"],
        )

    def test_another_checksum_fails(self) -> None:
        status, _, err = self._run("glibc-2.44=2.44-r38=Q1cccccccccccccccccccccccccccc=")
        self.assertEqual(status, 1)
        self.assertIn("glibc-2.44: installed 2.44-r38 Q1aaaaaaaaaaaaaaaaaaaaaaaaaaaa=", err)

    def test_another_version_fails(self) -> None:
        status, _, err = self._run("glibc-2.44=2.44-r31=Q1aaaaaaaaaaaaaaaaaaaaaaaaaaaa=")
        self.assertEqual(status, 1)
        self.assertIn("pinned 2.44-r31", err)

    def test_a_missing_package_fails(self) -> None:
        status, _, err = self._run("ld-linux-2.44=2.44-r38=Q1dddddddddddddddddddddddddddd=")
        self.assertEqual(status, 1)
        self.assertIn("ld-linux-2.44: 0 installed records", err)

    def test_wrong_usage_fails(self) -> None:
        self.assertEqual(self._run()[0], 2)
        self.assertEqual(self._run("glibc-2.44=2.44-r38")[0], 2)
        self.assertEqual(self._run("glibc-2.44=2.44-r38=sha256:abc")[0], 2)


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

    def _error(self, first: Path, second: Path) -> str:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(oci_diff.main(["kubetee_oci_diff.py", str(first), str(second)]), 2)
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_an_image_index_gets_a_message_not_a_traceback(self) -> None:
        # What buildx writes with attestations or several platforms:
        # index.json names an index, which names the image manifests.
        good = self._archive("a.tar", [("app/module.py", b"x = 1\n", 0o644, 100)])
        nested = json.dumps({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [{"mediaType": "application/vnd.oci.image.manifest.v1+json", "digest": "sha256:" + "0" * 64}],
        }).encode()
        digest = "sha256:" + hashlib.sha256(nested).hexdigest()
        index = json.dumps({"schemaVersion": 2, "manifests": [{"digest": digest, "size": len(nested)}]}).encode()
        path = self.directory / "index.tar"
        with tarfile.open(path, "w") as archive:
            for name, content in (("index.json", index), (f"blobs/sha256/{digest.split(':', 1)[1]}", nested)):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        message = self._error(good, path)
        self.assertIn("is an image index, not one image", message)
        self.assertIn("build-image.sh oci", message)

    def test_an_unreadable_archive_gets_a_message(self) -> None:
        good = self._archive("a.tar", [("app/module.py", b"x = 1\n", 0o644, 100)])
        plain = self.directory / "plain.tar"
        plain.write_bytes(b"not a tar archive")
        self.assertIn("not a readable tar archive", self._error(good, plain))
        self.assertIn("not a readable tar archive", self._error(self.directory / "missing.tar", good))
        empty = self.directory / "empty.tar"
        with tarfile.open(empty, "w"):
            pass
        self.assertIn("has no index.json", self._error(good, empty))

    def test_a_zstd_layer_is_reported_by_digest_and_its_files_are_not_listed(self) -> None:
        first = self.directory / "a.tar"
        second = self.directory / "b.tar"
        _oci_archive(first, [self.base, b"\x28\xb5\x2f\xfd" + b"one"], "t0")
        _oci_archive(second, [self.base, b"\x28\xb5\x2f\xfd" + b"two"], "t0")
        status, out = self._diff(first, second)
        self.assertEqual(status, 1)
        self.assertIn("layer 1 differs", out)
        self.assertIn("files not listed", out)
        self.assertIn("zstd-compressed", out)

    def test_a_layer_that_is_no_tar_is_reported_without_a_traceback(self) -> None:
        first = self.directory / "a.tar"
        second = self.directory / "b.tar"
        _oci_archive(first, [self.base, b"\x1f\x8bbroken gzip"], "t0")
        _oci_archive(second, [self.base, _tar([("app/module.py", b"x = 1\n", 0o644, 100)])], "t0")
        status, out = self._diff(first, second)
        self.assertEqual(status, 1)
        self.assertIn("files not listed", out)


if __name__ == "__main__":
    unittest.main()
