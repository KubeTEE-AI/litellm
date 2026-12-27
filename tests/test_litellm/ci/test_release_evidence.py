"""Tests for .github/scripts/kubetee_release_evidence.py and the release workflow's invariants.

The helper drives the build workflow's two riskiest pieces of shell: the GHCR
tag auto-increment (a wrong answer re-tags a released image) and the release
manifest (the record of what was signed). The workflow-invariant tests pin the
publish-safety properties so a later edit cannot quietly reintroduce a
workflow_dispatch publish, a hardcoded evidence artifact name, or a privileged
token scope.

Runnable standalone (stdlib only, no pytest needed on the runner):

    python3 tests/test_litellm/ci/test_release_evidence.py
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final
from unittest import mock

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_MODULE_PATH: Final = _REPO_ROOT / ".github" / "scripts" / "kubetee_release_evidence.py"
_WORKFLOW_PATH: Final = _REPO_ROOT / ".github" / "workflows" / "build-litellm-overlay.yaml"
_spec: Final = importlib.util.spec_from_file_location("kubetee_release_evidence", _MODULE_PATH)
release_evidence: Final = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = release_evidence
_spec.loader.exec_module(release_evidence)


def _version(tag: str) -> dict[str, Any]:
    return {"metadata": {"container": {"tags": [tag]}}}


class NextTagTests(unittest.TestCase):
    """The auto-increment must see every issued counter or it re-issues a live tag."""

    def test_first_counter_is_one_when_no_versions_match(self) -> None:
        self.assertEqual(release_evidence.next_tag("1.110.2", []), "1.110.2-kubetee.1")

    def test_next_counter_is_above_the_maximum_issued(self) -> None:
        self.assertEqual(release_evidence.next_tag("1.110.2", [2, 9, 5]), "1.110.2-kubetee.10")

    def test_counters_ignore_other_bases_and_non_release_tags(self) -> None:
        versions = [
            _version("1.110.2-kubetee.3"),
            _version("1.110.20-kubetee.40"),  # different base must not match
            _version("1.110.2-kubetee.9-rc1"),  # not a release counter
            {"metadata": {"container": {"tags": []}}},  # untagged version
            {"metadata": {}},
        ]
        self.assertEqual(release_evidence.counters_in_versions(versions, "1.110.2"), [3])

    def test_all_pages_are_scanned_not_just_the_first(self) -> None:
        # Regression: the old inline grep read one page (100 versions). Once the
        # package passed that, the highest counter was invisible and publish
        # re-issued an existing tag. The maximum here sits on page 2.
        pages: dict[int, list[dict[str, Any]]] = {
            1: [_version("1.110.2-kubetee." + str(n)) for n in range(1, 101)],
            2: [_version("1.110.2-kubetee.250"), _version("1.110.2-kubetee.7")],
            3: [],
        }
        requested: list[int] = []

        def fetch_page(page: int, per_page: int) -> Any:
            self.assertEqual(per_page, 100)
            requested.append(page)
            return pages.get(page, [])

        counters = release_evidence.fetch_counters_across_pages(fetch_page, "1.110.2")
        self.assertEqual(release_evidence.next_tag("1.110.2", counters), "1.110.2-kubetee.251")
        self.assertEqual(requested, [1, 2, 3])

    def test_scan_stops_at_the_first_empty_page(self) -> None:
        requested: list[int] = []

        def fetch_page(page: int, per_page: int) -> Any:
            requested.append(page)
            return [_version("1.110.2-kubetee.4")] if page == 1 else []

        counters = release_evidence.fetch_counters_across_pages(fetch_page, "1.110.2")
        self.assertEqual(counters, [4])
        self.assertEqual(requested, [1, 2])

    def test_exhausted_pagination_refuses_to_guess(self) -> None:
        def fetch_page(page: int, per_page: int) -> Any:
            return [_version("1.110.2-kubetee." + str(page))]

        with self.assertRaises(release_evidence.ReleaseEvidenceError):
            release_evidence.fetch_counters_across_pages(fetch_page, "1.110.2", max_pages=3)

    def test_a_non_list_api_response_fails_closed(self) -> None:
        def fetch_page(page: int, per_page: int) -> Any:
            return {"message": "Bad credentials"}

        with self.assertRaises(release_evidence.ReleaseEvidenceError):
            release_evidence.fetch_counters_across_pages(fetch_page, "1.110.2")

    def test_pages_are_requested_with_pagination_parameters(self) -> None:
        captured_urls: list[str] = []

        def fake_urlopen(request: Any, timeout: int = 0) -> Any:
            captured_urls.append(request.full_url)
            raise release_evidence.ReleaseEvidenceError("stop after first request")

        with mock.patch.object(release_evidence.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(release_evidence.ReleaseEvidenceError):
                release_evidence.resolve_next_tag(
                    base_tag="1.110.2",
                    org="KubeTEE-AI",
                    package="litellm-database",
                    token="***",
                )
        self.assertEqual(len(captured_urls), 1)
        self.assertRegex(
            captured_urls[0],
            r"/orgs/KubeTEE-AI/packages/container/litellm-database/versions\?per_page=100&page=1\Z",
        )

    def test_api_failure_exits_non_zero(self) -> None:
        with mock.patch.object(
            release_evidence.urllib.request, "urlopen", side_effect=OSError("network down")
        ):
            code = release_evidence.main(
                ["next-tag", "--base-tag", "1.110.2", "--org", "KubeTEE-AI", "--package", "litellm-database"]
            )
        self.assertEqual(code, 1)


def _trivy_report() -> dict[str, Any]:
    return {
        "ArtifactName": "ghcr.io/kubetee-ai/litellm-database:1.110.2-kubetee.2",
        "Results": [
            {
                "Target": "python3.13/site-packages",
                "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-1", "Severity": "HIGH"},
                    {"VulnerabilityID": "CVE-2", "Severity": "critical"},
                    {"VulnerabilityID": "CVE-3", "Severity": "HIGH"},
                ],
            },
            {"Target": "wolfi", "Vulnerabilities": None},
        ],
    }


def _manifest_arguments(tmp: Path, published: bool) -> list[str]:
    arguments = [
        "manifest",
        "--output", str(tmp / "release-manifest.json"),
        "--repository", "KubeTEE-AI/litellm",
        "--source-sha", "abc123",
        "--ref", "refs/heads/kubetee-prod",
        "--event-name", "push",
        "--run-url", "https://github.com/KubeTEE-AI/litellm/actions/runs/42",
        "--base-tag", "1.110.2",
        "--base-digest", "sha256:3b239acc",
        "--tag", "1.110.2-kubetee.2",
        "--image-repo", "ghcr.io/kubetee-ai/litellm-database",
        "--image-digest", "sha256:deadbeef",
        "--trivy-report", str(tmp / "kubetee-trivy-report.json"),
        "--certificate-identity", "https://github.com/KubeTEE-AI/litellm/.github/workflows/build-litellm-overlay.yaml.*",
        "--certificate-oidc-issuer", "https://token.actions.githubusercontent.com",
    ]
    if published:
        arguments += [
            "--published",
            "--cosign-bundle", str(tmp / "kubetee-cosign-bundle.json"),
            "--cosign-verification", str(tmp / "kubetee-cosign-verification.json"),
            "--provenance", str(tmp / "kubetee-overlay-provenance.json"),
            "--provenance-verification", str(tmp / "kubetee-overlay-provenance-verification.json"),
        ]
    return arguments


def _write_evidence(tmp: Path) -> None:
    (tmp / "kubetee-trivy-report.json").write_text(json.dumps(_trivy_report()), encoding="utf-8")
    for name in (
        "kubetee-cosign-bundle.json",
        "kubetee-cosign-verification.json",
        "kubetee-overlay-provenance.json",
        "kubetee-overlay-provenance-verification.json",
    ):
        (tmp / name).write_text("{}", encoding="utf-8")


class ReleaseManifestTests(unittest.TestCase):
    def _run(self, published: bool) -> tuple[int, dict[str, Any]]:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            _write_evidence(tmp)
            code = release_evidence.main(_manifest_arguments(tmp, published))
            manifest = json.loads((tmp / "release-manifest.json").read_text(encoding="utf-8"))
        return code, manifest

    def test_signed_build_manifest_carries_every_audit_field(self) -> None:
        code, manifest = self._run(published=True)
        self.assertEqual(code, 0)
        self.assertTrue(manifest["published"])
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["missing"], [])
        self.assertEqual(manifest["source"]["sha"], "abc123")
        self.assertEqual(manifest["run"]["url"], "https://github.com/KubeTEE-AI/litellm/actions/runs/42")
        self.assertEqual(manifest["base"], {"tag": "1.110.2", "digest": "sha256:3b239acc"})
        self.assertEqual(manifest["image"]["tag"], "1.110.2-kubetee.2")
        self.assertEqual(manifest["image"]["digest"], "sha256:deadbeef")
        cosign = manifest["cosign"]
        self.assertEqual(cosign["signatureBundle"], "kubetee-cosign-bundle.json")
        self.assertEqual(cosign["provenancePredicate"], "kubetee-overlay-provenance.json")
        self.assertEqual(cosign["provenancePredicateType"], "slsaprovenance")
        self.assertEqual(cosign["signedImage"], "ghcr.io/kubetee-ai/litellm-database@sha256:deadbeef")
        self.assertEqual(cosign["certificateOidcIssuer"], "https://token.actions.githubusercontent.com")
        summary = manifest["trivy"]["summary"]
        self.assertEqual(summary["findingsBySeverity"], {"CRITICAL": 1, "HIGH": 2})
        self.assertEqual(summary["totalFindings"], 3)
        self.assertEqual(manifest["trivy"]["report"], "kubetee-trivy-report.json")

    def test_validation_build_records_null_cosign_and_still_succeeds(self) -> None:
        code, manifest = self._run(published=False)
        self.assertEqual(code, 0)
        self.assertFalse(manifest["published"])
        self.assertTrue(manifest["complete"])
        self.assertIsNone(manifest["cosign"]["signatureBundle"])
        self.assertIsNone(manifest["cosign"]["provenancePredicate"])
        self.assertIsNone(manifest["cosign"]["signedImage"])

    def test_signed_build_without_cosign_evidence_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            (tmp / "kubetee-trivy-report.json").write_text(json.dumps(_trivy_report()), encoding="utf-8")
            code = release_evidence.main(_manifest_arguments(tmp, published=True))
            manifest = json.loads((tmp / "release-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(manifest["complete"])
        self.assertIn("cosign.signatureBundle", manifest["missing"])
        self.assertIn("cosign.provenancePredicate", manifest["missing"])

    def test_trivy_summary_tolerates_an_empty_report(self) -> None:
        summary = release_evidence.trivy_summary({"Results": None})
        self.assertEqual(summary["findingsBySeverity"], {})
        self.assertEqual(summary["totalFindings"], 0)

    def test_unreadable_trivy_report_fails_the_manifest_step(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            (tmp / "kubetee-trivy-report.json").write_text("not json", encoding="utf-8")
            code = release_evidence.main(_manifest_arguments(tmp, published=False))
        self.assertEqual(code, 1)


class StagingDispatchTests(unittest.TestCase):
    def _dispatch(
        self, *, published: bool, mutate: Callable[[dict[str, Any]], object] | None = None
    ) -> tuple[int, dict[str, Any]]:
        manifest_code, manifest = ReleaseManifestTests()._run(published=published)
        self.assertEqual(manifest_code, 0)
        if mutate is not None:
            mutate(manifest)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            source = tmp / "manifest.json"
            destination = tmp / "dispatch.json"
            source.write_text(json.dumps(manifest), encoding="utf-8")
            code = release_evidence.main([
                "staging-dispatch", "--manifest", str(source), "--output", str(destination)
            ])
            payload: dict[str, Any] = (
                json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else {}
            )
        return code, payload

    def test_verified_release_is_sent_to_staging_with_exact_image_identity(self) -> None:
        code, payload = self._dispatch(published=True)
        self.assertEqual(code, 0)
        self.assertEqual(payload, {
            "event_type": "litellm-staging-candidate",
            "client_payload": {
                "image_tag": "1.110.2-kubetee.2",
                "image_digest": "sha256:deadbeef",
                "source_run": "https://github.com/KubeTEE-AI/litellm/actions/runs/42",
            },
        })

    def test_unpublished_and_incomplete_builds_cannot_enter_staging(self) -> None:
        mutations: tuple[tuple[bool, Callable[[dict[str, Any]], object] | None], ...] = (
            (False, None),
            (True, lambda manifest: manifest.update(complete=False)),
            (True, lambda manifest: manifest["source"].update(ref="refs/heads/unreviewed")),
        )
        for published, mutate in mutations:
            with self.subTest(published=published, mutate=mutate):
                code, payload = self._dispatch(published=published, mutate=mutate)
                self.assertEqual(code, 1)
                self.assertEqual(payload, {})

    def test_dispatch_cannot_claim_a_different_signed_image(self) -> None:
        code, payload = self._dispatch(
            published=True,
            mutate=lambda manifest: manifest["cosign"].update(
                signedImage="ghcr.io/kubetee-ai/litellm-database@sha256:different"
            ),
        )
        self.assertEqual(code, 1)
        self.assertEqual(payload, {})


_TEST_RUNNER: Final = _REPO_ROOT / ".github" / "scripts" / "kubetee-overlay-tests.sh"
_OVERLAY_TESTS: Final = _REPO_ROOT / "tests" / "test_litellm" / "tools" / "kubetee-litellm-overlay"


def _runner_plan() -> dict[str, dict[str, str]]:
    """The regression groups the CI runner script will run, by group name."""
    listed = subprocess.run(
        ["bash", str(_TEST_RUNNER), "--list"], capture_output=True, text=True, check=True, timeout=60
    ).stdout
    plan: dict[str, dict[str, str]] = {}
    for line in listed.splitlines():
        group, network, workdir, env, command = line.split("\t")
        plan[group] = {"network": network, "workdir": workdir, "env": env, "pytest": command}
    return plan


class WorkflowInvariantTests(unittest.TestCase):
    """Publish-safety properties of build-litellm-overlay.yaml, pinned."""

    workflow: str
    runner: str
    plan: dict[str, dict[str, str]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.workflow = _WORKFLOW_PATH.read_text(encoding="utf-8")
        cls.runner = _TEST_RUNNER.read_text(encoding="utf-8")
        cls.plan = _runner_plan()

    def overlay_gate(self, test_file: str) -> dict[str, str]:
        """The group that runs one overlay test file: whole, never -k deselected."""
        group = self.plan[f"overlay:{test_file}"]
        self.assertIn(f"/tests/test_litellm/tools/kubetee-litellm-overlay/{test_file}", group["pytest"])
        self.assertNotIn(" -k ", group["pytest"])
        self.assertNotIn("KUBETEE_TEST_PART", group["env"])
        return group

    def overlay_parts(self, test_file: str) -> list[dict[str, str]]:
        """The groups that run one overlay test file in parts: parts 1 to N of N, each told which it is."""
        names = sorted(name for name in self.plan if name.startswith(f"overlay:{test_file}@"))
        count = len(names)
        self.assertGreater(count, 1, test_file)
        self.assertEqual(names, [f"overlay:{test_file}@{part}/{count}" for part in range(1, count + 1)])
        groups = [self.plan[name] for name in names]
        for part, group in enumerate(groups, start=1):
            self.assertIn(f"/tests/test_litellm/tools/kubetee-litellm-overlay/{test_file}", group["pytest"])
            self.assertNotIn(" -k ", group["pytest"])
            self.assertEqual(group["env"].split()[-1], f"KUBETEE_TEST_PART={part}/{count}")
        return groups

    def test_regression_tests_run_through_the_shared_runner(self) -> None:
        self.assertIn("run: .github/scripts/kubetee-overlay-tests.sh", self.workflow)
        self.assertIn('- ".github/scripts/kubetee-overlay-tests.sh"', self.workflow)
        self.assertTrue(os.access(_TEST_RUNNER, os.X_OK), "the runner must be executable")

    def test_every_overlay_test_file_runs_whole_in_its_own_container(self) -> None:
        # One container for a file, or parts 1 to N of N for a file the runner splits.
        files = sorted(path.name for path in _OVERLAY_TESTS.glob("test_*.py"))
        groups = [name.split(":", 1)[1] for name in self.plan if name.startswith("overlay:")]
        self.assertEqual(sorted({name.split("@")[0] for name in groups}), files)
        split = sorted({name.split("@")[0] for name in groups if "@" in name})
        self.assertEqual(split, ["test_kubetee_client_tls.py"])
        for name in files:
            if name in split:
                self.assertNotIn(f"overlay:{name}", self.plan)
                self.overlay_parts(name)
            else:
                self.overlay_gate(name)
        for name, group in self.plan.items():
            if " -k " in group["pytest"]:
                self.assertTrue(name.startswith("upstream-unit-"), name)
                self.assertNotIn("kubetee-litellm-overlay", group["pytest"], name)

    def test_the_parts_of_a_split_file_must_add_up_to_the_file(self) -> None:
        # A part runs every Nth collected test; the runner fails unless the parts it ran report,
        # together, as many tests as the file has.
        self.assertIn('if index % self.n == self.k - 1]', self.runner)
        self.assertIn('f"kubetee-part {self.k}/{self.n}: runs {len(mine)} of {len(items)} collected tests"', self.runner)
        self.assertIn('if [ "$state" = ok ] && [ "$ran" = "$total" ]; then', self.runner)
        self.assertIn('failed+=("overlay:$file@*/$parts")', self.runner)

    def test_production_publish_requires_a_push_event(self) -> None:
        publish_line = next(
            line for line in self.workflow.splitlines() if line.strip().startswith("PUBLISH:")
        )
        self.assertIn("github.event_name == 'push'", publish_line)
        self.assertIn("refs/heads/kubetee-prod", publish_line)
        self.assertNotIn("'pull_request'", publish_line)

    def test_no_actions_write_permission(self) -> None:
        self.assertIsNone(re.search(r"(?m)^\s*actions:\s*write\s*$", self.workflow))

    def test_concurrent_runs_are_serialized_and_never_cancelled_mid_publish(self) -> None:
        self.assertRegex(self.workflow, r"(?m)^concurrency:\s*$")
        self.assertIn("cancel-in-progress: false", self.workflow)

    def test_evidence_artifact_name_is_derived_from_the_resolved_tag(self) -> None:
        self.assertIn("name: ${{ steps.resolve-tag.outputs.evidence_name }}", self.workflow)
        self.assertNotIn("litellm-1.110.2-kubetee-release", self.workflow)

    def test_release_manifest_is_emitted_and_archived(self) -> None:
        self.assertIn("kubetee_release_evidence.py manifest", self.workflow)
        self.assertIn("/tmp/kubetee-release-manifest.json", self.workflow)

    def test_scan_and_provenance_gates_are_preserved(self) -> None:
        self.assertIn("cosign attest --yes --type slsaprovenance", self.workflow)
        self.assertIn("cosign sign --yes", self.workflow)
        self.assertIn("trivy image", self.workflow)
        self.assertIn("--exit-code 1", self.workflow)
        self.assertIn("cosign verify", self.workflow)

    def test_response_priced_mcp_admission_is_an_unfiltered_release_gate(self) -> None:
        # LiteLLM 1.112 skips the budget check for MCP calls it classifies as free; the overlay keeps
        # provider-invoiced servers (response_cost_field) charging. The gate must run, not be -k deselected.
        self.assertEqual(self.overlay_gate("test_mcp_charging_admission.py")["network"], "network=off")

    def test_semver_security_fix_is_verified_in_the_built_image(self) -> None:
        # From 1.112.2 the upstream base already ships the fixed semver 3.1.3, so the
        # wheel backport is gone; the built-image check keeps CVE-2026-140095 closed.
        self.assertIn('version("semver") == "3.1.3"', self.workflow)

    def test_openssl_and_nodejs_security_fixes_are_verified_in_the_built_image(self) -> None:
        # From 1.112.7 the upstream base ships the fixed OpenSSL and Node.js packages (1.115.1:
        # openssl-4.0 4.0.5_git20261222-r0, nodejs-26 26.15.1-r0), so the
        # apk backports are gone (re-adding them would pin older releases than the base has);
        # the built-image check keeps the CVEs closed.
        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        self.assertNotIn("openssl", dockerfile.split("RUN ", 1)[1])
        self.assertNotIn("nodejs", dockerfile.split("RUN ", 1)[1])
        packages = (
            "openssl-4.0=4.0.5_git20261222-r0",
            "openssl-4.0-libcrypto=4.0.5_git20261222-r0",
            "openssl-4.0-libssl=4.0.5_git20261222-r0",
        )
        self.assertIn(f"for p in {' '.join(packages)}; do apk info -e \"$p\" || exit 1; done", self.workflow)
        self.assertIn('apk info -e "nodejs-26=26.15.1-r0"', self.workflow)

    def test_glibc_security_fix_from_the_base_is_verified_in_the_built_image(self) -> None:
        # CVE-2026-136270 is fixed from 2.44-r34 and the 1.115.1 base ships the four glibc packages at
        # 2.44-r39, so the overlay no longer upgrades them; the built-image check keeps it closed.
        packages = (
            "glibc-2.44=2.44-r39",
            "ld-linux-2.44=2.44-r39",
            "libcrypt1-2.44=2.44-r39",
            "glibc-2.44-locale-posix=2.44-r39",
        )
        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        self.assertNotIn("glibc", dockerfile.split("RUN ", 1)[1])
        self.assertIn(f"for p in {' '.join(packages)}; do apk info -e \"$p\" || exit 1; done", self.workflow)

    def test_the_built_image_has_no_set_user_id_or_set_group_id_file(self) -> None:
        self.assertIn('found="$(find / -xdev -type f -perm /6000)" || exit 1;', self.workflow)

    def test_hotkey_auth_module_is_in_every_measured_inventory(self) -> None:
        module = "kubetee_gamma_hotkey_auth.py"
        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        copy_command = next(
            line for line in dockerfile.splitlines() if line.startswith("COPY") and "sitecustomize.py" in line
        )
        self.assertIn(module, copy_command.split())
        presence_loop = next(line for line in self.workflow.splitlines() if line.strip().startswith("for f in "))
        self.assertIn(module, presence_loop.split())
        manifest = self.workflow.split("expected='", 1)[1].split("'", 1)[0].split()
        self.assertIn(module, manifest)
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertIn(f"'{module}'", built_image_check)

    def test_retired_glm_effort_module_is_absent_from_every_inventory(self) -> None:
        # Retired 2026-12-09: the hook matched only pre-`-tee` GLM names, so it never fired after
        # the hard cut-over. The gates must keep it out of the image, not merely stop listing it.
        module = "kubetee_glm_effort.py"
        overlay = _REPO_ROOT / "tools/kubetee-litellm-overlay"
        self.assertFalse((overlay / module).exists())
        dockerfile = (overlay / "Dockerfile").read_text(encoding="utf-8")
        copy_command = next(
            line for line in dockerfile.splitlines() if line.startswith("COPY") and "sitecustomize.py" in line
        )
        self.assertNotIn(module, copy_command.split())
        presence_loop = next(line for line in self.workflow.splitlines() if line.strip().startswith("for f in "))
        self.assertNotIn(module, presence_loop.split())
        manifest = self.workflow.split("expected='", 1)[1].split("'", 1)[0].split()
        self.assertNotIn(module, manifest)
        self.assertIn(f"test ! -e {module}", self.workflow)
        self.assertIn("find_spec('kubetee_glm_effort') is None", self.workflow)
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertNotIn("kubetee_glm_effort", built_image_check)
        self.assertNotIn("KubeTEEGlmEffort", self.workflow)
        sitecustomize = (overlay / "sitecustomize.py").read_text(encoding="utf-8")
        self.assertNotIn("kubetee_glm_effort", sitecustomize)

    def test_hotkey_auth_gate_uses_pinned_sdk_and_runs_entire_file(self) -> None:
        self.assertIn(
            'cat tools/kubetee-litellm-overlay/gamma_hotkey_sdk/requirements.txt >> "$DEPS/requirements.txt"',
            self.runner,
        )
        self.overlay_gate("test_kubetee_gamma_hotkey_auth.py")

    def test_skill_download_gate_is_measured_installed_and_asserted(self) -> None:
        module = "kubetee_skill_download_gate.py"
        overlay = _REPO_ROOT / "tools/kubetee-litellm-overlay"
        dockerfile = (overlay / "Dockerfile").read_text(encoding="utf-8")
        copy_command = next(
            line for line in dockerfile.splitlines() if line.startswith("COPY") and "sitecustomize.py" in line
        )
        self.assertIn(module, copy_command.split())
        presence_loop = next(line for line in self.workflow.splitlines() if line.strip().startswith("for f in "))
        self.assertIn(module, presence_loop.split())
        manifest = self.workflow.split("expected='", 1)[1].split("'", 1)[0].split()
        self.assertIn(module, manifest)

        self.assertEqual(self.overlay_gate("test_kubetee_skill_download_gate.py")["network"], "network=off")
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertIn(f"'{module}'", built_image_check)
        self.assertIn("assert_download_gate(proxy_server.app)", built_image_check)
        # Always on: sitecustomize installs it after btauth/1, and the entrypoint asserts it unconditionally.
        sitecustomize = (overlay / "sitecustomize.py").read_text(encoding="utf-8")
        gamma = sitecustomize.index("from kubetee_gamma_hotkey_bindings import install_on_import")
        download_gate = sitecustomize.index("from kubetee_skill_download_gate import install_on_import")
        self.assertLess(gamma, download_gate)
        gate_line = next(line for line in sitecustomize.splitlines() if "kubetee_skill_download_gate" in line)
        self.assertFalse(gate_line.startswith(" "), "the gate must not be opt-in")
        entrypoint = (overlay / "kubetee-entrypoint.sh").read_text(encoding="utf-8")
        line = next(line for line in entrypoint.splitlines() if "assert_installed as assert_download_gate" in line)
        self.assertFalse(line.startswith(" "), "the gate assertion must not sit inside a conditional block")

    def test_hotkey_bindings_are_measured_and_fully_exercised(self) -> None:
        module = "kubetee_gamma_hotkey_bindings.py"
        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        copy_command = next(
            line for line in dockerfile.splitlines() if line.startswith("COPY") and "sitecustomize.py" in line
        )
        self.assertIn(module, copy_command.split())
        presence_loop = next(line for line in self.workflow.splitlines() if line.strip().startswith("for f in "))
        self.assertIn(module, presence_loop.split())
        manifest = self.workflow.split("expected='", 1)[1].split("'", 1)[0].split()
        self.assertIn(module, manifest)

        self.assertEqual(self.overlay_gate("test_kubetee_gamma_hotkey_bindings.py")["network"], "network=off")
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertIn(f"'{module}'", built_image_check)
        self.assertIn("__import__('kubetee_gamma_hotkey_bindings')", built_image_check)
        overlay = _REPO_ROOT / "tools/kubetee-litellm-overlay"
        entrypoint = (overlay / "kubetee-entrypoint.sh").read_text(encoding="utf-8")
        self.assertIn("assert_installed as assert_hotkey_auth", entrypoint)
        sitecustomize = (overlay / "sitecustomize.py").read_text(encoding="utf-8")
        self.assertIn("from kubetee_gamma_hotkey_bindings import install_on_import", sitecustomize)

    def test_gamma_gateway_factory_is_measured_and_fully_exercised(self) -> None:
        module = "kubetee_gamma_gateway.py"
        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        copy_command = next(
            line for line in dockerfile.splitlines() if line.startswith("COPY") and "sitecustomize.py" in line
        )
        self.assertIn(module, copy_command.split())
        presence_loop = next(line for line in self.workflow.splitlines() if line.strip().startswith("for f in "))
        self.assertIn(module, presence_loop.split())
        manifest = self.workflow.split("expected='", 1)[1].split("'", 1)[0].split()
        self.assertIn(module, manifest)

        self.assertEqual(self.overlay_gate("test_kubetee_gamma_gateway.py")["network"], "network=off")
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertIn(f"'{module}'", built_image_check)
        self.assertIn("import kubetee_gamma_gateway", built_image_check)
        self.assertIn("Path(kubetee_gamma_gateway.__file__).resolve().is_relative_to(base)", built_image_check)

    def test_removed_gamma_credit_guard_cannot_return(self) -> None:
        self.assertIn("test ! -e kubetee_gamma_credit_guard.py", self.workflow)
        self.assertIn("assert importlib.util.find_spec('kubetee_gamma_credit_guard') is None", self.workflow)
        self.assertFalse((_REPO_ROOT / "tools/kubetee-litellm-overlay/kubetee_gamma_credit_guard.py").exists())

    def test_hotkey_sdk_layer_has_locked_missing_closure_and_appended_path(self) -> None:
        sdk_directory = _REPO_ROOT / "tools/kubetee-litellm-overlay/gamma_hotkey_sdk"
        requirements_path = sdk_directory / "requirements.txt"
        self.assertTrue(requirements_path.is_file(), requirements_path)
        requirements = requirements_path.read_text(encoding="utf-8")
        requirement_names = {
            line.split("==", 1)[0].strip()
            for line in requirements.splitlines()
            if "==" in line and not line.lstrip().startswith("#")
        }
        self.assertEqual(
            requirement_names,
            {
                "bitarray",
                "bittensor",
                "bittensor-core",
                "ckzg",
                "cytoolz",
                "eth-abi",
                "eth-account",
                "eth-hash",
                "eth-keyfile",
                "eth-keys",
                "eth-rlp",
                "eth-typing",
                "eth-utils",
                "hexbytes",
                "parsimonious",
                "pycryptodome",
                "qrcode",
                "rlp",
                "shellingham",
                "toolz",
                "typer",
            },
        )
        self.assertIn("bittensor==11.3.15", requirements)
        self.assertGreaterEqual(requirements.count("--hash=sha256:"), len(requirement_names))
        self.assertEqual((sdk_directory / "site-path.pth").read_text(encoding="utf-8"), "/opt/kubetee-gamma-sdk\n")

        dockerfile = (_REPO_ROOT / "tools/kubetee-litellm-overlay/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(
            "COPY --chmod=0644 gamma_hotkey_sdk/requirements.txt /tmp/gamma-hotkey-sdk-requirements.txt", dockerfile
        )
        install = dockerfile.split("uv pip install --target /opt/kubetee-gamma-sdk", 1)[1].split(
            "COPY --chmod=0644 gamma_hotkey_sdk/site-path.pth", 1
        )[0]
        self.assertIn("--require-hashes", install)
        self.assertIn("--no-deps", install)
        self.assertIn(
            "COPY --chmod=0644 gamma_hotkey_sdk/site-path.pth"
            " /app/.venv/lib/python3.13/site-packages/zzz-kubetee-gamma-sdk.pth",
            dockerfile,
        )

    def test_hotkey_auth_built_image_smoke_checks_sdk_identity_and_precedence(self) -> None:
        built_image_check = self.workflow.split("- name: Verify built image and published registry reference", 1)[1]
        self.assertIn("import bittensor", built_image_check)
        self.assertIn("import kubetee_gamma_hotkey_auth", built_image_check)
        self.assertIn("version('bittensor') == '11.3.15'", built_image_check)
        self.assertIn("sys.path.index('/app/.venv/lib/python3.13/site-packages')", built_image_check)
        self.assertIn("sys.path.index('/opt/kubetee-gamma-sdk')", built_image_check)

    def test_verified_publish_dispatches_its_manifest_to_staging(self) -> None:
        step_name = "- name: Stage the verified release candidate\n"
        self.assertIn(step_name, self.workflow)
        dispatch = self.workflow[self.workflow.index(step_name):]
        self.assertIn("if: ${{ env.PUBLISH == 'true' }}", dispatch)
        self.assertIn("secrets.FLEET_DISPATCH_TOKEN", dispatch)
        payload_generation = "kubetee_release_evidence.py staging-dispatch"
        api_call = "gh api repos/pamanseau/fleet-kubetee/dispatches --input"
        self.assertLess(dispatch.index(payload_generation), dispatch.index(api_call))
        self.assertGreater(
            self.workflow.index(step_name),
            self.workflow.index("- name: Verify built image and published registry reference\n"),
        )

    def test_bundle_interfaces_are_checked_before_build(self) -> None:
        checker = "- name: Check the pinned signer interface before building\n"
        builder = "- name: Build and push overlay image (publish only from kubetee-prod)\n"
        self.assertEqual(self.workflow.count(checker), 1)
        check_start = self.workflow.index(checker)
        build_start = self.workflow.index(builder)
        self.assertLess(check_start, build_start)
        step = self.workflow[check_start:build_start]
        prefix = "python3 - <<'PY'\n"
        code_start = step.index(prefix) + len(prefix)
        code_end = step.index("\n          PY", code_start)
        script = textwrap.dedent(step[code_start:code_end])
        ast.parse(script, filename="cosign preflight")
        commands = ("sign", "attest", "verify", "verify-attestation")

        def run_preflight(bad_command: str | None = None, missing_bundle: str | None = None) -> list[list[str]]:
            def fake_help(arguments: list[str], *, text: bool) -> str:
                self.assertEqual(arguments[0], "cosign")
                self.assertEqual(len(arguments), 3)
                self.assertEqual(arguments[2], "--help")
                self.assertTrue(text)
                command = arguments[1]
                if command == bad_command:
                    raise subprocess.CalledProcessError(2, arguments)
                if command == missing_bundle:
                    return "--output FILE\n"
                # Cosign 3.1.6 renders its empty default as --bundle=''.
                if command in {"sign", "attest"}:
                    return "--bundle=''\n"
                # These verification commands use online bundle discovery here.
                return "--output FILE\n"

            with mock.patch("subprocess.check_output", side_effect=fake_help) as help_calls:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(script, "cosign-preflight.py", "exec"), {})
            return [call.args[0] for call in help_calls.call_args_list]

        expected = [["cosign", command, "--help"] for command in commands]
        self.assertEqual(run_preflight(), expected)
        for command in ("sign", "attest"):
            with self.subTest(missing_bundle=command):
                with self.assertRaisesRegex(AssertionError, command):
                    run_preflight(missing_bundle=command)
        for command in commands:
            with self.subTest(bad_command=command):
                with self.assertRaisesRegex(subprocess.CalledProcessError, command):
                    run_preflight(bad_command=command)


if __name__ == "__main__":
    unittest.main()
