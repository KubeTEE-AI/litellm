"""Rekor v2 signing helper: v2-only signing config, bundle assertion and bounded retry."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("kubetee_rekor_v2", ROOT / ".github/scripts/kubetee_rekor_v2.py")
assert SPEC and SPEC.loader
rekor = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rekor
SPEC.loader.exec_module(rekor)

V1_URL = "https://rekor.example"
V2_URL = "https://log2099-1.rekor.example"
V1_ID = "djE="
V2_ID = "djI="

SIGNING_CONFIG = {
    "mediaType": "application/vnd.dev.sigstore.signingconfig.v0.2+json",
    "rekorTlogUrls": [
        {"url": V2_URL, "majorApiVersion": 2, "operator": "example"},
        {"url": V1_URL, "majorApiVersion": 1, "operator": "example"},
    ],
    "tsaUrls": [{"url": "https://timestamp.example/api/v1/timestamp", "majorApiVersion": 1}],
    "rekorTlogConfig": {"selector": "ANY"},
}
TRUSTED_ROOT = {"tlogs": [
    {"baseUrl": V1_URL, "logId": {"keyId": V1_ID}},
    {"baseUrl": V2_URL, "logId": {"keyId": V2_ID}},
]}
V2_ENTRY = {
    "logIndex": "7",
    "logId": {"keyId": V2_ID},
    "kindVersion": {"kind": "dsse", "version": "0.0.2"},
    "inclusionProof": {"logIndex": "7", "checkpoint": {"envelope": "log2099-1.rekor.example\n8\n..."}},
    "canonicalizedBody": "e30=",
}
V1_ENTRY = {
    "logIndex": "9",
    "logId": {"keyId": V1_ID},
    "kindVersion": {"kind": "dsse", "version": "0.0.1"},
    "integratedTime": "1765400000",
    "inclusionPromise": {"signedEntryTimestamp": "c2V0"},
    "inclusionProof": {"logIndex": "9", "checkpoint": {"envelope": "rekor.example\n10\n..."}},
}


def bundle(*entries: dict, timestamps: bool = True) -> dict:
    material = {"tlogEntries": list(entries)}
    if timestamps:
        material["timestampVerificationData"] = {"rfc3161Timestamps": [{"signedTimestamp": "dHM="}]}
    return {"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json", "verificationMaterial": material}


class SigningConfigTest(unittest.TestCase):
    def test_keeps_only_rekor_v2_services(self) -> None:
        config = rekor.rekor_v2_only(SIGNING_CONFIG)
        self.assertEqual([service["url"] for service in config["rekorTlogUrls"]], [V2_URL])
        self.assertEqual(config["tsaUrls"], SIGNING_CONFIG["tsaUrls"])
        self.assertEqual(len(SIGNING_CONFIG["rekorTlogUrls"]), 2, "the input config is not mutated")

    def test_refuses_a_config_without_a_v2_log_or_a_timestamp_authority(self) -> None:
        only_v1 = {**SIGNING_CONFIG, "rekorTlogUrls": SIGNING_CONFIG["rekorTlogUrls"][1:]}
        plain_http = {**SIGNING_CONFIG, "rekorTlogUrls": [{"url": "http://log.example", "majorApiVersion": 2}]}
        for config in (only_v1, plain_http, {**SIGNING_CONFIG, "tsaUrls": []}, {}):
            with self.subTest(config=config), self.assertRaises(rekor.RekorV2Error):
                rekor.rekor_v2_only(config)

    def test_log_ids_are_those_of_the_v2_logs_only(self) -> None:
        self.assertEqual(rekor.rekor_v2_log_ids(SIGNING_CONFIG, TRUSTED_ROOT), frozenset({V2_ID}))
        with self.assertRaises(rekor.RekorV2Error):
            rekor.rekor_v2_log_ids(SIGNING_CONFIG, {"tlogs": TRUSTED_ROOT["tlogs"][:1]})


class BundleTest(unittest.TestCase):
    ids = frozenset({V2_ID})

    def test_accepts_a_rekor_v2_entry_with_a_signed_timestamp(self) -> None:
        for kind in ("dsse", "hashedrekord"):
            entry = {**V2_ENTRY, "kindVersion": {"kind": kind, "version": "0.0.2"}}
            self.assertEqual(rekor.assert_rekor_v2_bundle(bundle(entry), self.ids),
                             [f"{kind} 0.0.2 log {V2_ID} index 7"])
        self.assertTrue(rekor.assert_rekor_v2_bundle(bundle({**V2_ENTRY, "integratedTime": "0"}), self.ids))

    def test_refuses_rekor_v1_and_incomplete_bundles(self) -> None:
        no_checkpoint = copy.deepcopy(V2_ENTRY)
        del no_checkpoint["inclusionProof"]["checkpoint"]
        cases = {
            "v1 entry": bundle(V1_ENTRY),
            "v1 entry beside v2": bundle(V2_ENTRY, V1_ENTRY),
            "inclusion promise": bundle({**V2_ENTRY, "inclusionPromise": {"signedEntryTimestamp": "c2V0"}}),
            "integrated time": bundle({**V2_ENTRY, "integratedTime": "1765400000"}),
            "v1 kind version": bundle({**V2_ENTRY, "kindVersion": {"kind": "dsse", "version": "0.0.1"}}),
            "unknown kind": bundle({**V2_ENTRY, "kindVersion": {"kind": "intoto", "version": "0.0.2"}}),
            "another log": bundle({**V2_ENTRY, "logId": {"keyId": V1_ID}}),
            "no checkpoint": bundle(no_checkpoint),
            "no timestamp": bundle(V2_ENTRY, timestamps=False),
            "no entry": bundle(),
            "no material": {},
        }
        for name, value in cases.items():
            with self.subTest(name), self.assertRaises(rekor.RekorV2Error):
                rekor.assert_rekor_v2_bundle(value, self.ids)


class RetryTest(unittest.TestCase):
    command = ["cosign", "sign", "--yes", "--signing-config", "sc.json", "ghcr.io/o/i@sha256:00"]

    def run_with(self, statuses: list[int]) -> tuple[list[list[str]], list[float]]:
        calls: list[list[str]] = []
        sleeps: list[float] = []

        def call(command: list[str]) -> int:
            calls.append(list(command))
            return statuses[len(calls) - 1]

        with contextlib.redirect_stderr(io.StringIO()):
            rekor.retry(self.command, sleep=sleeps.append, call=call)
        return calls, sleeps

    def test_stops_at_the_first_success(self) -> None:
        calls, sleeps = self.run_with([1, 0])
        self.assertEqual(calls, [self.command, self.command])
        self.assertEqual(sleeps, [15])

    def test_three_failures_fail_without_any_other_command(self) -> None:
        calls: list[list[str]] = []
        sleeps: list[float] = []
        with self.assertRaisesRegex(rekor.RekorV2Error, "no fallback to Rekor v1"), \
                contextlib.redirect_stderr(io.StringIO()):
            rekor.retry(self.command, sleep=sleeps.append, call=lambda command: calls.append(list(command)) or 1)
        self.assertEqual(calls, [self.command] * 3)
        self.assertEqual(sleeps, [15, 45])

    def test_runs_only_cosign_with_an_explicit_signing_config(self) -> None:
        for command in (["cosign", "sign", "--yes", "img"], ["sh", "-c", "cosign --signing-config x"]):
            with self.subTest(command=command), self.assertRaises(rekor.RekorV2Error):
                rekor.retry(command, sleep=lambda _: None, call=lambda _: 0)


class PreflightTest(unittest.TestCase):
    def test_requires_every_flag_and_prints_the_version(self) -> None:
        def help_for(arguments: list[str]) -> str:
            if arguments == ["cosign", "version"]:
                return "GitVersion:    v3.1.6"
            command = tuple(arguments[1:-1])
            return "\n".join(f"    {flag}='':" for flag in rekor.REQUIRED_FLAGS[command])

        with contextlib.redirect_stdout(io.StringIO()):
            rekor.preflight(help_for)
        for command in rekor.REQUIRED_FLAGS:
            def missing(arguments: list[str], command: tuple[str, ...] = command) -> str:
                return "    --out='':" if tuple(arguments[1:-1]) == command else help_for(arguments)

            with self.subTest(command=command), self.assertRaisesRegex(rekor.RekorV2Error, " ".join(command)), \
                    contextlib.redirect_stdout(io.StringIO()):
                rekor.preflight(missing)


class WorkflowTest(unittest.TestCase):
    workflow = (ROOT / ".github/workflows/build-litellm-overlay.yaml").read_text()
    rehearsal = (ROOT / ".github/workflows/rehearse-rekor-v2-signing.yaml").read_text()

    def test_every_upload_goes_through_the_v2_signing_config(self) -> None:
        for text in (self.workflow, self.rehearsal):
            for command in ("cosign sign --yes", "cosign attest --yes --type slsaprovenance"):
                for line in (line for line in text.splitlines() if command in line):
                    self.assertIn("kubetee_rekor_v2.py retry -- ", line)
                    self.assertIn("--signing-config", line)
            self.assertNotIn("rekor.sigstore.dev", text)
            self.assertNotIn("--rekor-url", text)

    def test_each_upload_is_asserted_on_rekor_v2(self) -> None:
        self.assertEqual(self.workflow.count("kubetee_rekor_v2.py assert-bundle"), 2)
        self.assertIn(".github/scripts/kubetee_rekor_v2.py", self.workflow.split("pull_request:", 1)[0])


if __name__ == "__main__":
    unittest.main()
