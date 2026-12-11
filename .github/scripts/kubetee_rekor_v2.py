#!/usr/bin/env python3
"""Keyless cosign signing on Sigstore's Rekor v2 log, never Rekor v1.

The gateway image is signed and attested by GitHub Actions only. Cosign 3.1.6
reads its signing services from a Sigstore signing config; without one it uses
the TUF default, whose Rekor service is the v1 log (``rekor.sigstore.dev``).
This helper pins every signature of a run to Rekor v2. Stdlib only.

    kubetee_rekor_v2.py preflight
        Print ``cosign version`` and require the flags used below.

    kubetee_rekor_v2.py signing-config --out SC --trusted-root-out TR
        ``cosign signing-config create --with-default-rekor-v2`` and
        ``cosign trusted-root create --with-default-services``: both fetched
        through cosign's TUF client from the Sigstore TUF root in this run, so
        no log URL is written here or committed. The signing config keeps only
        its Rekor services with major API version 2 and fails when none is
        left: cosign's service selection would otherwise fall back to v1 if the
        v2 entry ever expired. Rekor v2 does not timestamp entries, so a
        timestamp authority is required too.

    kubetee_rekor_v2.py retry -- cosign sign|attest ... --signing-config SC ...
        Run one signing upload, at most three attempts with backoff. Each attempt
        runs the identical command with the same v2-only signing config.

    kubetee_rekor_v2.py assert-bundle BUNDLE --signing-config SC --trusted-root TR
        Fail unless every transparency-log entry in the bundle is a Rekor v2
        entry (kind version 0.0.2, no inclusion promise, no integrated time,
        an inclusion proof with a checkpoint) from a log the v2-only signing
        config names, and the bundle carries an RFC 3161 timestamp.

Failures print a ``::error::`` line to stderr and exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

REKOR_V2_API: Final = 2
REKOR_V2_ENTRY_VERSION: Final = "0.0.2"
REKOR_V2_KINDS: Final = frozenset({"hashedrekord", "dsse"})
ATTEMPTS: Final = 3
BACKOFF_SECONDS: Final = (15, 45)
REQUIRED_FLAGS: Final = {
    ("sign",): ("--signing-config", "--bundle"),
    ("attest",): ("--signing-config", "--bundle"),
    ("signing-config", "create"): ("--with-default-rekor-v2", "--out"),
    ("trusted-root", "create"): ("--with-default-services", "--out"),
    ("verify-blob-attestation",): ("--bundle", "--trusted-root", "--digest", "--digestAlg"),
}


class RekorV2Error(Exception):
    """The run is not on Rekor v2; callers must fail closed."""


def _flags(help_text: str) -> set[str]:
    # Cosign 3.1.6 renders flags as `--name=default:`; keep the name only.
    return {
        line.strip().split(maxsplit=1)[0].split("=", 1)[0]
        for line in help_text.splitlines()
        if line.strip().startswith("--")
    }


def preflight(run: Callable[[list[str]], str]) -> None:
    print(run(["cosign", "version"]))  # noqa: T201  # the cosign version is run evidence
    for command, required in REQUIRED_FLAGS.items():
        flags = _flags(run(["cosign", *command, "--help"]))
        missing = [flag for flag in required if flag not in flags]
        if missing:
            raise RekorV2Error(f"cosign {' '.join(command)} lacks {', '.join(missing)}")
        print(f"cosign {' '.join(command)}: {', '.join(required)} available")  # noqa: T201  # CI progress


def rekor_v2_only(signing_config: dict[str, Any]) -> dict[str, Any]:
    """The signing config with its Rekor v1 services removed; refuse one without v2 or a TSA."""
    services = signing_config.get("rekorTlogUrls")
    if not isinstance(services, list):
        raise RekorV2Error("signing config has no rekorTlogUrls list")
    v2 = [service for service in services if isinstance(service, dict) and service.get("majorApiVersion") == REKOR_V2_API]
    if not v2 or not all(isinstance(service.get("url"), str) and service["url"].startswith("https://") for service in v2):
        raise RekorV2Error("the Sigstore signing config names no HTTPS Rekor v2 log")
    if not signing_config.get("tsaUrls"):
        raise RekorV2Error("Rekor v2 needs a timestamp authority and the signing config names none")
    return {**signing_config, "rekorTlogUrls": v2}


def rekor_v2_log_ids(signing_config: dict[str, Any], trusted_root: dict[str, Any]) -> frozenset[str]:
    """The trusted-root key ids of the Rekor v2 logs the signing config names."""
    urls = {service["url"].rstrip("/") for service in rekor_v2_only(signing_config)["rekorTlogUrls"]}
    ids = frozenset(
        log["logId"]["keyId"]
        for log in trusted_root.get("tlogs") or []
        if isinstance(log, dict) and str(log.get("baseUrl", "")).rstrip("/") in urls
        and isinstance(log.get("logId"), dict) and isinstance(log["logId"].get("keyId"), str)
    )
    if not ids:
        raise RekorV2Error("the trusted root has no key for the Rekor v2 log the signing config names")
    return ids


def assert_rekor_v2_bundle(bundle: dict[str, Any], log_ids: frozenset[str]) -> list[str]:
    """Return a description of each v2 entry; raise unless the bundle is on Rekor v2 only."""
    material = bundle.get("verificationMaterial")
    if not isinstance(material, dict):
        raise RekorV2Error("bundle has no verificationMaterial")
    entries = material.get("tlogEntries")
    if not isinstance(entries, list) or not entries:
        raise RekorV2Error("bundle has no transparency-log entry")
    timestamps = (material.get("timestampVerificationData") or {}).get("rfc3161Timestamps")
    if not timestamps:
        raise RekorV2Error("bundle has no RFC 3161 timestamp, which a Rekor v2 entry requires")
    described = []
    for entry in entries:
        kind = entry.get("kindVersion") or {}
        log_id = (entry.get("logId") or {}).get("keyId")
        if kind.get("version") != REKOR_V2_ENTRY_VERSION or kind.get("kind") not in REKOR_V2_KINDS:
            raise RekorV2Error(f"entry kind {kind} is not a Rekor v2 entry")
        if "inclusionPromise" in entry:
            raise RekorV2Error("entry carries an inclusion promise: a Rekor v1 signed entry timestamp")
        if str(entry.get("integratedTime", "0")) != "0":
            raise RekorV2Error("entry carries an integrated time: Rekor v1 timestamps its entries, v2 does not")
        if not ((entry.get("inclusionProof") or {}).get("checkpoint") or {}).get("envelope"):
            raise RekorV2Error("entry has no inclusion proof checkpoint")
        if log_id not in log_ids:
            raise RekorV2Error(f"entry log {log_id} is not the Rekor v2 log of the signing config")
        described.append(f"{kind['kind']} {kind['version']} log {log_id} index {entry.get('logIndex')}")
    return described


def retry(command: Sequence[str], *, sleep: Callable[[float], None] = time.sleep,
          call: Callable[[Sequence[str]], int] = subprocess.call) -> int:
    if list(command[:1]) != ["cosign"] or "--signing-config" not in command:
        raise RekorV2Error("retry runs only cosign with an explicit --signing-config")
    for attempt in range(1, ATTEMPTS + 1):
        status = call(command)
        if status == 0:
            return 0
        if attempt < ATTEMPTS:
            delay = BACKOFF_SECONDS[attempt - 1]
            print(f"::warning::{command[1]} attempt {attempt}/{ATTEMPTS} exited {status}; retrying in {delay}s",  # noqa: T201
                  file=sys.stderr)
            sleep(delay)
    raise RekorV2Error(f"cosign {command[1]} failed {ATTEMPTS} times on Rekor v2; no fallback to Rekor v1")


def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RekorV2Error(f"{path} is not a JSON object")
    return value


def _cosign_output(arguments: list[str]) -> str:
    return subprocess.run(arguments, check=True, capture_output=True, text=True).stdout


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Rekor v2 cosign signing")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    create = commands.add_parser("signing-config")
    create.add_argument("--out", required=True)
    create.add_argument("--trusted-root-out", required=True)
    check = commands.add_parser("assert-bundle")
    check.add_argument("bundle")
    check.add_argument("--signing-config", required=True)
    check.add_argument("--trusted-root", required=True)
    commands.add_parser("retry")
    if arguments[:1] == ["retry"]:
        if arguments[1:2] != ["--"]:
            parser.error("retry needs -- before the cosign command")
        options, command = argparse.Namespace(command="retry"), arguments[2:]
    else:
        options, command = parser.parse_args(arguments), []
    try:
        if options.command == "preflight":
            preflight(_cosign_output)
        elif options.command == "signing-config":
            with tempfile.TemporaryDirectory() as scratch:
                full = Path(scratch) / "signing-config.json"
                subprocess.run(["cosign", "signing-config", "create", "--with-default-rekor-v2", "--out", str(full)], check=True)
                config = rekor_v2_only(_load(str(full)))
            subprocess.run(["cosign", "trusted-root", "create", "--with-default-services",
                            "--out", options.trusted_root_out], check=True)
            rekor_v2_log_ids(config, _load(options.trusted_root_out))
            Path(options.out).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            for service in config["rekorTlogUrls"]:
                print(f"Rekor v2 log from the Sigstore TUF root: {service['url']}")  # noqa: T201  # run evidence
        elif options.command == "retry":
            return retry(command)
        else:
            log_ids = rekor_v2_log_ids(_load(options.signing_config), _load(options.trusted_root))
            for line in assert_rekor_v2_bundle(_load(options.bundle), log_ids):
                print(f"Rekor v2 entry: {line}")  # noqa: T201  # run evidence
    except (RekorV2Error, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"::error::{error}", file=sys.stderr)  # noqa: T201  # workflow failure signal
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
