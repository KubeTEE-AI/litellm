#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
# ruff: noqa: T201  # the printed lines are run evidence
"""The Sigstore trust root the gateway image ships, checked in CI. Run through kubetee-trust-root.sh.

kubetee_sigstore_trust_root.py compare SHIPPED README
    Fetch the trust root from Sigstore's own TUF repository with the pinned library's TUF client, which
    verifies it, and require that the shipped file has the same bytes and that the README names their SHA-256.
    Prints the digest. Needs the network.

kubetee_sigstore_trust_root.py fetch DIRECTORY
    Write GitHub's public answer for the release RedPill signed from a branch into DIRECTORY (stdlib only). An
    answer that cannot be had is a warning: it says nothing about this image.

kubetee_sigstore_trust_root.py prove DIRECTORY RECORDED
    Inside the built image, without a network: RedPill's real signature verifies with the shipped trust root,
    what must not verify does not, and the evidence RedPill's gateway served is what that signed release states.
    RECORDED holds the public documents in the commit (tests: fixtures/redpill_gateway_release), so this part
    never depends on GitHub. DIRECTORY adds the release that must be refused.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Final

LOOKUP: Final = "https://api.github.com/repos/Dstack-TEE/private-ai-gateway/attestations/sha256:"
HOST: Final = "tee.redpill.ai"
# The compose hash of a public release RedPill signed from the branch main, not for a tag.
SIGNED_FROM_A_BRANCH: Final = "86024c7ab23ad594a0dd03dbb89868e028b048f6819f6863c03c7f15acefacc1"


def compare(shipped: Path, readme: Path) -> int:
    from sigstore._internal.tuf import DEFAULT_TUF_URL, TrustUpdater  # the pinned release's own client

    current = Path(TrustUpdater(DEFAULT_TUF_URL).get_trusted_root_path()).read_bytes()
    ours = shipped.read_bytes()
    digest = hashlib.sha256(ours).hexdigest()
    if ours != current:
        print(
            f"::error::{shipped.name} ({digest}) is not Sigstore's current trust root "
            f"({hashlib.sha256(current).hexdigest()}): replace the file and the digest in the README, and release an image",
            file=sys.stderr,
        )
        return 1
    if digest not in re.findall(r"\b[0-9a-f]{64}\b", readme.read_text(encoding="utf-8")):
        print(f"::error::the README does not name the SHA-256 of {shipped.name}: {digest}", file=sys.stderr)
        return 1
    print(digest)
    return 0


def fetch(directory: Path) -> int:
    token = os.environ.get("GITHUB_TOKEN")
    compose_hash = SIGNED_FROM_A_BRANCH
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    request = urllib.request.Request(f"{LOOKUP}{compose_hash}?per_page=100", headers=headers)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")  # never sent to another host
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            (directory / f"{compose_hash}.json").write_bytes(response.read())
    except (OSError, urllib.error.URLError) as error:
        print(f"::warning::RedPill's public statement {compose_hash[:12]} was not read: {error}", file=sys.stderr)
    return 0


def _bundle(module: Any, body: bytes) -> dict[str, Any]:
    for entry in json.loads(body)["attestations"]:
        statement = json.loads(base64.b64decode(entry["bundle"]["dsseEnvelope"]["payload"]))
        if statement["predicateType"].startswith(module.PREDICATE_FAMILY):
            return entry["bundle"]
    raise AssertionError("GitHub's answer holds no gateway-measurements statement")


def _refusal(module: Any, bundle: dict[str, Any]) -> Exception:
    try:
        module.verify_bundle(bundle)
    except Exception as error:
        return error
    raise AssertionError("a bundle that must not verify did")


def _reload(module: Any, trust_root: Path) -> None:
    module.TRUST_ROOT = trust_root
    module._verifier.cache_clear()
    module._known_keys.cache_clear()


def _prove_running(module: Any, release: Any, attestation: dict[str, Any]) -> None:
    """The evidence RedPill's gateway served, read by the image's own modules, has every value of the signed release."""
    import kubetee_redpill_evidence as evidence

    report = bytes.fromhex(attestation["evidence"]["quote"])[48:]  # its signature is not in the recording
    registers = {"mrtd": report[136:184].hex(), "mrconfigid": report[184:232].hex()}
    registers |= {f"rtmr{index}": report[328 + 48 * index : 376 + 48 * index].hex() for index in range(4)}
    workload = evidence.check(attestation, registers)
    keys = attestation["workload_keyset"]["tls_public_keys"]
    running = module.Running(
        compose_hash=workload.compose_hash,
        app_id=workload.app_id,
        commit=workload.commit,
        images=workload.images,
        kms_root=workload.kms_root,
        kms_ca=workload.kms_ca,
        os_image_hash=workload.os_image_hash,
        registers=registers,
        tls_keys=frozenset(key["spki_sha256"] for key in keys if key["domain"] == HOST),
    )
    assert module.differences(release, running) == [], module.differences(release, running)
    print(f"{release.tag}: the evidence RedPill's gateway served has every compared value of the signed release")


def _prove_signed(module: Any, recorded: Path) -> None:
    exchange = json.loads((recorded / "exchange.json").read_bytes())
    signed, tag = exchange["compose_hash"], exchange["release"]
    body = (recorded / "statements.json").read_bytes()
    found = module.read_answer(body, signed, HOST)
    assert found.otherwise is None, found.otherwise
    assert [release.tag for release in found.releases] == [tag], found.releases
    print(f"{tag}: signature, signer and statement verify offline")
    _prove_running(module, found.releases[0], json.loads((recorded / "attestation.json").read_bytes())["attestation"])

    bundle = _bundle(module, body)
    tampered = copy.deepcopy(bundle)
    payload = base64.b64decode(tampered["dsseEnvelope"]["payload"])
    changed = payload.replace(module.REFERENCE_IDENTITY.app_id.encode(), b"00" * 20)
    assert changed != payload
    tampered["dsseEnvelope"]["payload"] = base64.b64encode(changed).decode()
    refusal = _refusal(module, tampered)
    assert isinstance(refusal, module.SignatureInvalid), repr(refusal)
    print("a changed statement does not verify")

    # A trust root from before Sigstore changed a key: the outcome must say so, not blame RedPill.
    shipped = module.TRUST_ROOT
    root = json.loads(shipped.read_bytes())
    log = bundle["verificationMaterial"]["tlogEntries"][0]["logId"]["keyId"]
    without = {
        "transparency log": {**root, "tlogs": [item for item in root["tlogs"] if item["logId"]["keyId"] != log]},
        "certificate authority": {**root, "certificateAuthorities": root["certificateAuthorities"][:-1]},
        "certificate log": {**root, "ctlogs": root["ctlogs"][:-1]},
    }
    try:
        for key, older in without.items():
            assert older != root, key
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "older.json"
                path.write_text(json.dumps(older), encoding="utf-8")
                _reload(module, path)
                refusal = _refusal(module, bundle)
                assert isinstance(refusal, module.TrustRootOutdated) and str(refusal) == key, (key, repr(refusal))
                answer = module.read_answer(body, signed, HOST)
                assert not answer.releases and answer.otherwise.trust_root_outdated, answer
                assert answer.otherwise.outcome == module.NOT_COMPARED, answer
            print(f"without the {key} of the signature: not compared, trust root named")
    finally:
        _reload(module, shipped)


def _prove_refused(module: Any, body: bytes) -> None:
    found = module.read_answer(body, SIGNED_FROM_A_BRANCH, HOST)
    assert not found.releases and found.otherwise.outcome == module.UNSIGNED, found
    refusal = _refusal(module, _bundle(module, body))
    assert isinstance(refusal, module.SignerRefused), repr(refusal)
    print(f"the release signed from a branch is refused: {refusal}")


def prove(directory: Path, recorded: Path) -> int:
    import kubetee_redpill_release as module

    module.assert_library()
    _prove_signed(module, recorded)
    answer = directory / f"{SIGNED_FROM_A_BRANCH}.json"
    if answer.is_file():
        _prove_refused(module, answer.read_bytes())
    else:
        print(f"::warning::not proven with RedPill's public statement {SIGNED_FROM_A_BRANCH[:12]}: it was not read")
    return 0


def main(arguments: list[str]) -> int:
    match arguments:
        case ["compare", shipped, readme]:
            return compare(Path(shipped), Path(readme))
        case ["fetch", directory]:
            return fetch(Path(directory))
        case ["prove", directory, recorded]:
            return prove(Path(directory), Path(recorded))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
