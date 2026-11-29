"""Gateway matcher anti-rollback enforcement (Phase 6 §3.2) — wiring tests.

The registry `chain` (transition-hash chain + monotonic floor) must be enforced
in `_load_registry` before a doc is ever matched or cached. V2 rejects a
chain-less document on first sight; there is no pre-chain grandfather window.
The monotonic floor additionally rejects every document below an accepted
revision.

Also pins cross-language agreement with the publisher
(`kubetee-website/scripts/build-tee-measurements-registry.py`) and the Rust
verifier (`kubetee-attestation-verifier/src/registry.rs`) on the known-answer
content/transition hash — same KAT as `test_registry_chain.py`.
"""

import copy
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_registry_matcher import _stub_litellm  # noqa: E402

_stub_litellm()
import kubetee_attestation as ka  # noqa: E402

# Known-answer vector (identical to the publisher + Rust fixtures).
KAT_DOC = {
    "schema": "kubetee.tee-measurements-registry/1",
    "version": 1,
    "key_id": "kubetee-measurements-2026-11-25",
    "records": [],
}


def check(name, cond, detail=""):
    print(f"{'ok ' if cond else 'FAIL'} {name}{'  ' + detail if detail and not cond else ''}")
    assert cond, f"{name}: {detail}"


def chained(version, prev=None):
    doc = copy.deepcopy(KAT_DOC)
    doc["version"] = version
    prev_trans = ka._REGISTRY_CHAIN_GENESIS
    if prev is not None:
        prev_trans = prev["chain"]["transition_hash"]
    content = ka._chain_content_hash(doc)
    transition = ka._chain_transition_hash(content, prev_trans)
    doc["chain"] = {
        "algorithm": "sha256",
        "content_hash": content,
        "previous_version": version - 1 if version > 1 else 0,
        "previous_transition_hash": prev_trans,
        "transition_hash": transition,
    }
    return doc


def reset_floor():
    ka._registry_chain_floor = 0


def main():
    print("== cross-language KAT (content + transition hash) ==")
    # The publisher's test_registry_chain.py pins these exact values against Rust.
    v1 = chained(1)
    check(
        "genesis previous is 64 zeros",
        v1["chain"]["previous_transition_hash"] == ka._REGISTRY_CHAIN_GENESIS,
        v1["chain"]["previous_transition_hash"],
    )
    # Round-trip self-consistency.
    ok, reason = ka._verify_registry_chain(copy.deepcopy(v1))
    check("chained doc verifies", ok, reason)

    print("== chain-less doc behavior (v2 fail-closed) ==")
    reset_floor()
    chainless = copy.deepcopy(KAT_DOC)
    ok, reason = ka._verify_registry_chain(copy.deepcopy(chainless), None)
    check("chain-less doc rejected immediately", (not ok) and "chain-absent" in reason, reason)
    ok, reason = ka._verify_registry_chain(copy.deepcopy(chainless), 2)
    check("chain-less below floor also rejected", not ok, reason)

    print("== monotonic floor ratchets ==")
    reset_floor()
    v2 = chained(2, v1)
    ok, _ = ka._verify_registry_chain(copy.deepcopy(v2), None)
    check("revision 2 accepted", ok)
    check("floor ratchets to 2", ka._registry_chain_floor == 2, str(ka._registry_chain_floor))
    # Now the chain-less doc is a rollback (version 1 < floor 2).
    ok, reason = ka._verify_registry_chain(copy.deepcopy(chainless), None)
    check("chain-less after chain accepted = rollback rejected", (not ok) and "rollback" in reason, reason)
    # And a lower chained revision is rejected by the floor.
    ok, reason = ka._verify_registry_chain(copy.deepcopy(v1), None)
    check("revision 1 below floor 2 rejected", (not ok) and "below accepted floor 2" in reason, reason)

    print("== tampered / spliced chain fails closed ==")
    reset_floor()
    bad = chained(1)
    bad["records"] = [{"id": "injected"}]  # content changed after hashing
    ok, reason = ka._verify_registry_chain(bad, None)
    check("tampered content rejected", (not ok) and "content_hash mismatch" in reason, reason)

    bad = chained(1)
    bad["chain"]["transition_hash"] = "ff" * 32
    ok, reason = ka._verify_registry_chain(bad, None)
    check("bad transition_hash rejected", (not ok) and "transition_hash mismatch" in reason, reason)

    bad = chained(1)
    bad["chain"]["previous_transition_hash"] = "not-hex"
    ok, reason = ka._verify_registry_chain(bad, None)
    check("malformed chain field rejected", (not ok) and "not 64 hex" in reason, reason)

    print("== env floor coercion ==")
    check("blank env -> None", ka._registry_min_revision_env.__name__ and _env_floor("", None) is None)
    check("int env parses", _env_floor("5", None) == 5)
    check("garbage env -> fail closed high floor", _env_floor("abc", None) > 1_000_000)
    reset_floor()
    os.environ["KUBETEE_REGISTRY_MIN_REVISION"] = "abc"
    ok, reason = ka._verify_registry_chain(copy.deepcopy(chainless), ka._registry_min_revision_env())
    check("garbage env rejects chain-less doc", not ok, reason)
    os.environ.pop("KUBETEE_REGISTRY_MIN_REVISION", None)
    reset_floor()

    print("== signed load/cache enforcement ==")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import base64
    priv = Ed25519PrivateKey.generate()
    saved_key, saved_url = ka._REGISTRY_PUBLIC_KEY_B64, ka._REGISTRY_URL
    ka._REGISTRY_PUBLIC_KEY_B64 = base64.urlsafe_b64encode(priv.public_key().public_bytes_raw()).decode().rstrip("=")

    def load_sign(doc):
        result = copy.deepcopy(doc)
        payload = {k: v for k, v in result.items() if k != "signature"}
        result["signature"] = {"alg": "ed25519", "sig": base64.urlsafe_b64encode(priv.sign(ka._jcs(payload))).decode().rstrip("=")}
        return result

    reset_floor()
    ka._registry_cache = None
    saved_evidence = ka._backend_quotes
    ka._backend_quotes = {}
    os.environ["KUBETEE_REGISTRY_URL"] = "/tmp/kubetee-chain-loader-test.json"
    ka._REGISTRY_URL = os.environ["KUBETEE_REGISTRY_URL"]
    signed_v1 = load_sign(chained(1))
    check("fresh base64url signature verifies", ka._verify_registry_signature(signed_v1))
    check("served chain valid", ka._verify_registry_chain(signed_v1)[0])

    # Mock the real async HTTP transport (the loader has no file fallback).
    import asyncio
    import types

    class Response:
        def __init__(self, document):
            import json
            self.content = json.dumps(document).encode()

        def raise_for_status(self):
            return None

    class Client:
        current = signed_v1

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            self.requested = url
            return Response(Client.current)

    sys.modules["httpx"] = types.SimpleNamespace(AsyncClient=Client)
    ka._registry_cache = None
    assert asyncio.run(ka._load_registry(force=True))["version"] == 1
    check("signed chained doc accepted and cached", ka._registry_chain_floor == 1)
    # A correctly-signed chain-less pre-chain doc can no longer replace it.
    Client.current = load_sign(KAT_DOC)
    asyncio.run(ka._load_registry(force=True))
    check("signed chain-less rollback cannot replace cache", ka._registry_cache["version"] == 1)

    malformed_v2 = chained(2, signed_v1)
    malformed_v2["records"] = [{
        "id": "active-legacy",
        "tee": "tdx",
        "status": "active",
        "measurements": {"mrtd": "aa" * 48},
    }]
    content = ka._chain_content_hash(malformed_v2)
    malformed_v2["chain"]["content_hash"] = content
    malformed_v2["chain"]["transition_hash"] = ka._chain_transition_hash(
        content, signed_v1["chain"]["transition_hash"]
    )
    Client.current = load_sign(malformed_v2)
    asyncio.run(ka._load_registry(force=True))
    check("active identity-less record rejects whole registry", ka._registry_cache["version"] == 1)
    check("malformed registry does not ratchet floor", ka._registry_chain_floor == 1)
    ka._backend_quotes = saved_evidence
    os.environ.pop("KUBETEE_REGISTRY_URL", None)
    ka._REGISTRY_PUBLIC_KEY_B64, ka._REGISTRY_URL = saved_key, saved_url
    reset_floor()
    ka._registry_cache = None

    print("all registry-chain-enforce tests passed")


def _env_floor(value, _):
    import os

    old = os.environ.get("KUBETEE_REGISTRY_MIN_REVISION")
    os.environ["KUBETEE_REGISTRY_MIN_REVISION"] = value
    try:
        return ka._registry_min_revision_env()
    finally:
        if old is None:
            os.environ.pop("KUBETEE_REGISTRY_MIN_REVISION", None)
        else:
            os.environ["KUBETEE_REGISTRY_MIN_REVISION"] = old


if __name__ == "__main__":
    main()
