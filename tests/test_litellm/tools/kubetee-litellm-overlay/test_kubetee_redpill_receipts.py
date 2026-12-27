# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""RedPill receipt-level verification (kubetee_redpill_receipts), observe and enforce.

Real fixtures: six receipts RedPill signed on 2026-12-17 (five models and one stream) with the SHA-256 of the
exact request and response bytes recorded at the time, and the gateway's ACI attestation fetched without a key
with a known nonce. Neither holds request or response content or a key. Synthetic fixtures (a test Ed25519 key,
a TDX v4 quote shell carrying the REPORTDATA) cover what the real ones cannot: other keysets, failed upstream
results, and whole exchanges whose bytes the test controls.
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import datetime
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import NameOID

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_redpill_receipts as receipts  # noqa: E402

REAL_VERIFY_CAPTURE = receipts.verify_capture

FIXTURES = Path(__file__).resolve().parent / "fixtures/redpill_aci"
META = json.loads((FIXTURES / "exchanges.json").read_text())
ATTESTATION = (FIXTURES / "attestation.json").read_bytes()
NONCE = META["nonce"]
SPKI = META["tls_spki_sha256"]
EXCHANGES = META["exchanges"]
QUOTE_OK = receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "TCB UpToDate; workload identity not checked")
EVIDENCE_OK = receipts.EvidenceCheck(receipts.EVIDENCE_CONSISTENT, "app 00")
RELEASE_OK = receipts.ReleaseCheck(receipts.RELEASE_MATCHES, "signed release gateway-stable-2026-12-24")


@pytest.fixture(autouse=True)
def quote_check(monkeypatch):
    """The synthetic quotes here are shells no library accepts: this file takes the quote as verified, its evidence as
    consistent and the release as signed. The real checks are in test_kubetee_redpill_quote.py, _evidence.py and
    _release.py."""
    async def verified(raw_quote: bytes, expected: bytes, now: float) -> receipts.QuoteCheck:
        return QUOTE_OK

    async def consistent(document: dict | None, registers: dict | None) -> receipts.EvidenceCheck:
        return EVIDENCE_OK

    async def signed(*_: object) -> receipts.ReleaseCheck:
        return RELEASE_OK
    monkeypatch.setattr(receipts, "check_quote", verified)
    monkeypatch.setattr(receipts, "check_release", signed)
    monkeypatch.setattr(receipts, "check_evidence", consistent)


@pytest.fixture(autouse=True)
def noted_sessions(monkeypatch) -> list[str]:
    """The sessions handed to the background check, which would read RedPill's public records."""
    noted: list[str] = []
    monkeypatch.setattr(receipts.SESSIONS, "note", noted.append)
    return noted


def receipt_bytes(exchange: dict) -> bytes:
    return (FIXTURES / "receipts" / exchange["receipt"]).read_bytes()


def served_at(exchange: dict) -> int:
    return json.loads(receipt_bytes(exchange))["served_at"]


def attested(body: bytes, at: float) -> receipts.GatewayAttestation:
    """An attestation as the cache keeps it once its quote verified."""
    return dataclasses.replace(receipts.verify_attestation(body, NONCE, at), quote=QUOTE_OK, evidence=EVIDENCE_OK,
                               release=RELEASE_OK)


def real_gateway(at: float) -> receipts.GatewayAttestation:
    return attested(ATTESTATION, at)


def expectation(exchange: dict, **overrides: Any) -> receipts.Expectation:
    served = served_at(exchange)
    values = {
        "receipt_id": exchange["receipt_id"], "endpoint": exchange["endpoint"], "model": exchange["model"],
        "request_sha256": exchange["request_sha256"], "response_sha256": exchange["response_sha256"],
        "connection_spki_sha256": SPKI, "sent_at": served - 2, "now": served + 1,
    }
    return receipts.Expectation(**{**values, **overrides})


def rejected(body: bytes, gateway: receipts.GatewayAttestation, expected: receipts.Expectation) -> str:
    with pytest.raises(receipts.Rejected) as caught:
        receipts.verify_receipt(body, gateway, expected)
    return caught.value.outcome


# --- synthetic gateway: our own receipt key in a keyset a synthetic TDX v4 quote binds ---------------------

TEST_KEY = Ed25519PrivateKey.generate()
TEST_KEY_ID = "unit-receipt-ed25519"


def raw_public(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def synthetic_keyset(key: Ed25519PrivateKey = TEST_KEY, key_id: str = TEST_KEY_ID,
                     spki: str = SPKI, not_after: int = 4_000_000_000) -> dict:
    return {
        "subject": None, "not_after": not_after,
        "receipt_signing_keys": [{"key_id": key_id, "algo": "ed25519", "public_key": raw_public(key)}],
        "e2ee_public_keys": [],
        "tls_public_keys": [{"spki_sha256": spki, "domain": receipts.HOST}],
    }


def synthetic_quote(report_data: bytes) -> str:
    quote = bytearray(1000)
    quote[0:2] = (4).to_bytes(2, "little")
    quote[4:8] = (0x81).to_bytes(4, "little")
    quote[568:632] = report_data
    return quote.hex()


def synthetic_attestation(keyset: dict, nonce: str = NONCE) -> bytes:
    digest = "sha256:" + hashlib.sha256(receipts.jcs(keyset)).hexdigest()
    bound = receipts.report_data(digest, nonce)
    return json.dumps({
        "api_version": "aci/1", "workload_keyset_digest": digest,
        "attestation": {
            "tee_type": "tdx", "workload_keyset": keyset, "report_data": bound[:32].hex(),
            "evidence": {"quote": synthetic_quote(bound), "quote_report_data": bound.hex()},
        },
    }).encode()


def synthetic_gateway(at: float, keyset: dict | None = None) -> receipts.GatewayAttestation:
    return attested(synthetic_attestation(keyset or synthetic_keyset()), at)


def sign(receipt: dict, key: Ed25519PrivateKey = TEST_KEY) -> bytes:
    unsigned = {name: value for name, value in receipt.items() if name != "signature"}
    return json.dumps({**unsigned, "signature": key.sign(receipts.jcs(unsigned)).hex()}).encode()


def resigned(exchange: dict, gateway: receipts.GatewayAttestation, change=lambda receipt: None,
             key: Ed25519PrivateKey = TEST_KEY, key_id: str = TEST_KEY_ID) -> bytes:
    """A real receipt moved to the synthetic keyset, optionally changed, and signed with the test key."""
    receipt = json.loads(receipt_bytes(exchange))
    receipt["workload_keyset_digest"] = gateway.keyset_digest
    receipt["key_id"] = key_id
    change(receipt)
    return sign(receipt, key)


# --- RFC 8785 ---------------------------------------------------------------------------------------------

def test_jcs_sorts_by_utf16_code_units_and_escapes_like_rfc8785():
    value = {"\U0001f600": 1, "": 2, "b": [True, False, None], "a": "\u0001\n\"\\/\u007f€"}
    assert receipts.jcs(value) == '{"a":"\\u0001\\n\\"\\\\/\u007f€","b":[true,false,null],"\U0001f600":1,"":2}'.encode()


@pytest.mark.parametrize("value", [1.5, 2 ** 53, {"a": float("nan")}])
def test_jcs_refuses_numbers_it_cannot_write_exactly(value):
    with pytest.raises(ValueError):
        receipts.jcs(value)


def test_strict_json_refuses_duplicate_members_and_constants():
    with pytest.raises(ValueError):
        receipts.parse_json(b'{"a":1,"a":2}')
    with pytest.raises(ValueError):
        receipts.parse_json(b'{"a":NaN}')


# --- gateway attestation (real) --------------------------------------------------------------------------

DEEP = b"[" * 200_000


def test_json_nested_too_deep_is_malformed_like_any_other():
    for body in (DEEP, b'{"attestation":' + DEEP, b'{"a":' * 200_000 + b"1" + b"}" * 200_000):
        with pytest.raises(ValueError, match="nested too deeply"):
            receipts.parse_json(body)
        with pytest.raises(receipts.Rejected) as refused:
            receipts.verify_attestation(body, NONCE, 0.0)
        assert refused.value.outcome == "attestation_failed"
        assert receipts._named_keyset(body) is None
        assert receipts._request_fields(body) == (None, False)  # observe passes such a request on
        assert receipts._sse_holds(b"data: " + body) is False
    value: list = []
    for _ in range(5_000):
        value = [value]
    with pytest.raises(ValueError, match="nested too deeply"):
        receipts.jcs(value)


def test_a_receipt_nested_too_deep_is_malformed():
    exchange = META["exchanges"][0]
    assert rejected(DEEP, real_gateway(served_at(exchange)), expectation(exchange)) == "receipt_malformed"


async def test_a_deeply_nested_attestation_is_fetched_once_until_the_pause_ends():
    fetched: list[str] = []

    async def deep(nonce: str) -> bytes:
        fetched.append(nonce)
        return b'{"attestation":' + DEEP
    cache = receipts.AttestationCache(fetch=deep, clock=lambda: 0.0)
    for _ in range(3):
        with pytest.raises(receipts.Rejected, match="attestation document malformed"):
            await cache.for_keyset(None)
    assert len(fetched) == 1


def test_real_attestation_binds_keyset_nonce_and_tls_key():
    gateway = receipts.verify_attestation(ATTESTATION, NONCE, 1_797_500_000)
    assert gateway.keyset_digest == "sha256:d9abe2187d6258e4a3e45bbcf3a39684bf015c5ca45af92d0f4a6452739eb14f"
    assert SPKI in gateway.tls_spki_sha256
    assert set(gateway.receipt_keys) == {"dstack-kms-receipt-ed25519-v1"}
    assert gateway.valid_until == 1_797_500_000 + receipts.GATEWAY_TTL
    assert gateway.quote is receipts.NOT_YET_CHECKED  # check_quote's work: test_kubetee_redpill_quote.py
    assert gateway.evidence is receipts.EVIDENCE_NOT_YET_CHECKED  # check_evidence's: test_kubetee_redpill_evidence.py


def test_attestation_never_outlives_the_keyset():
    not_after = json.loads(ATTESTATION)["attestation"]["workload_keyset"]["not_after"]
    gateway = real_gateway(not_after - 10)
    assert gateway.valid_until == not_after
    with pytest.raises(receipts.Rejected, match="expired"):
        real_gateway(not_after)


def test_attestation_for_another_nonce_is_refused():
    with pytest.raises(receipts.Rejected) as caught:
        receipts.verify_attestation(ATTESTATION, "00" * 32, 1_797_500_000)
    assert caught.value.outcome == "attestation_failed"


def test_attestation_with_a_changed_keyset_is_refused():
    document = json.loads(ATTESTATION)
    document["attestation"]["workload_keyset"]["tls_public_keys"].append({"spki_sha256": "ab" * 32, "domain": receipts.HOST})
    with pytest.raises(receipts.Rejected, match="served keyset digest"):
        receipts.verify_attestation(json.dumps(document).encode(), NONCE, 1_797_500_000)
    document["workload_keyset_digest"] = "sha256:" + hashlib.sha256(receipts.jcs(document["attestation"]["workload_keyset"])).hexdigest()
    with pytest.raises(receipts.Rejected, match="report_data does not bind"):
        receipts.verify_attestation(json.dumps(document).encode(), NONCE, 1_797_500_000)


def test_attestation_whose_quote_does_not_carry_the_binding_is_refused():
    document = json.loads(ATTESTATION)
    quote = bytearray.fromhex(document["attestation"]["evidence"]["quote"])
    quote[570] ^= 1
    document["attestation"]["evidence"]["quote"] = quote.hex()
    with pytest.raises(receipts.Rejected, match="quote REPORTDATA"):
        receipts.verify_attestation(json.dumps(document).encode(), NONCE, 1_797_500_000)
    quote[570] ^= 1
    quote[0:2] = (5).to_bytes(2, "little")
    document["attestation"]["evidence"]["quote"] = quote.hex()
    with pytest.raises(receipts.Rejected, match="not a TDX v4 quote"):
        receipts.verify_attestation(json.dumps(document).encode(), NONCE, 1_797_500_000)


# --- receipts (real) -------------------------------------------------------------------------------------

@pytest.mark.parametrize("exchange", EXCHANGES, ids=[e["receipt"] for e in EXCHANGES])
def test_real_receipts_verify_against_the_attested_keyset(exchange):
    gateway = real_gateway(served_at(exchange) - 1)
    verified = receipts.verify_receipt(receipt_bytes(exchange), gateway, expectation(exchange))
    assert verified.session_id == exchange["session_id"]


def test_the_stream_receipt_hashes_the_raw_event_bytes():
    (stream,) = [e for e in EXCHANGES if e["stream"]]
    receipt = json.loads(receipt_bytes(stream))
    assert receipt["endpoint"] == "/v1/chat/completions"
    returned = [e for e in receipt["event_log"] if e["type"] == "response.returned"]
    assert returned == [{"type": "response.returned", "body_hash": "sha256:" + stream["response_sha256"]}]


FIRST = EXCHANGES[0]


def test_tampered_request_bytes_are_refused():
    gateway = real_gateway(served_at(FIRST) - 1)
    other = hashlib.sha256(b"{}").hexdigest()
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST, request_sha256=other)) == "request_hash_mismatch"


def test_tampered_response_bytes_are_refused():
    gateway = real_gateway(served_at(FIRST) - 1)
    other = hashlib.sha256(b"{}").hexdigest()
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST, response_sha256=other)) == "response_hash_mismatch"


def test_a_wrong_signature_is_refused():
    gateway = real_gateway(served_at(FIRST) - 1)
    receipt = json.loads(receipt_bytes(FIRST))
    receipt["signature"] = ("0" if receipt["signature"][0] != "0" else "1") + receipt["signature"][1:]
    assert rejected(json.dumps(receipt).encode(), gateway, expectation(FIRST)) == "signature_invalid"


def test_a_changed_signed_field_is_refused():
    gateway = real_gateway(served_at(FIRST) - 1)
    receipt = json.loads(receipt_bytes(FIRST))
    receipt["event_log"][0]["body_hash"] = "sha256:" + "0" * 64
    expected = expectation(FIRST, request_sha256="0" * 64)
    assert rejected(json.dumps(receipt).encode(), gateway, expected) == "signature_invalid"


def test_a_receipt_from_another_keyset_is_refused():
    gateway = synthetic_gateway(served_at(FIRST) - 1)
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST)) == "keyset_mismatch"


def test_a_receipt_signed_by_a_key_outside_the_attested_keyset_is_refused():
    gateway = real_gateway(served_at(FIRST) - 1)
    forged = resigned(FIRST, gateway, key_id="dstack-kms-receipt-ed25519-v1")  # right id, wrong key
    assert rejected(forged, gateway, expectation(FIRST)) == "signature_invalid"
    unknown = resigned(FIRST, gateway)
    assert rejected(unknown, gateway, expectation(FIRST)) == "signature_invalid"


def test_the_connection_tls_key_must_be_attested():
    gateway = real_gateway(served_at(FIRST) - 1)
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST, connection_spki_sha256="ab" * 32)) == "tls_key_not_attested"
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST, connection_spki_sha256=None)) == "tls_key_not_attested"


def test_served_at_must_be_near_the_request():
    gateway = real_gateway(served_at(FIRST) - 1)
    late = expectation(FIRST, sent_at=served_at(FIRST) + 61, now=served_at(FIRST) + 62)
    assert rejected(receipt_bytes(FIRST), real_gateway(served_at(FIRST) + 60), late) == "served_at_out_of_window"
    early = expectation(FIRST, sent_at=served_at(FIRST) - 200, now=served_at(FIRST) - 120)
    assert rejected(receipt_bytes(FIRST), gateway, early) == "served_at_out_of_window"


def test_a_request_sent_after_the_keyset_expired_is_refused():
    gateway = dataclasses.replace(real_gateway(served_at(FIRST) - 1), not_after=served_at(FIRST) - 2)
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST)) == "attestation_failed"


def test_a_stream_longer_than_the_attestation_cache_passes():
    """Point 4: rows allow 3,600 s; the attestation was refreshed long after the request was sent."""
    hour = 3_600
    gateway = real_gateway(served_at(FIRST) + hour)  # attested_at far past sent_at + GATEWAY_TTL
    long = expectation(FIRST, sent_at=served_at(FIRST) - 2, now=served_at(FIRST) + hour)
    assert receipts.verify_receipt(receipt_bytes(FIRST), gateway, long).session_id == FIRST["session_id"]


async def test_a_receipt_on_a_keyset_attested_before_a_rotation_still_verifies():
    """The cache keeps keysets it attested until their not_after, for streams that outlive a rotation."""
    now = [float(served_at(FIRST) - 1)]

    async def rotated(nonce: str) -> bytes:
        return synthetic_attestation(synthetic_keyset(), nonce)

    cache = receipts.AttestationCache(fetch=rotated, clock=lambda: now[0])
    real = attested(ATTESTATION, now[0])
    cache._value = real
    cache._attested[real.keyset_digest] = real
    now[0] += receipts.GATEWAY_TTL + 1  # the cache refreshes onto the rotated keyset
    outcome = await receipts.verify_capture(recorded_capture(FIRST), "k", cache, receipt_server(receipt_bytes(FIRST)),
                                            clock=lambda: now[0])
    assert outcome == (receipts.PASSED, RELEASE_OK.reason)
    assert (await cache.get()).keyset_digest != real.keyset_digest
    assert await cache.for_keyset(real.keyset_digest) is real


def test_a_rotated_away_keyset_does_not_cover_requests_sent_after_its_last_attestation():
    """A keyset RedPill stopped serving (rotation, revocation) covers no request sent after its valid_until,
    even though its not_after is far ahead."""
    gateway = real_gateway(served_at(FIRST) - receipts.GATEWAY_TTL - 10)  # last attested, then rotated away
    assert gateway.not_after > served_at(FIRST)
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST)) == "attestation_failed"


async def test_the_cache_keeps_an_earlier_keyset_only_while_a_stream_sent_under_it_can_run():
    now = [float(served_at(FIRST) - 1)]

    async def rotated(nonce: str) -> bytes:
        return synthetic_attestation(synthetic_keyset(), nonce)

    cache = receipts.AttestationCache(fetch=rotated, clock=lambda: now[0])
    real = attested(ATTESTATION, now[0])
    cache._value = real
    cache._attested[real.keyset_digest] = real
    now[0] = real.valid_until + receipts.MAX_STREAM_SECONDS + receipts.SERVED_AT_SKEW
    current = await cache.get()
    assert current.keyset_digest != real.keyset_digest
    with pytest.raises(receipts.Rejected, match="keyset_unknown"):
        await cache.for_keyset(real.keyset_digest)  # no longer kept: never silently swapped for the current one
    assert real.keyset_digest not in cache._attested


async def test_a_refresh_of_the_same_keyset_keeps_when_it_was_first_attested():
    now = [100.0]
    keyset = synthetic_keyset()

    async def same(nonce: str) -> bytes:
        return synthetic_attestation(keyset, nonce)

    cache = receipts.AttestationCache(fetch=same, clock=lambda: now[0])
    first = await cache.get()
    now[0] += receipts.GATEWAY_TTL + 1
    second = await cache.get()
    assert second is not first and second.keyset_digest == first.keyset_digest
    assert second.current_since == first.attested_at == 100.0


@pytest.mark.parametrize(("field", "value"), [
    ("model", "z-ai/other"), ("endpoint", "/v1/embeddings"), ("receipt_id", "rcpt-000000000000000000000000"),
])
def test_a_receipt_for_another_request_is_refused(field, value):
    gateway = real_gateway(served_at(FIRST) - 1)
    assert rejected(receipt_bytes(FIRST), gateway, expectation(FIRST, **{field: value})) == "receipt_mismatch"


# --- receipts (synthetic signatures over changed real receipts) -------------------------------------------

def _upstream(receipt: dict) -> dict:
    (event,) = [e for e in receipt["event_log"] if e["type"] == "upstream.verified"]
    return event


def test_a_resigned_receipt_under_an_attested_test_key_verifies():
    gateway = synthetic_gateway(served_at(FIRST) - 1)
    assert receipts.verify_receipt(resigned(FIRST, gateway), gateway, expectation(FIRST)).session_id == FIRST["session_id"]


@pytest.mark.parametrize(("change", "outcome"), [
    (lambda r: _upstream(r).update(result="failed"), "upstream_not_verified"),
    (lambda r: _upstream(r).update(required=False), "upstream_not_required"),
    (lambda r: r["event_log"].append(dict(_upstream(r))), "upstream_not_verified"),
    (lambda r: r.update(event_log=[e for e in r["event_log"] if e["type"] != "upstream.verified"]), "upstream_not_verified"),
    (lambda r: _upstream(r).update(session_id="not-a-digest"), "upstream_not_verified"),
    (lambda r: r["event_log"].append({"type": "response.returned", "body_hash": "sha256:" + "0" * 64}), "response_hash_mismatch"),
])
def test_upstream_result_and_event_shape_are_checked(change, outcome):
    gateway = synthetic_gateway(served_at(FIRST) - 1)
    assert rejected(resigned(FIRST, gateway, change), gateway, expectation(FIRST)) == outcome


# --- capture and the verify_capture outcomes ---------------------------------------------------------------

def capture_for(exchange: dict, **overrides: Any) -> receipts.Capture:
    capture = receipts.Capture(endpoint=exchange["endpoint"], model=exchange["model"], stream=exchange["stream"],
                               request_sha256=exchange["request_sha256"], sent_at=served_at(exchange) - 2,
                               status=200, receipt_id=exchange["receipt_id"], connection_spki_sha256=SPKI,
                               completed=True)
    for name, value in overrides.items():
        setattr(capture, name, value)
    return capture


class FixedResponseHash(receipts.Capture):
    """A capture whose response hash is the recorded one (the real bytes are not in the fixtures)."""

    recorded: str = ""

    @property
    def response_sha256(self) -> str:
        return self.recorded


def recorded_capture(exchange: dict, **overrides: Any) -> receipts.Capture:
    capture = FixedResponseHash(**{**capture_for(exchange).__dict__, **overrides})
    capture.recorded = exchange["response_sha256"]
    return capture


def fixed_attestations(gateway: receipts.GatewayAttestation) -> receipts.AttestationCache:
    async def unused(_: str) -> bytes:
        raise AssertionError("the cache was primed")
    cache = receipts.AttestationCache(fetch=unused, clock=lambda: gateway.attested_at)
    cache._value = gateway
    return cache


def receipt_server(body: bytes, seen: list | None = None):
    async def fetch(receipt_id: str, api_key: str) -> bytes:
        if seen is not None:
            seen.append((receipt_id, api_key))
        return body
    return fetch


async def test_verify_capture_passes_a_real_exchange_and_names_what_is_not_checked():
    gateway = real_gateway(served_at(FIRST) - 1)
    seen: list = []
    outcome, reason = await receipts.verify_capture(
        recorded_capture(FIRST), "row-key", fixed_attestations(gateway), receipt_server(receipt_bytes(FIRST), seen),
        clock=lambda: served_at(FIRST) + 1)
    assert (outcome, reason) == (receipts.PASSED, RELEASE_OK.reason)
    assert "verified" not in receipts.OUTCOMES and outcome.endswith("workload_matches_signed_release")
    assert seen == [(FIRST["receipt_id"], "row-key")]


@pytest.mark.parametrize(("overrides", "outcome"), [
    ({"receipt_id": None}, "receipt_id_missing"),
    ({"receipt_id": "rcpt-../../admin"}, "receipt_malformed"),
    ({"completed": False}, "capture_incomplete"),
    ({"content_encoding": "gzip"}, "capture_incomplete"),
    ({"status": 429}, receipts.NOT_APPLICABLE),
    ({"status": 204}, "unexpected_status"),
    ({"status": 302}, "unexpected_status"),
])
async def test_verify_capture_outcomes_before_any_fetch(overrides, outcome):
    async def never(*_: Any) -> bytes:
        raise AssertionError("nothing is fetched")
    cache = receipts.AttestationCache(fetch=never)
    assert (await receipts.verify_capture(recorded_capture(FIRST, **overrides), "k", cache, never))[0] == outcome


async def test_verify_capture_never_raises():
    async def broken(*_: Any) -> bytes:
        raise KeyError("boom")
    gateway = real_gateway(served_at(FIRST) - 1)
    assert await receipts.verify_capture(recorded_capture(FIRST), "k", fixed_attestations(gateway), broken) == (
        "verifier_error", "KeyError")


async def test_receipt_fetch_failure_is_an_outcome():
    async def missing(*_: Any) -> bytes:
        raise receipts.Rejected("receipt_fetch_failed", "receipt fetch status 404")
    gateway = real_gateway(served_at(FIRST) - 1)
    assert (await receipts.verify_capture(recorded_capture(FIRST), "k", fixed_attestations(gateway), missing))[0] == (
        "receipt_fetch_failed")


# --- the attestation cache ---------------------------------------------------------------------------------

async def test_attestation_cache_reuses_until_ttl_then_fetches_a_fresh_nonce():
    now = [1_800_000_000.0]
    nonces: list[str] = []

    async def fetch(nonce: str) -> bytes:
        nonces.append(nonce)
        return synthetic_attestation(synthetic_keyset(), nonce)

    cache = receipts.AttestationCache(fetch=fetch, clock=lambda: now[0])
    first = await cache.get()
    now[0] += receipts.GATEWAY_TTL - 1
    assert await cache.get() is first
    now[0] += 1
    assert await cache.get() is not first
    assert len(nonces) == 2 and nonces[0] != nonces[1]


async def test_attestation_cache_backs_off_after_a_failure():
    now = [1_800_000_000.0]
    calls = []

    async def fetch(nonce: str) -> bytes:
        calls.append(nonce)
        return b"{}"

    cache = receipts.AttestationCache(fetch=fetch, clock=lambda: now[0])
    for _ in range(2):
        with pytest.raises(receipts.Rejected):
            await cache.get()
    assert len(calls) == 1
    now[0] += receipts.ATTESTATION_RETRY_AFTER
    with pytest.raises(receipts.Rejected):
        await cache.get()
    assert len(calls) == 2


# --- the transport: whole exchanges whose bytes the test controls ------------------------------------------

def self_signed_der() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, receipts.HOST)])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                   .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
                   .sign(key, hashes.SHA256()))
    return certificate.public_bytes(serialization.Encoding.DER)


CERT_DER = self_signed_der()
CERT_SPKI = hashlib.sha256(x509.load_der_x509_certificate(CERT_DER).public_key().public_bytes(
    serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()


class FakeNetworkStream:
    class _Ssl:
        @staticmethod
        def getpeercert(binary_form: bool = False) -> bytes:
            assert binary_form
            return CERT_DER

    def get_extra_info(self, name: str) -> Any:
        return self._Ssl() if name == "ssl_object" else None


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], log: list[str]) -> None:
        self.chunks, self.log, self.closed = chunks, log, False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.log.append("chunk")
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class Upstream:
    """Stands in for the network under ReceiptCapturingTransport (its httpx.AsyncHTTPTransport parent)."""

    def __init__(self, chunks: list[bytes], headers: dict[str, str] | None = None, status: int = 200) -> None:
        self.chunks, self.status = chunks, status
        self.headers = {"x-receipt-id": "rcpt-0123456789abcdef01234567", **(headers or {})}
        self.requests: list[httpx.Request] = []
        self.bodies: list[bytes] = []
        self.log: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(await request.aread())
        return httpx.Response(self.status, headers=self.headers, stream=ChunkStream(self.chunks, self.log),
                              extensions={"network_stream": FakeNetworkStream()})


class Verifier:
    """Signs a receipt for whatever the upstream actually saw, and records when verification ran."""

    def __init__(self, upstream: Upstream, log: list[str], change=lambda receipt: None, fail: bool = False) -> None:
        self.upstream, self.log, self.change, self.fail = upstream, log, change, fail
        self.gateway = synthetic_gateway(1_800_000_000, synthetic_keyset(spki=CERT_SPKI))
        self.gate = asyncio.Event()
        self.gate.set()

    def receipt(self, receipt_id: str) -> bytes:
        body = self.upstream.bodies[-1]
        document = json.loads(body)
        receipt = {
            "api_version": "aci/1", "receipt_id": receipt_id, "method": "POST",
            "endpoint": self.upstream.requests[-1].url.path, "model": document["model"],
            "served_at": int(time.time()), "key_id": TEST_KEY_ID,
            "workload_keyset_digest": self.gateway.keyset_digest,
            "event_log": [
                {"type": "request.received", "body_hash": "sha256:" + hashlib.sha256(body).hexdigest()},
                {"type": "upstream.verified", "required": True, "result": "verified", "session_id": "ab" * 32},
                {"type": "response.returned", "body_hash": "sha256:" + hashlib.sha256(b"".join(self.upstream.chunks)).hexdigest()},
            ],
        }
        self.change(receipt)
        return sign(receipt)

    async def __call__(self, capture: receipts.Capture, api_key: str, *_: Any) -> tuple[str, str]:
        await self.gate.wait()
        self.log.append("verify")
        if self.fail:
            return "signature_invalid", "receipt signature does not verify"
        now = time.time()
        cache = receipts.AttestationCache(clock=lambda: now)
        cache._value = dataclasses.replace(self.gateway, attested_at=now, valid_until=now + receipts.GATEWAY_TTL)
        return await REAL_VERIFY_CAPTURE(capture, api_key, cache, lambda rid, key: asyncio.sleep(0, self.receipt(rid)))


@pytest.fixture
def network(monkeypatch):
    def install(chunks: list[bytes], verifier_change=lambda receipt: None, fail: bool = False, **kwargs: Any):
        upstream = Upstream(chunks, **kwargs)
        verifier = Verifier(upstream, upstream.log, verifier_change, fail)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: upstream(request))
        monkeypatch.setattr(receipts, "verify_capture", verifier)
        return upstream, verifier
    return install


@pytest.fixture
def recorded(monkeypatch):
    outcomes: list[tuple[str | None, str, str]] = []
    original = receipts.record

    def spy(model, outcome, reason):
        outcomes.append((model, outcome, reason))
        original(model, outcome, reason)
    monkeypatch.setattr(receipts, "record", spy)
    return outcomes


def client(enforce: bool, api_key: str = "row-key") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=receipts.ReceiptCapturingTransport(api_key=api_key, enforce=enforce),
                             base_url=f"{receipts.ORIGIN}/v1")


CHAT = {"model": "z-ai/glm-5.3", "messages": [{"role": "user", "content": "SECRET-PROMPT"}]}
COMPLETION = [b'{"id":"c","object":"chat.completion","choices":[{"index":0,"message":',
              b'{"role":"assistant","content":"SECRET-ANSWER"}}],"usage":{"total_tokens":3}}']
STREAM = [
    b'data: {"choices":[{"delta":{"content":"A"}}],"usage":null}\n\n',
    b'data: {"choices":[{"delta":{"content":"B"}}],"usage":null}\n\ndata: {"choices":[],',
    b'"usage":{"total_tokens":3}}\n\n',
    b"data: [DONE]\n\n",
]


async def test_observe_passes_the_exchange_unchanged_and_verifies_after_the_body(network, recorded, caplog):
    upstream, verifier = network(COMPLETION)
    verifier.gate.clear()  # the receipt fetch cannot finish until the client has its answer
    caplog.set_level(logging.INFO, logger="kubetee.redpill_receipts")
    async with client(enforce=False, api_key="sk-SECRET-KEY") as http:
        response = await http.post("/chat/completions", json=CHAT)
        assert response.content == b"".join(COMPLETION)
        assert upstream.log == ["chunk", "chunk"]  # answered before any verification ran
        assert json.loads(upstream.bodies[0]) == CHAT  # no field added in observe mode
        assert upstream.requests[0].headers["accept-encoding"] == "identity"
        verifier.gate.set()
        await receipts.drain()
    assert upstream.log == ["chunk", "chunk", "verify"]
    assert recorded == [("z-ai/glm-5.3", receipts.PASSED, RELEASE_OK.reason)]
    logged = caplog.text
    assert f"outcome={receipts.PASSED} " in logged and "model=z-ai/glm-5.3" in logged
    assert "SECRET" not in logged and "rcpt-" not in logged


async def test_observe_stream_passes_every_event_at_once_and_verifies_after_the_end(network, recorded):
    upstream, verifier = network(STREAM)
    verifier.gate.clear()
    seen = []
    async with client(enforce=False) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            async for chunk in response.aiter_raw():
                seen.append(chunk)
                assert "verify" not in upstream.log
        verifier.gate.set()
        await receipts.drain()
    assert seen == STREAM
    assert recorded == [("z-ai/glm-5.3", receipts.PASSED, RELEASE_OK.reason)]


async def test_observe_records_failures_without_touching_the_response(network, recorded):
    upstream, _ = network(COMPLETION, verifier_change=lambda r: r["event_log"][2].update(body_hash="sha256:" + "0" * 64))
    async with client(enforce=False) as http:
        response = await http.post("/chat/completions", json=CHAT)
        await receipts.drain()
    assert response.status_code == 200 and response.content == b"".join(COMPLETION)
    assert recorded[-1][1] == "response_hash_mismatch"


async def test_observe_missing_receipt_id_is_recorded(network, recorded):
    upstream, _ = network(COMPLETION)
    upstream.headers.pop("x-receipt-id")
    async with client(enforce=False) as http:
        assert (await http.post("/chat/completions", json=CHAT)).status_code == 200
        await receipts.drain()
    assert recorded[-1][1] == "receipt_id_missing"


async def test_observe_stream_closed_after_done_reads_the_end_and_verifies(network, recorded):
    """The OpenAI SDK closes the response at ``[DONE]`` without reading to the end of the body."""
    network(STREAM)
    async with client(enforce=False) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            async for chunk in response.aiter_raw():
                if b"[DONE]" in chunk:
                    break
        await receipts.drain()
    assert recorded == [("z-ai/glm-5.3", receipts.PASSED, RELEASE_OK.reason)]


async def test_observe_stream_closed_in_the_middle_is_incomplete(network, recorded):
    generation = [STREAM[0]] + [b'data: {"choices":[{"delta":{"content":"' + b"x" * 1024 + b'"}}]}\n\n'] * 80 + STREAM[3:]
    network(generation)
    async with client(enforce=False) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            async for _ in response.aiter_raw():
                break
        await receipts.drain()
    assert recorded == [("z-ai/glm-5.3", "capture_incomplete", "response body not read to its end")]


async def test_uncovered_paths_and_hosts_pass_through(network, recorded):
    upstream, _ = network(COMPLETION)
    async with client(enforce=False) as http:
        await http.get("/models")
        await http.post("https://example.invalid/v1/chat/completions", json=CHAT)
        await receipts.drain()
    assert recorded == []
    assert all(request.headers.get("accept-encoding") != "identity" for request in upstream.requests)
    async with client(enforce=False) as http:
        assert (await http.post("/images/generations", json=CHAT)).status_code == 200
    assert recorded == [(None, "not_covered", "endpoint without a checked receipt")]


async def test_enforce_refuses_redpill_calls_without_a_checked_receipt(network, recorded):
    upstream, _ = network(COMPLETION)
    async with client(enforce=True) as http:
        assert (await http.get("/models")).status_code == 200
        response = await http.post("/images/generations", json=CHAT)
    assert response.status_code == 502 and response.headers["x-should-retry"] == "false"
    assert [request.url.path for request in upstream.requests] == ["/v1/models"]


async def test_enforce_refuses_a_success_status_other_than_200(network, recorded):
    network(COMPLETION, status=203)
    async with client(enforce=True) as http:
        response = await http.post("/chat/completions", json=CHAT)
    assert response.status_code == 502
    assert recorded[-1][1] == "unexpected_status"


def test_the_model_label_is_printable_and_bounded(caplog):
    caplog.set_level(logging.INFO, logger="kubetee.redpill_receipts")
    receipts.record("bad\nmodel=x outcome=forged", "receipt_id_missing", "no x-receipt-id header")
    receipts.record("z" * 129, "receipt_id_missing", "no x-receipt-id header")
    assert caplog.text.count("model=unknown") == 2 and "forged" not in caplog.text


async def test_enforce_holds_a_non_stream_answer_and_adds_aci_verified(network, recorded):
    upstream, _ = network(COMPLETION)
    async with client(enforce=True) as http:
        response = await http.post("/chat/completions", json=CHAT)
    assert response.status_code == 200 and response.content == b"".join(COMPLETION)
    assert json.loads(upstream.bodies[0]) == {**CHAT, "provider": {"aci_verified": True}}
    assert int(upstream.requests[0].headers["content-length"]) == len(upstream.bodies[0])
    assert recorded == [("z-ai/glm-5.3", receipts.PASSED, RELEASE_OK.reason)]


async def test_enforce_refuses_a_non_stream_answer_that_does_not_verify(network, recorded):
    network(COMPLETION, fail=True)
    async with client(enforce=True) as http:
        response = await http.post("/chat/completions", json=CHAT)
    assert response.status_code == 502
    assert response.headers["x-should-retry"] == "false"
    assert b"SECRET-ANSWER" not in response.content
    assert response.json()["error"]["code"] == "upstream_receipt_unverified"


async def test_enforce_stream_withholds_usage_and_done_until_verified(network, recorded):
    upstream, verifier = network(STREAM)
    verifier.gate.clear()
    seen: list[bytes] = []
    async with client(enforce=True) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            iterator = response.aiter_raw()
            seen.append(await iterator.__anext__())
            seen.append(await iterator.__anext__())
            assert b"usage\":{" not in b"".join(seen) and b"[DONE]" not in b"".join(seen)
            verifier.gate.set()
            seen.extend([chunk async for chunk in iterator])
    assert b"".join(seen) == b"".join(STREAM)
    assert seen[-1] == b"data: [DONE]\n\n"
    assert recorded == [("z-ai/glm-5.3", receipts.PASSED, RELEASE_OK.reason)]


async def test_enforce_stream_that_does_not_verify_ends_without_usage_or_done(network, recorded):
    network(STREAM, fail=True)
    seen: list[bytes] = []
    async with client(enforce=True) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            with pytest.raises(receipts.ReceiptVerificationFailed):
                async for chunk in response.aiter_raw():
                    seen.append(chunk)
    joined = b"".join(seen)
    assert b'"content":"A"' in joined and b'"content":"B"' in joined
    assert b"total_tokens" not in joined and b"[DONE]" not in joined
    assert recorded[-1][1] == "signature_invalid"


async def test_enforce_stream_closed_by_its_consumer_is_recorded_incomplete(network, recorded):
    network(STREAM)
    async with client(enforce=True) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            async for _ in response.aiter_raw():
                break
    assert recorded == [("z-ai/glm-5.3", "capture_incomplete", "stream closed before its end")]


async def test_enforce_error_status_is_passed_on_unverified(network, recorded):
    network([b'{"error":{"message":"rate limited"}}'], status=429)
    async with client(enforce=True) as http:
        response = await http.post("/chat/completions", json=CHAT)
    assert response.status_code == 429
    assert recorded[-1][1] == receipts.NOT_APPLICABLE


def test_sync_transport_records_not_covered_and_refuses_in_enforce(monkeypatch, recorded):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: httpx.Response(200, content=b"{}"))
    with httpx.Client(transport=receipts.UncoveredSyncTransport(enforce=False), base_url=f"{receipts.ORIGIN}/v1") as http:
        assert http.post("/chat/completions", json=CHAT).status_code == 200
    with httpx.Client(transport=receipts.UncoveredSyncTransport(enforce=True), base_url=f"{receipts.ORIGIN}/v1") as http:
        assert http.post("/chat/completions", json=CHAT).status_code == 502
    assert [outcome for _, outcome, _ in recorded] == ["not_covered", "not_covered"]


def test_peer_spki_is_read_from_the_connection_certificate():
    response = httpx.Response(200, extensions={"network_stream": FakeNetworkStream()})
    assert receipts.peer_spki_sha256(response) == CERT_SPKI
    assert receipts.peer_spki_sha256(httpx.Response(200)) is None


def test_one_setting_names_the_mode_and_defaults_to_observe(monkeypatch):
    for value, expected in ((None, "observe"), ("", "observe"), ("off", "off"), ("observe", "observe"),
                            ("enforce", "enforce")):
        assert receipts.parse_mode(value) == expected
    for value in ("1", "on", "OFF", "Enforce", "report", " observe"):
        with pytest.raises(ValueError, match=receipts.MODE_ENV):
            receipts.parse_mode(value)
    assert receipts.mode() == "observe"  # the module default in the test environment
    monkeypatch.delenv(receipts.MODE_ENV, raising=False)
    monkeypatch.delenv(receipts.REMOVED_ENV, raising=False)
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=observe"
    monkeypatch.setenv(receipts.MODE_ENV, "off")
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=off"
    monkeypatch.setenv(receipts.MODE_ENV, "yes")
    with pytest.raises(ValueError):
        receipts.assert_from_env()


def test_the_removed_enforce_switch_stops_the_start(monkeypatch):
    monkeypatch.delenv(receipts.MODE_ENV, raising=False)
    monkeypatch.setenv(receipts.REMOVED_ENV, "0")
    with pytest.raises(RuntimeError, match=receipts.MODE_ENV):
        receipts.assert_from_env()


def test_the_entrypoint_checks_the_setting_before_start():
    entrypoint = (OVERLAY / "kubetee-entrypoint.sh").read_text()
    check = "import kubetee_redpill_receipts; print(\"kubetee:\", kubetee_redpill_receipts.assert_from_env())"
    assert check in entrypoint
    assert entrypoint.index(check) < entrypoint.index("exec /app/docker-entrypoint.sh")


def test_off_gives_redpill_rows_the_plain_transport(monkeypatch):
    """Off: no capture, no fetch, no header or body change: the transport the rows had before this module."""
    import redpill_tee
    tags = {"model_info": {"tags": ["origin=redpill", "tee"]}}
    monkeypatch.setattr(receipts, "_MODE", "off")
    client = redpill_tee.build_public_upstream_client(is_async=True, api_base=f"{receipts.ORIGIN}/v1",
                                                      api_key="k", litellm_params=tags)
    assert type(client._client._transport) is httpx.AsyncHTTPTransport
    sync = redpill_tee.build_public_upstream_client(is_async=False, api_base=f"{receipts.ORIGIN}/v1",
                                                    api_key="k", litellm_params=tags)
    assert type(sync._client._transport) is httpx.HTTPTransport
    sync.close()
    asyncio.run(client.close())
    receipts.assert_installed(redpill_tee.build_public_upstream_client, tags)  # off matches the plain transport
    monkeypatch.setattr(receipts, "_MODE", "observe")
    receipts.assert_installed(redpill_tee.build_public_upstream_client, tags)


async def test_a_probe_passes_the_transport_untouched(monkeypatch, recorded):
    sent: list[httpx.Request] = []

    async def answer(_transport: Any, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b'{"ok":true}', headers={"x-receipt-id": "rcpt-0123456789abcdef"})
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    scheduled: list = []
    monkeypatch.setattr(receipts, "schedule", lambda *args: scheduled.append(args))
    for enforce in (False, True):
        token = receipts.PROBE.set(receipts.SERVER_PROBE)
        try:
            async with client(enforce=enforce) as http:
                response = await http.post("/chat/completions", json=CHAT)
                assert response.json() == {"ok": True}
        finally:
            receipts.PROBE.reset(token)
    assert [json.loads(request.content) for request in sent] == [CHAT, CHAT]  # no provider.aci_verified
    assert all(request.headers.get("accept-encoding") != "identity" for request in sent)
    assert scheduled == [] and recorded == []


async def test_a_caller_test_connection_is_checked_in_enforce(monkeypatch, recorded):
    """A caller's /health/test_connection gets its answer back: untouched in observe, verified in enforce."""
    sent: list[httpx.Request] = []

    async def answer(_transport: Any, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b'{"ok":true}', headers={"x-receipt-id": "rcpt-0123456789abcdef"})
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    scheduled: list = []
    monkeypatch.setattr(receipts, "schedule", lambda *args: scheduled.append(args))

    async def failed(*_: Any, **__: Any) -> tuple[str, str]:
        return "signature_invalid", "test"
    monkeypatch.setattr(receipts, "verify_capture", failed)
    token = receipts.PROBE.set(receipts.CALLER_PROBE)
    try:
        async with client(enforce=False) as http:
            assert (await http.post("/chat/completions", json=CHAT)).json() == {"ok": True}
        async with client(enforce=True) as http:
            refused = await http.post("/chat/completions", json=CHAT)
            uncovered = await http.get("/aci/sessions/" + "ab" * 32)
    finally:
        receipts.PROBE.reset(token)
    assert json.loads(sent[0].content) == CHAT and scheduled == []
    assert json.loads(sent[1].content)["provider"] == {"aci_verified": True}
    assert refused.status_code == 502 and uncovered.status_code == 502 and len(sent) == 2
    assert [outcome for _, outcome, _ in recorded] == ["signature_invalid", "not_covered"]


def test_with_aci_verified_keeps_the_body_and_refuses_a_non_object_provider():
    body = json.dumps({**CHAT, "provider": {"order": ["x"]}}).encode()
    assert json.loads(receipts.with_aci_verified(body))["provider"] == {"order": ["x"], "aci_verified": True}
    with pytest.raises(receipts.Rejected):
        receipts.with_aci_verified(json.dumps({**CHAT, "provider": "x"}).encode())


def test_every_outcome_is_counted(monkeypatch):
    before = receipts.outcome_counts().get("receipt_id_missing", 0)
    receipts.record("z-ai/glm-5.3", "receipt_id_missing", "no x-receipt-id header")
    assert receipts.outcome_counts()["receipt_id_missing"] == before + 1
    receipts.record("z-ai/glm-5.3", "made-up", "x")
    assert receipts.outcome_counts()["verifier_error"] >= 1


class FailingStream(httpx.AsyncByteStream):
    """Two chunks, then the read fails (or blocks until cancelled); records whether it was closed."""

    def __init__(self, error: BaseException | None) -> None:
        self.error, self.closed = error, False
        self.blocked = asyncio.Event()

    async def __aiter__(self):
        yield STREAM[0]
        yield STREAM[1]
        if self.error is not None:
            raise self.error
        self.blocked.set()
        await asyncio.Event().wait()  # a generation still running
        yield b""

    async def aclose(self) -> None:
        self.closed = True


def observed(inner: httpx.AsyncByteStream, outcomes: list) -> tuple[receipts.ObservedStream, receipts.Capture]:
    capture = receipts.Capture(endpoint="/v1/chat/completions", model="z-ai/glm-5.3", stream=True,
                               request_sha256="0" * 64, sent_at=time.time(), status=200,
                               receipt_id="rcpt-0123456789abcdef01234567", connection_spki_sha256=SPKI)

    async def fetch_forbidden(*_: Any) -> bytes:
        raise AssertionError("an incomplete capture spends no receipt fetch")

    def done(finished: receipts.Capture) -> None:
        outcomes.append(finished)
    return receipts.ObservedStream(inner, capture, done), capture


async def test_a_read_error_mid_stream_is_incomplete_not_tampering():
    """Point 1: the inner generator already failed, so a later drain sees a normal end; never call it complete."""
    finished: list = []
    stream, capture = observed(FailingStream(httpx.ReadError("connection reset")), finished)
    with pytest.raises(httpx.ReadError):
        async for _ in stream:
            pass
    await stream.aclose()
    assert finished == [capture] and capture.completed is False
    assert await receipts.verify_capture(capture, "k", receipts.AttestationCache(), lambda *_: None) == (
        "capture_incomplete", "response body not read to its end")


async def test_a_read_cancelled_mid_stream_is_incomplete():
    finished: list = []
    inner = FailingStream(None)
    stream, capture = observed(inner, finished)

    async def consume() -> None:
        async for _ in stream:
            pass
    task = asyncio.create_task(consume())
    await inner.blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await stream.aclose()
    assert capture.completed is False and inner.closed


async def test_a_client_leaving_mid_answer_closes_at_once():
    """Point 2: no drain wait when the stream has not reached [DONE]; RedPill's connection closes now."""
    finished: list = []
    inner = FailingStream(None)
    stream, capture = observed(inner, finished)
    iterator = stream.__aiter__()
    await iterator.__anext__()
    await iterator.__anext__()
    started = time.monotonic()
    await stream.aclose()
    assert time.monotonic() - started < 0.2
    assert inner.closed and finished == [capture] and capture.completed is False


@pytest.mark.parametrize("done", [b"data: [DONE]\n\n", b"data:[DONE]\n\n", b"data:[DONE]"])
async def test_close_after_done_reads_the_end_of_the_body(done):
    """SSE allows "data:" with or without the space: either ending lets close read the rest."""
    chunks = [*STREAM[:-1], done]
    finished: list = []
    log: list[str] = []
    stream, capture = observed(ChunkStream(chunks, log), finished)
    iterator = stream.__aiter__()
    for _ in chunks:
        await iterator.__anext__()
    await stream.aclose()
    await receipts.drain()
    assert capture.completed is True and capture.response_sha256 == hashlib.sha256(b"".join(chunks)).hexdigest()


def test_done_inside_a_content_line_is_not_the_end():
    assert receipts.SSE_DONE_TAIL.search(b'data: {"content":"data: [DONE]"}\n\n') is None
    assert receipts.SSE_DONE_TAIL.search(b'"}\n\ndata:[DONE]\n\n') is not None


async def test_fetches_reuse_one_client_and_one_tls_context(monkeypatch):
    """Point 3: no CA bundle load and no new client per receipt."""
    def no_new_context(*_: Any, **__: Any):
        raise AssertionError("the CA bundle is loaded once, at import")
    monkeypatch.setattr(receipts.ssl, "create_default_context", no_new_context)
    transports: list = []

    async def answer(transport: Any, request: httpx.Request) -> httpx.Response:
        transports.append(transport)
        return httpx.Response(200, content=b'{"ok":true}')
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    await receipts.aclose()
    for _ in range(3):
        assert await receipts.fetch_receipt("rcpt-0123456789abcdef01234567", "k") == b'{"ok":true}'
    assert len(transports) == 3 and len({id(transport) for transport in transports}) == 1
    assert transports[0]._pool._ssl_context is receipts._FETCH_SSL
    assert receipts._FETCH_SSL.minimum_version == receipts.ssl.TLSVersion.TLSv1_3
    await receipts.aclose()


async def test_failed_receipt_fetches_are_counted_by_status(monkeypatch):
    """Point 6: a 429 on the row's key shows in its own counter."""
    statuses = iter([429])

    async def answer(path: str, headers: dict | None = None) -> tuple[int, bytes]:
        return next(statuses), b"{}"
    monkeypatch.setattr(receipts, "_get", answer)
    before = receipts.fetch_failure_counts().get("429", 0)
    with pytest.raises(receipts.Rejected, match="status 429"):
        await receipts.fetch_receipt("rcpt-0123456789abcdef01234567", "k")
    assert receipts.fetch_failure_counts()["429"] == before + 1


async def test_a_burst_of_receipt_fetches_queues_and_a_full_queue_is_its_own_outcome(monkeypatch):
    """Fetches run FETCH_CONCURRENCY at a time on a pool with room for the attestation and sessions; a slot not free in time is fetch_queue_full,
    never receipt_fetch_failed."""
    monkeypatch.setattr(receipts, "FETCH_CONCURRENCY", 2)
    monkeypatch.setattr(receipts, "FETCH_QUEUE_SECONDS", 0.05)
    await receipts.aclose()
    fetcher = receipts._current()
    assert fetcher.client._transport._pool._max_connections == len(receipts.HOSTS) * (2 + receipts.SESSION_CONCURRENCY + 1)
    release = asyncio.Event()
    running: list[int] = []

    async def slow(path: str, headers: dict | None = None) -> tuple[int, bytes]:
        running.append(1)
        await release.wait()
        return 200, b"{}"
    monkeypatch.setattr(receipts, "_get", slow)
    before = dict(receipts.fetch_failure_counts())
    held = [asyncio.create_task(receipts.fetch_receipt("rcpt-0123456789abcdef01234567", "k")) for _ in range(2)]
    await asyncio.sleep(0)
    with pytest.raises(receipts.Rejected) as refused:
        await receipts.fetch_receipt("rcpt-0123456789abcdef01234567", "k")
    assert refused.value.outcome == "fetch_queue_full" and len(running) == 2
    release.set()
    assert await asyncio.gather(*held) == [b"{}", b"{}"]
    assert receipts.fetch_failure_counts() == before
    await receipts.aclose()


async def test_a_pool_timeout_is_a_queue_refusal_not_a_failed_fetch(monkeypatch):
    async def pool_full(path: str, headers: dict | None = None) -> tuple[int, bytes]:
        raise httpx.PoolTimeout("no connection free")
    monkeypatch.setattr(receipts, "_get", pool_full)
    before = dict(receipts.fetch_failure_counts())
    with pytest.raises(receipts.Rejected) as refused:
        await receipts.fetch_receipt("rcpt-0123456789abcdef01234567", "k")
    assert refused.value.outcome == "fetch_queue_full"
    assert receipts.fetch_failure_counts() == before


def test_a_client_left_by_another_loop_is_closed_on_that_loop():
    import threading

    other = asyncio.new_event_loop()
    thread = threading.Thread(target=other.run_forever, daemon=True)
    thread.start()
    try:
        first = asyncio.run_coroutine_threadsafe(_fetcher_now(), other).result(5)
        second = asyncio.run(_fetcher_now())
        assert second is not first
        deadline = time.time() + 5
        while not first.client.is_closed and time.time() < deadline:
            time.sleep(0.01)
        assert first.client.is_closed
        asyncio.run(receipts.aclose())
    finally:
        other.call_soon_threadsafe(other.stop)
        thread.join(5)
        other.close()


async def _fetcher_now() -> Any:
    return receipts._current()


async def test_asgi_shutdown_closes_the_fetch_client():
    import contextlib

    import kubetee_privacy as privacy

    class App:
        def __init__(self) -> None:
            self.router = self

        @contextlib.asynccontextmanager
        async def lifespan_context(self, app):
            yield {}

    class Module:
        app = App()

    was_serving = privacy._SERVING.is_set()
    privacy.install_serving_signal(Module)
    try:
        async with Module.app.router.lifespan_context(Module.app):
            client = receipts._client()
            assert not client.is_closed
        assert client.is_closed and receipts._fetcher is None
        with pytest.raises(receipts.Rejected, match="shutting down"):
            receipts._client()  # a check still running cannot open a new client
    finally:
        receipts._reopen()
        if not was_serving:
            privacy._SERVING.clear()


async def test_a_failed_refresh_still_verifies_under_a_keyset_attested_when_the_request_was_sent():
    """The refresh fails (counted); the retained keyset covers the request within valid_until and not_after."""
    now = [float(served_at(FIRST) - 1)]

    async def down(nonce: str) -> bytes:
        raise receipts.Rejected("attestation_failed", "attestation fetch status 503")

    cache = receipts.AttestationCache(fetch=down, clock=lambda: now[0])
    real = attested(ATTESTATION, now[0])
    cache._value = real
    cache._attested[real.keyset_digest] = real
    now[0] = real.valid_until + 1  # the cache must refresh, and the refresh fails
    before = receipts.refresh_failure_count()
    outcome = await receipts.verify_capture(recorded_capture(FIRST), "k", cache, receipt_server(receipt_bytes(FIRST)),
                                            clock=lambda: now[0])
    assert outcome == (receipts.PASSED, RELEASE_OK.reason)
    assert receipts.refresh_failure_count() == before + 1


async def test_a_failed_refresh_does_not_cover_a_request_sent_after_the_retained_keyset_was_current():
    now = [float(served_at(FIRST) - receipts.GATEWAY_TTL - 10)]

    async def down(nonce: str) -> bytes:
        raise receipts.Rejected("attestation_failed", "attestation fetch status 503")

    cache = receipts.AttestationCache(fetch=down, clock=lambda: now[0])
    real = attested(ATTESTATION, now[0])
    cache._value = real
    cache._attested[real.keyset_digest] = real
    now[0] = float(served_at(FIRST) + 1)
    outcome, _ = await receipts.verify_capture(recorded_capture(FIRST), "k", cache,
                                               receipt_server(receipt_bytes(FIRST)), clock=lambda: now[0])
    assert outcome == "attestation_failed"


async def test_a_failed_refresh_with_no_retained_keyset_is_attestation_failed():
    async def down(nonce: str) -> bytes:
        raise receipts.Rejected("attestation_failed", "attestation fetch status 503")

    cache = receipts.AttestationCache(fetch=down, clock=lambda: float(served_at(FIRST) + 1))
    outcome, _ = await receipts.verify_capture(recorded_capture(FIRST), "k", cache,
                                               receipt_server(receipt_bytes(FIRST)), clock=lambda: served_at(FIRST) + 1)
    assert outcome == "attestation_failed"


async def test_shutdown_cancels_checks_still_running_and_opens_no_client(monkeypatch, recorded):
    monkeypatch.setattr(receipts, "SHUTDOWN_SECONDS", 0.05)
    stuck = asyncio.Event()

    async def never(capture: Any, api_key: str, *args: Any, **kwargs: Any) -> tuple[str, str]:
        await stuck.wait()
        return receipts.PASSED, RELEASE_OK.reason
    monkeypatch.setattr(receipts, "verify_capture", never)
    capture = receipts.Capture(endpoint="/v1/chat/completions", model="z-ai/glm-5.3", stream=False,
                               request_sha256="0" * 64, sent_at=time.time())
    try:
        receipts.schedule(capture, "k")
        await receipts.shutdown()
        assert not receipts._pending and receipts._fetcher is None
        receipts.schedule(capture, "k")  # after shutdown: recorded, not run
        assert [outcome for _, outcome, _ in recorded] == ["verifier_shutdown", "verifier_shutdown"]
        with pytest.raises(receipts.Rejected):
            receipts._current()
    finally:
        receipts._reopen()


async def test_a_held_end_of_body_does_not_delay_the_close():
    """Point 1 (second pass): RedPill holds the chunked end after [DONE]; close returns at once and the end is
    read in the background."""
    class HeldEnd(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            for chunk in STREAM:
                yield chunk
            await asyncio.sleep(0.3)  # the end of the chunked body arrives late

        async def aclose(self) -> None:
            self.closed = True

    finished: list = []
    inner = HeldEnd()
    stream, capture = observed(inner, finished)
    iterator = stream.__aiter__()
    for _ in STREAM:
        await iterator.__anext__()
    started = time.monotonic()
    await stream.aclose()
    assert time.monotonic() - started < 0.1 and not inner.closed and finished == []
    await receipts.drain()
    assert inner.closed and capture.completed is True and finished == [capture]


async def test_a_fetch_slot_is_not_held_through_the_404_pause(monkeypatch):
    monkeypatch.setattr(receipts, "FETCH_CONCURRENCY", 1)
    monkeypatch.setattr(receipts, "FETCH_QUEUE_SECONDS", 0.1)
    monkeypatch.setattr(receipts, "RECEIPT_FETCH_DELAYS", (0, 0.3))
    await receipts.aclose()
    answers = {"rcpt-0000000000000001": [404, 200], "rcpt-0000000000000002": [200]}

    async def answer(path: str, headers: dict | None = None) -> tuple[int, bytes]:
        return answers[path.rsplit("/", 1)[1]].pop(0), b"{}"
    monkeypatch.setattr(receipts, "_get", answer)
    first = asyncio.create_task(receipts.fetch_receipt("rcpt-0000000000000001", "k"))
    await asyncio.sleep(0.05)  # the first fetch got its 404 and sleeps
    assert await receipts.fetch_receipt("rcpt-0000000000000002", "k") == b"{}"  # its slot is free meanwhile
    assert await first == b"{}"
    await receipts.aclose()


async def test_a_receipt_on_an_unknown_keyset_re_attests_once_and_is_counted_as_such():
    """Replicas with different keysets (or a fresh rotation): re-attest at most every UNKNOWN_KEYSET_REFRESH
    seconds, and record keyset_unknown, never a swing between keyset_mismatch and tls_key_not_attested."""
    now = [float(served_at(FIRST) - 1)]
    fetches: list[str] = []

    async def other(nonce: str) -> bytes:
        fetches.append(nonce)
        return synthetic_attestation(synthetic_keyset(), nonce)

    cache = receipts.AttestationCache(fetch=other, clock=lambda: now[0])
    real = attested(ATTESTATION, now[0] - receipts.UNKNOWN_KEYSET_REFRESH)
    cache._value = real
    cache._attested[real.keyset_digest] = real
    unknown = json.dumps({**json.loads(receipt_bytes(FIRST)), "workload_keyset_digest": "sha256:" + "0" * 64}).encode()
    for _ in range(2):
        outcome, _ = await receipts.verify_capture(recorded_capture(FIRST), "k", cache, receipt_server(unknown),
                                                   clock=lambda: now[0])
        assert outcome == "keyset_unknown"
    assert len(fetches) == 1  # the second receipt did not re-attest within UNKNOWN_KEYSET_REFRESH
    # The original keyset is still retained, so its own receipts keep verifying.
    outcome = await receipts.verify_capture(recorded_capture(FIRST), "k", cache, receipt_server(receipt_bytes(FIRST)),
                                            clock=lambda: now[0])
    assert outcome == (receipts.PASSED, RELEASE_OK.reason)


async def test_two_replicas_with_different_keysets_both_stay_attested():
    """Replicas A and B behind tee.redpill.ai, each attestation fetch landing on one of them: a kept keyset past
    its valid_until is attested again (at most once per UNKNOWN_KEYSET_REFRESH), never served stale for an hour."""
    replica_a, replica_b = synthetic_keyset(not_after=4_000_000_000), synthetic_keyset(not_after=4_000_000_001)
    landing = iter([replica_a, replica_b, replica_a, replica_b])
    fetched: list[float] = []
    now = [1_800_000_000.0]

    async def fetch(nonce: str) -> bytes:
        fetched.append(now[0])
        return synthetic_attestation(next(landing), nonce)

    cache = receipts.AttestationCache(fetch=fetch, clock=lambda: now[0])
    digest = {name: "sha256:" + hashlib.sha256(receipts.jcs(keyset)).hexdigest()
              for name, keyset in (("a", replica_a), ("b", replica_b))}
    start = now[0]
    assert (await cache.for_keyset(digest["a"])).keyset_digest == digest["a"]
    now[0] = start + 40
    assert (await cache.for_keyset(digest["b"])).keyset_digest == digest["b"]  # unknown: attested once
    for offset in (400, 500):  # A's last attestation (t+0) is past valid_until: attest again, not served stale
        now[0] = start + offset
        a = await cache.for_keyset(digest["a"])
        assert a.keyset_digest == digest["a"] and a.valid_until > now[0] and a.current_since == start
    assert fetched == [start, start + 40, start + 400]  # t+500 reuses the t+400 attestation: no extra fetch
    now[0] = start + 410  # B is past valid_until, but the last fetch was 10 s ago: within the 30 s limit
    stale = await cache.for_keyset(digest["b"])
    assert stale.valid_until < now[0] and len(fetched) == 3
    now[0] = start + 440
    fresh = await cache.for_keyset(digest["b"])
    assert fresh.valid_until > now[0] and len(fetched) == 4


async def test_httpx_never_logs_a_receipt_url(caplog):
    caplog.set_level(logging.INFO, logger="httpx")

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{}")
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url=receipts.ORIGIN) as http:
        await http.get("/v1/aci/receipts/rcpt-0123456789abcdef01234567")
        await http.get("/v1/aci/attestation?nonce=" + "0" * 64)
    assert "rcpt-0123456789abcdef01234567" not in caplog.text
    assert "/v1/aci/attestation" in caplog.text  # other lines pass: the filter is that narrow


def test_model_labels_are_capped(monkeypatch, caplog):
    """A wildcard row would pass the client's model name through; the label set stays bounded."""
    monkeypatch.setattr(receipts, "_labels", set())
    caplog.set_level(logging.INFO, logger="kubetee.redpill_receipts")
    for index in range(receipts.MAX_MODEL_LABELS + 3):
        receipts.record(f"client/model-{index}", receipts.PASSED, RELEASE_OK.reason)
    assert len(receipts._labels) == receipts.MAX_MODEL_LABELS
    assert caplog.text.count("model=other") == 3


# --- the real router path: chat, stream and embeddings reach the capturing transport ----------------------

@pytest.fixture
def router_path(monkeypatch):
    """A real Router with a RedPill row, the RedPill guard applied, and only the network replaced."""
    import redpill_tee

    from litellm.router import Router

    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    captures: list[receipts.Capture] = []
    monkeypatch.setattr(receipts, "schedule", lambda capture, api_key: captures.append(capture))
    info = {"id": "unit-row", "tags": ["origin=redpill", "tee"], "allow_fail_open": False,
            "access_groups": ["origin-redpill-models"], "upstream_tracking": "receipt-forwarded-unverified"}
    router = Router(model_list=[
        {"model_name": name, "litellm_params": {"model": f"openai/{upstream}", "api_base": redpill_tee.TEE_API_BASE,
                                                "api_key": "os.environ/REDPILL_API_KEY", "num_retries": 0},
         "model_info": {**info, "id": f"unit-{index}"}}
        for index, (name, upstream) in enumerate((("glm-tee", "z-ai/glm-5.3"),
                                                   ("minilm-tee", "sentence-transformers/all-minilm-l6-v2")))
    ])
    return router, captures


def install_upstream(monkeypatch, chunks: list[bytes], content_type: str) -> Upstream:
    upstream = Upstream(chunks, headers={"content-type": content_type})
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: upstream(request))
    return upstream


async def test_router_chat_goes_through_the_receipt_transport(router_path, monkeypatch):
    router, captures = router_path
    upstream = install_upstream(monkeypatch, [
        b'{"id":"c","object":"chat.completion","created":1,"model":"z-ai/glm-5.3","choices":[{"index":0,',
        b'"finish_reason":"stop","message":{"role":"assistant","content":"OK"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}',
    ], "application/json")
    response = await router.acompletion(model="glm-tee", messages=[{"role": "user", "content": "hi"}], num_retries=0)
    assert response.choices[0].message.content == "OK"
    (capture,) = captures
    assert capture.endpoint == "/v1/chat/completions" and capture.model == "z-ai/glm-5.3" and not capture.stream
    assert capture.request_sha256 == hashlib.sha256(upstream.bodies[0]).hexdigest()
    assert capture.response_sha256 == hashlib.sha256(b"".join(upstream.chunks)).hexdigest()
    assert capture.completed and capture.receipt_id == upstream.headers["x-receipt-id"]
    assert capture.connection_spki_sha256 == CERT_SPKI


async def test_router_stream_goes_through_the_receipt_transport(router_path, monkeypatch):
    router, captures = router_path
    events = [
        b'data: {"id":"s","object":"chat.completion.chunk","created":1,"model":"z-ai/glm-5.3","choices":[{"index":0,"delta":{"role":"assistant","content":"TEE"}}]}\n\n',
        b'data: {"id":"s","object":"chat.completion.chunk","created":1,"model":"z-ai/glm-5.3","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    upstream = install_upstream(monkeypatch, events, "text/event-stream")
    stream = await router.acompletion(model="glm-tee", messages=[{"role": "user", "content": "hi"}], stream=True, num_retries=0)
    contents = [chunk.choices[0].delta.content async for chunk in stream]
    assert "TEE" in contents
    (capture,) = captures
    assert capture.stream and capture.completed
    assert capture.response_sha256 == hashlib.sha256(b"".join(events)).hexdigest()
    assert capture.request_sha256 == hashlib.sha256(upstream.bodies[0]).hexdigest()


async def test_router_embeddings_go_through_the_receipt_transport(router_path, monkeypatch):
    router, captures = router_path
    upstream = install_upstream(monkeypatch, [
        b'{"object":"list","model":"sentence-transformers/all-minilm-l6-v2","data":[{"object":"embedding","index":0,"embedding":[0.5,0.25]}],',
        b'"usage":{"prompt_tokens":1,"total_tokens":1}}',
    ], "application/json")
    response = await router.aembedding(model="minilm-tee", input=["hi"], num_retries=0)
    assert response.data[0]["embedding"] == [0.5, 0.25]
    (capture,) = captures
    assert capture.endpoint == "/v1/embeddings" and capture.model == "sentence-transformers/all-minilm-l6-v2"
    assert capture.request_sha256 == hashlib.sha256(upstream.bodies[0]).hexdigest()
    assert capture.response_sha256 == hashlib.sha256(b"".join(upstream.chunks)).hexdigest()


def test_the_guard_builds_redpill_clients_on_the_receipt_transport_and_others_unchanged():
    import redpill_tee
    tags = {"model_info": {"tags": ["origin=redpill", "tee"]}}
    redpill = redpill_tee.build_public_upstream_client(is_async=True, api_base=redpill_tee.TEE_API_BASE,
                                                       api_key="k", litellm_params=tags)
    assert isinstance(redpill._client._transport, receipts.ReceiptCapturingTransport)
    sync = redpill_tee.build_public_upstream_client(is_async=False, api_base=redpill_tee.TEE_API_BASE,
                                                    api_key="k", litellm_params=tags)
    assert isinstance(sync._client._transport, receipts.UncoveredSyncTransport)
    chutes = redpill_tee.build_public_upstream_client(is_async=True, api_base=redpill_tee.CHUTES.api_base, api_key="k",
                                                      litellm_params={"model_info": {"tags": ["origin=chutes", "tee"]}},
                                                      model="x-TEE")
    assert type(chutes._client._transport) is httpx.AsyncHTTPTransport
    for built in (redpill, chutes):
        asyncio.run(built.close())
    sync.close()
    receipts.assert_installed(redpill_tee.build_public_upstream_client, tags)


def test_assert_installed_refuses_the_bypass_handler_in_enforce(monkeypatch):
    import redpill_tee
    tags = {"model_info": {"tags": ["origin=redpill", "tee"]}}
    monkeypatch.setenv(receipts.BYPASS_ENV, "1")
    receipts.assert_installed(redpill_tee.build_public_upstream_client, tags)  # observe: a warning only
    monkeypatch.setattr(receipts, "_MODE", "enforce")
    with pytest.raises(RuntimeError, match=receipts.BYPASS_ENV):
        receipts.assert_installed(redpill_tee.build_public_upstream_client, tags)


# --- the session record a receipt names -----------------------------------------------------------------------

def session_record(content: bytes = b"evidence", **changes: Any) -> tuple[str, bytes]:
    """A record in the served format, and its id."""
    record = {"api_version": "aci/1", "upstream_name": "phala-426", "verifier_id": "private-ai-verifier/phala-direct/v1",
              "evidence": {"digest": "sha256:" + hashlib.sha256(content).hexdigest(),
                           "data": "data:multipart/mixed;boundary=b;base64," + base64.b64encode(content).decode()},
              **changes}
    return receipts.sha256_hex(receipts.jcs(record)), json.dumps(record, indent=1).encode()


def sessions(answers: Any, clock: Any = lambda: 0.0) -> tuple[receipts.SessionRecords, list[str]]:
    fetched: list[str] = []

    async def fetch(session_id: str) -> tuple[int, bytes]:
        fetched.append(session_id)
        return await answers(session_id) if callable(answers) else answers
    return receipts.SessionRecords(fetch=fetch, clock=clock), fetched


def session_lines(caplog: Any) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("redpill session record:")]


def test_a_session_record_matches_the_id_the_receipt_signs():
    session_id, body = session_record()
    found = receipts.check_session(session_id, body)
    assert found == receipts.SessionCheck("session_record_matches", (
        f"session {session_id}, upstream phala-426, verifier private-ai-verifier/phala-direct/v1; its claims are "
        "the provider's, not checked"))
    named, body = session_record(upstream_name="two\nlines")
    assert "upstream unknown," in receipts.check_session(named, body).reason


def test_another_record_or_other_evidence_is_a_mismatch():
    session_id, _ = session_record()
    _, other = session_record(b"other")
    assert receipts.check_session(session_id, other).outcome == "session_record_mismatch"
    evidence = {"digest": "sha256:" + "0" * 64, "data": "data:application/json;base64,e30="}
    found = receipts.check_session(*session_record(evidence=evidence))
    assert found == receipts.SessionCheck("session_record_mismatch", "the record's evidence is not the one its digest names")


@pytest.mark.parametrize("changes", [
    {"api_version": "aci/2"}, {"evidence": None}, {"evidence": {"digest": "sha256:00"}},
    {"evidence": {"digest": "sha256:00", "data": "https://example.com/e"}},
    {"evidence": {"digest": "sha256:00", "data": "data:application/json;base64,*"}},
])
def test_a_record_this_gateway_does_not_know_is_unchecked(changes):
    assert receipts.check_session(*session_record(**changes)).outcome == "session_record_unchecked"


@pytest.mark.parametrize("body", [b"", b"not json", b'{"a":1,"a":2}', b'{"a":1.5}', b"[" * 100_000])
def test_a_body_that_is_no_record_is_unchecked(body):
    assert receipts.check_session("0" * 64, body).outcome == "session_record_unchecked"


async def test_a_verified_receipt_hands_its_session_over_and_its_outcome_does_not_wait(noted_sessions):
    named = next(event for event in json.loads(receipt_bytes(FIRST))["event_log"] if event["type"] == "upstream.verified")
    for request_sha256, noted in ((FIRST["request_sha256"], [named["session_id"]]), ("0" * 64, [])):
        noted_sessions.clear()
        capture = recorded_capture(FIRST)
        capture.request_sha256 = request_sha256
        await receipts.verify_capture(capture, "k", fixed_attestations(real_gateway(served_at(FIRST) - 1)),
                                      receipt_server(receipt_bytes(FIRST)), clock=lambda: served_at(FIRST) + 1)
        assert noted_sessions == noted  # only a receipt that verified names a session


async def test_a_matching_session_is_read_once(caplog):
    session_id, body = session_record()
    records, fetched = sessions((200, body))
    with caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        for _ in range(3):
            records.note(session_id)
            records.note(session_id)  # already running
            await receipts.drain()
    assert fetched == [session_id]
    assert len(session_lines(caplog)) == 1 and "outcome=session_record_matches" in session_lines(caplog)[0]


@pytest.mark.parametrize("answer", [(404, b"{}"), (200, session_record(b"other")[1])])
async def test_a_session_that_did_not_match_is_read_again_after_a_pause(answer, caplog):
    now = [0.0]
    records, fetched = sessions(answer, lambda: now[0])
    for offset in (0, receipts.SESSION_RETRY_AFTER - 1, receipts.SESSION_RETRY_AFTER):
        now[0] = float(offset)
        records.note("0" * 64)
        await receipts.drain()
    assert len(fetched) == 2
    assert all("session_record_matches" not in line for line in session_lines(caplog))


async def test_a_failing_session_fetch_is_recorded_without_its_text(caplog):
    async def fail(_: str) -> tuple[int, bytes]:
        raise httpx.ReadError("secret text")
    records, _ = sessions(fail)
    records.note("0" * 64)
    await receipts.drain()
    assert session_lines(caplog) == ["redpill session record: outcome=session_record_unchecked "
                                     "reason=session record check failed (ReadError) mode=observe"]


async def test_session_checks_are_bounded_at_once_and_per_minute():
    now, gate = [0.0], asyncio.Event()

    async def held(_: str) -> tuple[int, bytes]:
        await gate.wait()
        return 404, b""
    records, fetched = sessions(held, lambda: now[0])
    ids = [f"{index:064x}" for index in range(100)]
    for session_id in ids:
        records.note(session_id)
    await asyncio.sleep(0)
    assert fetched == ids[:receipts.SESSION_CONCURRENCY]  # the rest is dropped, not queued
    gate.set()
    await receipts.drain()
    for session_id in ids:
        records.note(session_id)
        await receipts.drain()
    assert len(fetched) == receipts.SESSION_CHECKS_PER_MINUTE
    now[0] = 60.0
    records.note(ids[-1])
    await receipts.drain()
    assert len(fetched) == receipts.SESSION_CHECKS_PER_MINUTE + 1


async def test_the_session_cache_has_a_size_cap(monkeypatch):
    monkeypatch.setattr(receipts, "MAX_SESSIONS", 3)
    records, _ = sessions((404, b""))
    for index in range(5):
        records.note(f"{index:064x}")
        await receipts.drain()
    assert list(records._retry_at) == [f"{index:064x}" for index in (2, 3, 4)]


async def test_no_session_check_starts_during_shutdown(monkeypatch):
    monkeypatch.setattr(receipts, "_stopping", True)
    records, fetched = sessions((404, b""))
    records.note("0" * 64)
    assert fetched == [] and not records._running


async def test_the_session_fetch_sends_no_key(monkeypatch):
    seen: list = []

    async def get(path: str, headers: dict | None = None) -> tuple[int, bytes]:
        seen.append((path, headers))
        return 404, b""
    monkeypatch.setattr(receipts, "_get", get)
    await receipts.fetch_session("0" * 64)
    assert seen == [("/v1/aci/sessions/" + "0" * 64, None)]
