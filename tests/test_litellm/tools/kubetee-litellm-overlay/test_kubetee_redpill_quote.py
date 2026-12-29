# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The TDX quote check of RedPill's gateway attestation (kubetee_redpill_receipts.check_quote), with the pinned
library on the real quote RedPill's gateway served on 2026-12-17 and Intel's collateral for its platform.

Every verification runs at a fixed time inside the collateral's validity: no network, and nothing ages.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_tdx_quote as tq  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures/redpill_aci"
META = json.loads((FIXTURES / "exchanges.json").read_text())
NONCE = META["nonce"]
ATTESTATION = (FIXTURES / "attestation.json").read_bytes()
COLLATERAL = json.dumps(json.loads((FIXTURES / "collateral.json").read_text())["collateral"])
AT = 1_798_160_400.0  # 2026-12-25T01:00:00Z, inside the collateral's validity
FIRST = META["exchanges"][0]
RECEIPT = (FIXTURES / "receipts" / FIRST["receipt"]).read_bytes()
SERVED_AT = json.loads(RECEIPT)["served_at"]
MR_TD_AT = 48 + 136  # inside the TD report body, away from REPORTDATA


class Source:
    """A collateral source: serves the committed collateral, or fails while ``down``."""

    def __init__(self) -> None:
        self.down = False
        self.calls = 0

    async def __call__(self, raw_quote: bytes) -> str:
        self.calls += 1
        if self.down:
            raise ConnectionError("collateral source unreachable")
        return COLLATERAL


def collateral(source: Source | None = None, clock=lambda: AT) -> tq.CollateralCache:
    return tq.CollateralCache(fetch=source or Source(), clock=clock)


def parsed(body: bytes = ATTESTATION, at: float = AT) -> receipts.GatewayAttestation:
    return receipts.verify_attestation(body, NONCE, at)


def forged(offset: int = MR_TD_AT) -> bytes:
    """The real document with one bit of its quote changed outside REPORTDATA: the byte checks still pass."""
    document = json.loads(ATTESTATION)
    quote = bytearray.fromhex(document["attestation"]["evidence"]["quote"])
    quote[offset] ^= 1
    document["attestation"]["evidence"]["quote"] = quote.hex()
    return json.dumps(document).encode()


async def check(gateway: receipts.GatewayAttestation, cache: tq.CollateralCache | None = None) -> receipts.QuoteCheck:
    return await receipts.check_quote(gateway.raw_quote, gateway.report_data, AT, cache or collateral())


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    monkeypatch.delenv(receipts.TCB_POLICY_ENV, raising=False)
    monkeypatch.delenv(tq.COLLATERAL_URL_ENV, raising=False)


# --- the quote cases ----------------------------------------------------------------------------------------

async def test_the_real_quote_verifies_under_the_default_policy():
    result = await check(parsed())
    assert result.outcome == receipts.QUOTE_VERIFIED == "quote_verified_workload_unchecked"
    assert result.reason == "TCB UpToDate, evaluation 20, 0 advisories; workload identity not checked"


@pytest.mark.parametrize("offset", [MR_TD_AT, 48 + 472, 48 + 120, 48 + 584 + 4 + 10],
                         ids=["mrtd", "rtmr3", "debug-attribute", "signature"])
async def test_a_changed_quote_that_passes_the_byte_checks_is_invalid(offset):
    result = await check(parsed(forged(offset)))
    assert result.outcome == receipts.QUOTE_INVALID
    assert result.reason.startswith("quote_invalid: ")


async def test_a_quote_shell_that_only_carries_the_binding_is_invalid():
    """What the module accepted before: any bytes shaped like a TDX v4 quote with the right REPORTDATA."""
    document = json.loads(ATTESTATION)
    shell = bytearray(1000)
    shell[0:2], shell[4:8] = (4).to_bytes(2, "little"), (0x81).to_bytes(4, "little")
    shell[receipts.TDX_V4_REPORT_DATA] = parsed().report_data
    document["attestation"]["evidence"]["quote"] = shell.hex()
    assert (await check(parsed(json.dumps(document).encode()))).outcome == receipts.QUOTE_INVALID


async def test_reportdata_is_compared_as_the_verified_quote_states_it():
    result = await receipts.check_quote(parsed().raw_quote, bytes(64), AT, collateral())
    assert result.outcome == receipts.QUOTE_INVALID and "REPORTDATA of the verified quote" in result.reason


async def test_a_platform_outside_the_policy_is_its_own_outcome(monkeypatch):
    monkeypatch.setenv(receipts.TCB_POLICY_ENV, '{"min_tcb_evaluation_data_number": 21}')
    result = await check(parsed())
    assert result.outcome == receipts.QUOTE_TCB_REFUSED and result.reason.startswith("tcb_policy: ")


@pytest.mark.parametrize("text", [
    "TCB status OutOfDate is not acceptable by policy",
    "Platform TCB too old: tcb_date_tag 1755043200 + grace 31622400 < now 1798160400",
    "QE TCB too old: tcb_date_tag 1755043200 + grace 0 < now 1798160400",
    "No matching TCB level found",
])
async def test_an_out_of_date_platform_is_a_policy_refusal_not_an_invalid_quote(monkeypatch, text):
    """No recorded collateral rates this platform OutOfDate, so the library's own texts stand in for its verdict."""
    async def refuse(*_: Any) -> Any:
        raise tq._rejection(ValueError(f"Verification failed: {text}"))
    monkeypatch.setattr(tq, "verify", refuse)
    result = await check(parsed())
    assert result.outcome == receipts.QUOTE_TCB_REFUSED and result.reason.startswith("tcb_policy: ")


async def test_an_unreachable_collateral_source_leaves_the_quote_unchecked():
    source = Source()
    source.down = True
    result = await check(parsed(), collateral(source))
    assert result.outcome == receipts.QUOTE_UNCHECKED and result.reason.startswith("collateral_unavailable: ")


async def test_expired_collateral_leaves_the_quote_unchecked():
    late = AT + 31 * 86_400
    gateway = parsed()
    result = await receipts.check_quote(gateway.raw_quote, gateway.report_data, late, collateral(clock=lambda: late))
    assert result.outcome == receipts.QUOTE_UNCHECKED and result.reason.startswith("collateral_expired: ")


async def test_a_missing_or_broken_library_leaves_the_quote_unchecked(monkeypatch):
    def missing() -> Any:
        raise ImportError("dcap_qvl")
    monkeypatch.setattr(tq, "library", missing)
    assert await check(parsed()) == receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "the TDX quote library is not installed")

    def broken() -> Any:
        raise OSError("SECRET-PATH")
    monkeypatch.setattr(tq, "library", broken)
    result = await check(parsed())
    assert result.outcome == receipts.QUOTE_UNCHECKED and "SECRET-PATH" not in result.reason


@pytest.mark.parametrize(("shared", "expected"), [
    ("quote_invalid", receipts.QUOTE_INVALID), ("td_debug", receipts.QUOTE_INVALID),
    ("td_attributes", receipts.QUOTE_INVALID), ("tcb_policy", receipts.QUOTE_TCB_REFUSED),
    ("collateral_unavailable", receipts.QUOTE_UNCHECKED), ("collateral_expired", receipts.QUOTE_UNCHECKED),
    ("an outcome added later", receipts.QUOTE_INVALID),
])
async def test_every_refusal_of_the_shared_module_has_a_case_here(monkeypatch, shared, expected):
    async def refuse(*_: Any) -> Any:
        raise tq.QuoteRejected(shared, "text")
    monkeypatch.setattr(tq, "verify", refuse)
    assert await check(parsed()) == receipts.QuoteCheck(expected, f"{shared}: text")


async def test_redpill_collateral_is_kept_apart_from_the_backends_cache(monkeypatch):
    monkeypatch.setattr(receipts, "_collateral", None)
    own = receipts._own_collateral(tq)
    assert isinstance(own, tq.CollateralCache) and own is not tq.COLLATERAL and receipts._own_collateral(tq) is own


async def test_the_librarys_work_is_too_short_to_need_another_process():
    """The library holds the GIL while it verifies, so its time is time the event loop waits."""
    gateway, cache = parsed(), collateral()
    await check(gateway, cache)  # the first run imports the library and loads the collateral
    seconds = []
    for _ in range(15):
        start = time.perf_counter()
        assert (await check(gateway, cache)).outcome == receipts.QUOTE_VERIFIED
        seconds.append(time.perf_counter() - start)
    assert statistics.median(seconds) < 0.025, seconds


# --- the attestation cache and a request's outcome ------------------------------------------------------------

def attestation_cache(body: bytes, source: Source | None = None, clock=lambda: float(SERVED_AT - 1)) -> receipts.AttestationCache:
    """A cache whose fetch serves ``body`` for any nonce, and that verifies quotes for real, at ``AT``."""
    material = collateral(source)

    async def serve(_: str) -> bytes:
        return body

    async def verify(raw_quote: bytes, expected: bytes, _now: float) -> receipts.QuoteCheck:
        return await receipts.check_quote(raw_quote, expected, AT, material)

    return receipts.AttestationCache(fetch=serve, clock=clock, quote_check=verify)


@pytest.fixture(autouse=True)
def no_session_check(monkeypatch):
    monkeypatch.setattr(receipts.SESSIONS, "note", lambda session_id: None)


@pytest.fixture(autouse=True)
def recorded_nonce(monkeypatch):
    monkeypatch.setattr(receipts.secrets, "token_hex", lambda size: NONCE)


class Exchange(receipts.Capture):
    """The recorded exchange; its response bytes are not in the fixtures, their hash is."""

    @property
    def response_sha256(self) -> str:
        return FIRST["response_sha256"]


def exchange(**overrides: Any) -> receipts.Capture:
    return Exchange(**{**dict(endpoint=FIRST["endpoint"], model=FIRST["model"], stream=FIRST["stream"],
                              request_sha256=FIRST["request_sha256"], sent_at=SERVED_AT - 2.0, status=200,
                              receipt_id=FIRST["receipt_id"], connection_spki_sha256=META["tls_spki_sha256"],
                              completed=True), **overrides})


async def receipt(_id: str, _key: str) -> bytes:
    return RECEIPT


async def outcome(cache: receipts.AttestationCache, **overrides: Any) -> str:
    return (await receipts.verify_capture(exchange(**overrides), "k", cache, receipt, clock=lambda: SERVED_AT + 1.0))[0]


CONSISTENT = receipts.EvidenceCheck(receipts.EVIDENCE_CONSISTENT, "app 00")
SIGNED = receipts.ReleaseCheck(receipts.RELEASE_MATCHES, "signed release gateway-stable-2026-12-24")


@pytest.fixture
def consistent_evidence(monkeypatch):
    """The two checks after the quote have their own files: test_kubetee_redpill_evidence.py and _release.py."""
    async def consistent(*_: Any) -> receipts.EvidenceCheck:
        return CONSISTENT

    async def signed(*_: Any) -> receipts.ReleaseCheck:
        return SIGNED
    monkeypatch.setattr(receipts, "check_release", signed)
    monkeypatch.setattr(receipts, "check_evidence", consistent)


async def test_the_recorded_gateway_does_not_pass_because_it_served_no_image_measurement(caplog):
    """The whole path on real bytes. dstack 0.5.15 did not serve what the OS image check needs; 0.6.7 does."""
    with caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        assert await outcome(attestation_cache(ATTESTATION)) == "evidence_unchecked"
    assert ("redpill gateway evidence: outcome=evidence_unchecked reason=the evidence carries no measurement of its OS "
            "image mode=observe") in [r.getMessage() for r in caplog.records]


async def test_a_contradiction_in_the_evidence_names_the_request():
    """The verified registers reach the evidence check: a changed compose file no longer fits them."""
    document = json.loads(ATTESTATION)
    document["attestation"]["evidence"]["app_compose"] += " "
    assert await outcome(attestation_cache(json.dumps(document).encode())) == "evidence_contradictory"


async def test_the_quote_cases_of_a_request_whose_receipt_passes(consistent_evidence):
    down = Source()
    down.down = True
    assert await outcome(attestation_cache(ATTESTATION)) == (
        "receipt_and_quote_verified_workload_matches_signed_release")
    assert await outcome(attestation_cache(forged())) == "quote_invalid"
    assert await outcome(attestation_cache(ATTESTATION, down)) == "quote_unchecked"


def test_the_pass_of_earlier_images_is_not_reused_for_anything():
    """Two images run side by side during a rolling update: one label must not mean a pass and a failure."""
    assert "receipt_verified_quote_unverified" not in receipts.OUTCOMES
    assert set(receipts._REQUEST_OUTCOMES.values()) <= set(receipts.OUTCOMES)


async def test_a_platform_the_policy_refuses_names_the_request_too(monkeypatch):
    monkeypatch.setenv(receipts.TCB_POLICY_ENV, '{"min_tcb_evaluation_data_number": 21}')
    assert await outcome(attestation_cache(ATTESTATION)) == "quote_tcb_refused"


async def test_a_receipt_failure_is_reported_whatever_the_quote_says():
    for body in (ATTESTATION, forged()):
        assert await outcome(attestation_cache(body), request_sha256="0" * 64) == "request_hash_mismatch"


async def test_one_attestation_is_checked_once_and_leaves_one_log_line_per_check(caplog, consistent_evidence):
    source = Source()
    cache = attestation_cache(ATTESTATION, source)
    with caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        for _ in range(3):
            assert await outcome(cache) == receipts.PASSED
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("redpill gateway quote:")]
    assert lines == ["redpill gateway quote: outcome=quote_verified_workload_unchecked reason=TCB UpToDate, "
                     "evaluation 20, 0 advisories; workload identity not checked mode=observe"]
    assert [r.getMessage() for r in caplog.records if "gateway evidence:" in r.getMessage()] == [
        "redpill gateway evidence: outcome=evidence_consistent reason=app 00 mode=observe"]
    assert [r.getMessage() for r in caplog.records if "gateway release:" in r.getMessage()] == [
        "redpill gateway release: outcome=workload_matches_signed_release reason=signed release "
        "gateway-stable-2026-12-24 mode=observe"]
    assert source.calls == 1


async def test_an_unverified_quote_is_tried_again_after_a_minute_a_verified_one_after_the_ttl(consistent_evidence):
    now = [float(SERVED_AT)]
    results = iter([receipts.QUOTE_UNCHECKED, receipts.QUOTE_INVALID, receipts.QUOTE_VERIFIED, receipts.QUOTE_VERIFIED])
    fetched: list[float] = []

    async def serve(_: str) -> bytes:
        fetched.append(now[0] - SERVED_AT)
        return ATTESTATION

    async def verify(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(next(results), "text")

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    for offset in (0, 59, 60, 119, 120, 419, 420):
        now[0] = SERVED_AT + offset
        await cache.get()
    assert fetched == [0, 60, 120, 420]


async def test_each_retry_in_a_collateral_outage_asks_the_collateral_source_again():
    """The collateral cache does not repeat a failed fetch for COLLATERAL_RETRY_S. An attestation is replaced only
    after that pause, whatever the two fetches take, or every other attestation would meet a source not asked."""
    now = [float(SERVED_AT)]
    attestations: list[float] = []
    collaterals: list[float] = []

    async def serve(_: str) -> bytes:
        attestations.append(now[0] - SERVED_AT)
        now[0] += 0.5
        return ATTESTATION

    async def unreachable(_: bytes) -> str:
        now[0] += 3
        collaterals.append(now[0] - SERVED_AT)
        raise ConnectionError("collateral source unreachable")

    material = tq.CollateralCache(fetch=unreachable, clock=lambda: now[0])

    async def verify(raw_quote: bytes, *_: Any) -> receipts.QuoteCheck:
        with pytest.raises(tq.QuoteRejected):
            await material.get(("fmspc", "platform"), raw_quote)
        return receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "text")

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    while now[0] < SERVED_AT + 600:
        await cache.get()
        now[0] += 1
    assert len(collaterals) == len(attestations) >= 9
    assert all(60 <= later - earlier < 66 for earlier, later in zip(attestations, attestations[1:]))


async def test_an_earlier_keyset_with_an_unverified_quote_is_attested_again_too(consistent_evidence):
    """Two replicas with a keyset each: the one that is not current must not keep an unchecked quote until its
    ``valid_until``. When RedPill no longer answers with it, the attempts stay a minute apart."""
    now = [float(SERVED_AT)]
    first = parsed(at=SERVED_AT)
    earlier = dataclasses.replace(first, quote=receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "text"),
                                  checked_at=float(SERVED_AT))
    current = dataclasses.replace(first, keyset_digest="sha256:" + "1" * 64, evidence=CONSISTENT, release=SIGNED,
                                  quote=receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text"))
    answers = {"rotated": True}
    fetched: list[float] = []

    async def serve(_: str) -> bytes:
        fetched.append(now[0] - SERVED_AT)
        if answers["rotated"]:
            raise receipts.Rejected("attestation_failed", "text")
        return ATTESTATION

    async def verify(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text")

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    cache._value = current
    cache._attested = {earlier.keyset_digest: earlier, current.keyset_digest: current}
    for offset in (1, 59):
        now[0] = SERVED_AT + offset
        assert await cache.for_keyset(earlier.keyset_digest) is earlier
    assert fetched == []
    now[0] = SERVED_AT + 60
    assert await cache.for_keyset(earlier.keyset_digest) is earlier
    await receipts.drain()
    assert await cache.for_keyset(earlier.keyset_digest) is earlier  # the attempt failed: the kept one still answers
    assert await cache.get() is current  # and so does the current one
    answers["rotated"] = False
    now[0] = SERVED_AT + 100
    assert await cache.for_keyset(earlier.keyset_digest) is earlier  # judged on what is known; the retry is behind it
    await receipts.drain()
    assert (await cache.for_keyset(earlier.keyset_digest)).check is SIGNED
    assert fetched == [60, 100]


async def test_a_keyset_redpill_rotated_away_from_costs_one_attempt_a_minute(consistent_evidence):
    now = [float(SERVED_AT)]
    gone = dataclasses.replace(parsed(at=SERVED_AT), keyset_digest="sha256:" + "2" * 64,
                               quote=receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "text"), checked_at=float(SERVED_AT))
    fetched: list[float] = []

    async def serve(_: str) -> bytes:
        fetched.append(now[0] - SERVED_AT)
        return ATTESTATION

    async def verify(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text")

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    cache._attested = {gone.keyset_digest: gone}
    for offset in range(0, 299, 5):
        now[0] = SERVED_AT + offset
        assert await cache.for_keyset(gone.keyset_digest) is gone
        await receipts.drain()
    assert fetched == [0, 60, 120, 180, 240]


async def test_no_request_waits_for_the_retry_of_an_earlier_keyset(consistent_evidence):
    """In enforce a request waits for its keyset. A slow attestation for an earlier keyset must hold up neither the
    request that starts it nor one on the current keyset."""
    now = float(SERVED_AT)
    first = parsed(at=SERVED_AT)
    earlier = dataclasses.replace(first, quote=receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "text"))
    current = dataclasses.replace(first, keyset_digest="sha256:" + "1" * 64, evidence=CONSISTENT, release=SIGNED,
                                  quote=receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text"))
    release, fetches = asyncio.Event(), []

    async def slow(_: str) -> bytes:
        fetches.append(1)
        await release.wait()
        return ATTESTATION

    async def verify(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text")

    cache = receipts.AttestationCache(fetch=slow, clock=lambda: now + 60, quote_check=verify)
    cache._value = current
    cache._attested = {earlier.keyset_digest: earlier, current.keyset_digest: current}
    for _ in range(3):
        assert await asyncio.wait_for(cache.for_keyset(earlier.keyset_digest), 1) is earlier
        assert await asyncio.wait_for(cache.for_keyset(current.keyset_digest), 1) is current
        await asyncio.sleep(0)
    assert fetches == [1]
    release.set()
    await receipts.drain()
    assert (await cache.for_keyset(earlier.keyset_digest)).check is SIGNED


async def test_two_unverified_keysets_in_an_outage_never_retry_inside_the_collateral_pause():
    """Two replicas with a keyset each, both unchecked: whichever is retried, the pause counts from the end of the last
    check, so each attestation asks the collateral source again."""
    now = [float(SERVED_AT)]
    first = parsed(at=SERVED_AT)
    unchecked = receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "text")
    keysets = [dataclasses.replace(first, keyset_digest="sha256:" + digit * 64, quote=unchecked) for digit in "12"]
    attestations: list[float] = []
    collaterals: list[float] = []

    async def serve(_: str) -> bytes:
        attestations.append(now[0] - SERVED_AT)
        now[0] += 0.5
        return ATTESTATION

    async def unreachable(_: bytes) -> str:
        now[0] += 3
        collaterals.append(now[0] - SERVED_AT)
        raise ConnectionError("collateral source unreachable")

    material = tq.CollateralCache(fetch=unreachable, clock=lambda: now[0])

    async def verify(raw_quote: bytes, *_: Any) -> receipts.QuoteCheck:
        with pytest.raises(tq.QuoteRejected):
            await material.get(("fmspc", "platform"), raw_quote)
        return unchecked

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    cache._value = keysets[0]
    cache._attested = {kept.keyset_digest: kept for kept in keysets}
    while now[0] < SERVED_AT + 290:
        for kept in keysets:
            await cache.for_keyset(kept.keyset_digest)
            await receipts.drain()
        now[0] += 1
    assert len(collaterals) == len(attestations) >= 4


async def test_evidence_that_does_not_pass_is_tried_again_after_a_minute():
    now, fetched = [float(SERVED_AT)], []

    async def serve(_: str) -> bytes:
        fetched.append(now[0] - SERVED_AT)
        return ATTESTATION

    async def verify(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text")

    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now[0], quote_check=verify)
    for offset in (0, 59, 60):
        now[0] = SERVED_AT + offset
        assert (await cache.get()).check is receipts.EVIDENCE_NOT_YET_CHECKED  # no registers: nothing to check against
    assert fetched == [0, 60]
    assert cache._value is not None and cache._value.document is None  # not kept after its check


# --- enforce ------------------------------------------------------------------------------------------------

class Body:
    """A recorded stream with a content event and the events enforce holds back."""

    EVENTS = [b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n', b'data: {"usage":{"total_tokens":3}}\n\n', b"data: [DONE]\n\n"]

    async def __aiter__(self):
        for event in self.EVENTS:
            yield event

    async def aclose(self) -> None:
        pass


@pytest.mark.parametrize(("quote", "evidence"), [
    (receipts.QUOTE_VERIFIED, receipts.EVIDENCE_CONSISTENT), (receipts.QUOTE_VERIFIED, receipts.EVIDENCE_CONTRADICTORY),
    (receipts.QUOTE_VERIFIED, receipts.EVIDENCE_UNCHECKED), (receipts.QUOTE_UNCHECKED, receipts.EVIDENCE_CONSISTENT),
    (receipts.QUOTE_INVALID, receipts.EVIDENCE_CONSISTENT), (receipts.QUOTE_TCB_REFUSED, receipts.EVIDENCE_CONSISTENT)])
async def test_enforce_lets_only_a_verified_quote_with_consistent_evidence_through(quote, evidence):
    """What could not be checked refuses like what failed: a collateral outage fails closed."""
    gateway = dataclasses.replace(parsed(at=SERVED_AT - 1), quote=receipts.QuoteCheck(quote, "text"),
                                  evidence=receipts.EvidenceCheck(evidence, "text"), release=SIGNED)
    cache = attestation_cache(ATTESTATION)
    cache._value = gateway
    stream = receipts.EnforcedStream(Body(), exchange(), lambda capture: receipts.verify_capture(  # type: ignore[arg-type]
        capture, "k", cache, receipt, clock=lambda: SERVED_AT + 1.0))
    passed: list[bytes] = []
    if (quote, evidence) == (receipts.QUOTE_VERIFIED, receipts.EVIDENCE_CONSISTENT):
        async for event in stream:
            passed.append(event)
        assert passed == Body.EVENTS
        return
    with pytest.raises(receipts.ReceiptVerificationFailed):
        async for event in stream:
            passed.append(event)
    assert passed == Body.EVENTS[:1]


# --- settings -----------------------------------------------------------------------------------------------

def test_the_policy_setting_is_checked_at_start_and_named_in_the_refusal(monkeypatch):
    monkeypatch.delenv(receipts.REMOVED_ENV, raising=False)
    monkeypatch.setenv(receipts.MODE_ENV, "observe")
    assert receipts.tcb_policy() == tq.TcbPolicy()
    monkeypatch.setenv(receipts.TCB_POLICY_ENV, '{"allow_status": ["UpToDate", "OutOfDate"], "platform_grace_period_s": 86400}')
    assert receipts.tcb_policy().allow_status == ("UpToDate", "OutOfDate")
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=observe"
    for bad in ('{"allow_status": ["Revoked"]}', "{", '{"nope": 1}'):
        monkeypatch.setenv(receipts.TCB_POLICY_ENV, bad)
        with pytest.raises(ValueError, match=receipts.TCB_POLICY_ENV):
            receipts.assert_from_env()
    monkeypatch.setenv(receipts.MODE_ENV, "off")
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=off"  # nothing reads the policy


def test_enforce_does_not_start_without_the_pinned_library(monkeypatch):
    monkeypatch.delenv(receipts.REMOVED_ENV, raising=False)
    monkeypatch.setenv(receipts.MODE_ENV, "enforce")
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=enforce"

    def missing() -> Any:
        raise ImportError("dcap_qvl")
    monkeypatch.setattr(tq, "library", missing)
    with pytest.raises(ImportError):
        receipts.assert_from_env()
    monkeypatch.setenv(receipts.MODE_ENV, "observe")
    assert receipts.assert_from_env() == "KUBETEE_REDPILL_RECEIPTS=observe"  # recorded as unchecked instead


def test_the_collateral_fixture_is_for_the_platform_of_the_quote():
    assert json.loads(json.loads(COLLATERAL)["tcb_info"])["fmspc"] == "20A06F000000"
    assert hashlib.sha256(parsed().raw_quote).hexdigest() == hashlib.sha256(
        bytes.fromhex(json.loads(ATTESTATION)["attestation"]["evidence"]["quote"])).hexdigest()
