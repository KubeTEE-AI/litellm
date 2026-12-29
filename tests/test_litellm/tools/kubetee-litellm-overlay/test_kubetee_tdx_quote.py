# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""TDX quote verification through the pinned library, on quotes two backends served through the gateway.

The fixtures are backend evidence as a client of the staging gateway received it on 2026-12-17, and the
Intel collateral for those platforms fetched the same day. Every verification runs at the capture time, so
the tests need no network and do not age with the collateral.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "backend_pin"
sys.path.insert(0, str(OVERLAY))

import kubetee_tdx_quote as tq  # noqa: E402

DAY = 86_400.0
# Quote-absolute offsets of the TD report fields (48-byte header, then the report body).
MR_TD_AT = 48 + 136
REPORT_DATA_AT = 48 + 520
SIGNATURE_AT = 48 + 584 + 4 + 10  # inside the ECDSA signature over the header and report body


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def quote_bytes(name: str) -> bytes:
    return base64.b64decode(fixture(name)["evidence"]["quote"])


COLLATERAL = json.dumps(fixture("collateral")["collateral"])


class Source:
    """A collateral source: serves the committed collateral, or fails while ``down``."""

    def __init__(self, document: str = COLLATERAL) -> None:
        self.document = document
        self.down = False
        self.calls = 0

    async def __call__(self, raw_quote: bytes) -> str:
        self.calls += 1
        if self.down:
            raise ConnectionError("collateral source unreachable")
        return self.document


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def cache(source: Source | None = None, at: float = 0.0) -> tuple[tq.CollateralCache, Source, Clock]:
    source = source or Source()
    clock = Clock(at)
    return tq.CollateralCache(fetch=source, clock=clock), source, clock


def flipped(raw: bytes, offset: int) -> bytes:
    return raw[:offset] + bytes([raw[offset] ^ 0x01]) + raw[offset + 1 :]


# ------------------------------------------------------------------------------------------------- the policy


def test_the_default_policy_is_up_to_date_only_with_no_grace():
    policy = tq.parse_policy(None)
    assert policy == tq.parse_policy("") == tq.parse_policy("  {} ") == tq.TcbPolicy()
    assert policy.describe() == {
        "allow_status": ["UpToDate"],
        "reject_advisories": [],
        "min_tcb_evaluation_data_number": 0,
        "platform_grace_period_s": 0,
        "qe_grace_period_s": 0,
        "allow_dynamic_platform": True,
        "allow_cached_keys": True,
        "allow_smt": True,
    }


def test_a_stated_policy_is_read_field_by_field():
    policy = tq.parse_policy(
        json.dumps(
            {
                "allow_status": ["UpToDate", "SWHardeningNeeded"],
                "reject_advisories": ["INTEL-SA-00837"],
                "min_tcb_evaluation_data_number": 20,
                "platform_grace_period_s": 3600,
                "allow_smt": False,
            }
        )
    )
    assert policy.allow_status == ("UpToDate", "SWHardeningNeeded")
    assert policy.reject_advisories == ("INTEL-SA-00837",)
    assert policy.min_tcb_evaluation_data_number == 20
    assert policy.platform_grace_period_s == 3600 and policy.qe_grace_period_s == 0
    assert policy.allow_smt is False and policy.allow_cached_keys is True


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        '"UpToDate"',
        '{"allow_statuses": ["UpToDate"]}',  # unknown key
        '{"allow_status": []}',
        '{"allow_status": "UpToDate"}',
        '{"allow_status": ["Revoked"]}',  # never allowed
        '{"allow_status": ["uptodate"]}',
        '{"allow_status": ["UpToDate", "UpToDate"]}',
        '{"allow_status": ["UpToDate"], "allow_status": ["OutOfDate"]}',  # set twice
        '{"reject_advisories": ["SA-00837"]}',
        '{"min_tcb_evaluation_data_number": -1}',
        '{"min_tcb_evaluation_data_number": true}',
        '{"platform_grace_period_s": 1.5}',
        '{"qe_grace_period_s": 99999999999}',
        '{"allow_smt": "yes"}',
        '{"allow_dynamic_platform": 1}',
    ],
)
def test_a_malformed_policy_is_refused(raw):
    with pytest.raises(ValueError):
        tq.parse_policy(raw)


def test_the_collateral_source_must_be_https(monkeypatch):
    monkeypatch.delenv(tq.COLLATERAL_URL_ENV, raising=False)
    assert tq.collateral_url() == "https://api.trustedservices.intel.com"
    monkeypatch.setenv(tq.COLLATERAL_URL_ENV, "https://pccs.internal.example:8081/")
    assert tq.collateral_url() == "https://pccs.internal.example:8081"
    for bad in ("http://pccs.internal.example", "pccs.internal.example", "https://a b"):
        monkeypatch.setenv(tq.COLLATERAL_URL_ENV, bad)
        with pytest.raises(ValueError):
            tq.collateral_url()


def test_the_installed_library_is_the_pinned_release():
    assert tq.assert_library() == tq.LIBRARY_VERSION == "0.7.1"
    requirements = (OVERLAY / "backend_pin" / "requirements.txt").read_text()
    assert f"dcap-qvl=={tq.LIBRARY_VERSION} \\" in requirements
    assert requirements.count("--hash=sha256:") == 4


def _dockerfile_instructions() -> list[str]:
    """The image's Dockerfile instructions, comments dropped and continuation lines joined."""
    joined: list[str] = []
    current = ""
    for line in (OVERLAY / "Dockerfile").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
            continue
        joined.append(current + stripped)
        current = ""
    return joined


def test_the_library_is_installed_in_the_one_hash_locked_step_and_leaves_no_cache():
    """The image stays reproducible: one install step, no uv cache in the layer, file modes set by COPY."""
    instructions = _dockerfile_instructions()
    runs = [line for line in instructions if line.startswith("RUN ") and "uv pip install" in line]
    assert len(runs) == 1, "one install step"
    assert runs[0].count("--mount=from=") == 1, "one pinned uv image for both installs"
    own = runs[0][runs[0].index("uv pip install --target /opt/kubetee-backend-pin") :].split("&& uv pip install", 1)[0]
    for part in (" --no-cache ", "--require-hashes", "--no-deps", "--requirement /tmp/backend-pin-requirements.txt",
                 "rm -f /tmp/backend-pin-requirements.txt"):
        assert part in own, part
    copies = [line for line in instructions if line.startswith("COPY ") and ("backend_pin/" in line or "kubetee_backend_pin.py" in line)]
    assert len(copies) == 3 and all(line.startswith("COPY --chmod=0644 ") for line in copies), copies


# ------------------------------------------------------------------------------------------ live quotes verify


@pytest.mark.parametrize("name", ["kimi-epoch", "deepseek-epoch", "kimi-fresh"])
async def test_a_served_quote_verifies_against_intel_collateral(name):
    doc = fixture(name)
    collateral, source, _ = cache(at=doc["verify_at"])
    verified = await tq.verify(quote_bytes(name), doc["verify_at"], tq.TcbPolicy(), collateral)

    assert verified.tcb_status == "UpToDate"
    assert verified.advisory_ids == ()
    assert verified.tcb_evaluation_data_number == 20
    assert verified.fmspc.upper() == "00A06D080000" and verified.pck_ca == "platform"
    assert int(verified.td_attributes[:2], 16) & tq.TD_ATTRIBUTE_DEBUG == 0
    assert verified.report_data == base64.b64decode(doc["evidence"]["report_data"])
    assert len(verified.mrconfigid) == 96 and len(verified.mrtd) == 96
    assert set(verified.registers()) == {"mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3", "mrconfigid"}
    assert source.calls == 1


async def test_what_the_two_platforms_report_is_what_the_default_policy_accepts():
    """The platform facts a policy is written against, as the live backends report them."""
    collateral, _, _ = cache(at=fixture("kimi-epoch")["verify_at"])
    kimi = await tq.verify(quote_bytes("kimi-epoch"), fixture("kimi-epoch")["verify_at"], None, collateral)
    deepseek = await tq.verify(quote_bytes("deepseek-epoch"), fixture("deepseek-epoch")["verify_at"], None, collateral)
    assert (kimi.dynamic_platform, kimi.cached_keys, kimi.smt_enabled) == ("True", "False", "True")
    assert (deepseek.dynamic_platform, deepseek.cached_keys, deepseek.smt_enabled) == ("True", "True", "True")
    assert kimi.mrconfigid != deepseek.mrconfigid


async def test_one_collateral_serves_both_platforms_and_each_quote_brings_its_own_pck_chain():
    """The cache keeps collateral per FMSPC and CA without a platform's PCK chain, so a second machine of the
    same processor family verifies with the cached collateral and with the chain inside its own quote."""
    at = fixture("kimi-epoch")["verify_at"]
    with_chain = json.dumps({**json.loads(COLLATERAL), "pck_certificate_chain": "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"})
    collateral, source, _ = cache(Source(with_chain), at=at)
    await tq.verify(quote_bytes("kimi-epoch"), at, None, collateral)
    await tq.verify(quote_bytes("deepseek-epoch"), at, None, collateral)
    assert source.calls == 1


# --------------------------------------------------------------------------------------------- tampered quotes


@pytest.mark.parametrize("offset", [REPORT_DATA_AT, REPORT_DATA_AT + 40, MR_TD_AT, 48 + 184, SIGNATURE_AT])
async def test_a_tampered_quote_is_refused(offset):
    doc = fixture("kimi-epoch")
    collateral, _, _ = cache(at=doc["verify_at"])
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(flipped(quote_bytes("kimi-epoch"), offset), doc["verify_at"], None, collateral)
    assert refused.value.outcome == "quote_invalid"


@pytest.mark.parametrize("raw", [b"", b"\x04\x00", quote_bytes("kimi-epoch")[:600], b"A" * 5243])
async def test_a_quote_that_does_not_parse_is_refused(raw):
    collateral, source, _ = cache(at=fixture("kimi-epoch")["verify_at"])
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(raw, fixture("kimi-epoch")["verify_at"], None, collateral)
    assert refused.value.outcome == "quote_invalid"
    assert source.calls == 0, "no collateral is fetched for a quote that does not parse"


async def test_a_tampered_pck_certificate_inside_the_quote_is_refused():
    doc = fixture("kimi-epoch")
    raw = quote_bytes("kimi-epoch")
    marker = raw.index(b"-----BEGIN CERTIFICATE-----")
    collateral, _, _ = cache(at=doc["verify_at"])
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(flipped(raw, marker + 200), doc["verify_at"], None, collateral)
    assert refused.value.outcome == "quote_invalid"


async def test_tampered_collateral_is_refused():
    doc = fixture("kimi-epoch")
    document = json.loads(COLLATERAL)
    document["tcb_info"] = document["tcb_info"].replace("UpToDate", "UpToDatf", 1)
    collateral, _, _ = cache(Source(json.dumps(document)), at=doc["verify_at"])
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral)
    assert refused.value.outcome == "quote_invalid"


# ------------------------------------------------------------------------------------------------ TCB policy


@pytest.mark.parametrize(
    ("policy", "name"),
    [
        (tq.TcbPolicy(allow_dynamic_platform=False), "kimi-epoch"),
        (tq.TcbPolicy(allow_smt=False), "kimi-epoch"),
        (tq.TcbPolicy(allow_cached_keys=False), "deepseek-epoch"),
        (tq.TcbPolicy(min_tcb_evaluation_data_number=21), "kimi-epoch"),
    ],
)
async def test_a_platform_outside_the_policy_is_refused(policy, name):
    doc = fixture(name)
    collateral, _, _ = cache(at=doc["verify_at"])
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(quote_bytes(name), doc["verify_at"], policy, collateral)
    assert refused.value.outcome == "tcb_policy"


async def test_the_policy_floor_at_the_reported_evaluation_number_passes():
    doc = fixture("kimi-epoch")
    collateral, _, _ = cache(at=doc["verify_at"])
    policy = tq.TcbPolicy(min_tcb_evaluation_data_number=20, allow_cached_keys=False)
    assert (await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], policy, collateral)).tcb_status == "UpToDate"


# ------------------------------------------------------------------------------------- collateral availability


async def test_collateral_past_its_validity_is_refused_and_fetched_again():
    doc = fixture("kimi-epoch")
    collateral, source, clock = cache(at=doc["verify_at"])
    await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral)
    late = doc["verify_at"] + 31 * DAY  # the TCB info of the fixture ends on 2027-01-16
    clock.now = doc["verify_at"] + 60  # the cached copy is still young by the cache's own clock
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(quote_bytes("kimi-epoch"), late, None, collateral)
    assert refused.value.outcome == "collateral_expired"
    assert not collateral._entries, "expired collateral is dropped"
    with pytest.raises(tq.QuoteRejected):
        await tq.verify(quote_bytes("kimi-epoch"), late, None, collateral)
    assert source.calls == 2, "expired collateral is dropped, so the next verification fetches it again"


async def test_an_outage_with_nothing_cached_is_its_own_outcome_and_is_not_retried_at_once():
    doc = fixture("kimi-epoch")
    collateral, source, clock = cache(at=doc["verify_at"])
    source.down = True
    for _ in range(3):
        with pytest.raises(tq.QuoteRejected) as refused:
            await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral)
        assert refused.value.outcome == "collateral_unavailable"
    assert source.calls == 1, "a failed fetch is not repeated inside the retry interval"

    clock.now += tq.COLLATERAL_RETRY_S + 1
    source.down = False
    assert (await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral)).tcb_status == "UpToDate"
    assert source.calls == 2


async def test_the_record_of_failed_fetches_is_bounded():
    """The cache key is what a quote names before it is verified: the record of failures cannot grow with it."""
    collateral, source, clock = cache(at=1_797_502_593.0)
    source.down = True
    for index in range(tq.COLLATERAL_MAX_ENTRIES * 4):
        with pytest.raises(tq.QuoteRejected):
            await collateral.get((f"{index:012x}", "platform"), b"quote")
    assert len(collateral._failed_at) == tq.COLLATERAL_MAX_ENTRIES
    assert len(collateral._entries) == 0 and len(collateral._inflight) == 0


@pytest.mark.parametrize(
    ("library_text", "outcome"),
    [
        ("Debug mode is enabled", "td_debug"),
        ("TD profiling is enabled", "td_debug"),
        ("TD migration is enabled", "td_attributes"),
        ("SEPT_VE_DISABLE is not enabled", "td_attributes"),
        ("SERVTD_EXT is enabled", "td_attributes"),
        ("Reserved bits in TD attributes are set", "td_attributes"),
        ("Invalid MR service TD", "td_attributes"),
        ("Failed to parse TD attributes", "td_attributes"),
        ("Failed to verify quote signature", "quote_invalid"),
    ],
)
def test_a_td_attribute_the_library_refuses_has_its_own_outcome(library_text, outcome):
    """The library refuses a debug TD itself, with fixed text (dcap-qvl 0.7.1, ``validate_attrs``), after the
    signature checks: that refusal is reported as what it is, not as an invalid quote."""
    assert tq._rejection(ValueError(library_text)).outcome == outcome


@pytest.mark.parametrize(
    "library_text",
    [
        "TCB status OutOfDate is not acceptable by policy",
        "TCB status is invalid: Revoked",
        "Platform TCB too old: tcb_date_tag 1755043200 + grace 31622400 < now 1798160400",
        "QE TCB too old: tcb_date_tag 1755043200 + grace 0 < now 1798160400",
        "No matching TCB level found",
        "TDX module TCB level check",
        "Failed to evaluate the current TDX TCB (TEE_TCB_SVN2)",
        "QE ISVSVN 3 is below minimum required 4 from QE Identity",
        "Advisory ID INTEL-SA-00001 is rejected by policy",
        "TCB eval data number 20 is below minimum 21",
        "SMT (hyperthreading) is not allowed by policy",
    ],
)
def test_every_tcb_refusal_of_the_library_is_a_policy_outcome(library_text):
    """The texts of dcap-qvl 0.7.1 (policy/simple.rs, verify.rs), with the prefix its Python binding adds. An
    out-of-date platform, or one past its grace period, is a genuine quote and never ``quote_invalid``."""
    refused = tq._rejection(ValueError(f"Verification failed: {library_text}"))
    assert refused.outcome == "tcb_policy" and refused.reason == tq._REASON_RE.sub("?", library_text)


@pytest.mark.parametrize(
    ("library_text", "outcome"),
    [
        ("TCBInfo expired", "collateral_expired"),
        ("QE Identity issue date is in the future", "collateral_expired"),
        ("Signature is invalid for tcb_info in quote_collateral", "quote_invalid"),
        ("TDX module identity check", "quote_invalid"),  # the module's signer or attributes, not its TCB level
        ("Failed to parse TCB Info leaf certificate", "quote_invalid"),
        ("QE report hash mismatch", "quote_invalid"),
    ],
)
def test_texts_that_name_the_tcb_but_are_no_policy_refusal_keep_their_outcome(library_text, outcome):
    assert tq._rejection(ValueError(f"Verification failed: {library_text}")).outcome == outcome


async def test_a_debug_td_the_library_refuses_is_reported_as_one(monkeypatch):
    doc = fixture("kimi-epoch")
    collateral, _, _ = cache(at=doc["verify_at"])
    real = tq.library()

    class Verifier:
        def verify_with_policy(self, *args):
            raise ValueError("Debug mode is enabled")

    class Library:
        QuoteVerifier = Verifier

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(tq, "library", lambda: Library())
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral)
    assert refused.value.outcome == "td_debug"


async def test_a_quote_with_the_debug_bit_flipped_fails_its_signature_first():
    """The attribute cannot be set on a served quote without breaking it: the outcome is an invalid quote."""
    doc = fixture("kimi-epoch")
    collateral, _, _ = cache(at=doc["verify_at"])
    raw = quote_bytes("kimi-epoch")
    assert raw[48 + 120] & tq.TD_ATTRIBUTE_DEBUG == 0
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(flipped(raw, 48 + 120), doc["verify_at"], None, collateral)
    assert refused.value.outcome == "quote_invalid"


async def test_an_outage_with_cached_collateral_keeps_verifying_until_the_bound():
    doc = fixture("kimi-epoch")
    at = doc["verify_at"]
    collateral, source, clock = cache(at=at)
    await tq.verify(quote_bytes("kimi-epoch"), at, None, collateral)
    source.down = True

    # Past the refresh interval: the cached collateral answers at once and a refresh runs behind it.
    clock.now = at + tq.COLLATERAL_REFRESH_S + 1
    verified = await tq.verify(quote_bytes("kimi-epoch"), at, None, collateral)
    assert verified.tcb_status == "UpToDate" and verified.collateral_age_s > tq.COLLATERAL_REFRESH_S
    await asyncio.sleep(0.05)
    assert source.calls == 2 and collateral.failures == 1

    # Still inside the bound, days later: verification goes on with the cached collateral.
    clock.now = at + 6 * DAY
    assert (await tq.verify(quote_bytes("kimi-epoch"), at, None, collateral)).tcb_status == "UpToDate"

    # Past the bound the cached collateral is no longer used: the outage becomes visible.
    clock.now = at + tq.COLLATERAL_MAX_AGE_S + 1
    await asyncio.sleep(0.05)
    with pytest.raises(tq.QuoteRejected) as refused:
        await tq.verify(quote_bytes("kimi-epoch"), at, None, collateral)
    assert refused.value.outcome == "collateral_unavailable"


async def test_a_slow_collateral_source_is_cut_off(monkeypatch):
    doc = fixture("kimi-epoch")

    async def never(raw_quote: bytes) -> str:
        await asyncio.sleep(3600)
        return COLLATERAL

    monkeypatch.setattr(tq, "COLLATERAL_FETCH_TIMEOUT_S", 0.05)
    collateral = tq.CollateralCache(fetch=never, clock=Clock(doc["verify_at"]))
    with pytest.raises(tq.QuoteRejected) as refused:
        await asyncio.wait_for(tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral), 2)
    assert refused.value.outcome == "collateral_unavailable"


async def test_concurrent_verifications_share_one_collateral_fetch():
    doc = fixture("kimi-epoch")
    collateral, source, _ = cache(at=doc["verify_at"])
    results = await asyncio.gather(
        *(tq.verify(quote_bytes("kimi-epoch"), doc["verify_at"], None, collateral) for _ in range(8))
    )
    assert {r.tcb_status for r in results} == {"UpToDate"}
    assert source.calls == 1


def test_a_reason_is_one_bounded_printable_line():
    reason = tq._reason(ValueError("Verification failed: bad\nthing\x00 " + "x" * 400))
    assert "\n" not in reason and "\x00" not in reason and len(reason) <= 160
    assert reason.startswith("bad?thing")
