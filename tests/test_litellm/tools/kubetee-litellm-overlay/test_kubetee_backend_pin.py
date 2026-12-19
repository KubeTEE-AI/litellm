# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Backend evidence verification and the connection key check (kubetee_backend_pin).

Evidence cases run on documents two backends served through the staging gateway on 2026-12-17, verified at
their capture time against the Intel collateral of that day. Connection cases run against local TLS servers
with a throwaway CA. Nothing here reaches a network.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Final
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backend_pin_support as support  # noqa: E402
import kubetee_attestation as att  # noqa: E402
import kubetee_backend_pin as pin  # noqa: E402
import kubetee_tdx_quote as tq  # noqa: E402

KIMI = support.host_of("kimi-epoch")
DEEPSEEK = support.host_of("deepseek-epoch")
KIMI_AT = support.fixture("kimi-epoch")["verify_at"]
KIMI_KEY = support.fixture("kimi-epoch")["evidence"]["keyset"]["tls_public_keys"][0]["spki_sha256"]
REGISTRY = support.registry("kimi-epoch", "deepseek-epoch")
NONCE = support.fixture("kimi-fresh")["nonce"]
UNIT_HOST = "unit-a.pin-test.inference.kubetee.ai"


@pytest.fixture(autouse=True)
def world(monkeypatch):
    """Capture-time clock, committed collateral, the fixtures' own MRCONFIGIDs accepted, a clean state."""
    clock = support.Clock(KIMI_AT)
    source = support.CollateralSource()
    monkeypatch.setattr(pin, "_now", clock)
    monkeypatch.setattr(tq, "COLLATERAL", tq.CollateralCache(fetch=source, clock=clock))
    monkeypatch.setattr(
        att,
        "_ACCEPTED_MRCONFIGIDS",
        {KIMI: (support.registers("kimi-epoch")["mrconfigid"],), DEEPSEEK: (support.registers("deepseek-epoch")["mrconfigid"],)},
    )
    monkeypatch.delenv(tq.POLICY_ENV, raising=False)
    pin.reset()
    pin.set_mode("report")
    yield clock, source
    pin.reset()
    pin.set_mode("off")


async def rejected(document: dict, **kwargs) -> pin.Rejected:
    with pytest.raises(pin.Rejected) as refused:
        await pin.verify_evidence(document, registry=kwargs.pop("registry", REGISTRY), **kwargs)
    return refused.value


# --------------------------------------------------------------------------------------------------- evidence


@pytest.mark.parametrize("name", ["kimi-epoch", "deepseek-epoch"])
async def test_epoch_evidence_verifies_and_yields_the_keyset_pins(name, world):
    clock, _ = world
    doc = support.fixture(name)
    clock.now = doc["verify_at"]
    verified = await pin.verify_evidence(support.evidence(name), registry=REGISTRY)
    assert verified.pins == {doc["evidence"]["keyset"]["tls_public_keys"][0]["spki_sha256"]}
    assert verified.fresh is False
    assert verified.epoch_id == doc["evidence"]["epoch"]["id"]
    assert verified.valid_until is not None and 0 < verified.valid_until - clock.now <= 300
    assert verified.keyset_digest == doc["evidence"]["keyset_digest"]
    assert verified.tcb["tcb_status"] == "UpToDate"
    assert verified.reference == "registry-unsigned", "a registry record matched; no registry key is configured here"


async def test_the_result_says_what_the_launch_registers_were_compared_with(monkeypatch):
    monkeypatch.setattr(att, "_REGISTRY_PUBLIC_KEY_B64", "configured-key")
    assert (await pin.verify_evidence(support.evidence("kimi-epoch"), registry=REGISTRY)).reference == "registry"


async def test_fresh_evidence_verifies_with_the_nonce_that_was_sent(world):
    clock, _ = world
    clock.now = support.fixture("kimi-fresh")["verify_at"]
    verified = await pin.verify_evidence(support.evidence("kimi-fresh"), nonce=NONCE, registry=REGISTRY)
    assert verified.fresh is True and verified.valid_until is None
    assert verified.pins == {KIMI_KEY}, "the fresh form binds the same keyset as the epoch form"


async def test_a_tampered_quote_is_refused():
    document = support.evidence("kimi-epoch")
    raw = bytearray(support.quote_bytes("kimi-epoch"))
    raw[48 + 136] ^= 0x01  # MRTD
    document["quote"] = base64.b64encode(bytes(raw)).decode()
    assert (await rejected(document)).outcome == "quote_invalid"


async def test_report_data_that_is_not_the_hash_of_the_served_statement_is_refused():
    document = support.evidence("kimi-epoch")
    document["report_data_statement"] = document["report_data_statement"].replace("-1\"", "-2\"", 1)
    refusal = await rejected(document)
    assert refusal.outcome == "report_data_mismatch"
    assert refusal.reason == "REPORTDATA is not the hash of the served statement"


async def test_another_backends_quote_does_not_carry_this_statement(world):
    document = support.evidence("kimi-epoch")
    document["quote"] = support.fixture("deepseek-epoch")["evidence"]["quote"]
    document["report_data"] = support.fixture("deepseek-epoch")["evidence"]["report_data"]
    assert (await rejected(document)).outcome == "report_data_mismatch"


async def test_report_data_served_beside_the_quote_must_be_the_quotes():
    document = support.evidence("kimi-epoch")
    document["report_data"] = base64.b64encode(bytes(64)).decode()
    assert (await rejected(document)).outcome == "report_data_mismatch"


@pytest.mark.parametrize(
    "change",
    [
        lambda keyset: keyset["tls_public_keys"][0].__setitem__("spki_sha256", "ab" * 32),
        lambda keyset: keyset["tls_public_keys"].append({"domain": "other", "spki_sha256": "cd" * 32}),
        lambda keyset: keyset.__setitem__("not_after", "2099-01-01T00:00:00Z"),
        lambda keyset: keyset.__setitem__("extra", 1),  # no canonical form in the attestation input class
    ],
)
async def test_a_keyset_that_does_not_match_its_digest_is_refused(change):
    document = support.evidence("kimi-epoch")
    change(document["keyset"])
    assert (await rejected(document)).outcome == "keyset_mismatch"


async def test_a_keyset_digest_served_beside_the_statement_must_agree():
    document = support.evidence("kimi-epoch")
    document["keyset_digest"] = "sha256:" + "00" * 32
    assert (await rejected(document)).outcome == "keyset_mismatch"


async def test_the_nonce_must_be_the_one_that_was_sent(world):
    clock, _ = world
    clock.now = support.fixture("kimi-fresh")["verify_at"]
    other = "11" * 32
    assert (await rejected(support.evidence("kimi-fresh"), nonce=other)).outcome == "nonce_mismatch"
    assert (await rejected(support.evidence("kimi-fresh"), nonce="not-a-nonce")).outcome == "nonce_mismatch"
    # A fresh document is not an epoch document, and an epoch document answers no nonce.
    assert (await rejected(support.evidence("kimi-fresh"))).outcome == "report_data_mismatch"
    clock.now = KIMI_AT
    assert (await rejected(support.evidence("kimi-epoch"), nonce=NONCE)).outcome == "nonce_mismatch"


EPOCH_END = KIMI_AT + 240  # the epoch of the kimi fixture ends 240 s after its capture time


async def test_a_stale_epoch_is_refused(world):
    clock, _ = world
    clock.now = KIMI_AT + 600
    refusal = await rejected(support.evidence("kimi-epoch"))
    assert (refusal.outcome, refusal.reason) == ("epoch_stale", "the epoch has ended")
    clock.now = KIMI_AT - 600
    assert (await rejected(support.evidence("kimi-epoch"))).reason == "the statement is issued in the future"
    clock.now = support.fixture("kimi-fresh")["verify_at"] + pin.FRESH_MAX_AGE_S + 60
    assert (await rejected(support.evidence("kimi-fresh"), nonce=NONCE)).outcome == "epoch_stale"


async def test_a_document_of_the_epoch_that_just_ended_is_accepted_within_the_clock_allowance(world):
    """The backend's clock and the gateway's differ by seconds: at the epoch end the backend may still serve
    the document of the epoch that just ended. It is accepted for the clock allowance and no longer."""
    clock, _ = world
    clock.now = EPOCH_END + 0.5
    verified = await pin.verify_evidence(support.evidence("kimi-epoch"), registry=REGISTRY)
    assert verified.valid_until == EPOCH_END
    clock.now = EPOCH_END + pin.CLOCK_SKEW_S - 1
    await pin.verify_evidence(support.evidence("kimi-epoch"), registry=REGISTRY)
    clock.now = EPOCH_END + pin.CLOCK_SKEW_S
    assert (await rejected(support.evidence("kimi-epoch"))).outcome == "epoch_stale"


async def test_measurements_outside_the_accepted_set_are_refused(monkeypatch):
    monkeypatch.setattr(att, "_ACCEPTED_MRCONFIGIDS", {KIMI: ("ee" * 48,)})
    refusal = await rejected(support.evidence("kimi-epoch"))
    assert (refusal.outcome, refusal.reason) == ("measurement_mismatch", "mrconfigid-drift")


async def test_measurements_matching_no_registry_record_are_refused():
    refusal = await rejected(support.evidence("kimi-epoch"), registry=support.registry("deepseek-epoch"))
    assert (refusal.outcome, refusal.reason) == ("measurement_mismatch", "registry-no-match")


async def test_a_role_other_than_the_expected_one_is_refused():
    document = support.evidence("kimi-epoch")
    document["role"] = "something-else"
    assert (await rejected(document)).reason == "role-mismatch"


async def test_claims_served_beside_the_quote_are_not_what_is_measured(monkeypatch):
    """The registers checked are the verified quote's own: parsed claims in the document are not read."""
    monkeypatch.setattr(att, "_ACCEPTED_MRCONFIGIDS", {KIMI: ("ee" * 48,)})
    document = support.evidence("kimi-epoch")
    document["tdx"] = {"quote": {"body": {"mr_config_id": "ee" * 48, "mr_td": support.registers("kimi-epoch")["mrtd"]}}}
    assert (await rejected(document)).outcome == "measurement_mismatch"


@pytest.mark.parametrize("registry", [None, {}, {"records": []}, {"records": ["not a record"]}])
async def test_without_a_reference_for_the_launch_registers_nothing_verifies(registry, monkeypatch):
    """No registry record and not all five register values configured: there is nothing to compare MRTD
    and RTMR0-3 with, so a genuine quote with the accepted MRCONFIGID still does not verify."""
    assert att._registry_cache is None
    refusal = await rejected(support.evidence("kimi-epoch"), registry=registry)
    assert (refusal.outcome, refusal.reason) == ("reference_unavailable", "no reference for the launch measurements is loaded")

    registers = support.registers("kimi-epoch")
    partly = {**att._EXPECTED_BACKEND, **{name: registers[name] for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2")}}
    monkeypatch.setattr(att, "_EXPECTED_BACKEND", partly)
    assert (await rejected(support.evidence("kimi-epoch"), registry=registry)).outcome == "reference_unavailable"


async def test_the_registry_the_gateway_holds_is_the_reference_when_none_is_passed(monkeypatch):
    monkeypatch.setattr(att, "_registry_cache", REGISTRY)
    assert (await pin.verify_evidence(support.evidence("kimi-epoch"), registry=None)).reference == "registry-unsigned"
    monkeypatch.setattr(att, "_registry_cache", support.registry("deepseek-epoch"))
    assert (await rejected(support.evidence("kimi-epoch"), registry=None)).reason == "registry-no-match"


async def test_five_configured_register_values_are_a_reference(monkeypatch):
    registers = support.registers("kimi-epoch")
    pinned = {**att._EXPECTED_BACKEND, **{name: registers[name] for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3")}}
    monkeypatch.setattr(att, "_EXPECTED_BACKEND", pinned)
    assert (await pin.verify_evidence(support.evidence("kimi-epoch"), registry=None)).reference == "configured"

    monkeypatch.setattr(att, "_EXPECTED_BACKEND", {**pinned, "rtmr3": "ee" * 48})
    refusal = await rejected(support.evidence("kimi-epoch"), registry=None)
    assert (refusal.outcome, refusal.reason) == ("measurement_mismatch", "rtmr3-drift")


async def test_a_measurement_mismatch_is_reported_before_a_missing_reference(monkeypatch):
    monkeypatch.setattr(att, "_ACCEPTED_MRCONFIGIDS", {KIMI: ("ee" * 48,)})
    assert (await rejected(support.evidence("kimi-epoch"), registry=None)).outcome == "measurement_mismatch"


async def test_the_tcb_policy_setting_decides(monkeypatch):
    monkeypatch.setenv(tq.POLICY_ENV, '{"allow_smt": false}')
    assert (await rejected(support.evidence("kimi-epoch"))).outcome == "tcb_policy"
    monkeypatch.setenv(tq.POLICY_ENV, '{"allow_status": ["UpToDate"], "min_tcb_evaluation_data_number": 20}')
    assert (await pin.verify_evidence(support.evidence("kimi-epoch"), registry=REGISTRY)).pins == {KIMI_KEY}


@pytest.mark.parametrize(
    ("change", "outcome"),
    [
        (lambda d: d.pop("quote"), "evidence_unavailable"),
        (lambda d: d.__setitem__("tee", "snp"), "evidence_unavailable"),
        (lambda d: d.__setitem__("quote", "!!not base64!!"), "quote_invalid"),
        (lambda d: d.pop("report_data_statement"), "statement_invalid"),
        (lambda d: d.pop("keyset"), "keyset_mismatch"),
    ],
)
async def test_an_incomplete_document_is_refused(change, outcome):
    document = support.evidence("kimi-epoch")
    change(document)
    assert (await rejected(document)).outcome == outcome


async def test_a_collateral_outage_with_nothing_cached_is_its_own_outcome(world):
    _, source = world
    source.down = True
    assert (await rejected(support.evidence("kimi-epoch"))).outcome == "collateral_unavailable"


def test_the_spki_hash_is_the_one_the_keyset_uses(tmp_path):
    authority = support.Authority(tmp_path)
    cert_file, _, key_hash = authority.issue("leaf", hosts=(UNIT_HOST,))
    der = ssl.PEM_cert_to_DER_cert(cert_file.read_text())
    assert pin.spki_sha256(der) == key_hash


# ----------------------------------------------------------------------------------------- the request check


def deployment(api_base: str) -> dict:
    return {"model_name": "m", "litellm_params": {"model": "openai/m", "api_base": api_base}, "model_info": {"id": "row"}}


KIMI_ROW = deployment(support.fixture("kimi-epoch")["api_base"])


class Evidence:
    """The backend's evidence route, replaced: serves a fixture, fails, or hangs."""

    def __init__(self, monkeypatch, name: str = "kimi-epoch") -> None:
        self.document = support.backend_document(name)
        self.calls = 0
        self.hang = False
        self.fail = False
        self.registry: dict | None = REGISTRY
        self.attached_during_fetch: bool | None = None
        self.urls: list[str] = []
        self.dead_ports: set[int] = set()

        async def fetch(url: str, nonce: str | None = None) -> dict:
            self.calls += 1
            self.urls.append(url)
            self.attached_during_fetch = pin.attached(pin.attach(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)))
            if self.hang:
                await asyncio.sleep(3600)
            if self.fail or urlsplit(url).port in self.dead_ports:
                raise ConnectionError("evidence route unreachable")
            return json.loads(json.dumps(self.document))

        async def registry(force: bool = False) -> dict | None:
            return self.registry

        monkeypatch.setattr(att, "_fetch_backend_evidence", fetch)
        monkeypatch.setattr(att, "_load_registry", registry)


async def settle(host: str = KIMI) -> None:
    task = pin._BACKENDS[host].task
    if task is not None:
        await asyncio.wait({task}, timeout=5)


def counts(check: str, host: str = KIMI) -> dict[str, int]:
    return {outcome: n for (c, h, outcome), n in pin.outcome_counts().items() if c == check and h == host}


async def test_report_verifies_behind_the_first_request_and_never_holds_it(monkeypatch):
    evidence = Evidence(monkeypatch)
    started = time.perf_counter()
    await pin.check_deployment(KIMI_ROW)
    assert time.perf_counter() - started < 0.05
    assert counts("request") == {"pending": 1}

    await settle()
    await pin.check_deployment(KIMI_ROW)
    await pin.check_deployment(KIMI_ROW)
    assert counts("request") == {"pending": 1, "verified": 2}
    assert counts("evidence") == {"verified": 1}
    assert evidence.calls == 1, "one fetch per backend and epoch, whatever the request rate"
    assert pin.standing(KIMI)["pins"] == 1
    assert evidence.attached_during_fetch is False, "the evidence fetch itself is not a pinned connection"


async def test_report_never_waits_for_a_hanging_evidence_fetch(monkeypatch):
    evidence = Evidence(monkeypatch)
    evidence.hang = True
    started = time.perf_counter()
    for _ in range(200):
        await pin.check_deployment(KIMI_ROW)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, f"200 request checks took {elapsed:.3f}s"
    assert counts("request") == {"pending": 200}
    await asyncio.sleep(0.01)  # let the one verification task reach its fetch
    assert evidence.calls == 1
    assert pin.timing()["request_check_max_s"] < 0.05


async def test_report_never_raises_when_the_evidence_does_not_verify(monkeypatch, world):
    clock, _ = world
    evidence = Evidence(monkeypatch)
    evidence.document["report_data_statement"] = evidence.document["report_data_statement"].replace("-1\"", "-2\"", 1)
    await pin.check_deployment(KIMI_ROW)
    await settle()
    for _ in range(3):
        await pin.check_deployment(KIMI_ROW)
    assert counts("request") == {"pending": 1, "report_data_mismatch": 3}
    assert evidence.calls == 1, "a failed verification is not repeated inside the retry interval"

    clock.now += pin.RETRY_S + 1
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert evidence.calls == 2


async def test_the_result_is_refreshed_once_per_epoch(monkeypatch, world):
    clock, _ = world
    evidence = Evidence(monkeypatch)
    await pin.check_deployment(KIMI_ROW)
    await settle()
    for _ in range(50):
        await pin.check_deployment(KIMI_ROW)
    assert evidence.calls == 1

    # The epoch of the fixture ends 240 s after the capture time: the next request starts a refresh, and
    # the last result stays in use while it runs.
    clock.now = KIMI_AT + 250
    evidence.hang = True
    await pin.check_deployment(KIMI_ROW)
    await asyncio.sleep(0.01)
    assert evidence.calls == 2
    assert pin.standing(KIMI)["outcome"] == "verified"

    # No newer evidence verified by the end of the grace: the result has run out.
    clock.now = KIMI_AT + 240 + pin.EPOCH_GRACE_S + 1
    assert pin.standing(KIMI)["outcome"] == "epoch_stale"


async def test_an_unreachable_evidence_route_keeps_the_last_result_until_it_runs_out(monkeypatch, world):
    clock, _ = world
    evidence = Evidence(monkeypatch)
    await pin.check_deployment(KIMI_ROW)
    await settle()
    evidence.fail = True
    clock.now = KIMI_AT + 250
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence") == {"verified": 1, "evidence_unavailable": 1}
    assert pin.standing(KIMI)["outcome"] == "verified" and pin.standing(KIMI)["pins"] == 1
    clock.now = KIMI_AT + 240 + pin.EPOCH_GRACE_S + 1
    assert pin.standing(KIMI)["outcome"] == "epoch_stale"


async def test_a_collateral_outage_keeps_the_last_result_and_evidence_that_fails_withdraws_it(monkeypatch, world):
    clock, source = world
    evidence = Evidence(monkeypatch)
    await pin.check_deployment(KIMI_ROW)
    await settle()

    # The collateral source is down and the cached collateral is past its bound: a different outcome from
    # an invalid quote, and the last verified result stays.
    source.down = True
    monkeypatch.setattr(tq, "COLLATERAL", tq.CollateralCache(fetch=source, clock=clock))
    clock.now = KIMI_AT + 250
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence")["collateral_unavailable"] == 1
    assert pin.standing(KIMI)["outcome"] == "verified"

    # The backend now serves evidence that does not verify: its last result is withdrawn at once.
    source.down = False
    evidence.document["keyset"]["tls_public_keys"][0]["spki_sha256"] = "ab" * 32
    clock.now += tq.COLLATERAL_RETRY_S + 1
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert (pin.standing(KIMI)["outcome"], pin.standing(KIMI)["pins"]) == ("keyset_mismatch", 0)


async def test_a_refresh_at_the_epoch_end_keeps_the_result_through_the_grace(monkeypatch, world):
    """The gateway's clock reaches the epoch end while the backend still serves the document of that epoch,
    first inside the clock allowance and then past it: the verified result stays in use for the grace,
    the refresh is tried again within seconds, and nothing is refused meanwhile."""
    clock, _ = world
    evidence = Evidence(monkeypatch)
    pin.set_mode("enforce")
    await pin.check_deployment(KIMI_ROW)
    assert evidence.calls == 1

    clock.now = EPOCH_END + 0.5
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence") == {"verified": 2}, "the document of the epoch that just ended, inside the allowance"

    clock.now = EPOCH_END + pin.CLOCK_SKEW_S + 1
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence") == {"verified": 2, "epoch_stale": 1}
    assert pin.standing(KIMI)["pins"] == 1, "a document that is only out of date withdraws nothing"
    for step in (1, 2, 3):
        clock.now += pin.EPOCH_RETRY_S + 0.1
        await pin.check_deployment(KIMI_ROW)  # passes: no BackendNotVerified
        await settle()
        assert evidence.calls == 3 + step, "the next document is tried again within seconds"
    assert set(counts("request")) == {"verified"}

    clock.now = EPOCH_END + pin.EPOCH_GRACE_S + 1
    with pytest.raises(pin.BackendNotVerified) as refused:
        await pin.check_deployment(KIMI_ROW)
    assert refused.value.outcome == "epoch_stale"


async def test_a_backend_that_restarts_with_a_new_key_is_verified_again_after_the_retry_pause(monkeypatch, world):
    """A connection presents a key outside the pin set seconds after a verification (the backend restarted
    with a new keyset). The next verification is not left to the epoch end: it starts once the pause
    between attempts has passed, from the request check or from a connection."""
    clock, _ = world
    evidence = Evidence(monkeypatch)
    pin.set_mode("enforce")
    await pin.check_deployment(KIMI_ROW)
    state = pin._BACKENDS[KIMI]

    clock.now = KIMI_AT + 5
    connection = SimpleNamespace(_kubetee_pin_key="ab" * 32)  # what the handshake check stores for that peer
    with pytest.raises(pin.BackendKeyRefused):
        pin._judge(connection, state, "handshake")
    for at in (6, 15, pin.RETRY_S - 1):
        clock.now = KIMI_AT + at
        with pytest.raises(pin.BackendNotVerified) as refused:
            await pin.check_deployment(KIMI_ROW)
        assert refused.value.outcome == "key_mismatch"
    assert evidence.calls == 1, "not repeated inside the pause"

    clock.now = KIMI_AT + pin.RETRY_S
    await pin.check_deployment(KIMI_ROW)  # waits for the new verification and passes
    assert evidence.calls == 2 and pin.standing(KIMI)["outcome"] == "verified"

    # The same from the connection path: a mismatching handshake after the pause starts the verification.
    clock.now = KIMI_AT + 2 * pin.RETRY_S + 1
    with pytest.raises(pin.BackendKeyRefused):
        pin._judge(SimpleNamespace(_kubetee_pin_key="cd" * 32), state, "handshake")
    await settle()
    assert evidence.calls == 3


async def test_a_reference_that_is_not_loaded_never_creates_a_pin_set_and_keeps_the_last_result(monkeypatch, world):
    clock, _ = world
    evidence = Evidence(monkeypatch)
    evidence.registry = None
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendNotVerified) as refused:
        await pin.check_deployment(KIMI_ROW)
    assert refused.value.outcome == "reference_unavailable"
    assert pin.standing(KIMI)["pins"] == 0 and counts("evidence") == {"reference_unavailable": 1}

    evidence.registry = REGISTRY
    clock.now += pin.RETRY_S
    await pin.check_deployment(KIMI_ROW)
    assert (pin.standing(KIMI)["pins"], pin.standing(KIMI)["reference"]) == (1, "registry-unsigned")

    # The reference is gone at the next refresh: the result verified with it stays until it runs out.
    evidence.registry = None
    clock.now = EPOCH_END + 1
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence") == {"reference_unavailable": 2, "verified": 1}
    assert pin.standing(KIMI)["outcome"] == "verified"
    clock.now = EPOCH_END + pin.EPOCH_GRACE_S + 1
    with pytest.raises(pin.BackendNotVerified):
        await pin.check_deployment(KIMI_ROW)


MOVED_API = support.fixture("kimi-epoch")["api_base"].replace(":443/", ":9443/")
MOVED_ROW = deployment(MOVED_API)


async def test_a_row_that_moves_to_another_port_is_followed(monkeypatch, world):
    """The evidence route is the one the deployment in use names, not the first one ever seen for the host."""
    clock, _ = world
    evidence = Evidence(monkeypatch)
    pin.set_mode("enforce")
    await pin.check_deployment(KIMI_ROW)
    assert urlsplit(evidence.urls[-1]).port == 443

    # The backend now listens on 9443 only; the old row is still asked once, then the row moves.
    evidence.dead_ports = {443}
    clock.now = EPOCH_END + 1
    await pin.check_deployment(KIMI_ROW)
    await settle()
    assert counts("evidence") == {"verified": 1, "evidence_unavailable": 1}

    clock.now += pin.RETRY_S
    await pin.check_deployment(MOVED_ROW)
    await settle()
    assert urlsplit(evidence.urls[-1]).port == 9443
    assert counts("evidence") == {"verified": 2, "evidence_unavailable": 1}
    assert pin.standing(KIMI)["outcome"] == "verified" and set(counts("request")) == {"verified"}


async def test_a_backend_that_was_never_verified_is_verified_from_the_row_that_moved(monkeypatch, world):
    clock, _ = world
    evidence = Evidence(monkeypatch)
    evidence.dead_ports = {443}
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendNotVerified):
        await pin.check_deployment(KIMI_ROW)
    clock.now += pin.RETRY_S
    await pin.check_deployment(MOVED_ROW)  # passes: the evidence comes from the port the row names now
    assert [urlsplit(url).port for url in evidence.urls] == [443, 9443]


async def test_a_verification_no_request_check_feeds_follows_the_deployment_list(monkeypatch, world):
    """A backend only connections reach: when the evidence route it has stops answering, the next attempt
    takes the next api_base the deployment list names for the host; with one row it keeps trying that one."""
    clock, _ = world
    evidence = Evidence(monkeypatch)
    evidence.dead_ports = {443}
    router_with(monkeypatch, deployment("https://another.pin-test.inference.kubetee.ai/v1"), KIMI_ROW, MOVED_ROW, KIMI_ROW)
    state = pin._backend(KIMI)
    pin._refresh(state, clock.now)
    await settle()
    assert state.outcome == "evidence_unavailable" and state.api_base == KIMI_ROW["litellm_params"]["api_base"]

    clock.now += pin.RETRY_S
    pin._refresh(state, clock.now)
    await settle()
    assert state.outcome == "verified" and state.api_base == MOVED_API
    assert [urlsplit(url).port for url in evidence.urls] == [443, 9443]

    # One row only: the same route is tried again, once per pause.
    pin.reset()
    router_with(monkeypatch, KIMI_ROW)
    state = pin._backend(KIMI)
    for _ in range(3):
        pin._refresh(state, clock.now)
        await settle()
        clock.now += pin.RETRY_S
    assert [urlsplit(url).port for url in evidence.urls[2:]] == [443, 443, 443]


@pytest.mark.parametrize("trust", [False, "false", True, "/etc/ssl/another-ca.pem"])
async def test_call_parameters_with_their_own_ssl_verify_are_reported_and_refused_in_enforce(monkeypatch, trust):
    """What the HTTP client is built from is the merged parameters of the call, whichever side set them."""
    monkeypatch.setattr(pin, "_east_west_ca", lambda: "/run/kubetee-eastwest/ca.pem")
    call = {"model": "served-model", "api_base": KIMI_ROW["litellm_params"]["api_base"], "ssl_verify": trust}
    pin.check_call(call)  # report: recorded, never raised
    assert counts("request") == {"ssl_verify_override": 1}

    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    assert await att.kubetee_attestation_logger.async_pre_call_deployment_hook(call, None) is None
    assert counts("request") == {"ssl_verify_override": 2} and call["ssl_verify"] == trust, "the call is not altered"

    pin.set_mode("enforce")
    with pytest.raises(pin.CallNotChecked) as refused:
        await att.kubetee_attestation_logger.async_pre_call_deployment_hook(call, None)
    assert isinstance(refused.value, pin.BackendNotVerified)
    assert (refused.value.status_code, refused.value.outcome) == (400, "ssl_verify_override")
    # The class the router ends a request on: no retry, no fallback group (the router file shows both).
    from litellm.integrations.custom_guardrail import is_guardrail_intervention

    assert is_guardrail_intervention(refused.value)
    assert type(refused.value).__name__ == "CallNotChecked"
    assert str(refused.value) == f"backend {KIMI} is not verified (ssl_verify_override)"


@pytest.mark.parametrize(
    "call",
    [
        {"api_base": KIMI_ROW["litellm_params"]["api_base"]},
        {"api_base": KIMI_ROW["litellm_params"]["api_base"], "ssl_verify": None},
        {"api_base": KIMI_ROW["litellm_params"]["api_base"], "ssl_verify": "/run/kubetee-eastwest/ca.pem"},
        {"api_base": "https://tee.redpill.ai/v1", "ssl_verify": False},
        {"ssl_verify": False},
        {"api_base": 7, "ssl_verify": False},
        None,
    ],
)
async def test_call_parameters_that_keep_the_checked_context_pass(monkeypatch, call):
    monkeypatch.setattr(pin, "_east_west_ca", lambda: "/run/kubetee-eastwest/ca.pem")
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    pin.set_mode("enforce")
    assert await att.kubetee_attestation_logger.async_pre_call_deployment_hook(call, None) is None
    assert pin.outcome_counts() == {}


async def test_the_call_check_is_not_run_without_the_setting(monkeypatch):
    call = {"api_base": KIMI_ROW["litellm_params"]["api_base"], "ssl_verify": False}
    pin.set_mode("enforce")
    monkeypatch.setattr(att, "_BACKEND_PIN", None)
    assert await att.kubetee_attestation_logger.async_pre_call_deployment_hook(call, None) is None
    pin.set_mode("off")
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    assert await att.kubetee_attestation_logger.async_pre_call_deployment_hook(call, None) is None
    assert pin.outcome_counts() == {}


@pytest.mark.parametrize("trust", [False, "/etc/ssl/another-ca.pem", True])
async def test_a_deployment_with_its_own_ssl_verify_is_reported_and_refused_in_enforce(monkeypatch, trust):
    """Such a deployment connects on another TLS context than the one that carries the connection check."""
    Evidence(monkeypatch)
    monkeypatch.setattr(pin, "_east_west_ca", lambda: "/run/kubetee-eastwest/ca.pem")
    row = deployment(support.fixture("kimi-epoch")["api_base"])
    row["litellm_params"]["ssl_verify"] = trust
    await pin.check_deployment(row)  # report: recorded, never raised
    pin.check_deployment_sync(row)
    await settle()
    assert counts("request") == {"ssl_verify_override": 2}
    assert counts("evidence") == {"verified": 1}, "the backend is still verified behind the request"

    pin.set_mode("enforce")
    for check in (pin.check_deployment_sync,):
        with pytest.raises(pin.BackendNotVerified) as refused:
            check(row)
        assert refused.value.outcome == "ssl_verify_override"
    with pytest.raises(pin.BackendNotVerified) as refused:
        await pin.check_deployment(row)
    assert refused.value.outcome == "ssl_verify_override" and refused.value.status_code == pin.REFUSED_STATUS


async def test_ssl_verify_naming_the_east_west_ca_is_the_checked_context(monkeypatch):
    Evidence(monkeypatch)
    monkeypatch.setattr(pin, "_east_west_ca", lambda: "/run/kubetee-eastwest/ca.pem")
    row = deployment(support.fixture("kimi-epoch")["api_base"])
    row["litellm_params"]["ssl_verify"] = "/run/kubetee-eastwest/ca.pem"
    pin.set_mode("enforce")
    await pin.check_deployment(row)
    row["litellm_params"]["ssl_verify"] = None
    await pin.check_deployment(row)
    assert counts("request") == {"verified": 2}


async def test_enforce_waits_for_the_first_verification_and_lets_a_verified_backend_through(monkeypatch):
    Evidence(monkeypatch)
    pin.set_mode("enforce")
    await pin.check_deployment(KIMI_ROW)  # no raise: verified inside the wait
    assert counts("request") == {"verified": 1}


async def test_enforce_refuses_a_backend_whose_evidence_does_not_verify(monkeypatch):
    evidence = Evidence(monkeypatch)
    raw = bytearray(support.quote_bytes("kimi-epoch"))
    raw[48 + 520] ^= 0x01
    evidence.document["quote"] = base64.b64encode(bytes(raw)).decode()
    pin.set_mode("enforce")
    for _ in range(2):
        with pytest.raises(pin.BackendNotVerified) as refused:
            await pin.check_deployment(KIMI_ROW)
        assert refused.value.status_code == 403 and refused.value.outcome == "quote_invalid"
        assert KIMI in str(refused.value)
    assert evidence.calls == 1


async def test_enforce_bounds_its_wait_for_a_hanging_evidence_fetch(monkeypatch):
    evidence = Evidence(monkeypatch)
    evidence.hang = True
    pin.set_mode("enforce")
    monkeypatch.setattr(pin, "ENFORCE_WAIT_S", 0.1)
    started = time.perf_counter()
    with pytest.raises(pin.BackendNotVerified) as refused:
        await pin.check_deployment(KIMI_ROW)
    assert refused.value.outcome == "pending"
    assert time.perf_counter() - started < 1.0


async def test_a_bug_in_the_request_check_never_reaches_a_request_in_report_and_refuses_in_enforce(monkeypatch):
    Evidence(monkeypatch)

    def broken(state, now):
        raise RuntimeError("bug")

    monkeypatch.setattr(pin, "_request_outcome", broken)
    await pin.check_deployment(KIMI_ROW)
    pin.check_deployment_sync(KIMI_ROW)
    pin.set_mode("enforce")
    for check in (pin.check_deployment_sync,):
        with pytest.raises(pin.BackendNotVerified) as refused:
            check(KIMI_ROW)
        assert refused.value.outcome == "check_failed"
    with pytest.raises(pin.BackendNotVerified):
        await pin.check_deployment(KIMI_ROW)


async def test_off_does_nothing(monkeypatch):
    evidence = Evidence(monkeypatch)
    pin.set_mode("off")
    await pin.check_deployment(KIMI_ROW)
    pin.check_deployment_sync(KIMI_ROW)
    assert evidence.calls == 0 and pin.outcome_counts() == {}
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    assert pin.attach(context) is context and not pin.attached(context)


@pytest.mark.parametrize(
    "row",
    [
        deployment("https://tee.redpill.ai/v1"),
        deployment("https://inference.kubetee.ai.example.com/v1"),
        deployment("https://staging-firecrawl-api.staging-firecrawl.svc.cluster.local:3002/v2"),
        {"litellm_params": {"model": "openai/m"}},
        {},
        None,
    ],
)
async def test_a_deployment_that_is_not_an_own_backend_is_left_alone(monkeypatch, row):
    evidence = Evidence(monkeypatch)
    pin.set_mode("enforce")
    await pin.check_deployment(row)
    pin.check_deployment_sync(row)
    assert evidence.calls == 0 and pin.outcome_counts() == {}


async def test_the_synchronous_check_reads_the_standing_and_starts_nothing(monkeypatch):
    evidence = Evidence(monkeypatch)
    pin.check_deployment_sync(KIMI_ROW)
    assert evidence.calls == 0 and counts("request") == {"pending": 1}
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendNotVerified):
        pin.check_deployment_sync(KIMI_ROW)


async def test_fresh_evidence_fetched_for_a_client_is_verified_behind_the_request(monkeypatch, world):
    clock, _ = world
    Evidence(monkeypatch)
    clock.now = support.fixture("kimi-fresh")["verify_at"]
    api_base = support.fixture("kimi-fresh")["api_base"]
    pin.observe_fresh(api_base, support.evidence("kimi-fresh"), NONCE.upper())
    pin.observe_fresh(api_base, support.evidence("kimi-fresh"), "22" * 32)
    await support.until(lambda: sum(counts("fresh_evidence").values()) == 2)
    assert counts("fresh_evidence") == {"verified": 1, "nonce_mismatch": 1}
    assert pin.standing(KIMI)["pins"] == 0, "a fresh document never becomes the pin set"


async def test_the_log_line_names_the_backend_the_outcome_and_the_reason_only(monkeypatch, caplog):
    evidence = Evidence(monkeypatch)
    evidence.document["keyset"]["tls_public_keys"][0]["spki_sha256"] = "ab" * 32
    with caplog.at_level(logging.INFO, logger="kubetee.backend_pin"):
        await pin.check_deployment(KIMI_ROW)
        await settle()
        await pin.check_deployment(KIMI_ROW)
        await pin.check_deployment(KIMI_ROW)
    lines = [record.getMessage() for record in caplog.records if record.name == "kubetee.backend_pin"]
    assert lines == [
        f"kubetee backend pin: check=request backend={KIMI} outcome=pending reason=- mode=report",
        f"kubetee backend pin: check=evidence backend={KIMI} outcome=keyset_mismatch "
        "reason=the keyset is not the one the statement names mode=report",
        f"kubetee backend pin: check=request backend={KIMI} outcome=keyset_mismatch "
        "reason=the keyset is not the one the statement names mode=report",
    ], "one line per backend and outcome inside the log interval"
    text = "\n".join(lines)
    for secret in (evidence.document["quote"][:40], "ab" * 32, KIMI_KEY, evidence.document["report_data"]):
        assert secret not in text


def test_the_mode_setting_is_strict(monkeypatch):
    assert pin.parse_mode(None) == pin.parse_mode("") == "off"
    assert [pin.parse_mode(m) for m in pin.MODES] == ["off", "report", "enforce"]
    for bad in ("on", "Report", "enforce ", "1", "true"):
        with pytest.raises(ValueError):
            pin.parse_mode(bad)
    monkeypatch.setenv(pin.MODE_ENV, "off")
    assert pin.assert_from_env() == "KUBETEE_BACKEND_PIN=off"
    monkeypatch.setenv(pin.MODE_ENV, "audit")
    with pytest.raises(ValueError):
        pin.assert_from_env()


# -------------------------------------------------------------------------------------- the connection check


def verified(pins: set[str]) -> pin.Verified:
    return pin.Verified(
        pins=frozenset(pins), epoch_id="unit", issued_at=KIMI_AT - 10, valid_until=KIMI_AT + 290, fresh=False,
        keyset_digest="sha256:" + "00" * 32,
    )


@pytest.fixture
def tls(tmp_path):
    authority = support.Authority(tmp_path)
    cert_file, key_file, key_hash = authority.issue("unit-a", hosts=(UNIT_HOST, "other.example"))
    server = support.EchoServer(support.server_context(authority, cert_file, key_file))
    context = pin.attach(ssl.create_default_context(cafile=str(authority.ca_file)))
    assert pin.attached(context)
    yield server, context, key_hash
    server.close()


async def exchange(server, context, host: str = UNIT_HOST, messages: tuple[bytes, ...] = (b"request-1",)):
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, ssl=context, server_hostname=host)
    try:
        for message in messages:
            writer.write(message)
            await writer.drain()
            assert await reader.read(100) == b"ok:" + message
    finally:
        writer.close()
    return reader, writer


async def test_a_connection_whose_key_is_in_the_verified_keyset_is_recorded_as_pinned(tls):
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash, "ff" * 32}))
    await exchange(server, context, messages=(b"request-1", b"request-2"))
    assert counts("connection", UNIT_HOST) == {"key_pinned": 1}, "checked once per connection, not per request"
    assert server.received == [b"request-1", b"request-2"]


async def test_report_records_a_key_outside_the_keyset_and_changes_nothing(tls):
    server, context, _ = tls
    pin.set_verified(UNIT_HOST, verified({"ff" * 32}))
    await exchange(server, context)
    assert counts("connection", UNIT_HOST) == {"key_mismatch": 1}
    assert server.received == [b"request-1"], "report never blocks the request"
    assert pin.standing(UNIT_HOST)["outcome"] == "key_mismatch"


async def test_report_judges_a_connection_again_when_the_keyset_arrives_later(tls):
    server, context, key_hash = tls
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, ssl=context, server_hostname=UNIT_HOST)
    writer.write(b"request-1")
    await writer.drain()
    await reader.read(100)
    assert counts("connection", UNIT_HOST) == {"key_unverified": 1}
    assert pin.peer_keys(UNIT_HOST) == {key_hash: "key_unverified"}

    pin.set_verified(UNIT_HOST, verified({key_hash}))
    writer.write(b"request-2")
    await writer.drain()
    await reader.read(100)
    assert counts("connection", UNIT_HOST) == {"key_unverified": 1, "key_pinned": 1}
    writer.close()


async def test_enforce_closes_a_connection_with_a_key_outside_the_keyset_before_any_request_is_written(tls):
    server, context, _ = tls
    pin.set_verified(UNIT_HOST, verified({"ff" * 32}))
    pin.set_mode("enforce")
    with pytest.raises(ssl.SSLCertVerificationError) as refused:
        await exchange(server, context)
    assert isinstance(refused.value, pin.BackendKeyRefused)
    await asyncio.sleep(0.1)
    assert server.received == [], "the handshake completed and nothing was written after it"
    assert counts("connection", UNIT_HOST) == {"key_mismatch": 1}


async def test_enforce_refuses_a_connection_while_no_keyset_is_verified(tls):
    server, context, _ = tls
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendKeyRefused):
        await exchange(server, context)
    await asyncio.sleep(0.1)
    assert server.received == [] and counts("connection", UNIT_HOST) == {"key_unverified": 1}


async def test_enforce_stops_writing_on_an_open_connection_when_the_result_is_withdrawn(tls):
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash}))
    pin.set_mode("enforce")
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, ssl=context, server_hostname=UNIT_HOST)
    writer.write(b"request-1")
    await writer.drain()
    assert await reader.read(100) == b"ok:request-1"

    pin.set_rejected(UNIT_HOST, "quote_invalid", "unit")
    writer.write(b"request-2")
    try:
        await writer.drain()
    except (OSError, ssl.SSLError):
        pass
    await asyncio.sleep(0.1)
    assert server.received == [b"request-1"], "the second request never left the gateway"
    writer.close()


async def test_a_response_being_read_is_not_interrupted_when_the_result_is_withdrawn(tls):
    """The check runs before a write, never on a read: an answer in flight is read to its end."""
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash}))
    pin.set_mode("enforce")
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, ssl=context, server_hostname=UNIT_HOST)
    writer.write(b"request-1")
    await writer.drain()
    pin.set_rejected(UNIT_HOST, "quote_invalid", "unit")
    assert await reader.read(100) == b"ok:request-1"
    writer.close()


async def test_a_bug_in_the_connection_check_never_reaches_a_connection_in_report_and_refuses_in_enforce(tls, monkeypatch):
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash}))

    def broken(connection, state, when):
        raise RuntimeError("bug")

    monkeypatch.setattr(pin, "_judge", broken)
    await exchange(server, context)
    assert server.received == [b"request-1"]

    pin.set_mode("enforce")
    with pytest.raises(pin.BackendKeyRefused):
        await exchange(server, context, messages=(b"request-2",))
    await exchange(server, context, host="other.example", messages=(b"request-3",))
    await asyncio.sleep(0.1)
    assert server.received == [b"request-1", b"request-3"]


UNIT_API = f"https://{UNIT_HOST}:8443/v1"


def router_with(monkeypatch, *rows: dict) -> None:
    """The running router's deployment list, as the proxy module holds it."""
    proxy = ModuleType("litellm.proxy.proxy_server")
    listed = list(rows)
    proxy.llm_router = SimpleNamespace(registry=lambda: SimpleNamespace(all=lambda: listed))
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)


async def test_a_connection_that_passed_no_request_check_starts_the_verification(tls, monkeypatch):
    """A health check, or a router call kind without a pre-call step, reaches a backend nothing has verified
    yet. enforce refuses that connection; the verification it starts lets the next one through."""
    server, context, key_hash = tls
    router_with(monkeypatch, deployment("https://another.pin-test.inference.kubetee.ai/v1"), deployment(UNIT_API))
    fetched: list[str] = []

    async def fetch_and_verify(api_base: str) -> pin.Verified:
        fetched.append(api_base)
        return verified({key_hash})

    monkeypatch.setattr(pin, "_fetch_and_verify", fetch_and_verify)
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendKeyRefused):
        await exchange(server, context)
    await settle(UNIT_HOST)
    assert fetched == [UNIT_API], "the evidence route comes from the deployment that names this host"

    await exchange(server, context, messages=(b"request-2",))
    assert server.received == [b"request-2"]
    assert counts("connection", UNIT_HOST) == {"key_unverified": 1, "key_pinned": 1}
    assert counts("evidence", UNIT_HOST) == {"verified": 1}


async def test_a_backend_no_deployment_names_stays_unverified(tls, monkeypatch, world):
    clock, _ = world
    server, context, _ = tls
    router_with(monkeypatch, deployment("https://another.pin-test.inference.kubetee.ai/v1"))
    for _ in range(3):
        await exchange(server, context)  # report
    await settle(UNIT_HOST)
    assert counts("evidence", UNIT_HOST) == {"evidence_unavailable": 1}, "one attempt per pause, not one per connection"
    assert pin.standing(UNIT_HOST)["reason"] == "no deployment names this backend"
    pin.set_mode("enforce")
    with pytest.raises(pin.BackendKeyRefused):
        await exchange(server, context)


async def test_a_write_on_an_open_connection_renews_the_result_at_the_epoch_end(tls, monkeypatch, world):
    """A backend that only such connections reach still gets its result renewed once per epoch."""
    clock, _ = world
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash}), api_base=UNIT_API)
    fetched: list[str] = []

    async def fetch_and_verify(api_base: str) -> pin.Verified:
        fetched.append(api_base)
        return pin.Verified(
            pins=frozenset({key_hash}), epoch_id="next", issued_at=clock.now, valid_until=clock.now + 300, fresh=False,
            keyset_digest="sha256:" + "00" * 32,
        )

    monkeypatch.setattr(pin, "_fetch_and_verify", fetch_and_verify)
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port, ssl=context, server_hostname=UNIT_HOST)
    for message in (b"request-1", b"request-2"):
        writer.write(message)
        await writer.drain()
        await reader.read(100)
    assert fetched == []

    clock.now = KIMI_AT + 291  # the epoch of that result ended a second ago
    for message in (b"request-3", b"request-4"):
        writer.write(message)
        await writer.drain()
        await reader.read(100)
    await settle(UNIT_HOST)
    writer.close()
    assert fetched == [UNIT_API]
    assert len(server.received) == 4 and counts("connection", UNIT_HOST) == {"key_pinned": 1}


def test_a_write_that_is_the_first_call_on_a_connection_is_checked_first(tls):
    """The handshake left to the first write: it is completed and judged before anything is written."""
    server, context, key_hash = tls
    pin.set_mode("enforce")  # and no verified keyset: nothing may be written
    for send in ("sendall", "write"):
        with socket.create_connection(("127.0.0.1", server.port)) as raw:
            connection = context.wrap_socket(raw, server_hostname=UNIT_HOST, do_handshake_on_connect=False)
            with pytest.raises(pin.BackendKeyRefused):
                getattr(connection, send)(b"request-without-a-handshake-call")
            connection.close()
    time.sleep(0.1)
    assert server.received == []
    assert counts("connection", UNIT_HOST) == {"key_unverified": 2}

    pin.set_verified(UNIT_HOST, verified({key_hash}))
    with socket.create_connection(("127.0.0.1", server.port)) as raw:
        connection = context.wrap_socket(raw, server_hostname=UNIT_HOST, do_handshake_on_connect=False)
        connection.sendall(b"request-1")
        assert connection.recv(100) == b"ok:request-1"
        connection.close()
    assert server.received == [b"request-1"]
    assert counts("connection", UNIT_HOST) == {"key_unverified": 2, "key_pinned": 1}


def test_a_memory_bio_write_before_the_handshake_raises_what_the_write_itself_would(tls):
    _, context, _ = tls
    pin.set_mode("enforce")
    outgoing = ssl.MemoryBIO()
    connection = context.wrap_bio(ssl.MemoryBIO(), outgoing, server_hostname=UNIT_HOST)
    with pytest.raises(ssl.SSLWantReadError):
        connection.write(b"request-before-the-handshake")
    assert b"request-before-the-handshake" not in outgoing.read()
    assert pin.outcome_counts() == {}


async def test_every_backend_evidence_fetch_of_the_gateway_is_the_named_exemption(monkeypatch):
    """``kubetee_attestation._fetch_backend_evidence`` builds its client inside the exemption, whoever calls
    it (a verification, a client's nonce, the epoch path); without the setting it runs as it always did."""
    import httpx

    seen: list[bool] = []

    class Client:
        def __init__(self, **kwargs) -> None:
            seen.append(pin.attached(pin.attach(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *error) -> None:
            return None

        async def get(self, url, params=None):
            return SimpleNamespace(raise_for_status=lambda: None, content=b'{"quote": "00"}')

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    assert await att._fetch_backend_evidence("https://unit.invalid/attest") == {"quote": "00"}
    assert await att._fetch_backend_evidence("https://unit.invalid/attest", nonce=NONCE) == {"quote": "00"}
    assert seen == [False, False]
    assert pin.attached(pin.attach(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))), "and only inside the fetch"

    monkeypatch.setattr(att, "_BACKEND_PIN", None)
    assert await att._fetch_backend_evidence("https://unit.invalid/attest") == {"quote": "00"}
    assert seen == [False, False, True], "without the setting nothing is exempted: nothing is attached anywhere"


def test_the_evidence_fetch_exemption_is_scoped_to_its_block(tls):
    _, context, _ = tls
    plain = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with pin.evidence_fetch_exemption():
        assert not pin.attached(pin.attach(plain))
    assert pin.attached(pin.attach(plain)) and pin.attached(context)


async def test_a_host_outside_the_inference_domain_is_not_checked(tls):
    server, context, _ = tls
    pin.set_mode("enforce")
    await exchange(server, context, host="other.example")
    assert server.received == [b"request-1"] and pin.outcome_counts() == {}


def test_blocking_sockets_run_the_same_check(tls):
    server, context, key_hash = tls
    pin.set_verified(UNIT_HOST, verified({key_hash}))
    with socket.create_connection(("127.0.0.1", server.port)) as raw:
        with context.wrap_socket(raw, server_hostname=UNIT_HOST) as connection:
            connection.sendall(b"request-1")
            assert connection.recv(100) == b"ok:request-1"
    assert counts("connection", UNIT_HOST) == {"key_pinned": 1}

    pin.set_verified(UNIT_HOST, verified({"ff" * 32}))
    pin.set_mode("enforce")
    with socket.create_connection(("127.0.0.1", server.port)) as raw:
        with pytest.raises(pin.BackendKeyRefused):
            context.wrap_socket(raw, server_hostname=UNIT_HOST)
    time.sleep(0.1)
    assert server.received == [b"request-1"]


def test_the_check_runs_on_uvloop_connections_too(tls):
    import uvloop  # the gateway image serves on uvloop: a missing uvloop is a failure here, not a skip

    server, context, key_hash = tls

    async def run() -> None:
        pin.set_verified(UNIT_HOST, verified({key_hash}))
        await exchange(server, context)
        pin.set_verified(UNIT_HOST, verified({"ff" * 32}))
        pin.set_mode("enforce")
        with pytest.raises(ssl.SSLError):
            await exchange(server, context, messages=(b"request-2",))
        await asyncio.sleep(0.1)

    with asyncio.Runner(loop_factory=uvloop.new_event_loop) as runner:
        runner.run(run())
    assert server.received == [b"request-1"]
    assert counts("connection", UNIT_HOST) == {"key_pinned": 1, "key_mismatch": 1}


def _hook(monkeypatch, ca: str, attach_to: str = "east-west") -> None:
    """``ssl.create_default_context`` as sitecustomize replaces it, or a faulty variant of it."""
    site = ModuleType("sitecustomize")
    site._CA = ca
    original = ssl.create_default_context

    def hooked(*args, **kwargs):
        context = original(*args, **kwargs)
        if attach_to == "every" or (attach_to == "east-west" and kwargs.get("cafile") == ca):
            pin.attach(context)
        return context

    hooked.__module__ = "sitecustomize"
    monkeypatch.setitem(sys.modules, "sitecustomize", site)
    monkeypatch.setattr(ssl, "create_default_context", hooked)


def test_the_start_up_assertion_builds_the_context_the_way_the_clients_do(monkeypatch, tmp_path):
    ca = str(support.Authority(tmp_path).ca_file)
    monkeypatch.setenv(pin.MODE_ENV, "report")
    monkeypatch.setattr(att, "_BACKEND_PIN", None)
    with pytest.raises(RuntimeError, match="pre-call step"):
        pin.assert_from_env()
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    monkeypatch.setitem(sys.modules, "sitecustomize", ModuleType("sitecustomize"))
    with pytest.raises(RuntimeError, match="TLS context hook"):
        pin.assert_from_env()

    _hook(monkeypatch, ca)
    summary = pin.assert_from_env()
    assert summary.startswith("KUBETEE_BACKEND_PIN=report; dcap-qvl 0.7.1; collateral https://api.trustedservices.intel.com; TCB policy {")
    assert summary.endswith("reference registry signature not checked (no key configured)")

    monkeypatch.setenv(tq.POLICY_ENV, '{"allow_status": ["Revoked"]}')
    with pytest.raises(ValueError):
        pin.assert_from_env()


@pytest.mark.parametrize(
    ("attach_to", "ca_present", "message"),
    [
        ("nothing", True, "did not attach to the east-west TLS context"),
        ("every", True, "other than the east-west one"),
        ("east-west", False, "east-west CA file is not in place"),
    ],
)
def test_the_start_up_assertion_refuses_a_check_that_is_not_where_it_belongs(monkeypatch, tmp_path, attach_to, ca_present, message):
    ca = str(support.Authority(tmp_path).ca_file) if ca_present else str(tmp_path / "absent" / "ca.pem")
    monkeypatch.setenv(pin.MODE_ENV, "report")
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    _hook(monkeypatch, ca, attach_to)
    with pytest.raises(RuntimeError, match=message):
        pin.assert_from_env()


def test_enforce_does_not_start_without_the_registry_key(monkeypatch, tmp_path):
    monkeypatch.setenv(pin.MODE_ENV, "enforce")
    pin.set_mode("enforce")
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    _hook(monkeypatch, str(support.Authority(tmp_path).ca_file))
    with pytest.raises(RuntimeError, match="KUBETEE_REGISTRY_PUBLIC_KEY"):
        pin.assert_from_env()
    monkeypatch.setattr(att, "_REGISTRY_PUBLIC_KEY_B64", "configured-key")
    assert pin.assert_from_env().endswith("reference registry signature checked")


# ------------------------------------------------------------------------- the entrypoint line, as the image runs it


def _entrypoint_line() -> str:
    lines = [
        match.group(1)
        for raw in (OVERLAY / "kubetee-entrypoint.sh").read_text().splitlines()
        if (match := re.match(r"^\s*/app/\.venv/bin/python -c '([^']*)'\s*$", raw)) and "kubetee_backend_pin" in match.group(1)
    ]
    assert len(lines) == 1, lines
    return lines[0]


def _run_entrypoint_line(tmp_path, value: str | None, **extra: str) -> subprocess.CompletedProcess:
    """The entrypoint's backend pin line in a fresh interpreter whose sitecustomize is the overlay's."""
    env = {name: v for name, v in os.environ.items() if not name.startswith("KUBETEE_BACKEND")}
    env["PYTHONPATH"] = os.pathsep.join([str(OVERLAY), os.environ.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The east-west directory as the entrypoint leaves it before this line runs; any CA file serves.
    env["KUBETEE_EASTWEST_DIR"] = str(tmp_path)
    if not (tmp_path / "ca.pem").exists() and extra.pop("_east_west_ca", "present") == "present":
        support.Authority(tmp_path)
    env.pop("KUBETEE_REGISTRY_PUBLIC_KEY", None)
    if value is not None:
        env[pin.MODE_ENV] = value
    env.update(extra)
    code: Final = extra.pop("_code", None) or _entrypoint_line()
    env.pop("_code", None)
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)


_WITHOUT_THE_SETTING: Final = """
import os, ssl, sys
import sitecustomize, kubetee_attestation
assert sitecustomize.__file__.startswith(os.environ["OVERLAY"]), sitecustomize.__file__
loaded = sorted(name for name in ("kubetee_backend_pin", "kubetee_tdx_quote", "dcap_qvl") if name in sys.modules)
assert loaded == [], loaded
assert sitecustomize._backend_pin is None and kubetee_attestation._BACKEND_PIN is None
context = ssl.create_default_context(cafile=sitecustomize._CA)
assert context.sslobject_class is ssl.SSLObject and context.sslsocket_class is ssl.SSLSocket
print("stock")
"""


def test_a_gateway_that_does_not_set_the_variable_loads_nothing_and_attaches_nothing(tmp_path):
    """Unset: neither module nor the verification library is imported, the east-west TLS context keeps the
    stock connection classes, and the two hooks in the attestation module see no pin module."""
    result = _run_entrypoint_line(tmp_path, None, _code=_WITHOUT_THE_SETTING, OVERLAY=str(OVERLAY))
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("stock")


@pytest.mark.parametrize("value", ["off", ""])
def test_off_or_empty_imports_the_module_and_attaches_nothing(tmp_path, value):
    code = _WITHOUT_THE_SETTING.replace(
        'assert loaded == [], loaded\nassert sitecustomize._backend_pin is None and kubetee_attestation._BACKEND_PIN is None',
        'assert loaded == ["kubetee_backend_pin"], loaded\nassert sitecustomize._backend_pin.mode() == "off"',
    )
    assert code != _WITHOUT_THE_SETTING
    result = _run_entrypoint_line(tmp_path, value, _code=code, OVERLAY=str(OVERLAY))
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("stock")


REGISTRY_KEY = base64.urlsafe_b64encode(bytes(32)).decode().rstrip("=")  # a well-formed key value; nothing is verified with it here


@pytest.mark.parametrize(("value", "extra"), [("report", {}), ("enforce", {"KUBETEE_REGISTRY_PUBLIC_KEY": REGISTRY_KEY})])
def test_the_entrypoint_line_passes_with_the_overlays_own_sitecustomize(tmp_path, value, extra):
    result = _run_entrypoint_line(tmp_path, value, **extra)
    assert result.returncode == 0, result.stderr[-2000:]
    assert f"kubetee: KUBETEE_BACKEND_PIN={value}; dcap-qvl 0.7.1; collateral https://api.trustedservices.intel.com" in result.stdout


@pytest.mark.parametrize(
    ("value", "extra", "message"),
    [
        ("enforce", {}, "KUBETEE_REGISTRY_PUBLIC_KEY"),
        ("report", {"_east_west_ca": "absent"}, "east-west CA file is not in place"),
    ],
)
def test_the_entrypoint_line_stops_the_start_when_something_it_needs_is_missing(tmp_path, value, extra, message):
    result = _run_entrypoint_line(tmp_path, value, **extra)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr and message in result.stderr


def test_the_entrypoint_line_passes_when_the_setting_is_off(tmp_path):
    result = _run_entrypoint_line(tmp_path, "off")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "kubetee: KUBETEE_BACKEND_PIN=off" in result.stdout


@pytest.mark.parametrize(
    ("value", "extra"),
    [
        ("audit", {}),
        ("Report", {}),
        ("report", {tq.POLICY_ENV: '{"allow_status": ["Revoked"]}'}),
        ("report", {tq.POLICY_ENV: "{not json"}),
        ("enforce", {tq.COLLATERAL_URL_ENV: "http://pccs.internal.example"}),
    ],
)
def test_the_entrypoint_line_stops_the_start_on_an_unreadable_setting(tmp_path, value, extra):
    result = _run_entrypoint_line(tmp_path, value, **extra)
    assert result.returncode != 0
    assert "ValueError" in result.stderr


def test_the_entrypoint_runs_the_line_only_when_the_setting_is_present():
    text = (OVERLAY / "kubetee-entrypoint.sh").read_text()
    guard = 'if [ -n "${KUBETEE_BACKEND_PIN+set}" ]; then'
    assert text.count(guard) == 1
    assert text.index(guard) < text.index(_entrypoint_line()) < text.rindex("exec /app/docker-entrypoint.sh")
