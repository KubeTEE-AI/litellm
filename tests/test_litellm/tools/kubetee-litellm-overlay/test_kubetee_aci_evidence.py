# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence of Phala's and RedPill's TEE for the client (kubetee_aci_evidence), without the proxy.

Real documents: Phala's public attestation and two public session records (fixtures/phala_aci) go through the
checks written for RedPill, which runs the same service. A stand-in (aci_support.FakeAci) signs receipts for the
bytes it really received, for whole exchanges. The proxy tests are in test_kubetee_aci_evidence_proxy.py.
"""
from __future__ import annotations

import asyncio
import base64
import gc
import hashlib
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import aci_support as support  # noqa: E402
from aci_support import KEYS, MODEL, PHALA, REDPILL, FakeAci  # noqa: E402

sys.path.insert(0, str(support.OVERLAY / "client_checks"))

import check_provider_evidence as client_check  # noqa: E402
import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_proof as proof  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
META = json.loads((FIXTURES / "phala_aci/exchange.json").read_text())
ATTESTATION = (FIXTURES / "phala_aci/attestation.json").read_bytes()
CHAT = {"model": MODEL, "messages": [{"role": "user", "content": "SECRET-PROMPT"}]}


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(provider, "MODE", "on")
    aci._calls.clear()  # every test has a "call-1", which pytest keeps in the context the next test runs in


@pytest.fixture
def fake(monkeypatch) -> FakeAci:
    return support.install(monkeypatch)


# --- Phala's real documents -----------------------------------------------------------------------------------

def test_phalas_attestation_passes_with_the_tls_key_of_phalas_own_host():
    gateway = receipts.verify_attestation(ATTESTATION, META["nonce"], META["received_at"], PHALA)
    assert gateway.keyset_digest == META["keyset_digest"]
    assert gateway.tls_spki_sha256 == {META["tls_spki_sha256"]}
    # The keyset lists RedPill's hosts too: a connection to one is not a connection to the other.
    assert receipts.verify_attestation(ATTESTATION, META["nonce"], META["received_at"]).tls_spki_sha256.isdisjoint(
        gateway.tls_spki_sha256)


async def test_phalas_real_gateway_passes_the_quote_the_evidence_and_the_release_check(monkeypatch):
    """Everything but the receipt, on real bytes; only an answer on a Phala key has one of those."""
    tq = pytest.importorskip("kubetee_tdx_quote")
    pytest.importorskip("dcap_qvl")
    import kubetee_redpill_release as release
    from test_kubetee_redpill_quote import collateral
    from test_kubetee_redpill_release import RECORDED, signed_tag
    monkeypatch.delenv(receipts.TCB_POLICY_ENV, raising=False)
    monkeypatch.delenv(tq.COLLATERAL_URL_ENV, raising=False)
    real_quote, now = receipts.check_quote, float(META["received_at"])

    async def serve(_: str) -> bytes:
        return ATTESTATION

    async def quote(raw: bytes, expected: bytes, at: float) -> receipts.QuoteCheck:
        return await real_quote(raw, expected, at, collateral(clock=lambda: at))

    async def statements(_: str) -> tuple[int, bytes]:
        return 200, (RECORDED / "statements.json").read_bytes()
    monkeypatch.setattr(receipts.secrets, "token_hex", lambda size: META["nonce"])
    monkeypatch.setitem(receipts._other_releases, PHALA, release.Releases(PHALA, fetch=statements, verify=signed_tag))
    cache = receipts.AttestationCache(fetch=serve, clock=lambda: now, quote_check=quote, host=PHALA)
    gateway = await cache.get()
    assert gateway.quote.outcome == receipts.QUOTE_VERIFIED, gateway.quote.reason
    assert gateway.evidence.outcome == receipts.EVIDENCE_CONSISTENT, gateway.evidence.reason
    assert gateway.release == receipts.ReleaseCheck(receipts.RELEASE_MATCHES, f"signed release {META['release']}")


@pytest.mark.parametrize(("name", "expected"), [
    ("tinfoil", {"name": "tinfoil", "verifier_id": "private-ai-verifier/tinfoil/v1", "scope": "router", "claims": {
        "tee_attested": "asserted:hardware_proven", "tcb_up_to_date": "asserted:verifier_derived",
        "no_unattested_accelerators": "asserted:verifier_derived", "os_known_good": "unknown",
        "serving_software_known_good": "asserted:verifier_derived", "model_weights_provenance": "unknown"}}),
    ("privatemode", {"name": "privatemode", "verifier_id": "privatemode-proxy/co-deployed-contrast/v1",
                     "scope": "attested-compose-privatemode-proxy", "claims": {
                         "tee_attested": "asserted:verifier_derived", "tcb_up_to_date": "unknown",
                         "no_unattested_accelerators": "unknown", "os_known_good": "unknown",
                         "serving_software_known_good": "unknown", "model_weights_provenance": "unknown"}}),
])
def test_a_real_session_record_says_which_upstream_served_and_how_strong_its_evidence_is(name, expected):
    body = (FIXTURES / f"phala_aci/sessions/{META[name]}.json").read_bytes()
    found = receipts.check_session(META[name], body)
    assert found.outcome == receipts.SESSION_MATCHES and found.upstream == expected
    assert aci.upstream_attested(found.upstream) is (name == "tinfoil")


@pytest.mark.parametrize("claims", [None, [], {"tee_attested": None}, {"tee_attested": {"status": "asserted\r\nx: y"}},
                                    {"tee_attested": {"status": "asserted"}},
                                    {"tee_attested": {"status": ["asserted"], "source": "hardware_proven"}},
                                    {"tee_attested": {"status": "refuted", "source": "hardware_proven"}},
                                    {f"claim_{n}": {"status": "asserted"} for n in range(500)}])
def test_claims_of_another_form_never_count_as_attested_and_stay_short(claims):
    record = {**support.session_record(*support.PHALA_DIRECT), "claims": claims}
    found = receipts.check_session(receipts.sha256_hex(receipts.jcs(record)), json.dumps(record).encode())
    assert found.outcome == receipts.SESSION_MATCHES and not aci.upstream_attested(found.upstream)
    stated = json.dumps(found.upstream)
    assert len(stated) < 1_500 and "\\r" not in stated


# --- the two hosts are kept apart -----------------------------------------------------------------------------

async def test_each_host_is_asked_for_its_own_attestation_and_session(fake):
    for host in (PHALA, REDPILL):
        gateway = await receipts.attestations(host).get()
        assert gateway.tls_spki_sha256 == {fake.spki(host)}
        await receipts.sessions(host).read("0" * 64)
    assert fake.calls == {f"{host} {route}": 1 for host in (PHALA, REDPILL) for route in ("attestation", "sessions")}


async def test_phalas_checks_do_not_count_as_redpills(fake, caplog):
    before = receipts.refresh_failure_count(), receipts.outcome_counts(), receipts.fetch_failure_counts()
    fake.certificates[PHALA] = fake.certificates[REDPILL]
    fake.not_after = 0
    with caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        with pytest.raises(receipts.Rejected):
            await receipts.attestations(PHALA).get()
        with pytest.raises(receipts.Rejected):
            await receipts.fetch_receipt("rcpt-00000000", KEYS[PHALA], PHALA)
        await receipts.sessions(PHALA).read("0" * 64)
    assert (receipts.refresh_failure_count(), receipts.outcome_counts(), receipts.fetch_failure_counts()) == before
    assert caplog.records and not any("redpill" in line.getMessage() for line in caplog.records)


def test_no_receipt_url_of_either_host_is_logged():
    for host in (PHALA, REDPILL):
        line = logging.LogRecord("httpx", logging.INFO, "", 0, "HTTP Request: %s %s", (
            "GET", httpx.URL(f"https://{host}/v1/aci/receipts/rcpt-00000000")), None)
        assert not receipts._HIDE_RECEIPT_REQUESTS.filter(line)


# --- reading a session record for an answer that waits --------------------------------------------------------

async def test_reading_a_session_joins_a_check_that_already_runs_and_keeps_its_result():
    record = support.session_record(*support.PHALA_DIRECT)
    session_id, gate, fetched = receipts.sha256_hex(receipts.jcs(record)), asyncio.Event(), []

    async def fetch(asked: str) -> tuple[int, bytes]:
        fetched.append(asked)
        await gate.wait()
        return 200, json.dumps(record).encode()
    records = receipts.SessionRecords(fetch=fetch, clock=lambda: 0.0)
    records.note(session_id)
    readers = [asyncio.create_task(records.read(session_id)) for _ in range(3)]
    await asyncio.sleep(0)
    gate.set()
    for found in (*await asyncio.gather(*readers), await records.read(session_id)):
        assert found.outcome == receipts.SESSION_MATCHES and found.upstream["name"] == "phala-426"
    assert fetched == [session_id]


async def test_more_sessions_than_run_at_once_are_read_in_turn_and_the_minutes_bound_holds():
    fetched: list[str] = []

    async def fetch(asked: str) -> tuple[int, bytes]:
        fetched.append(asked)
        await asyncio.sleep(0)
        return 404, b""
    records = receipts.SessionRecords(fetch=fetch, clock=lambda: 0.0)
    ids = [f"{index:064x}" for index in range(receipts.SESSION_CHECKS_PER_MINUTE + 5)]
    found = await asyncio.gather(*(records.read(session_id) for session_id in ids))
    assert len(fetched) == receipts.SESSION_CHECKS_PER_MINUTE
    assert {item.outcome for item in found} == {receipts.SESSION_UNCHECKED}
    assert sum("too many" in item.reason for item in found) == 5


# --- one exchange ---------------------------------------------------------------------------------------------

class Request:
    """What LiteLLM's logging object is here: something that lives as long as the request."""


def client(host: str) -> httpx.AsyncClient:
    """The client of a row of this provider (redpill_tee)."""
    return httpx.AsyncClient(base_url=f"https://{host}/v1", headers={"Authorization": f"Bearer {KEYS[host]}"},
                             transport=receipts.ReceiptCapturingTransport(
                                 api_key=KEYS[host], enforce=False, on_demand=host == PHALA, note=aci.note_exchange))


def attempt(host: str, *, call_id: str = "call-1", request: Any = None, kind: str = "acompletion", **row: Any) -> None:
    """LiteLLM is about to call this provider (``async_pre_call_deployment_hook``)."""
    aci.note_call({"litellm_call_id": call_id, "litellm_logging_obj": request, "api_base": f"https://{host}/v1", **row}, kind)


async def call(host: str, *, call_id: str = "call-1", request: Any = None) -> httpx.Response:
    attempt(host, call_id=call_id, request=request)
    async with client(host) as http:
        return await http.post("/chat/completions", json=CHAT)


async def text_call(host: str, *, call_id: str = "call-1", request: Any = None) -> httpx.Response:
    attempt(host, call_id=call_id, request=request, kind="atext_completion")
    async with client(host) as http:
        return await http.post("/completions", json={"model": CHAT["model"], "prompt": "x"})


async def evidence_of(response: httpx.Response, call_id: str = "call-1") -> provider.ProviderEvidence | None:
    return await aci.provider_evidence(call_id, {name.lower(): value for name, value in response.headers.items()})


@pytest.mark.parametrize(("host", "name"), [(PHALA, "phala"), (REDPILL, "redpill")])
async def test_the_envelope_holds_what_the_receipt_and_the_connection_say(fake, host, name):
    request = Request()
    response = await call(host, request=request)
    found = await evidence_of(response)
    (seen,) = fake.inference
    assert (found.provider, found.kind, found.tee, found.verified) == (name, "aci-receipt/1", "tdx", True)
    assert found.label == ("gateway quote, signed release and receipt verified by this gateway; model upstream as stated "
                           "by the provider: private-ai-verifier/phala-direct/v1, scope model_instance")
    (exchange,) = found.facts["exchanges"]
    receipt, upstream = exchange.pop("receipt"), exchange.pop("upstream")
    sent_at = exchange.pop("sent_at")
    assert abs(sent_at - receipt["served_at"]) <= 2
    assert exchange.pop("model_files")["state"] == "not_checked"  # test_kubetee_model_files.py has the later answers
    assert exchange == {
        "host": host, "endpoint": "/v1/chat/completions", "status": 200, "answered": True, "verified": True,
        "outcome": receipts.PASSED, "tls_spki_sha256": fake.spki(host), "keyset_digest": fake.keyset_digest,
        "request_sha256": seen["request_sha256"], "response_sha256": seen["response_sha256"],
        "receipt_id": seen["receipt_id"],
        "session_id": next(e["session_id"] for e in receipt["event_log"] if e["type"] == "upstream.verified")}
    assert upstream == {"name": "phala-426", "verifier_id": "private-ai-verifier/phala-direct/v1", "scope": "model_instance",
                        "claims": {"tee_attested": "asserted:hardware_proven", "tcb_up_to_date": "asserted:hardware_proven",
                                   "model_weights_provenance": "unknown"}}
    assert receipt == json.loads(fake.receipts[seen["receipt_id"]])
    stated = json.dumps(found.facts)
    assert "SECRET" not in stated and KEYS[host] not in stated


async def test_the_receipt_in_the_envelope_still_verifies_after_the_header(fake):
    """The envelope carries it as JSON: its signature is over the canonical form, not over the bytes served."""
    request = Request()
    found = await evidence_of(await call(PHALA, request=request))
    text = provider.headers(found, 24_000)["X-KubeTEE-Backend-Evidence"]
    exchange = json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))["exchanges"][0]
    gateway = await receipts.attestations(PHALA).get()
    expected = receipts.Expectation(exchange["receipt_id"], exchange["endpoint"], MODEL, exchange["request_sha256"],
                                    exchange["response_sha256"], exchange["tls_spki_sha256"], exchange["sent_at"],
                                    exchange["sent_at"] + 1)
    assert receipts.verify_receipt(json.dumps(exchange["receipt"]).encode(), gateway, expected).session_id == exchange["session_id"]


async def test_nothing_is_fetched_for_a_phala_answer_nobody_asks_about(fake):
    request = Request()
    response = await call(PHALA, request=request)
    await receipts.drain()
    assert response.status_code == 200 and fake.inference[0]["accept_encoding"] == "identity"
    assert fake.calls == {f"{PHALA} /v1/chat/completions": 1}


async def test_redpills_own_check_and_the_clients_question_share_one_receipt_fetch(fake):
    request = Request()
    before = receipts.outcome_counts().get(receipts.PASSED, 0)
    assert (await evidence_of(await call(REDPILL, request=request))).verified
    await receipts.drain()
    assert fake.calls[f"{REDPILL} receipts"] == 1
    assert fake.calls[f"{REDPILL} sessions"] == 2  # one for what the record states, one for the files it shows
    assert receipts.outcome_counts()[receipts.PASSED] == before + 1


def wrong(kind: str, field: str, value: Any) -> Any:
    def change(receipt: dict[str, Any]) -> None:
        next(event for event in receipt["event_log"] if event["type"] == kind)[field] = value
    return change


async def refused(fake: FakeAci, host: str = PHALA) -> provider.ProviderEvidence:
    request = Request()
    found = await evidence_of(await call(host, request=request))
    assert found is not None and not found.verified
    label = provider.headers(found, 24_000)["X-KubeTEE-Backend-Attested"]
    assert label.startswith(f"not available (provider: {aci.PROVIDERS[host]}; ")
    return found


@pytest.mark.parametrize(("change", "outcome"), [
    (wrong("request.received", "body_hash", "sha256:" + "0" * 64), "request_hash_mismatch"),
    (wrong("response.returned", "body_hash", "sha256:" + "0" * 64), "response_hash_mismatch"),
    (wrong("upstream.verified", "result", "failed"), "upstream_not_verified"),
    (wrong("upstream.verified", "required", False), "upstream_not_required"),
    (lambda receipt: receipt.update(model="another/model"), "receipt_mismatch"),
    (lambda receipt: receipt.update(served_at=1), "served_at_out_of_window"),
])
async def test_a_receipt_for_anything_else_is_named_and_never_reads_as_attested(fake, change, outcome):
    fake.change = change
    found = await refused(fake)
    (exchange,) = found.facts["exchanges"]
    assert found.label == f"receipt check: {outcome}" and exchange["outcome"] == outcome
    assert (exchange["verified"], exchange["receipt"], exchange["session_id"], exchange["upstream"]) == (
        False, None, None, None)  # nothing that was not verified is stated


async def test_a_forged_signature_is_refused(fake):
    fake.break_signature = True
    assert (await refused(fake)).label == "receipt check: signature_invalid"


async def test_a_connection_to_another_key_is_refused(fake):
    fake.served[PHALA] = support.certificate(PHALA)
    assert (await refused(fake)).label == "receipt check: tls_key_not_attested"


async def test_no_receipt_is_no_evidence(fake):
    fake.receipt_status = 403
    assert (await refused(fake)).label == "receipt check: receipt_fetch_failed"


@pytest.mark.parametrize(("check", "result", "outcome"), [
    ("check_quote", receipts.QuoteCheck(receipts.QUOTE_INVALID, "x"), receipts.QUOTE_INVALID),
    ("check_evidence", receipts.EvidenceCheck(receipts.EVIDENCE_UNCHECKED, "x"), receipts.EVIDENCE_UNCHECKED),
    ("check_release", receipts.ReleaseCheck(receipts.WORKLOAD_DIFFERS, "x"), receipts.WORKLOAD_DIFFERS),
])
async def test_a_gateway_that_did_not_pass_its_own_checks_is_not_attested(fake, monkeypatch, check, result, outcome):
    async def answer(*_: Any) -> Any:
        return result
    monkeypatch.setattr(receipts, check, answer)
    found = await refused(fake)
    assert found.label == f"receipt check: {outcome}" and found.facts["exchanges"][0]["upstream"] is None


async def test_an_upstream_whose_tee_was_not_proven_by_hardware_is_named_and_not_attested(fake):
    fake.upstream = support.PRIVATEMODE
    found = await refused(fake)
    assert found.label == ("model upstream not attested by hardware, as stated by the provider: "
                           "privatemode-proxy/co-deployed-contrast/v1, scope not stated")
    (exchange,) = found.facts["exchanges"]
    assert exchange["outcome"] == "upstream_not_hardware_attested" and exchange["upstream"]["claims"]["tee_attested"] == (
        "asserted:verifier_derived")
    assert exchange["receipt"] is not None  # the receipt did verify


async def test_a_session_record_that_could_not_be_read_leaves_the_upstream_unknown(fake):
    fake.session_status = 404
    found = await refused(fake)
    assert found.label == "session record: session_record_unchecked"
    assert found.facts["exchanges"][0]["upstream"] is None


async def test_the_answer_does_not_wait_longer_than_the_bound_and_the_check_goes_on(fake, monkeypatch):
    monkeypatch.setattr(aci, "WAIT_SECONDS", 0.05)
    gate, real = asyncio.Event(), receipts.fetch_receipt

    async def slow(*args: Any, **more: Any) -> bytes:
        await gate.wait()
        return await real(*args, **more)
    monkeypatch.setattr(receipts, "fetch_receipt", slow)
    request = Request()
    response = await call(PHALA, request=request)
    found = await evidence_of(response)
    assert found.label == "receipt check: check_not_finished" and not found.verified
    gate.set()
    await receipts.drain()
    assert (await evidence_of(response)).verified


# --- every exchange of the call -------------------------------------------------------------------------------

async def test_an_attempt_that_failed_at_the_other_host_is_listed_and_its_connection_checked(fake):
    fake.fail[PHALA] = [503]
    request = Request()
    assert (await call(PHALA, request=request)).status_code == 503
    found = await evidence_of(await call(REDPILL, request=request))
    first, second = found.facts["exchanges"]
    assert found.verified and found.provider == "redpill"
    assert (first["host"], first["status"], first["answered"], first["verified"], first["outcome"]) == (
        PHALA, 503, False, True, receipts.NOT_APPLICABLE)
    assert first["receipt"] is None and first["request_sha256"] and second["answered"]


async def test_a_failed_attempt_on_a_key_that_is_not_attested_loses_the_label(fake):
    fake.served[PHALA], fake.fail[PHALA] = support.certificate(PHALA), [503]
    request = Request()
    await call(PHALA, request=request)
    found = await evidence_of(await call(REDPILL, request=request))
    assert not found.verified and found.label == "receipt check: tls_key_not_attested"
    assert [item["verified"] for item in found.facts["exchanges"]] == [False, True]


@pytest.mark.parametrize(("error", "listed"), [
    (httpx.ConnectError("x"), False), (httpx.ConnectTimeout("x"), False), (httpx.PoolTimeout("x"), False),
    (httpx.ReadTimeout("x"), True), (httpx.RemoteProtocolError("x"), True), (httpx.WriteError("x"), True)])
async def test_a_request_that_may_have_been_sent_is_listed_and_one_that_was_not_is_left_out(fake, error, listed):
    fake.fail[PHALA] = [error]
    request = Request()
    with pytest.raises(type(error)):
        await call(PHALA, request=request)
    found = await evidence_of(await call(REDPILL, request=request))
    assert found.verified is not listed and len(found.facts["exchanges"]) == 1 + listed
    if listed:
        assert found.label == "receipt check: no_answer" and found.facts["exchanges"][0]["status"] is None


async def test_a_call_inside_the_call_is_listed_with_it(fake):
    outer, inner = Request(), Request()
    aci.note_call({"litellm_call_id": "outer", "litellm_logging_obj": outer})
    await call(PHALA, call_id="inner", request=inner)
    served = await call(PHALA, call_id="outer", request=outer)
    assert len((await evidence_of(served, "outer")).facts["exchanges"]) == 2


@pytest.mark.parametrize("seen", [True, False])
async def test_a_call_of_the_gateway_itself_inside_the_call_is_not_listed(fake, seen):
    outer, inner = Request(), Request()
    aci.note_call({"litellm_call_id": "outer", "litellm_logging_obj": outer})
    with provider.apart():
        if seen:
            own = await call(PHALA, call_id="inner", request=inner)
            assert len((await evidence_of(own, "inner")).facts["exchanges"]) == 1  # it has a record of its own
        else:
            attempt(REDPILL, call_id="inner", request=inner)
    await call(PHALA, call_id="later", request=inner)  # a call inside the call, as before
    served = await call(PHALA, call_id="outer", request=outer)
    assert len((await evidence_of(served, "outer")).facts["exchanges"]) == 2


async def test_two_requests_never_share_a_record(fake):
    async def one(call_id: str) -> int:
        request = Request()
        found = await evidence_of(await call(PHALA, call_id=call_id, request=request), call_id)
        return len(found.facts["exchanges"])
    assert await asyncio.gather(*(asyncio.create_task(one(f"call-{n}")) for n in range(5))) == [1] * 5
    assert await one("call-late") == 1  # made in the context the others ran in


async def test_the_record_ends_with_the_request(fake):
    request = Request()
    response = await call(PHALA, request=request)
    assert "call-1" in aci._calls
    aci._chain.set(())
    del request
    gc.collect()
    assert "call-1" not in aci._calls and await evidence_of(response) is None


# --- which exchange the answer is of --------------------------------------------------------------------------

async def test_the_answer_is_found_by_its_receipt_id(fake):
    request = Request()
    first, second = await call(PHALA, request=request), await call(PHALA, request=request)
    for response, answered in ((first, [True, False]), (second, [False, True])):
        assert [item["answered"] for item in (await evidence_of(response)).facts["exchanges"]] == answered


async def test_without_a_receipt_id_only_a_single_answer_is_certain(fake):
    """LiteLLM keeps no upstream header of a text completion."""
    request = Request()
    await text_call(PHALA, request=request)
    assert (await aci.provider_evidence("call-1", {})).verified
    await text_call(PHALA, request=request)
    assert await aci.provider_evidence("call-1", {}) is None


async def test_a_missing_receipt_id_is_accepted_on_a_text_completion_only(fake):
    request = Request()
    await call(PHALA, request=request)
    assert await aci.provider_evidence("call-1", {}) is None


async def test_an_answer_whose_headers_are_known_and_name_no_receipt_has_no_evidence(fake):
    request = Request()
    await text_call(PHALA, request=request)
    assert await aci.provider_evidence("call-1", {"content-type": "application/json"}) is None


async def test_without_a_receipt_id_the_answer_of_a_call_inside_the_call_is_not_taken_for_it(fake):
    outer, inner = Request(), Request()
    aci.note_call({"litellm_call_id": "outer", "litellm_logging_obj": outer, "api_base": "https://other.example/v1"})
    await text_call(PHALA, call_id="inner", request=inner)
    assert await aci.provider_evidence("outer", {}) is None
    assert (await aci.provider_evidence("inner", {})).verified


# --- attempts this module cannot see --------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["acompletion", "aresponses", "anthropic_messages", None])
async def test_an_attempt_sent_by_a_client_that_does_not_report_leaves_no_evidence(fake, kind):
    """RedPill with its receipts off, or a route LiteLLM sends itself: the list would miss that request."""
    request = Request()
    attempt(REDPILL, request=request, kind=kind)
    assert await evidence_of(await call(PHALA, request=request)) is None


@pytest.mark.parametrize("seen", [True, False])
async def test_an_attempt_of_a_call_inside_the_call_has_to_be_seen_as_well(fake, seen):
    outer, inner = Request(), Request()
    aci.note_call({"litellm_call_id": "outer", "litellm_logging_obj": outer})
    if seen:
        await call(REDPILL, call_id="inner", request=inner)
    else:
        attempt(REDPILL, call_id="inner", request=inner)
    found = await evidence_of(await call(PHALA, call_id="outer", request=outer), "outer")
    assert (None if found is None else len(found.facts["exchanges"])) == (2 if seen else None)


async def test_an_attempt_that_still_runs_leaves_no_evidence(fake):
    request = Request()
    response = await call(PHALA, request=request)
    assert (await evidence_of(response)).verified
    attempt(REDPILL, request=request)
    assert await evidence_of(response) is None


async def test_an_attempt_at_another_provider_does_not_count(fake):
    request = Request()
    attempt("llm.chutes.ai", request=request)
    assert (await evidence_of(await call(PHALA, request=request))).verified


@pytest.mark.parametrize("kind", ["aresponses", "anthropic_messages"])
async def test_a_route_litellm_turns_into_a_chat_completion_is_seen_in_that_call(fake, kind):
    request = Request()
    attempt(PHALA, request=request, kind=kind, use_chat_completions_api=True)
    assert (await evidence_of(await call(PHALA, request=request))).verified


async def test_a_chat_call_of_such_a_row_has_to_be_seen_itself(fake):
    request = Request()
    attempt(REDPILL, request=request, use_chat_completions_api=True)
    assert await evidence_of(await call(PHALA, request=request)) is None


async def test_an_answer_of_another_receipt_or_a_receipt_id_used_twice_has_no_evidence(fake):
    fake.receipt_ids = ["rcpt-aaaaaaaa", "rcpt-aaaaaaaa"]
    request = Request()
    await call(PHALA, request=request)
    assert await aci.provider_evidence("call-1", {"x-receipt-id": "rcpt-bbbbbbbb"}) is None
    response = await call(PHALA, request=request)
    assert await evidence_of(response) is None


async def test_a_stream_has_no_evidence_before_its_end(fake):
    request = Request()
    aci.note_call({"litellm_call_id": "call-1", "litellm_logging_obj": request})
    async with client(PHALA) as http:
        async with http.stream("POST", "/chat/completions", json={**CHAT, "stream": True}) as response:
            assert await evidence_of(response) is None
    assert aci.hold_stream("call-1") is False


@pytest.mark.parametrize("kwargs", [{}, {"litellm_call_id": "call-1"}, {"litellm_logging_obj": Request()},
                                    {"litellm_call_id": 1, "litellm_logging_obj": Request()}])
async def test_an_exchange_outside_a_known_call_is_kept_nowhere(fake, kwargs):
    aci._chain.set(())
    aci.note_call(kwargs)
    async with client(PHALA) as http:
        assert (await http.post("/chat/completions", json=CHAT)).status_code == 200
    assert await aci.provider_evidence("call-1", {}) is None


@pytest.mark.parametrize("mode", ["off", "on"])
def test_a_call_without_parameters_is_no_failure(monkeypatch, mode):
    monkeypatch.setattr(provider, "MODE", mode)
    aci.note_call(None)


async def test_off_keeps_no_record(fake, monkeypatch):
    monkeypatch.setattr(provider, "MODE", "off")
    request = Request()
    response = await call(PHALA, request=request)
    assert "call-1" not in aci._calls and await evidence_of(response) is None


# --- the outcome is counted -----------------------------------------------------------------------------------

async def test_every_answer_asked_about_is_counted_and_a_failure_is_logged_without_content(fake, caplog):
    counted = dict(aci.outcome_counts())
    request = Request()
    with caplog.at_level(logging.INFO, logger="kubetee.provider_evidence"):
        await evidence_of(await call(PHALA, request=request))
        fake.break_signature = True
        await refused(fake)
    assert aci.outcome_counts()[("phala", receipts.PASSED)] == counted.get(("phala", receipts.PASSED), 0) + 1
    assert aci.outcome_counts()[("phala", "signature_invalid")] == counted.get(("phala", "signature_invalid"), 0) + 1
    (line,) = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert line == ("provider evidence: provider=phala outcome=signature_invalid "
                    "reason=receipt signature does not verify")


# --- the check a client makes (client_checks/check_provider_evidence.py), without the gateway's signature -------

async def received(host: str, call_id: str = "call-1") -> dict[str, Any]:
    """The envelope of one answer as a client reads it from the header."""
    request = Request()
    found = await evidence_of(await call(host, call_id=call_id, request=request), call_id)
    text = provider.headers(found, 24_000)["X-KubeTEE-Backend-Evidence"]
    return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))


@pytest.mark.parametrize("host", [PHALA, REDPILL])
async def test_a_client_checks_the_receipt_with_an_attestation_of_its_own(fake, host):
    envelope = await received(host)
    before, asked_with_key = len(fake.nonces), fake.calls[f"{host} receipts"]
    outside = client_check.Outside()
    (result,) = await client_check.check_provider(envelope, outside)
    assert (result.host, result.status, result.model) == (host, 200, MODEL)
    assert result.receipt_id == fake.inference[0]["receipt_id"] and result.upstream["scope"] == "model_instance"
    assert len(fake.nonces) == before + 1 and fake.nonces[-1] not in fake.nonces[:-1]
    assert fake.calls[f"{host} receipts"] == asked_with_key  # it holds no key of the provider


async def test_every_changed_copy_of_a_receipt_is_refused_by_the_client(fake):
    envelope = await received(PHALA)
    outside = client_check.Outside()
    await client_check.check_provider(envelope, outside)
    before = sum(fake.calls.values())
    assert dict(await client_check._negative_receipts(envelope, outside)) == {
        "the hash of another request": "request_hash_mismatch",
        "the hash of another answer": "response_hash_mismatch",
        "another TLS key": "tls_key_not_attested",
        "a receipt for another model": "signature_invalid",
        "another session": "envelope_differs_from_receipt",
        "another scope of the upstream": "upstream_mismatch"}
    assert sum(fake.calls.values()) == before  # the provider is not asked again


async def refusal(envelope: dict[str, Any], **more: Any) -> tuple[type, str]:
    with pytest.raises(client_check.Refused) as raised:
        await client_check.check_provider(envelope, client_check.Outside(), **more)
    return raised.type, raised.value.outcome


async def test_a_strict_client_refuses_an_upstream_by_its_scope_or_its_missing_hardware_proof(fake):
    envelope = await received(PHALA)
    await client_check.check_provider(envelope, client_check.Outside(), scope="model_instance")
    assert await refusal(envelope, scope="router") == (client_check.Refused, "upstream_scope")
    fake.upstream = support.PRIVATEMODE
    weak = await received(PHALA, "call-2")
    assert await refusal(weak) == (client_check.Refused, "upstream_not_hardware_attested")


async def test_the_client_does_not_take_the_gateways_word_for_a_receipt_that_failed(fake):
    fake.break_signature = True
    envelope = await received(PHALA)
    assert await refusal(envelope) == (client_check.Refused, "signature_invalid")
    envelope["exchanges"][0] |= {"verified": True, "outcome": receipts.PASSED}
    assert (await refusal(envelope))[0] is client_check.Refused


@pytest.mark.parametrize(("change", "kind", "outcome"), [
    ({"host": "attacker.example"}, "Refused", "host_unknown"),
    ({"status": None, "answered": False}, "Refused", "envelope_malformed"),
    ({"answered": False}, "Refused", "envelope_malformed")])
async def test_the_client_refuses_an_envelope_that_names_something_else(fake, change, kind, outcome):
    envelope = await received(PHALA)
    envelope["exchanges"][0] |= change
    assert await refusal(envelope) == (getattr(client_check, kind), outcome)


async def test_what_the_client_could_not_read_is_unverified_and_not_refused(fake):
    envelope = await received(PHALA)
    fake.session_status = 404
    assert await refusal(envelope) == (client_check.Unverified, receipts.SESSION_UNCHECKED)
    fake.session_status = 200
    fake.not_after += 1  # another keyset now: the receipt's key is not in what the client can attest
    assert await refusal(envelope) == (client_check.Unverified, "keyset_changed")


async def test_the_client_refuses_a_gateway_that_does_not_pass_its_own_checks(fake, monkeypatch):
    envelope = await received(PHALA)

    async def differs(*_: Any) -> receipts.ReleaseCheck:
        return receipts.ReleaseCheck(receipts.WORKLOAD_DIFFERS, "another image")
    monkeypatch.setattr(receipts, "check_release", differs)
    assert await refusal(envelope) == (client_check.Refused, receipts.WORKLOAD_DIFFERS)


@pytest.mark.parametrize("outcome", [
    "check_not_finished", "receipt_fetch_failed", "fetch_queue_full", "verifier_backlog", "verifier_shutdown",
    "verifier_error", "keyset_unknown", "attestation_failed"])
async def test_a_receipt_the_gateway_could_not_check_is_unverified_and_not_refused(fake, outcome):
    """Exit status 2: nothing was found against the provider."""
    envelope = await received(PHALA)
    envelope["exchanges"][0] |= {"receipt": None, "outcome": outcome, "verified": False}
    assert await refusal(envelope) == (client_check.Unverified, outcome)


@pytest.mark.parametrize("outcome", ["signature_invalid", "request_hash_mismatch", "receipt_malformed", "anything else"])
async def test_a_receipt_the_gateway_refused_is_refused(fake, outcome):
    envelope = await received(PHALA)
    envelope["exchanges"][0] |= {"receipt": None, "outcome": outcome, "verified": False}
    assert await refusal(envelope) == (client_check.Refused, outcome)


async def test_a_receipt_from_before_the_clients_request_is_refused(fake):
    """The receipt is genuine and signed: only its time shows that it is of another request."""
    envelope, now = await received(PHALA), time.time()
    await client_check.check_provider(envelope, client_check.Outside(), asked_at=now)
    await client_check.check_provider(envelope, client_check.Outside(), asked_at=now + 50)  # clocks differ
    assert await refusal(envelope, asked_at=now + 3000) == (client_check.Refused, "older_than_the_request")


async def test_the_provider_named_has_to_be_the_one_of_the_host_that_answered(fake):
    envelope = await received(REDPILL)
    assert envelope["provider"] == "redpill"
    assert await refusal({**envelope, "provider": "phala"}) == (client_check.Refused, "provider_mismatch")


def asked(path: str, headers: dict[str, str]) -> Any:
    return client_check.Asked(path, {}, headers, "", "ab" * 32, b"", {})


def test_an_envelope_left_out_for_its_size_is_unverified_also_where_no_proof_comes_without_it():
    with pytest.raises(client_check.Unverified, match="envelope_left_out"):
        client_check.check_gateway(asked("/v1/completions", {
            "x-kubetee-proof-error": "no proof recipe for this route",
            "x-kubetee-backend-attested": "not available (provider: phala; evidence left out: too long)"}))


def test_the_provider_header_has_to_name_the_provider_of_the_envelope(monkeypatch):
    raw = json.dumps({"schema": client_check.SCHEMA, "kind": client_check.ACI, "provider": "phala", "exchanges": [{}]}).encode()
    monkeypatch.setattr(client_check, "check_statement", lambda _: {
        "backend_evidence_digest": hashlib.sha256(raw).hexdigest()})
    headers = {client_check.EVIDENCE: base64.urlsafe_b64encode(raw).decode().rstrip("="),
               f"{client_check.EVIDENCE}-schema": client_check.SCHEMA}
    for named in ({}, {"x-kubetee-provider": "phala"}):  # an encrypted answer has that header outside the encrypted part
        assert client_check.check_gateway(asked("/v1/chat/completions", {**headers, **named}))["provider"] == "phala"
    with pytest.raises(client_check.Refused, match="provider_mismatch"):
        client_check.check_gateway(asked("/v1/chat/completions", {**headers, "x-kubetee-provider": "redpill"}))


# --- what the checks of one provider may cost the other -------------------------------------------------------

async def test_receipt_fetches_of_one_host_never_take_the_places_of_the_other(fake, monkeypatch):
    """RedPill's enforce mode holds an answer for its receipt: Phala's gateway must not be able to delay it."""
    monkeypatch.setattr(receipts, "FETCH_CONCURRENCY", 2)
    await receipts.aclose()
    gate = asyncio.Event()

    async def fetch(receipt_id: str, api_key: str, host: str) -> tuple[int, bytes]:
        if host == PHALA:
            await gate.wait()
        return 200, b"{}"
    monkeypatch.setattr(receipts, "_fetch_once", fetch)
    held = [asyncio.create_task(receipts.fetch_receipt(f"rcpt-{n}", "key", PHALA)) for n in range(4)]
    await asyncio.sleep(0)
    assert await asyncio.wait_for(receipts.fetch_receipt("rcpt-redpill", "key", REDPILL), 1) == b"{}"
    pool = receipts._current().client._transport._pool._max_connections
    assert pool == 2 * (2 + receipts.SESSION_CONCURRENCY + 1)
    gate.set()
    await asyncio.gather(*held)


@pytest.mark.parametrize("content", [b'{"model": "m", "messages": []}', b"[]"])
async def test_a_request_refused_before_it_was_sent_costs_the_call_no_evidence(fake, monkeypatch, content):
    """In RedPill's enforce mode: no server had it, and another provider can still answer the call."""
    if content != b"[]":  # which cannot carry provider.aci_verified
        async def refused() -> tuple[str, str]:
            return "quote_invalid", "known"
        monkeypatch.setattr(receipts.ATTESTATIONS, "known_refusal", refused)
    request = Request()
    aci.note_call({"litellm_call_id": "refused", "litellm_logging_obj": request,
                   "api_base": f"https://{REDPILL}/v1"}, "acompletion")
    transport = receipts.ReceiptCapturingTransport(api_key=KEYS[REDPILL], enforce=True, note=aci.note_exchange)
    response = await transport.handle_async_request(httpx.Request(
        "POST", f"https://{REDPILL}/v1/chat/completions", content=content))
    assert response.status_code >= 400 and fake.inference == []
    assert aci._calls["refused"].whole() and aci._calls["refused"].exchanges == []


# --- the request the signature covers -------------------------------------------------------------------------

def sent(value: Any, request: Any) -> dict[str, Any]:
    return {"proxy_server_request": {"url": "http://gateway.test/v1/responses"}, "model": MODEL, "input": value,
            "litellm_logging_obj": request}


async def test_the_signature_covers_the_request_as_it_came_in(fake):
    """LiteLLM edits the items of ``input`` in place for the provider it tries: encrypted reasoning is taken out."""
    request = Request()
    data = sent([{"type": "reasoning", "encrypted_content": "x"}, {"role": "user", "content": "hello"}], request)
    client_side = proof.picked_request_digest(json.loads(json.dumps({"input": data["input"], "model": MODEL})), ("input", "model"))
    await proof.keep_evidence_request(data)
    del data["input"][0]
    assert proof.evidence_proof_inputs(data).request_digest == client_side
    assert proof.evidence_request_error(data) is None


async def test_a_request_that_was_not_kept_is_not_read_later():
    """After the answer it may no longer be the one the client sent, and reading it would hold the event loop."""
    for request in (None, Request()):
        data = sent("hello", request)
        assert proof.evidence_proof_inputs(data) is None and proof.evidence_request_error(data) is None
    await proof.keep_evidence_request(sent("hello", None))  # nothing to keep it by: no error


async def test_other_requests_run_while_a_request_is_hashed(monkeypatch):
    """The digest ends only once the event loop has done something else meanwhile."""
    others_ran, real = threading.Event(), proof.RequestDigest.finish

    def finish(work: Any) -> str:
        assert others_ran.wait(5), "the event loop stood still"
        return real(work)
    monkeypatch.setattr(proof.RequestDigest, "finish", finish)
    data = sent([[1234] * 512] * 2048, Request())
    keeping = asyncio.create_task(proof.keep_evidence_request(data))
    await asyncio.sleep(0.01)
    others_ran.set()
    await keeping
    assert proof.evidence_request_error(data) is None
    assert proof.evidence_proof_inputs(data).request_digest == proof._sha256_jcs({"input": data["input"], "model": MODEL})


@pytest.mark.parametrize("value", [[1234] * 300_000, [[1234] * 512] * 600, ["word"] * 100_000, "x" * 3_000_000,
                                   [{"content": "x" * 2_000_000}]])
def test_a_large_request_is_written_in_small_pieces(value):
    """One call into C over the whole request would hold every other thread, the event loop's too."""
    pieces = list(proof.jcs_pieces(value))
    assert max(map(len, pieces)) <= 6 * proof.PIECE
    assert "".join(pieces) == json.dumps(value, separators=(",", ":"))


def test_the_hash_is_fed_in_large_batches(monkeypatch):
    """hashlib lets go of the interpreter lock in every update, and every time the wait of the event loop's thread for
    its turn starts again: many short updates keep it out for as long as the digest takes."""
    fed: list[int] = []

    class Hash:
        def update(self, data: bytes) -> None:
            fed.append(len(data))

        def hexdigest(self) -> str:
            return ""
    request = {"input": [[1234] * 512] * 2048}
    monkeypatch.setattr(proof.hashlib, "sha256", Hash)
    proof.picked_request_digest(request, ("input",))
    assert sum(fed) == len(json.dumps(request, separators=(",", ":"))) and len(fed) > 1
    assert min(fed[:-1]) >= proof.HASHED_AT_ONCE >= 2**19


@pytest.mark.parametrize("value", [
    None, True, 0, -1, 1.0, 1e21, 1.5e-7, 2**53 - 1, 2**53, -(2**64), float("inf"), "", "é\u2028\"\\\n\x00😀", [], {}, [[]],
    [1, True, 2], [1, 2.0, None], [2**60, 1], ["a", 1], {"b": 1, "a": [1, {"c": "d"}]}, {"\U00010000": 1, "\uffff": 2},
    {"tuple": (1, "x", ())}, [0] * 5000, ["é"] * 5000, [[1, "a", {"b": [None, {}]}], 2] * 1500])
def test_the_pieces_are_the_canonical_form(value):
    assert "".join(proof.jcs_pieces(value)) == proof.jcs_json(value)


def nested(levels: int, value: Any, *, named: bool = False) -> Any:
    for _ in range(levels):
        value = {"a": value} if named else [value]
    return value


LARGE = ["x" * 500_000]  # more than what is hashed on the event loop


def steps(value: Any) -> int:
    return calls(lambda: [None for _ in proof.jcs_pieces(value)])


def calls(work: Any) -> int:
    """How often Python enters or resumes a function during ``work``."""
    count = 0

    def seen(_frame: Any, event: str, _arg: Any) -> None:
        nonlocal count
        count += event == "call"
    sys.setprofile(seen)
    try:
        work()
    finally:
        sys.setprofile(None)
    return count


@pytest.mark.parametrize("named", [False, True])
def test_the_work_does_not_grow_with_the_depth_of_the_request(named):
    """A small body can be nested as deep as the JSON reader allows: size times depth would be seconds of work."""
    flat = [1, "a"] * 2_000
    assert steps(nested(400, flat, named=named)) < 2 * steps(flat)


def test_a_request_deeper_than_pythons_stack_is_written():
    depth = 5 * sys.getrecursionlimit()
    try:
        written = "".join(proof.jcs_pieces(nested(depth, "x"))) == "[" * depth + '"x"' + "]" * depth
    except RecursionError:
        written = False
    assert written  # a plain bool: pytest would take minutes to print the values


async def test_the_digests_never_take_the_threads_others_need(monkeypatch):
    """The loop's own pool also looks up names for every new connection to a provider."""
    name_found, real = threading.Event(), proof.RequestDigest.finish

    def finish(work: Any) -> str:
        assert name_found.wait(5), "the default pool was taken"
        return real(work)
    monkeypatch.setattr(proof.RequestDigest, "finish", finish)
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))
    asked = [sent(LARGE, Request()) for _ in range(4)]
    keeping = [asyncio.create_task(proof.keep_evidence_request(data)) for data in asked]
    await asyncio.sleep(0.01)
    await asyncio.get_running_loop().run_in_executor(None, name_found.set)
    await asyncio.gather(*keeping)
    assert [proof.evidence_request_error(data) for data in asked] == [None] * 4


async def test_a_client_that_left_before_its_turn_costs_no_digest(monkeypatch):
    begun, go, made = threading.Event(), threading.Event(), []

    def finish(work: Any) -> str:
        made.append(work)
        begun.set()
        assert go.wait(5)
        return "sha256:"
    monkeypatch.setattr(proof.RequestDigest, "finish", finish)
    first, gone = [asyncio.create_task(proof.keep_evidence_request(sent(LARGE, Request()))) for _ in range(2)]
    assert await asyncio.to_thread(begun.wait, 5)
    gone.cancel()
    await asyncio.gather(gone, return_exceptions=True)
    go.set()
    await first
    await proof.keep_evidence_request(sent(LARGE, Request()))
    assert len(made) == 2


async def test_a_small_request_does_not_wait_for_a_large_one(monkeypatch):
    begun, small_done, real = threading.Event(), threading.Event(), proof.RequestDigest.finish

    def finish(work: Any) -> str:
        begun.set()
        assert small_done.wait(5), "the small request waited"
        return real(work)
    monkeypatch.setattr(proof.RequestDigest, "finish", finish)
    large, small = sent(LARGE, Request()), sent([{"role": "user", "content": "hello"}] * 50, Request())
    keeping = asyncio.create_task(proof.keep_evidence_request(large))
    assert await asyncio.to_thread(begun.wait, 5)
    await proof.keep_evidence_request(small)
    small_done.set()
    await keeping
    for data in (large, small):
        assert proof.evidence_proof_inputs(data).request_digest == proof._sha256_jcs(
            {"input": data["input"], "model": MODEL})


@pytest.mark.parametrize("value", [
    "x" * 3_000_000, "\x00" * 3_000_000, [1234] * 500_000, [1, "a"] * 100_000, [[]] * 100_000, [1.5] * 100_000,
    {str(n): n for n in range(100_000)}, [{str(n): n for n in range(100_000)}], {"k" * 3_000_000: 1}, ["word"] * 500_000,
    [{"role": "user", "content": "hello"}] * 50_000, [object()] * 10],
    ids=lambda value: f"{type(value).__name__}-{len(value)}")
def test_what_is_done_on_the_event_loop_is_bounded(value):
    """In text and in pieces: neither a long text nor many tiny items can hold it."""
    work = proof.RequestDigest({"input": value}, ("input",))
    count = calls(work.begin)
    assert count < 10 * proof.BRIEF_WORK
    assert sum(map(len, work.batch)) <= proof.BRIEF_TEXT + 6 * proof.PIECE and len(work.batch) <= proof.BRIEF_WORK


@pytest.mark.parametrize("around", [
    lambda inner: {"\x00": inner, **{str(n): 0 for n in range(1_000)}},
    lambda inner: {"\x00": inner, "k" * 60_000: 0},
    lambda inner: [inner, *range(1_000)],
    lambda inner: [inner, *["word"] * 1_000]], ids=["names", "long-name", "numbers", "texts"])
def test_work_that_writes_nothing_yet_counts_as_well(around):
    """The names of an object are sorted, and a list is looked through, before the first thing in it is written."""
    value: Any = 0
    for _ in range(300):
        value = around(value)
    work = proof.RequestDigest({"input": value}, ("input",))
    assert work.begin() is None
    assert "".join(work.batch).count("[") + "".join(work.batch).count("{") < 15
    assert work.finish() == proof.RequestDigest({"input": value}, ("input",)).finish()


async def test_an_address_that_cannot_be_read_costs_the_statement_only():
    data = {**sent("hello", Request()), "proxy_server_request": {"url": "http://[gateway/v1/responses"}}
    await proof.keep_evidence_request(data)
    assert proof.evidence_proof_inputs(data) is None


@pytest.mark.parametrize("value", ["a\ud83d", [10**400], {"a": object()}, ["x" * 500_000, "a\ud83d"], ["x" * 500_000, 10**400]],
                         ids=["surrogate", "number", "object", "surrogate-late", "number-late"])
async def test_a_request_that_cannot_be_hashed_goes_on_without_a_statement(value, caplog):
    data = sent(value, Request())
    await proof.keep_evidence_request(data)
    assert proof.evidence_proof_inputs(data) is None
    assert proof.evidence_request_error(data) == "the request could not be hashed"
    assert "a\ud83d" not in caplog.text and "could not be hashed" in caplog.text


@pytest.mark.parametrize(("verified", "label"), [
    (True, "not available (provider: phala; evidence left out, WHY)"),
    (False, "not available (provider: phala; receipt check: x; evidence left out, WHY)")])
def test_an_envelope_that_cannot_be_signed_is_left_out_whole(verified, label):
    made = provider.headers(provider.ProviderEvidence("phala", aci.KIND, "tdx", verified, "ok" if verified else "receipt check: x",
                                                      {"exchanges": []}), 8_000)
    assert provider.unsigned({"X-Other": "1", **made}, "WHY") == {"X-Other": "1", "X-KubeTEE-Backend-Attested": label}


def test_headers_without_a_providers_envelope_are_left_alone():
    own = {"X-KubeTEE-Backend-Attested": "tdx", "X-KubeTEE-Backend-Evidence-Schema": "kubetee.other.v1"}
    assert provider.unsigned(own, "WHY") == own
