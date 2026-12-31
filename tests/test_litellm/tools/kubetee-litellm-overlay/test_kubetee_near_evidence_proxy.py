# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""NEAR AI's checks and evidence, from the client's request to the headers, or the last chunk, of its answer.

The overlay loads as the image loads it, with KUBETEE_PROVIDER_EVIDENCE=on. Requests go through the real proxy app,
router and LiteLLM handlers to stand-ins for NEAR AI (``near_support``) and for Phala (``aci_support``), and the client's
check script reads what comes back. Each check by itself is tested in ``test_kubetee_near_evidence.py``.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_kubetee_aci_evidence_proxy as proxied  # noqa: E402 -- loads the overlay as the image does; the same gateway

import aci_support  # noqa: E402
import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_model_files  # noqa: E402
import kubetee_near_evidence as near  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_stream_evidence as stream_evidence  # noqa: E402
import near_support as support  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport  # noqa: E402

client = proxied.client
CHAT, TEXT, RESPONSES, ANTHROPIC = proxied.CHAT, proxied.TEXT, proxied.RESPONSES, proxied.ANTHROPIC
PHALA = proxied.PHALA
ATTESTED, PREFIX = "x-kubetee-backend-attested", proxied.PREFIX
STREAMED = proxied.STREAMED
BY_GATEWAY = ("provider-evidence (provider: near; NEAR gateway and model machines verified before the request; "
              "answer signed by NEAR's gateway)")
BY_MODEL = BY_GATEWAY.replace("NEAR's gateway)", "the model machines' key)")
NONE = "not available (provider: near)"


def near_row(name: str = "near", *, order: int | None = None, number: int = 1) -> dict[str, Any]:
    params: dict[str, Any] = {"model": f"openai/{support.GLM}", "api_base": f"{near.ORIGIN}/v1", "num_retries": 0,
                              "api_key": "os.environ/NEAR_API_KEY", "use_chat_completions_api": True}
    if order is not None:
        params["order"] = order
    return {"model_name": name, "litellm_params": params, "model_info": {
        "id": f"near-{number}", "tags": ["origin=near", "tee"], "allow_fail_open": False,
        "upstream_tracking": "receipt-forwarded-unverified"}}


class Both(proxied.Gateway):
    """The real proxy app over NEAR AI and Phala."""

    def __init__(self, fake: support.FakeNear, phala: aci_support.FakeAci) -> None:
        super().__init__(phala)
        self.near = fake
        self.phala = phala

    async def ask(self, path: str = CHAT, *, model: str = "near", **more: Any) -> client.Asked:
        return await super().ask(path, model=model, **more)

    def outside(self) -> client.Outside:
        """A client's own checks, which ask NEAR AI for a report of their own."""
        return client.Outside(near=near.Checks(verify=self.near.verify))


@pytest.fixture
def gateway(monkeypatch) -> Both:
    phala = aci_support.install(monkeypatch)
    fake = support.install(monkeypatch)

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        if request.url.host in receipts.HOSTS:
            response = await phala(request)
        else:
            support.as_the_handshake(fake, transport)
            response = await fake(request)
        response.request = request
        return response

    async def elsewhere(_transport: Any, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"LiteLLM's own client sent a request to {request.url.host}")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", elsewhere)
    monkeypatch.setenv("NEAR_API_KEY", support.ROW_KEY)
    monkeypatch.setenv("PHALA_AI_API_KEY", aci_support.KEYS[PHALA])
    monkeypatch.setattr(proxied.proxy_server, "master_key", proxied.MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [proxied.att.kubetee_attestation_logger, redpill_tee.redpill_tee_logger])
    monkeypatch.setattr(proxied.att, "_load_serving_key", lambda: proxied.SERVING_KEY)
    served = proxied.kubetee_binding.keyset_digest(proxied.kubetee_binding.keyset_from_cert_pem(proxied.PEM, "gateway.test"))
    monkeypatch.setattr(proxied.att, "_served_keyset_digest", lambda: served)
    monkeypatch.setattr(near, "RECEIPT_AGAIN", 0.01)
    proxied.serve(monkeypatch, near_row(), near_row("both", order=1), proxied.row(PHALA, "both", order=2),
                  near_row("twice", order=1), near_row("twice", order=2, number=2))
    return Both(fake, phala)


def status_of(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.text


async def post(gateway: Both, model: str, path: str = CHAT, **body: Any) -> httpx.Response:
    return await gateway.post(path, json.dumps({"model": model, **proxied.BODIES[path], **body}).encode(),
                              {"content-type": "application/json", "X-KubeTEE-Proof": proxied.NONCE})


async def checked_ahead() -> None:
    """What the proxy app does beside the requests (``kubetee_near_evidence.Ahead``)."""
    await near.CHECKS.look(support.GLM)


# --- a verified answer -------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("signer", "label"), [("gateway", BY_GATEWAY), ("model", BY_MODEL)])
@pytest.mark.parametrize("path", [CHAT, RESPONSES, ANTHROPIC])
async def test_a_client_that_asks_gets_the_checked_machines_and_the_receipt(gateway, capsys, path, signer, label):
    gateway.near.signer = signer
    asked = await gateway.ask(path)
    (seen,) = gateway.near.chats
    assert support.ANSWER in asked.body and seen["path"] == CHAT
    assert (asked.headers["x-kubetee-provider"], asked.headers[ATTESTED]) == ("near", label)
    envelope = client.check_gateway(asked)
    (exchange,), (checked,) = envelope["exchanges"], envelope["checks"]
    assert (envelope["kind"], envelope["provider"]) == ("near-receipt/1", "near")
    assert (exchange["request_sha256"], exchange["response_sha256"]) == (seen["request_sha256"], seen["response_sha256"])
    assert (exchange["receipt"]["signed_by"], exchange["answered"], exchange["check"]) == (signer, True, 0)
    assert checked["nonce"] in gateway.near.nonces and checked["machines"]["count"] == 2
    (result,) = await client.check_provider(envelope, gateway.outside(), asked_at=asked.asked_at)
    assert (result.receipt_id, result.signed_by) == ("chatcmpl-1", signer)
    client._print_near(result)
    said = capsys.readouterr().out
    assert "GPUs [8, 8], as stated by NEAR AI and not checked here" in said and "the oldest entry of each log is from 2026-09-21, 2026-09-21; 0 start" in said
    text = json.dumps(envelope)
    assert "SECRET" not in text and support.ROW_KEY not in text


async def test_every_changed_copy_is_refused(gateway):
    asked, outside = await gateway.ask(), gateway.outside()
    await client.check_provider(client.check_gateway(asked), outside)
    refused = dict(await client.negative_runs(asked, outside))
    assert len(refused) == 8 and "accepted" not in refused.values(), refused
    assert refused["a running file that is not on the list"] == "not_listed"


async def test_a_client_that_checks_machines_that_no_longer_pass_refuses(gateway):
    envelope = client.check_gateway(await gateway.ask())
    gateway.near.machines[1].kms = "9" * 64
    with pytest.raises(client.Refused, match="not_listed"):
        await client.check_provider(envelope, gateway.outside())
    gateway.near.machines[1].kms = support.KMS
    for machine in gateway.near.machines:
        machine.key = support.SigningKey("the next key")
    gateway.near.gateway.key = support.SigningKey("the next gateway key")
    with pytest.raises(client.Unverified, match="signing_key_changed"):
        await client.check_provider(envelope, gateway.outside())
    gateway.near.reports = [500]
    with pytest.raises(client.Unverified, match="report_unavailable"):
        await client.check_provider(envelope, gateway.outside())
    gateway.near.named_spki = "4" * 64  # a genuine report that came from another server than the one it is about
    with pytest.raises(client.Unverified, match="report_unavailable.*another TLS key"):
        await client.check_provider(envelope, gateway.outside())


async def test_a_client_is_told_when_the_machines_or_the_gateway_have_another_key_by_now(gateway, capsys):
    """A receipt of NEAR AI's gateway holds without the machines' key, so a new one there is no refusal, but it is said."""
    asked = await gateway.ask()
    envelope = client.check_gateway(asked)
    (same,) = await client.check_provider(envelope, gateway.outside())
    client._print_near(same)
    assert "another signing key" not in capsys.readouterr().out
    for machine in gateway.near.machines:
        machine.key = support.SigningKey("the next key")
    (later,) = await client.check_provider(envelope, gateway.outside())
    client._print_near(later)
    assert ("the machines checked now have another signing key than those of the answer: what is said above is of the "
            "machines of now") in capsys.readouterr().out
    gateway.near.certificate, gateway.near.spki = aci_support.certificate(near.HOST)
    with pytest.raises(client.Unverified, match="tls_key_changed"):
        await client.check_provider(envelope, gateway.outside())
    (exchange,) = envelope["exchanges"]  # a key that the gateway's own check does not name is refused all the same
    with pytest.raises(client.Refused, match="tls_key_not_attested") as refused:
        await client.check_provider({**envelope, "exchanges": [{**exchange, "tls_spki_sha256": "4" * 64}]}, gateway.outside())
    assert not isinstance(refused.value, client.Unverified)


async def test_the_check_in_the_envelope_is_of_the_gateway_that_answered(gateway):
    """NEAR AI has more than one gateway, each with keys of its own, and they do not change together."""
    first = gateway.near.certificate, gateway.near.spki, gateway.near.gateway.key
    await checked_ahead()
    gateway.near.certificate, gateway.near.spki = aci_support.certificate(near.HOST)
    gateway.near.gateway.key = support.SigningKey("the second gateway")
    near.CHECKS._state(support.GLM).next_at = 0.0
    await checked_ahead()
    gateway.near.certificate, gateway.near.spki, gateway.near.gateway.key = first
    asked = await gateway.ask()
    assert gateway.near.calls["report"] == 2 and asked.headers[ATTESTED] == BY_GATEWAY
    envelope = client.check_gateway(asked)
    (exchange,), (checked,) = envelope["exchanges"], envelope["checks"]
    assert exchange["tls_spki_sha256"] == checked["tls_spki_sha256"] == first[1]
    assert checked["gateway"]["signing_address"] == first[2].address and checked["nonce"] == gateway.near.nonces[0]
    await client.check_provider(envelope, gateway.outside())


async def test_an_encrypted_request_gets_its_evidence_in_the_encrypted_part(gateway):
    asked, wire = await gateway.ask_encrypted(model="near")
    assert not any(name.startswith(PREFIX) for name in wire.headers) and asked.headers[ATTESTED] == BY_GATEWAY
    await client.check_provider(client.check_gateway(asked), gateway.outside())


async def test_a_client_that_does_not_ask_gets_the_checked_machines_and_no_receipt_is_read(gateway):
    asked = await gateway.ask(headers={})
    await receipts.drain()
    assert support.ANSWER in asked.body and ATTESTED not in asked.headers
    assert gateway.near.calls["receipt"] == 0 and near.counts("requests") == {"sent_checked": 1}


async def test_two_clients_at_once_get_each_their_own_receipt(gateway):
    many = await asyncio.gather(*(gateway.ask(messages=[{"role": "user", "content": f"SECRET {n}"}]) for n in range(8)))
    hashes = {client.check_gateway(asked)["exchanges"][0]["request_sha256"] for asked in many}
    assert hashes == {seen["request_sha256"] for seen in gateway.near.chats} and len(hashes) == 8
    assert gateway.near.calls["report"] == 1


# --- a receipt that does not hold ----------------------------------------------------------------------------------

def text(change: Any) -> Any:
    return lambda fake: setattr(fake, "receipt_text", change)


OTHER = "0" * 64
BAD_RECEIPTS = {
    "for another answer": (text(lambda model, asked, answer: f"{asked}:{OTHER}"), "receipt_mismatch"),
    "for another request": (text(lambda model, asked, answer: f"{OTHER}:{answer}"), "receipt_mismatch"),
    "wrong signature": (lambda fake: setattr(fake, "change_receipt", lambda receipt: receipt.update(
        signature=support.SigningKey("another").sign(receipt["text"]))), "receipt_mismatch"),
    "no signature": (lambda fake: setattr(fake, "change_receipt", lambda receipt: receipt.pop("signature")), "receipt_mismatch"),
    "none for the answer": (lambda fake: setattr(fake, "receipt_answers", [
        {"error_code": "SIGNATURE_UNAVAILABLE", "message": "unit"}]), "receipt_unavailable"),
    "route down": (lambda fake: setattr(fake, "receipt_answers", [503]), "receipt_unavailable"),
    "route busy": (lambda fake: setattr(fake, "receipt_answers", [429]), "receipt_unavailable"),
    "no connection": (lambda fake: setattr(fake, "receipt_answers", [httpx.ConnectError("unit")]), "receipt_unavailable")}


@pytest.mark.parametrize("name", BAD_RECEIPTS)
@pytest.mark.parametrize("stream", [False, True])
async def test_a_receipt_that_does_not_hold_is_named_and_the_answer_still_comes(gateway, name, stream):
    harm, outcome = BAD_RECEIPTS[name]
    harm(gateway.near)
    asked = await gateway.ask(headers=STREAMED, stream=stream)
    assert support.ANSWER in asked.body
    if stream:
        said = client._data(client.events(asked.raw)[-2])["kubetee_evidence"]["attested"]
    else:
        said = asked.headers[ATTESTED]
        assert client.check_gateway(asked)["exchanges"][0]["verified"] is False
    assert said == f"not available (provider: near; receipt check: {outcome})"
    expected = client.Refused if outcome == "receipt_mismatch" else client.Unverified
    with pytest.raises(expected):
        await client.check_provider(client.check_stream(asked) if stream else client.check_gateway(asked), gateway.outside())


async def test_a_receipt_that_comes_a_moment_later_is_waited_for(gateway):
    gateway.near.receipt_misses = 3
    asked = await gateway.ask()
    assert asked.headers[ATTESTED] == BY_GATEWAY and gateway.near.calls["receipt"] == 4


@pytest.mark.parametrize("stream", [False, True])
async def test_an_answer_without_a_receipt_is_not_held_longer_than_the_limit(gateway, monkeypatch, stream):
    monkeypatch.setattr(aci, "WAIT_SECONDS", 0.2)
    monkeypatch.setattr(stream_evidence, "WAIT_SECONDS", 0.2)
    gateway.near.receipt_misses = 10 ** 6
    asked = await asyncio.wait_for(gateway.ask(headers=STREAMED, stream=stream), 5)
    assert support.ANSWER in asked.body
    said = client._data(client.events(asked.raw)[-2])["kubetee_evidence"]["attested"] if stream else asked.headers[ATTESTED]
    assert said == "not available (provider: near; receipt check: receipt_unavailable)"


# --- without a pass --------------------------------------------------------------------------------------------------

def unlisted(fake: support.FakeNear) -> None:
    fake.change_list = lambda document: document["images"].pop("alpine")


NO_PASS = {
    "a file that is not listed": unlisted,
    "report route down": lambda fake: fake.reports.extend([500] * 9),
    "report route busy": lambda fake: fake.reports.extend([429] * 9),
    "no TDX quote": lambda fake: setattr(fake, "change_report", lambda report: report["model_attestations"][0].update(intel_quote="")),
    "another TLS key": lambda fake: setattr(fake, "named_spki", "4" * 64),
    "no connection": lambda fake: fake.answers.append(httpx.ConnectTimeout("unit")),
    "no machine for the key": lambda fake: fake.answers.append(421)}
ASKED = ("no machine for the key", "no connection")  # the others are known before a request would be sent


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", NO_PASS)
async def test_the_next_provider_gets_the_request_when_the_check_does_not_pass(gateway, name, stream):
    NO_PASS[name](gateway.near)
    await checked_ahead()
    response = await post(gateway, "both", stream=stream)
    assert response.status_code == 200 and aci_support.ANSWER in response.text
    assert len(gateway.near.chats) == (1 if name in ASKED else 0)
    assert (response.headers["x-kubetee-provider"], response.headers["x-litellm-model-id"]) == ("phala", "row-inference.phala.com-both")
    if not stream:  # its own evidence is whole: nothing of NEAR AI is in it
        assert response.headers[ATTESTED] == proxied.VERIFIED.format("phala")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, RESPONSES, ANTHROPIC])
async def test_without_a_result_yet_the_next_provider_gets_the_request_at_once(gateway, path, stream):
    """The report comes only when the answer is there: a request that waited for it would not end."""
    answered = asyncio.Event()
    gateway.near.reports = [answered.wait]
    response = await asyncio.wait_for(post(gateway, "both", path, stream=stream), near.REQUEST_WAIT)
    assert response.headers["x-kubetee-provider"] == "phala" and near.counts("waits") == {} and gateway.near.chats == []
    answered.set()
    await receipts.drain()
    assert (await post(gateway, "both", path, stream=stream)).headers["x-kubetee-provider"] == "near"


async def test_with_no_other_provider_after_it_a_request_waits_for_the_result(gateway, monkeypatch):
    for model in ("near", "twice"):  # the second has another row of NEAR AI: that is no other provider
        monkeypatch.setattr(near, "CHECKS", near.Checks(verify=gateway.near.verify))
        assert (await post(gateway, model)).headers["x-kubetee-provider"] == "near"
    assert near.counts("waits") == {"admitted": 2}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, RESPONSES, ANTHROPIC])
@pytest.mark.parametrize("name", NO_PASS)
async def test_without_a_next_provider_the_client_gets_an_error_and_nothing_was_sent(gateway, name, path, stream):
    NO_PASS[name](gateway.near)
    response = await post(gateway, "near", path, stream=stream)
    assert response.status_code >= (408 if name == "no connection" else 500) and support.ANSWER not in response.text, response.text
    assert "near.ai" not in response.text and proxied.PROMPT not in response.text
    assert len(gateway.near.chats) == (1 if name in ASKED else 0)


NOT_SENT = "The upstream provider's attestation did not pass this gateway's check. The request was not sent to it."
NO_MACHINE = ("The provider's gateway found no machine with the key this gateway checked, and did not answer the request.")
CHAT_ONLY = "This endpoint is not available for this model: its requests are sent as chat completions only."


@pytest.mark.parametrize("path", [CHAT, RESPONSES, ANTHROPIC])
@pytest.mark.parametrize(("name", "said"), [("a file that is not listed", NOT_SENT), ("no machine for the key", NO_MACHINE)])
async def test_the_client_is_told_what_happened_and_nothing_else(gateway, name, said, path):
    """LiteLLM adds advice of its own, about encrypted content, to an error with certain words."""
    NO_PASS[name](gateway.near)
    message = (await post(gateway, "near", path)).json()["error"]["message"]
    assert message == said


async def test_a_text_completion_goes_to_the_next_provider(gateway):
    response = await post(gateway, "both", TEXT)
    assert response.status_code == 200 and response.headers["x-kubetee-provider"] == "phala" and gateway.near.chats == []
    alone = await post(gateway, "near", TEXT)
    assert (alone.status_code, gateway.near.chats) == (400, []) and CHAT_ONLY in alone.json()["error"]["message"]


ORDERS = {"near first": (1, 2), "near second": (2, 1), "no order": (None, None)}


def rows_of(monkeypatch: Any, order: str, **settings: Any) -> None:
    """One group of NEAR AI and Phala, and one of Phala alone, on a router with the settings of a gateway."""
    ours, theirs = ORDERS[order]
    monkeypatch.setattr(proxied.proxy_server, "llm_router", Router(
        model_list=[near_row("both", order=ours), proxied.row(PHALA, "both", order=theirs), proxied.row(PHALA, "alone")],
        num_retries=3, cooldown_time=5, enable_pre_call_checks=True, **settings))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("order", ORDERS)
async def test_a_text_completion_is_never_sent_where_it_cannot_be_answered(gateway, monkeypatch, order, stream):
    """LiteLLM asks no next row after a failed streamed text completion, so the first choice has to be the right one."""
    rows_of(monkeypatch, order)
    await checked_ahead()
    for _ in range(4):
        response = await post(gateway, "both", TEXT, stream=stream)
        assert (response.status_code, response.headers["x-kubetee-provider"]) == (200, "phala"), response.text
        assert aci_support.ANSWER in response.text
    assert gateway.near.chats == [] and near.counts("requests") == {}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 429, 500, 503])
@pytest.mark.parametrize("order", ORDERS)
async def test_a_failed_text_completion_ends_with_the_error_of_the_provider_that_had_it(gateway, monkeypatch, order, status, stream):
    """The same status and text as from a group without NEAR AI, and not that there is no provider left."""
    said = []
    for group in ("both", "alone"):
        rows_of(monkeypatch, order)  # each with nothing at rest
        await checked_ahead()
        gateway.phala.fail[PHALA] = [status] * 9
        response = await post(gateway, group, TEXT, stream=stream)
        error = response.json()["error"]
        said.append((response.status_code, error["message"], error["type"]))
    assert said[0] == said[1] and said[0][0] == status and gateway.near.chats == [], said


async def test_a_text_completion_whose_provider_rests_is_told_so(gateway, monkeypatch):
    """The other row rests after a failure (``cooldown_time``): the client is told to come back, not that its endpoint is
    wrong."""
    rows_of(monkeypatch, "near second", allowed_fails=0)
    await checked_ahead()
    gateway.phala.fail[PHALA] = [500]
    assert (await post(gateway, "both", TEXT)).status_code == 500
    resting = await post(gateway, "both", TEXT)
    assert resting.status_code == 429 and "Try again in 5 seconds" in resting.json()["error"]["message"]
    assert (await post(gateway, "both")).headers["x-kubetee-provider"] == "near" and len(gateway.near.chats) == 1


async def test_a_blocked_row_is_no_other_provider(gateway, monkeypatch):
    blocked = proxied.row(PHALA, "both", order=2)
    blocked["model_info"]["blocked"] = True
    proxied.serve(monkeypatch, near_row("both", order=1), blocked)
    response = await post(gateway, "both", TEXT)
    assert response.status_code == 400 and CHAT_ONLY in response.json()["error"]["message"]


@pytest.mark.parametrize("mode", ["record", "off"])
async def test_the_choice_of_a_row_changes_only_in_enforce(gateway, monkeypatch, mode):
    monkeypatch.setattr(near, "MODE", mode)
    assert (await post(gateway, "both", TEXT)).headers["x-kubetee-provider"] == "near"


async def test_only_text_completions_have_their_rows_chosen_here(gateway, monkeypatch):
    """The router hands its rows to Python for the filter: no other request pays for that."""
    asked = []
    choose = near.rows_for
    monkeypatch.setattr(near, "rows_for", lambda *given: asked.append(given[0]) or choose(*given))
    await checked_ahead()
    for path in (CHAT, RESPONSES, ANTHROPIC):
        assert (await post(gateway, "both", path)).headers["x-kubetee-provider"] == "near"
    assert asked == []
    await post(gateway, "both", TEXT)
    assert asked == ["both"]


async def test_text_completions_cost_the_chat_completions_of_the_same_row_nothing(gateway, monkeypatch):
    """A row whose requests fail rests for a while (``cooldown_time``), for every caller. This is not such a failure."""
    rows = [near_row("both", order=1), proxied.row(PHALA, "both", order=2)]
    monkeypatch.setattr(proxied.proxy_server, "llm_router", Router(
        model_list=rows, num_retries=3, cooldown_time=60, enable_pre_call_checks=True))
    await checked_ahead()
    for _ in range(8):
        assert (await post(gateway, "both", TEXT)).headers["x-kubetee-provider"] == "phala"
    assert [(await post(gateway, "both", CHAT)).headers["x-kubetee-provider"] for _ in range(3)] == ["near"] * 3


async def test_an_attempt_that_failed_is_listed_with_the_answer(gateway):
    gateway.near.answers = [500]
    asked = await gateway.ask(model="twice")
    assert asked.headers[ATTESTED] == BY_GATEWAY
    failed, served = client.check_gateway(asked)["exchanges"]
    assert (failed["status"], failed["answered"], failed["receipt"], failed["verified"]) == (500, False, None, True)
    assert (served["status"], served["answered"], served["check"]) == (200, True, failed["check"])
    assert len(await client.check_provider(client.check_gateway(asked), gateway.outside())) == 2


async def test_an_attempt_another_provider_answered_is_not_verified(gateway):
    """The request may have gone to a machine nobody checked: the evidence of the next answer says so."""
    gateway.near.answer_headers = {"x-serving-provider": "other"}
    sent = near.Exchanges._forward

    async def then_itself(self: Any, request: httpx.Request, exchange: near.Exchange, forward: Any) -> httpx.Response:
        response = await sent(self, request, exchange, forward)
        gateway.near.answer_headers = {}
        return response
    near.Exchanges._forward = then_itself
    try:
        asked = await gateway.ask(model="twice")
    finally:
        near.Exchanges._forward = sent
    assert asked.headers[ATTESTED] == "not available (provider: near; receipt check: other_serving_provider)"
    with pytest.raises(client.Refused, match="other_serving_provider"):
        await client.check_provider(client.check_gateway(asked), gateway.outside())


# --- one header for the evidence of all of them ----------------------------------------------------------------------

FILES = {  # of the largest size there was on 2026-12-31
    "state": "checked_at_start", "model": proxied.MODEL, "repository": "moonshotai/Kimi-K3.1-Pro", "revision": "6d" * 20,
    "files": 108, "list_sha256": "f7" * 32, "compose_hash": "28" * 32, "also": [
        {"as": name, "repository": repository, "revision": "d0" * 20, "files": 2, "list_sha256": "68" * 32}
        for name, repository in (("draft model", "RadixArk/Kimi-K3.1-Dflash2-Preview"),
                                 ("add-on unc", "PhalaCloud/Kimi-K3.1-Pro-Uncensored-LoRA"))]}
FILES_CHECKED = "; model files checked by its machine at the start)"
REDPILL = proxied.REDPILL


@pytest.fixture
def with_files(gateway, monkeypatch) -> Both:
    """Three rows, one after the other: NEAR AI, RedPill in front of a machine of Phala, Phala."""
    for host in (REDPILL, PHALA):
        monkeypatch.setattr(kubetee_model_files.records(host), "read", lambda _: FILES)
    monkeypatch.setenv("REDPILL_API_KEY", aci_support.KEYS[REDPILL])
    proxied.serve(monkeypatch, near_row("all", order=1), proxied.row(REDPILL, "all", order=2), proxied.row(PHALA, "all", order=3))
    return gateway


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("redpill", [200, 500])
@pytest.mark.parametrize("tried", ["refused here", "sent and failed", "no result yet"])
async def test_the_evidence_of_an_answer_is_whole_after_a_try_at_near(with_files, tried, redpill, stream):
    gateway = with_files
    if tried == "refused here":
        unlisted(gateway.near)
    if tried != "no result yet":
        await checked_ahead()
    gateway.near.answers = [500]
    gateway.phala.fail[REDPILL] = [500] if redpill == 500 else []
    asked = await gateway.ask(model="all", headers=STREAMED if stream else None, stream=stream)
    assert len(gateway.near.chats) == (1 if tried == "sent and failed" else 0)
    assert max(map(len, asked.headers.values())) <= provider.MAX_HEADER_CHARS
    served = "redpill" if redpill == 200 else "phala"
    assert asked.headers["x-kubetee-provider"] == served and aci_support.ANSWER in asked.body
    if stream:
        envelope, said = client.check_stream(asked), client._data(client.events(asked.raw)[-2])["kubetee_evidence"]["attested"]
    else:
        envelope, said = client.check_gateway(asked), asked.headers[ATTESTED]
    assert said == proxied.VERIFIED.format(served).removesuffix(")") + FILES_CHECKED
    hosts = [REDPILL] if redpill == 200 else [REDPILL, PHALA]
    assert (envelope["kind"], [item["host"] for item in envelope["exchanges"]]) == ("aci-receipt/1", hosts)
    assert [item["model_files"] for item in envelope["exchanges"]] == [None] * (len(hosts) - 1) + [FILES]
    assert "near" not in json.dumps(envelope)
    assert len(await client.check_provider(envelope, gateway.outside())) == len(hosts)


async def test_an_envelope_of_near_without_room_is_left_out_whole(gateway, monkeypatch):
    gateway.near.answers = [500]
    whole = await gateway.ask(model="twice")
    size = len(whole.headers[PREFIX])
    assert size <= provider.MAX_HEADER_CHARS and len(client.check_gateway(whole)["exchanges"]) == 2
    monkeypatch.setattr(provider, "MAX_HEADER_CHARS", size - 200)
    gateway.near.answers = [500]
    asked = await gateway.ask(model="twice")
    assert support.ANSWER in asked.body and PREFIX not in asked.headers
    assert asked.headers[ATTESTED] == f"not available (provider: near; {provider.LEFT_OUT})"


# --- streams ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("more", [{}, {"stream_options": {"include_usage": True}}])
async def test_a_stream_ends_with_its_evidence_and_the_clients_check_passes(gateway, more):
    asked, other = [await gateway.ask(headers=STREAMED, stream=True, **more) for _ in range(2)]
    assert asked.headers[client.STREAM] == "kubetee.stream-proof.v1" and PREFIX not in asked.headers
    envelope, outside = client.check_stream(asked), gateway.outside()
    (result,) = await client.check_provider(envelope, outside)
    seen = gateway.near.chats[0]
    assert (result.receipt_id, envelope["exchanges"][0]["response_sha256"]) == ("chatcmpl-1", seen["response_sha256"])
    signed = json.loads(client._data(client.events(asked.raw)[-2])["kubetee_evidence"]["statement"])
    assert (signed["response_hash"], signed["received_sha256"]) == ("match", seen["response_sha256"])
    refused = dict(await client.negative_stream_runs(asked, other, outside))
    assert len(refused) == 13 and "accepted" not in refused.values(), refused


async def test_a_stream_whose_receipt_is_for_other_bytes_says_that_they_differ(gateway):
    gateway.near.receipt_text = lambda model, asked, answer: f"{asked}:{OTHER}"
    asked = await gateway.ask(headers=STREAMED, stream=True)
    signed = json.loads(client._data(client.events(asked.raw)[-2])["kubetee_evidence"]["statement"])
    assert signed["response_hash"] == "differs"
    with pytest.raises(client.Refused, match="response_hash_mismatch"):
        client.check_stream(asked)


async def test_the_headers_of_a_stream_have_no_evidence(gateway):
    asked = await gateway.ask(stream=True)
    assert asked.headers[ATTESTED] == NONE and support.ANSWER in asked.body and gateway.near.calls["receipt"] == 0


async def test_a_stream_that_breaks_before_its_first_word_goes_to_the_next_provider(gateway):
    gateway.near.cut = 0
    await checked_ahead()
    response = await post(gateway, "both", stream=True)
    assert len(gateway.near.chats) == 1
    assert response.headers["x-kubetee-provider"] == "phala" and aci_support.ANSWER in response.text


# --- record and off ----------------------------------------------------------------------------------------------------

def shown(asked: client.Asked) -> dict[str, str]:
    """What a client sees of the evidence."""
    return {name: value for name, value in asked.headers.items() if name.startswith(("x-kubetee-backend", client.STREAM))}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, TEXT, RESPONSES, ANTHROPIC])
async def test_record_shows_a_client_what_off_shows_and_sends_the_same_request(gateway, monkeypatch, path, stream):
    seen, sent = {}, {}
    for mode in ("off", "record"):
        monkeypatch.setattr(near, "MODE", mode)
        asked = await gateway.ask(path, headers=STREAMED, stream=stream)
        await receipts.drain()
        assert support.ANSWER in asked.body and "kubetee_evidence" not in asked.body
        seen[mode], sent[mode] = shown(asked), gateway.near.chats.pop()
    assert seen["record"] == seen["off"] and seen["off"][ATTESTED] == NONE
    volatile = ("x-stainless-", "traceparent")
    assert {key: value for key, value in sent["record"]["headers"].items() if not key.startswith(volatile)} == {
        key: value for key, value in sent["off"]["headers"].items() if not key.startswith(volatile)}
    assert sent["record"]["raw"] == sent["off"]["raw"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
async def test_record_counts_what_the_receipt_of_a_client_that_asked_says(gateway, monkeypatch, stream, compressed):
    monkeypatch.setattr(near, "MODE", "record")
    gateway.near.compress = compressed
    await near.CHECKS.current(support.GLM)
    asked = await gateway.ask(headers=STREAMED, stream=stream)
    await receipts.drain()
    assert support.ANSWER in asked.body and near.counts("receipts") == {"signed_by_gateway": 1}
    assert near.counts("requests") == {"sent_checked": 1}
    await gateway.ask(headers={}, stream=stream)
    await receipts.drain()
    assert near.counts("receipts") == {"signed_by_gateway": 1} and gateway.near.calls["receipt"] == 1


async def test_record_holds_no_request_when_nothing_passes(gateway, monkeypatch):
    monkeypatch.setattr(near, "MODE", "record")
    unlisted(gateway.near)
    gateway.near.receipt_text = lambda *_: "unit"
    for _ in range(2):
        response = await post(gateway, "both")
        await receipts.drain()
        assert response.headers["x-kubetee-provider"] == "near" and response.headers[ATTESTED] == NONE
    assert near.counts("requests") == {"sent_unchecked": 2} and near.counts("receipts") == {"receipt_unavailable": 2}


async def test_an_attempt_at_near_in_record_costs_the_next_provider_no_evidence(gateway, monkeypatch):
    monkeypatch.setattr(near, "MODE", "record")
    gateway.near.answers = [500]
    asked = await gateway.ask(model="both")
    assert asked.headers[ATTESTED] == proxied.VERIFIED.format("phala")
    (exchange,) = client.check_gateway(asked)["exchanges"]
    assert exchange["host"] == PHALA


async def test_without_provider_evidence_the_checks_still_admit_and_nothing_is_kept(gateway, monkeypatch):
    monkeypatch.setattr(provider, "MODE", "off")
    asked = await gateway.ask()
    assert support.ANSWER in asked.body and asked.headers[ATTESTED] == NONE
    assert near.counts("requests") == {"sent_checked": 1} and gateway.near.calls["receipt"] == 0


async def test_the_id_of_an_answer_stays_out_of_the_logs(gateway, caplog):
    with caplog.at_level("INFO"):
        await gateway.ask()
    assert not [record for record in caplog.records if "/v1/signature/" in record.getMessage()]
