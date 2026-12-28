# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The evidence chunk of a streamed answer (kubetee_stream_evidence), without the proxy.

A small ASGI application stands for the proxy: it calls the stand-in for Phala's and RedPill's hosts through the
client of such a row, names the answer as the response header hook does, and passes the events on. The client's
script reads the raw stream. The proxy tests are in test_kubetee_aci_evidence_proxy.py.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

import aci_support as support  # noqa: E402
from aci_support import KEYS, MODEL, PHALA, REDPILL, FakeAci  # noqa: E402

sys.path.insert(0, str(support.OVERLAY / "client_checks"))

import check_provider_evidence as client  # noqa: E402
import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_binding  # noqa: E402
import kubetee_proof as proof  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_stream_evidence as stream  # noqa: E402

CHAT = "/v1/chat/completions"
REQUEST = {"model": MODEL, "messages": [{"role": "user", "content": "SECRET-PROMPT"}], "stream": True}
NONCE = "ab" * 32
KEY = ec.generate_private_key(ec.SECP256R1())
ASKS = {"x-kubetee-stream-evidence": "1", "x-kubetee-proof": NONCE}
DONE = b"data: [DONE]\n\n"


def _certificate() -> x509.Certificate:
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "gateway.test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(KEY.public_key()).serial_number(1)
            .not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1)).sign(KEY, hashes.SHA256()))


CERTIFICATE = _certificate()
PEM, DER = (CERTIFICATE.public_bytes(form) for form in (serialization.Encoding.PEM, serialization.Encoding.DER))
KEYSET = kubetee_binding.keyset_from_cert_pem(PEM, "gateway.test")


def bundle() -> dict[str, Any]:
    keyset = kubetee_binding.keyset_with_pkix(KEYSET, "gateway.test", b"\x01" * 64)
    return json.loads(json.dumps({"nonce": NONCE, "keyset": keyset, "bindings": {
        "keyset_digest": kubetee_binding.keyset_digest(keyset)}}))


def proof_of(request: dict[str, Any]) -> dict[str, str]:
    """The v1 proof headers of a stream, as the header hook makes them."""
    digest = proof.request_digest(request["messages"], request["model"])
    return proof.proof_headers(
        response_mode=proof.MODE_REQUEST_BOUND, response_input=proof.RECIPE_REQUEST, response_digest_value=digest,
        request_anchor={"kind": "nonce", "value": NONCE}, backend_evidence_digest="", backend_endpoint="",
        keyset_digest=kubetee_binding.keyset_digest(KEYSET), issued_at="2026-12-28T00:00:00Z", signing_key=KEY)


class Request:
    """What LiteLLM's logging object is here."""


class Proxy:
    """The application inside the layer: one provider call, its events passed on one by one."""

    def __init__(self, host: str = PHALA) -> None:
        self.host = host
        self.follow = True
        self.key: Any = KEY
        self.pieces: Callable[[bytes], list[bytes]] = lambda event: [event]
        self.edit: Callable[[list[bytes]], list[bytes]] = lambda events: events
        self.calls = 0

    async def answer(self) -> tuple[httpx.Response, bytes, Request]:
        self.calls += 1
        call_id, request = f"stream-{id(self)}-{self.calls}", Request()
        aci.note_call({"litellm_call_id": call_id, "litellm_logging_obj": request,
                       "api_base": f"https://{self.host}/v1"}, "acompletion")
        async with httpx.AsyncClient(
                base_url=f"https://{self.host}/v1", headers={"Authorization": f"Bearer {KEYS[self.host]}"},
                transport=receipts.ReceiptCapturingTransport(
                    api_key=KEYS[self.host], enforce=False, on_demand=self.host == PHALA, note=aci.note_exchange)) as http:
            async with http.stream("POST", "/chat/completions", json=REQUEST) as response:
                if self.follow:
                    stream.follow(aci.PROVIDERS[self.host], call_id, dict(response.headers), proof_of(REQUEST), self.key)
                body = await response.aread()
        return response, body, request

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        _, body, _request = await self.answer()
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"text/event-stream; charset=utf-8")]})
        for event in self.edit(client.events(body)):
            for piece in self.pieces(event):
                await send({"type": "http.response.body", "body": piece, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class Answer:
    """What left the layer."""

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.body = b""
        self.ended = False

    async def send(self, message: dict[str, Any]) -> None:
        assert not self.ended
        if message["type"] == "http.response.start":
            self.headers = {name.decode(): value.decode() for name, value in message["headers"]}
            return
        self.body += message["body"]
        self.ended = not message.get("more_body", False)

    def asked(self) -> client.Asked:
        headers = {"x-kubetee-provider": "phala", **proof_of(REQUEST), **self.headers}
        return client.Asked(CHAT, REQUEST, {name.lower(): value for name, value in headers.items()},
                            self.body.decode(), NONCE, DER, bundle(), raw=self.body)

    def has_chunk(self) -> bool:
        return b'"kubetee_evidence"' in self.body

    def chunk(self) -> dict[str, Any]:
        return json.loads(client.events(self.body)[-2].removeprefix(b"data: "))["kubetee_evidence"]

    def said(self) -> dict[str, Any]:
        return json.loads(self.chunk()["statement"])


async def ask(app: Any, headers: dict[str, str] = ASKS, path: str = CHAT, answer: Answer | None = None,
              gone: asyncio.Event | None = None) -> Answer:
    """``gone``: set when the client hangs up. The server then says so, and cancels nothing (ASGI 2.4)."""
    answer = answer or Answer()
    gone = gone or asyncio.Event()

    async def receive() -> dict[str, Any]:
        await gone.wait()
        return {"type": "http.disconnect"}
    await stream.StreamEvidence(app)({"type": "http", "method": "POST", "path": path, "headers": [
        (name.encode(), value.encode()) for name, value in headers.items()]}, receive, answer.send)
    return answer


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(provider, "MODE", "on")
    aci._calls.clear()


@pytest.fixture
def fake(monkeypatch) -> FakeAci:
    fake = support.install(monkeypatch)
    fake.words = ["SECRET", "-", "ANSWER"]
    return fake


def held(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """The receipt does not come before the event is set."""
    gate, fetch = asyncio.Event(), receipts.fetch_receipt

    async def waits(*args: Any, **more: Any) -> bytes:
        await gate.wait()
        return await fetch(*args, **more)
    monkeypatch.setattr(receipts, "fetch_receipt", waits)
    return gate


# --- the chunk ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("host", "name"), [(PHALA, "phala"), (REDPILL, "redpill")])
async def test_the_evidence_is_the_last_chunk_before_done_and_signs_every_byte_before_it(fake, host, name):
    answer = await ask(Proxy(host))
    (seen,) = fake.inference
    *before, chunk, done = client.events(answer.body)
    assert done == DONE and answer.ended
    text = b"".join(before)
    document = json.loads(chunk.removeprefix(b"data: "))
    first = json.loads(before[0].removeprefix(b"data: "))
    assert {key: value for key, value in document.items() if key != "kubetee_evidence"} == {
        "id": first["id"], "created": first["created"], "model": first["model"], "object": "chat.completion.chunk",
        "choices": []}
    evidence = document["kubetee_evidence"]
    assert set(evidence) == {"spec", "attested", "evidence", "statement", "signature", "signature_alg"}
    assert evidence["spec"] == "kubetee.stream-proof.v1"
    assert evidence["attested"].startswith(f"provider-evidence (provider: {name}; gateway quote, signed release and receipt")
    assert proof.verify_statement(evidence["statement"], evidence["signature_alg"], evidence["signature"], KEY.public_key())
    envelope = base64.urlsafe_b64decode(evidence["evidence"] + "=" * (-len(evidence["evidence"]) % 4))
    (exchange,) = json.loads(envelope)["exchanges"]
    said = json.loads(evidence["statement"])
    assert abs(datetime.datetime.fromisoformat(said.pop("issued_at")).timestamp() - time.time()) < 5
    assert said == {
        "purpose": "kubetee.stream-proof", "version": "kubetee.stream-proof.v1", "provider": name,
        "request_digest": proof.request_digest(REQUEST["messages"], MODEL), "request_input": proof.RECIPE_REQUEST,
        "nonce": NONCE, "keyset_digest": kubetee_binding.keyset_digest(KEYSET),
        "stream_sha256": hashlib.sha256(text).hexdigest(), "stream_input": stream.STREAM_INPUT,
        "received_sha256": seen["response_sha256"], "response_hash": "match",
        "receipt_sha256": hashlib.sha256(receipts.jcs(json.loads(fake.receipts[seen["receipt_id"]]))).hexdigest(),
        "receipt_input": stream.RECEIPT_INPUT, "evidence_sha256": hashlib.sha256(envelope).hexdigest(),
        "outcome": receipts.PASSED, "attested": evidence["attested"]}
    assert exchange["response_sha256"] == seen["response_sha256"] and exchange["receipt_id"] == seen["receipt_id"]
    assert b"SECRET" not in chunk and not any(key.encode() in chunk for key in KEYS.values())
    assert answer.headers["X-KubeTEE-Stream-Evidence"] == "kubetee.stream-proof.v1"


async def test_the_clients_script_accepts_it_and_refuses_every_changed_copy(fake):
    asked, other, outside = (await ask(Proxy())).asked(), (await ask(Proxy())).asked(), client.Outside()
    (result,) = await client.check_provider(client.check_stream(asked), outside, scope="model_instance")
    assert result.receipt_id == fake.inference[0]["receipt_id"]
    refused = dict(await client.negative_stream_runs(asked, other, outside))
    assert "accepted" not in refused.values() and "not_applicable" not in refused.values()
    assert {name: refused[name] for name in list(refused)[:7]} == {
        "the evidence chunk missing": "evidence_chunk_missing",
        "the evidence chunk of another answer": "stream_hash_mismatch",
        "one text chunk changed": "stream_hash_mismatch",
        "one text chunk dropped": "stream_hash_mismatch",
        "two chunks swapped": "stream_hash_mismatch",
        "the end of the stream missing": "stream_cut",
        "one byte of the signed statement changed": "stream_proof_signature_invalid"}
    assert len(refused) == 13  # and the six changed receipts


async def test_a_chunk_is_told_from_text_that_looks_like_the_end(fake):
    fake.words = ["data: [DONE]", "\ndata: [DONE]\n\n", '"kubetee_evidence"']
    answer = await ask(Proxy())
    assert len(client.events(answer.body)) == 6
    client.check_stream(answer.asked())


@pytest.mark.parametrize("pieces", [
    lambda event: [event[index:index + 1] for index in range(len(event))],
    lambda event: [event[:7], event[7:]],
])
async def test_how_the_bytes_are_cut_into_messages_changes_nothing(fake, pieces):
    proxy = Proxy()
    proxy.pieces = pieces
    answer = await ask(proxy)
    assert answer.said()["stream_sha256"] == hashlib.sha256(b"".join(client.events(answer.body)[:-2])).hexdigest()
    client.check_stream(answer.asked())


async def test_comments_and_the_end_in_one_message_are_covered_as_well(fake):
    proxy = Proxy()
    proxy.edit = lambda events: [b": ping\n\n", *events[:-2], events[-2] + events[-1] + b": after\n\n"]
    answer = await ask(proxy)
    assert answer.body.startswith(b": ping\n\n") and answer.body.endswith(DONE + b": after\n\n")
    assert hashlib.sha256(answer.body[:answer.body.index(b'data: {"id":"aci-1","object"')]).hexdigest() == (
        json.loads(json.loads(client.events(answer.body)[-3][6:])["kubetee_evidence"]["statement"])["stream_sha256"])


# --- who gets it ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("headers", [{}, {"x-kubetee-proof": NONCE}, {"x-kubetee-stream-evidence": " "}])
async def test_a_client_that_does_not_ask_gets_the_same_bytes_and_no_receipt_is_read(fake, headers):
    answer = await ask(Proxy(), headers)
    assert client.events(answer.body)[-1] == DONE and not answer.has_chunk()
    assert hashlib.sha256(answer.body).hexdigest() == fake.inference[0]["response_sha256"]
    assert answer.headers == {"content-type": "text/event-stream; charset=utf-8"}
    assert fake.calls == {f"{PHALA} /v1/chat/completions": 1}


@pytest.mark.parametrize(("headers", "path", "why"), [
    (ASKS, "/v1/completions", "only on chat completion streams"),
    (ASKS, "/v1/messages", "only on chat completion streams"),
    (ASKS, "/v1/responses", "only on chat completion streams"),
    ({"x-kubetee-stream-evidence": "1"}, CHAT, "send X-KubeTEE-Proof with this header"),
])
async def test_where_there_is_none_the_header_says_why_before_the_first_byte(fake, headers, path, why):
    proxy = Proxy()
    proxy.follow = False
    answer = await ask(proxy, headers, path)
    assert answer.headers["X-KubeTEE-Stream-Evidence"] == f"not available ({why})"
    assert not answer.has_chunk() and fake.calls == {f"{PHALA} /v1/chat/completions": 1}


@pytest.mark.parametrize("name", ["chutes", "kubetee", "saygm"])
async def test_an_answer_of_another_provider_says_so(fake, name):
    async def app(scope: Any, receive: Any, send: Any) -> None:
        stream.follow(name, "call-1", {}, proof_of(REQUEST), KEY)
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": DONE, "more_body": False})
    answer = await ask(app)
    assert answer.headers["X-KubeTEE-Stream-Evidence"].startswith(f"not available (provider: {name}; ")
    assert answer.body == DONE


async def test_an_answer_that_is_not_a_stream_is_left_as_it_is(fake):
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
    answer = await ask(app)
    assert answer.headers == {"content-type": "application/json"} and answer.body == DONE and answer.ended


async def test_an_application_cannot_write_the_header_itself(fake):
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"text/event-stream"), (b"x-kubetee-stream-evidence", b"kubetee.stream-proof.v1")]})
        await send({"type": "http.response.body", "body": DONE})
    assert (await ask(app)).headers == {"content-type": "text/event-stream", "X-KubeTEE-Stream-Evidence":
                                        "not available (no evidence of a provider for this answer)"}


async def test_the_next_request_on_the_connection_does_not_inherit_the_question(fake):
    await ask(Proxy())
    stream.follow("phala", "call-1", {}, proof_of(REQUEST), KEY)  # outside a request that asks: nothing to attach to
    assert not (await ask(Proxy(), {})).has_chunk()


async def test_a_request_begun_in_the_context_of_another_is_asked_about_on_its_own(fake):
    """A server can start a connection's next request from within the one before."""
    inner: list[Answer] = []

    class Outer(Proxy):
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            inner.append(await ask(Proxy(), {}))
            await super().__call__(scope, receive, send)
    outer = await ask(Outer())
    assert not inner[0].has_chunk() and outer.said()["outcome"] == receipts.PASSED


async def test_two_answers_named_for_one_request_have_no_evidence(fake):
    class Twice(Proxy):
        async def answer(self) -> Any:
            await super().answer()
            return await super().answer()
    said = (await ask(Twice())).said()
    assert said["outcome"] == stream.AMBIGUOUS and said["evidence_sha256"] is None


# --- waiting for the receipt ----------------------------------------------------------------------------------

async def test_only_the_end_waits_for_the_receipt(fake, monkeypatch):
    gate, answer = held(monkeypatch), Answer()
    asking = asyncio.create_task(ask(Proxy(), answer=answer))
    while len(client.events(answer.body)) < 4:
        await asyncio.sleep(0.001)
    await asyncio.sleep(0.02)
    assert not asking.done() and len(client.events(answer.body)) == 4 and b"[DONE]" not in answer.body
    gate.set()
    await asking
    client.check_stream(answer.asked())


async def test_text_that_comes_in_one_message_with_the_end_does_not_wait_either(fake, monkeypatch):
    gate, answer, proxy = held(monkeypatch), Answer(), Proxy()
    proxy.edit = lambda events: [b"".join(events)]
    asking = asyncio.create_task(ask(proxy, answer=answer))
    while not receipts._pending:
        await asyncio.sleep(0.001)
    assert len(client.events(answer.body)) == 4 and b"[DONE]" not in answer.body
    gate.set()
    await asking


async def test_a_receipt_that_is_late_is_said_so_and_never_reads_as_attested(fake, monkeypatch):
    held(monkeypatch)
    monkeypatch.setattr(stream, "WAIT_SECONDS", 0.05)
    started = time.monotonic()
    answer = await ask(Proxy())
    assert time.monotonic() - started < 2 and answer.body.endswith(DONE)
    said = answer.said()
    assert (said["outcome"], said["response_hash"], said["receipt_sha256"]) == (aci.NOT_FINISHED, "not_compared", None)
    assert said["received_sha256"] == fake.inference[0]["response_sha256"]
    assert said["attested"] == "not available (provider: phala; receipt check: check_not_finished)"
    with pytest.raises(client.Unverified, match="check_not_finished"):
        await client.check_provider(client.check_stream(answer.asked()), client.Outside())


def test_the_end_waits_at_most_five_seconds():
    assert stream.WAIT_SECONDS == 5.0


async def test_a_provider_that_does_not_end_its_answer_is_not_waited_for_longer(fake, monkeypatch):
    """The body's end is read after [DONE]: without it there is no hash to compare."""
    monkeypatch.setattr(stream, "WAIT_SECONDS", 0.05)

    async def never(self: Any) -> Any:
        for chunk in self.chunks:
            yield chunk
        await asyncio.Event().wait()
    monkeypatch.setattr(support._Body, "__aiter__", never)

    class Stops(Proxy):
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            request = Request()
            aci.note_call({"litellm_call_id": "stops", "litellm_logging_obj": request,
                           "api_base": f"https://{PHALA}/v1"}, "acompletion")
            transport = receipts.ReceiptCapturingTransport(api_key=KEYS[PHALA], on_demand=True, enforce=False,
                                                           note=aci.note_exchange)
            asked = httpx.Request("POST", f"https://{PHALA}{CHAT}", json=REQUEST,
                                  headers={"Authorization": f"Bearer {KEYS[PHALA]}"})
            response = await transport.handle_async_request(asked)
            stream.follow("phala", "stops", dict(response.headers), proof_of(REQUEST), KEY)
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
            async for chunk in response.stream:
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
    asking = asyncio.create_task(ask(Stops(), answer=(answer := Answer())))
    while b"[DONE]" not in answer.body:
        await asyncio.sleep(0.005)
    asking.cancel()
    await asyncio.gather(asking, return_exceptions=True)
    assert (answer.said()["outcome"], answer.said()["received_sha256"]) == (aci.NOT_FINISHED, None)


async def test_a_client_that_hangs_up_leaves_no_task_behind(fake, monkeypatch):
    held(monkeypatch)
    before, answer = asyncio.all_tasks(), Answer()
    asking = asyncio.create_task(ask(Proxy(), answer=answer))
    while len(client.events(answer.body)) < 4 or not receipts._pending:
        await asyncio.sleep(0.001)
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    for _ in range(5):
        await asyncio.sleep(0)
    assert asyncio.all_tasks() == before and b"[DONE]" not in answer.body


async def test_a_client_that_hangs_up_is_not_waited_for_where_the_server_only_says_so(fake, monkeypatch):
    held(monkeypatch)
    before, answer, gone = asyncio.all_tasks(), Answer(), asyncio.Event()
    asking = asyncio.create_task(ask(Proxy(), answer=answer, gone=gone))
    while len(client.events(answer.body)) < 4 or not receipts._pending:
        await asyncio.sleep(0.001)
    gone.set()
    await asyncio.wait_for(asking, 1)
    for _ in range(5):
        await asyncio.sleep(0)
    assert asyncio.all_tasks() == before and not answer.has_chunk()


async def test_a_client_that_hangs_up_does_not_end_a_check_another_one_waits_for(fake, monkeypatch):
    """Two answers through the same gateway share its attestation."""
    gate, fetch = asyncio.Event(), receipts._get

    async def waits(*args: Any, **more: Any) -> Any:
        await gate.wait()
        return await fetch(*args, **more)
    monkeypatch.setattr(receipts, "_get", waits)
    first, second = (asyncio.create_task(ask(Proxy())) for _ in range(2))
    while len(receipts._pending) < 2:
        await asyncio.sleep(0.001)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    gate.set()
    client.check_stream((await second).asked())


# --- what is not attested -------------------------------------------------------------------------------------

@pytest.mark.parametrize("late", [False, True])
async def test_the_script_says_that_the_bytes_were_compared_only_when_they_were(fake, monkeypatch, capsys, late):
    if late:
        held(monkeypatch)
        monkeypatch.setattr(stream, "WAIT_SECONDS", 0.05)
    answer = await ask(Proxy())

    async def asked(*_: Any, **__: Any) -> client.Asked:
        return answer.asked()
    monkeypatch.setattr(client, "ask", asked)
    monkeypatch.setenv("KUBETEE_API_KEY", "sk-test")
    code = await client.run(argparse.Namespace(gateway="https://gateway.test", model=MODEL, stream=True, negative=False))
    printed = capsys.readouterr().out
    assert code == (2 if late else 0)
    assert ("the gateway received the bytes the provider's receipt signs" in printed) is not late
    assert ("not compared" in printed) is late


def _event(kind: str, field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(receipt: dict[str, Any]) -> None:
        next(event for event in receipt["event_log"] if event["type"] == kind)[field] = value
    return change


async def test_other_bytes_than_the_receipt_signs_are_said_so_counted_and_refused(fake):
    before = aci.outcome_counts().get(("phala", "response_hash_mismatch"), 0)
    fake.change = _event("response.returned", "body_hash", "sha256:" + "0" * 64)
    answer = await ask(Proxy())
    said = answer.said()
    assert (said["response_hash"], said["outcome"]) == ("differs", "response_hash_mismatch")
    assert said["attested"] == "not available (provider: phala; receipt check: response_hash_mismatch)"
    assert said["received_sha256"] == fake.inference[0]["response_sha256"]
    assert aci.outcome_counts()[("phala", "response_hash_mismatch")] == before + 1
    with pytest.raises(client.Refused, match="response_hash_mismatch") as refused:
        client.check_stream(answer.asked())
    assert not isinstance(refused.value, client.Unverified)


async def test_a_weak_upstream_is_named_and_not_attested(fake):
    fake.upstream = support.PRIVATEMODE
    answer = await ask(Proxy())
    said = answer.said()
    assert (said["outcome"], said["response_hash"]) == (aci.UPSTREAM_NOT_ATTESTED, "match")
    assert said["attested"].startswith("not available (provider: phala; model upstream not attested by hardware")
    with pytest.raises(client.Refused, match=aci.UPSTREAM_NOT_ATTESTED):
        await client.check_provider(client.check_stream(answer.asked()), client.Outside())


async def test_a_stream_continued_by_a_second_answer_has_no_evidence(fake):
    class Continued(Proxy):
        async def answer(self) -> Any:
            found = await super().answer()
            aci._calls[f"stream-{id(self)}-1"].exchanges.append(
                aci.Exchange(receipts.Capture(CHAT, MODEL, True, "0" * 64, time.time(), status=200, host=PHALA), "x"))
            return found
    said = (await ask(Continued())).said()
    assert (said["outcome"], said["evidence_sha256"], said["response_hash"]) == (aci.CONTINUED, None, "not_compared")
    assert said["attested"].startswith("not available (provider: phala; ")


async def test_a_stream_continued_by_any_other_provider_has_no_evidence(fake):
    """The receipt would be good, and part of the text would be from someone else."""
    class Continued(Proxy):
        async def answer(self) -> Any:
            found = await super().answer()
            aci.note_call({"litellm_call_id": f"stream-{id(self)}-1", "litellm_logging_obj": Request(),
                           "api_base": "https://elsewhere.test/v1"}, "acompletion")
            return found
    said = (await ask(Continued())).said()
    assert (said["outcome"], said["evidence_sha256"], said["response_hash"]) == (aci.CONTINUED, None, "not_compared")
    assert said["attested"].startswith("not available (provider: phala; ")


async def test_an_attempt_that_was_not_seen_leaves_no_evidence(fake):
    class Unseen(Proxy):
        async def answer(self) -> Any:
            found = await super().answer()
            aci._calls[f"stream-{id(self)}-1"].attempts.append(aci._Attempt())
            return found
    said = (await ask(Unseen())).said()
    assert (said["outcome"], said["evidence_sha256"]) == (aci.NOT_WHOLE, None)


async def test_a_failure_of_the_check_is_said_and_the_stream_ends_as_it_does(fake, monkeypatch, caplog):
    async def breaks(*_: Any) -> Any:
        raise RuntimeError("SECRET-DETAIL")
    monkeypatch.setattr(aci.FollowedStream, "finish", breaks)
    answer = await ask(Proxy())
    assert (answer.said()["outcome"], answer.said()["evidence_sha256"]) == (stream.FAILED, None)
    assert answer.body.endswith(DONE) and "SECRET-DETAIL" not in caplog.text + answer.body.decode()


async def test_without_a_signature_there_is_no_chunk(fake, caplog):
    proxy = Proxy()
    proxy.key = object()
    answer = await ask(proxy)
    assert answer.body.endswith(DONE) and not answer.has_chunk() and "no chunk" in caplog.text
    with pytest.raises(client.Refused, match="evidence_chunk_missing"):
        client.check_stream(answer.asked())


# --- streams that did not end well ----------------------------------------------------------------------------

async def test_a_stream_that_failed_has_no_evidence_and_ends_as_it_does_today(fake):
    error = b'data: {"error": {"message": "x", "code": "500"}}\n\n'
    proxy = Proxy()
    proxy.edit = lambda events: [events[0], error, DONE]
    answer = await ask(proxy)
    assert answer.body.endswith(error + DONE) and not answer.has_chunk()
    assert f"{PHALA} receipts" not in fake.calls


async def test_a_cut_stream_has_no_evidence_and_the_client_sees_that_it_was_cut(fake):
    proxy = Proxy()
    proxy.edit = lambda events: events[:2] + [events[2][:20]]
    answer = await ask(proxy)
    assert not answer.has_chunk() and answer.ended and b"[DONE]" not in answer.body
    with pytest.raises(client.Refused, match="stream_cut"):
        client.check_stream(answer.asked())


# --- the client's checks --------------------------------------------------------------------------------------

async def test_the_client_wants_the_chunk_last_and_once(fake):
    asked = (await ask(Proxy())).asked()
    *text, chunk, done = client.events(asked.raw)

    def of(*events: bytes) -> client.Asked:
        return client.dataclasses.replace(asked, raw=b"".join(events))
    for events, outcome in (((*text, chunk, text[0], done), "evidence_chunk_not_last"),
                            ((*text, chunk, chunk, done), "evidence_chunk_repeated"),
                            ((*text, chunk, done, text[0]), "stream_cut")):
        with pytest.raises(client.Refused, match=outcome):
            client.check_stream(of(*events))


async def test_the_client_ties_the_statement_to_its_own_request_and_nonce(fake):
    asked = (await ask(Proxy())).asked()
    said = (await ask(Proxy())).said()
    for change, outcome in (({"nonce": "cd" * 32}, "nonce_mismatch"), ({"nonce": None}, "nonce_mismatch"),
                            ({"request_digest": "sha256:" + "0" * 64}, "request_digest_mismatch"),
                            ({"keyset_digest": "sha256:" + "0" * 64}, "keyset_digest_mismatch"),
                            ({"provider": "redpill"}, "provider_mismatch"),
                            ({"version": "kubetee.stream-proof.v2"}, "stream_proof_version"),
                            ({"evidence_sha256": "0" * 64}, "envelope_digest_mismatch"),
                            ({"receipt_sha256": "0" * 64}, "envelope_differs_from_statement"),
                            ({"received_sha256": "0" * 64}, "envelope_differs_from_statement"),
                            ({"attested": "x"}, "envelope_differs_from_statement")):
        *text, chunk, done = client.events(asked.raw)
        document = json.loads(chunk[6:])
        statement = proof.jcs_json({**said, "stream_sha256": hashlib.sha256(b"".join(text)).hexdigest(), **json.loads(
            document["kubetee_evidence"]["statement"]), **change})
        algorithm, signature = proof.sign_statement(statement, KEY)
        document["kubetee_evidence"].update(statement=statement, signature=signature, signature_alg=algorithm)
        changed = client.dataclasses.replace(
            asked, raw=b"".join([*text, b"data: " + json.dumps(document).encode() + b"\n\n", done]))
        with pytest.raises(client.Refused, match=outcome):
            client.check_stream(changed)


async def test_what_the_gateway_said_it_does_not_have_is_unverified_and_not_refused(fake):
    proxy = Proxy()
    proxy.follow = False
    with pytest.raises(client.Unverified, match="stream_evidence_not_available"):
        client.check_stream((await ask(proxy, path="/v1/completions")).asked())
