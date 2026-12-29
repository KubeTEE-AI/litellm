# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence of Phala's and RedPill's TEE, from the client's request to the headers of its answer.

The overlay loads as the image loads it, with KUBETEE_PROVIDER_EVIDENCE=on and client encryption on. Requests go
through the real proxy app, router and LiteLLM handlers to a stand-in for both hosts (aci_support.FakeAci), and the
client's check script (client_checks/check_provider_evidence.py) reads what comes back. The stand-in's quote is a
shell: the checks of real documents are in test_kubetee_aci_evidence.py.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import ipaddress
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

# As the pod spec and the entrypoint give them: before the overlay loads (see test_kubetee_client_e2ee_proxy.py).
os.environ["KUBETEE_PROVIDER_EVIDENCE"] = "on"
os.environ["KUBETEE_CLIENT_E2EE"] = "on"
_MEMORY = Path("/dev/shm")
assert _MEMORY.is_dir(), "run with .github/scripts/kubetee-overlay-tests.sh: /dev/shm is the memory file system used here"
os.environ["KUBETEE_CLIENT_E2EE_KEY_FILE"] = str(Path(tempfile.mkdtemp(prefix="kubetee-e2ee-", dir=_MEMORY)) / "client-e2ee.key")

from content_filter_support import load_overlay  # noqa: E402

load_overlay()

import aci_support as support  # noqa: E402
import client_e2ee_support as sealed  # noqa: E402
import kubetee_client_e2ee as encryption  # noqa: E402

assert encryption.main() == 0  # the entrypoint's key step

from aci_support import KEYS, MODEL, PHALA, REDPILL  # noqa: E402

sys.path.insert(0, str(support.OVERLAY / "client_checks"))

import check_provider_evidence as client  # noqa: E402
import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_attestation as att  # noqa: E402
import kubetee_binding  # noqa: E402
import kubetee_proof  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_stream_evidence as stream_evidence  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.router import Router  # noqa: E402

MASTER_KEY = "sk-unit-test-master"
PROMPT = "SECRET-PROMPT"
MESSAGES = [{"role": "user", "content": PROMPT}]
PREFIX = "x-kubetee-backend-evidence"
NONCE = "ab" * 32
CHAT, TEXT, EMBEDDINGS = "/v1/chat/completions", "/v1/completions", "/v1/embeddings"
RESPONSES, ANTHROPIC = "/v1/responses", "/v1/messages"
BODIES = {CHAT: {"messages": MESSAGES}, TEXT: {"prompt": PROMPT}, EMBEDDINGS: {"input": PROMPT},
          RESPONSES: {"input": PROMPT}, ANTHROPIC: {"messages": MESSAGES, "max_tokens": 16}}
VERIFIED = ("provider-evidence (provider: {}; gateway quote, signed release and receipt verified by this gateway; model "
            "upstream as stated by the provider: private-ai-verifier/phala-direct/v1, scope model_instance)")
SERVING_KEY = ec.generate_private_key(ec.SECP256R1())
ROWS = {
    PHALA: ("https://inference.phala.com/v1", "PHALA_AI_API_KEY", {"tags": ["origin=phala", "tee"]}),
    REDPILL: (redpill_tee.TEE_API_BASE, "REDPILL_API_KEY",
              {"tags": ["origin=redpill", "tee"], "access_groups": ["origin-redpill-models"]}),
}


def row(host: str, name: str = "", *, order: int | None = None, bridged: bool = True) -> dict[str, Any]:
    api_base, key, info = ROWS[host]
    params: dict[str, Any] = {"model": f"openai/{MODEL}", "api_base": api_base, "api_key": f"os.environ/{key}",
                              "num_retries": 0}
    if bridged:
        params["use_chat_completions_api"] = True
    if order is not None:
        params["order"] = order
    return {"model_name": name or host, "litellm_params": params,
            "model_info": {**info, "id": f"row-{host}-{name}", "allow_fail_open": False,
                           "upstream_tracking": "receipt-forwarded-unverified"}}


def certificate() -> x509.Certificate:
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "gateway.test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(SERVING_KEY.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .sign(SERVING_KEY, hashes.SHA256()))


CERTIFICATE = certificate()
PEM, DER = (CERTIFICATE.public_bytes(form) for form in (serialization.Encoding.PEM, serialization.Encoding.DER))


def bundle() -> dict[str, Any]:
    """What GET /v1/attestation answers, as far as the client's check reads it."""
    keyset = kubetee_binding.keyset_with_pkix(kubetee_binding.keyset_from_cert_pem(PEM, "gateway.test"),
                                              "gateway.test", b"\x01" * 64)
    return json.loads(json.dumps({"nonce": NONCE, "keyset": keyset, "bindings": {
        "keyset_digest": kubetee_binding.keyset_digest(keyset)}}))


class Gateway:
    """The real proxy app over the stand-in for the two hosts."""

    def __init__(self, fake: support.FakeAci) -> None:
        self.fake = fake

    async def post(self, path: str, content: bytes, headers: dict[str, str]) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app),
                                     base_url="http://gateway.test", timeout=30) as http:
            return await http.post(path, content=content, headers={"Authorization": f"Bearer {MASTER_KEY}", **headers})

    async def ask(self, path: str = CHAT, *, model: str = PHALA, headers: dict[str, str] | None = None,
                  **body: Any) -> client.Asked:
        request = {"model": model, **BODIES[path], **body}
        response = await self.post(path, json.dumps(request).encode(), {
            "content-type": "application/json", **({"X-KubeTEE-Proof": NONCE} if headers is None else headers)})
        assert response.status_code == 200, response.text
        return client.Asked(path, request, dict(response.headers), response.text, NONCE, DER, bundle(), raw=response.content)

    async def ask_encrypted(self, *, model: str = PHALA, headers: dict[str, str] | None = None, **body: Any) -> tuple[client.Asked, httpx.Response]:
        request = {"model": model, **BODIES[CHAT], **body}
        pod = encryption.pod_key()
        document, key = sealed.seal_request(json.dumps(request).encode(), {
            pod.kid: pod.spki[len(sealed.SPKI_PREFIX):]}, ts=str(int(time.time())))
        response = await self.post(CHAT, document, {"content-type": sealed.CONTENT_TYPE, "X-KubeTEE-Proof": NONCE,
                                                  **(headers or {})})
        opened = sealed.open_http_response(response, key)
        assert opened.status == 200, opened.body
        inside = {name.lower(): value for name, value in opened.sealed_headers.items()}
        return client.Asked(CHAT, request, inside, opened.body.decode(), NONCE, DER, bundle(), raw=opened.body), response


@pytest.fixture
def gateway(monkeypatch):
    fake = support.install(monkeypatch)

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        response = await fake(request)
        response.request = request
        return response
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    for host in (PHALA, REDPILL):
        monkeypatch.setenv(ROWS[host][1], KEYS[host])
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    monkeypatch.setattr(att, "_load_serving_key", lambda: SERVING_KEY)
    served = kubetee_binding.keyset_digest(kubetee_binding.keyset_from_cert_pem(PEM, "gateway.test"))
    monkeypatch.setattr(att, "_served_keyset_digest", lambda: served)
    serve(monkeypatch, row(PHALA), row(REDPILL))
    return Gateway(fake)


def serve(monkeypatch: pytest.MonkeyPatch, *rows: dict[str, Any]) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=list(rows), num_retries=0,
                                                           enable_pre_call_checks=True))


def envelope_of(asked: client.Asked) -> dict[str, Any]:
    text = asked.headers[PREFIX]
    return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))


def evidence_headers(asked: client.Asked) -> list[str]:
    return [name for name in asked.headers if name.startswith(PREFIX)]


# --- where there is evidence ----------------------------------------------------------------------------------

@pytest.mark.parametrize("host", [PHALA, REDPILL])
@pytest.mark.parametrize("path", [CHAT, TEXT, EMBEDDINGS, RESPONSES, ANTHROPIC])
async def test_a_client_that_asks_gets_the_receipt_of_its_answer_and_its_own_check_passes(gateway, host, path):
    asked = await gateway.ask(path, model=host)
    (seen,) = gateway.fake.inference
    assert seen["path"] == (path if path in (TEXT, EMBEDDINGS) else CHAT)
    name = "phala" if host == PHALA else "redpill"
    assert asked.headers["x-kubetee-provider"] == name
    assert asked.headers["x-kubetee-backend-attested"] == VERIFIED.format(name)
    assert asked.headers[f"{PREFIX}-subject"] == f"provider:{name}"
    envelope = client.check_gateway(asked)  # the gateway's signature covers these very bytes
    assert {name: value for name, value in envelope.items() if name != "exchanges"} == {
        "schema": "kubetee.provider-evidence.v1", "kind": "aci-receipt/1", "provider": name}
    (exchange,) = envelope["exchanges"]
    assert (exchange["request_sha256"], exchange["response_sha256"], exchange["receipt_id"]) == (
        seen["request_sha256"], seen["response_sha256"], seen["receipt_id"])
    (result,) = await client.check_provider(envelope, client.Outside(), scope="model_instance")
    assert result.receipt_id == seen["receipt_id"] and result.model == MODEL
    text = json.dumps(envelope)
    assert "SECRET" not in text and not any(key in text for key in KEYS.values())


@pytest.mark.parametrize("path", [CHAT, TEXT, EMBEDDINGS, RESPONSES, ANTHROPIC])
async def test_every_changed_copy_is_refused_on_every_route(gateway, path):
    asked, outside = await gateway.ask(path), client.Outside()
    await client.check_provider(client.check_gateway(asked), outside)
    refused = dict(await client.negative_runs(asked, outside))
    assert len(refused) == 8 and "accepted" not in refused.values()
    assert refused["one byte of the envelope changed"] == "envelope_digest_mismatch"
    assert refused["one byte of the signed statement changed"] == "proof_signature_invalid"


@pytest.mark.parametrize(("path", "field"), [(TEXT, "prompt"), (EMBEDDINGS, "input"), (RESPONSES, "input")])
async def test_on_a_route_without_a_recipe_the_signature_covers_the_request(gateway, path, field):
    asked = await gateway.ask(path)
    signed = client.check_statement(asked)
    assert client.covered(signed) == "the request (not the answer)"
    for change in ({field: "another"}, {"model": "another"}):
        other = client.Asked(path, {**asked.request, **change}, asked.headers, asked.body, NONCE, DER, asked.bundle)
        with pytest.raises(client.Refused, match="request_digest_mismatch"):
            client.check_statement(other)


async def test_the_signature_covers_the_items_the_client_sent_also_when_a_hook_edits_them(gateway, monkeypatch):
    edited = []

    class Edits(CustomLogger):
        async def async_pre_call_deployment_hook(self, kwargs: dict, call_type: Any) -> None:
            if isinstance(kwargs.get("input"), list):
                kwargs["input"][0]["content"] = "edited"  # in place, as LiteLLM does with encrypted reasoning
                edited.append(call_type)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, Edits()])
    asked = await gateway.ask(RESPONSES, input=[{"role": "user", "content": PROMPT}])
    assert edited and client.covered(client.check_statement(asked)) == "the request (not the answer)"


def left_out(asked: client.Asked, why: str) -> None:
    assert asked.headers["x-kubetee-backend-attested"] == f"not available (provider: phala; evidence left out, {why})"
    assert evidence_headers(asked) == [] and "x-kubetee-proof-signature" not in asked.headers
    with pytest.raises(client.Unverified, match="envelope_left_out"):
        client.check_gateway(asked)


@pytest.mark.parametrize("path", [TEXT, EMBEDDINGS, RESPONSES])
async def test_an_answer_never_fails_over_a_request_that_cannot_be_hashed(gateway, monkeypatch, path):
    plain = await gateway.ask(path, headers={})
    monkeypatch.setattr(kubetee_proof, "jcs_pieces", lambda _value: iter(["a\ud83d"]))  # cannot be written as UTF-8
    asked = await gateway.ask(path)
    assert len(gateway.fake.inference) == 2 and (support.ANSWER in asked.body) == (support.ANSWER in plain.body)
    left_out(asked, "the request could not be hashed")
    assert asked.headers["x-kubetee-proof-error"] == "no proof: the request could not be hashed"


@pytest.mark.parametrize(("path", "field"), [(TEXT, "prompt"), (EMBEDDINGS, "input"), (RESPONSES, "input")])
@pytest.mark.parametrize("text", ['["a", 1' + "0" * 400 + "]", '"a\\ud83d"'])
async def test_what_a_client_sends_is_answered_the_same_with_and_without_the_question(gateway, path, field, text):
    """A number no double holds, and half of a surrogate pair (LiteLLM itself refuses that one)."""
    body = f'{{"model": "{PHALA}", "{field}": {text}}}'.encode()
    plain, asked = [await gateway.post(path, body, {"content-type": "application/json", **more})
                    for more in ({}, {"X-KubeTEE-Proof": NONCE})]
    assert plain.status_code == asked.status_code, asked.text
    assert "provider-evidence (" not in asked.headers.get("x-kubetee-backend-attested", "")
    assert "x-kubetee-proof-signature" not in asked.headers and PREFIX not in asked.headers


async def test_an_envelope_comes_only_with_the_proof_a_client_asked_for(gateway, monkeypatch):
    def fails(**_: Any) -> dict[str, str]:
        raise RuntimeError("no key")
    monkeypatch.setattr(kubetee_proof, "proof_headers", fails)
    left_out(await gateway.ask(), "it could not be signed")


async def test_the_evidence_of_an_encrypted_request_travels_in_the_encrypted_part(gateway):
    asked, wire = await gateway.ask_encrypted()
    assert not any(name.startswith((PREFIX, "x-kubetee-proof", "x-kubetee-backend")) for name in wire.headers)
    assert gateway.fake.inference[0]["receipt_id"].encode() not in wire.content
    envelope = client.check_gateway(asked)
    (result,) = await client.check_provider(envelope, client.Outside())
    assert result.receipt_id == gateway.fake.inference[0]["receipt_id"]


async def test_a_nonce_header_asks_as_well(gateway, monkeypatch):
    async def payload(*_: Any, **__: Any) -> dict[str, Any]:
        return {}
    monkeypatch.setattr(att, "get_attestation_payload", payload)  # the pod's own evidence needs its hardware
    monkeypatch.setattr(att, "_attestation_headers", lambda *_: {"X-KubeTEE-Nonce": NONCE})
    asked = await gateway.ask(headers={"X-KubeTEE-Nonce": NONCE})
    assert asked.headers["x-kubetee-backend-attested"] == VERIFIED.format("phala")
    assert envelope_of(asked)["exchanges"][0]["verified"]


@pytest.mark.parametrize("path", [CHAT, TEXT, EMBEDDINGS, RESPONSES, ANTHROPIC])
async def test_an_attempt_on_the_other_provider_is_listed_with_the_answer(gateway, monkeypatch, path):
    serve(monkeypatch, row(PHALA, "both", order=1), row(REDPILL, "both", order=2))
    gateway.fake.fail[PHALA] = [500] * 9  # LiteLLM's client of embeddings tries again itself
    asked = await gateway.ask(path, model="both")
    assert asked.headers["x-kubetee-provider"] == "redpill"
    assert asked.headers["x-kubetee-backend-attested"] == VERIFIED.format("redpill")
    *failed, served = client.check_gateway(asked)["exchanges"]
    assert len(failed) == 9 - len(gateway.fake.fail[PHALA]) >= 1  # every request Phala had is listed
    for exchange in failed:
        assert (exchange["host"], exchange["status"], exchange["answered"], exchange["receipt"]) == (PHALA, 500, False, None)
    assert (served["host"], served["status"], served["answered"]) == (REDPILL, 200, True)
    assert len(await client.check_provider(client.check_gateway(asked), client.Outside())) == len(failed) + 1


@pytest.mark.parametrize(("harm", "label"), [
    (lambda fake: setattr(fake, "break_signature", True), "receipt check: signature_invalid"),
    (lambda fake: setattr(fake, "receipt_status", 404), "receipt check: receipt_fetch_failed"),
    (lambda fake: setattr(fake, "session_status", 404), "session record: session_record_unchecked"),
    (lambda fake: setattr(fake, "upstream", support.PRIVATEMODE),
     "model upstream not attested by hardware, as stated by the provider: "
     "privatemode-proxy/co-deployed-contrast/v1, scope not stated")])
async def test_a_check_that_failed_is_named_signed_and_never_reads_as_attested(gateway, harm, label):
    harm(gateway.fake)
    asked = await gateway.ask()
    assert support.ANSWER in asked.body
    assert asked.headers["x-kubetee-backend-attested"] == f"not available (provider: phala; {label})"
    (exchange,) = client.check_gateway(asked)["exchanges"]
    assert exchange["verified"] is False
    with pytest.raises(client.Refused):
        await client.check_provider(client.check_gateway(asked), client.Outside())


# --- where there is none --------------------------------------------------------------------------------------

def none_for(asked: client.Asked, name: str = "phala") -> None:
    assert asked.headers["x-kubetee-backend-attested"] == f"not available (provider: {name})"
    assert evidence_headers(asked) == []


@pytest.mark.parametrize("path", [CHAT, TEXT, RESPONSES, ANTHROPIC])
async def test_the_headers_of_a_stream_have_none_and_the_proof_alone_adds_no_chunk(gateway, path):
    """Its receipt exists after its last byte."""
    asked = await gateway.ask(path, stream=True)
    assert support.ANSWER in asked.body and "kubetee_evidence" not in asked.body
    assert client.STREAM not in asked.headers and f"{PHALA} receipts" not in gateway.fake.calls
    none_for(asked)


# --- the evidence chunk of a stream ---------------------------------------------------------------------------

STREAMED = {"X-KubeTEE-Proof": NONCE, "X-KubeTEE-Stream-Evidence": "1"}


@pytest.mark.parametrize("host", [PHALA, REDPILL])
@pytest.mark.parametrize("more", [{}, {"stream_options": {"include_usage": True}}])
async def test_a_stream_ends_with_its_evidence_and_the_clients_check_passes(gateway, host, more):
    gateway.fake.words = ["one", " two", " three"]
    asked, other = [await gateway.ask(model=host, headers=STREAMED, stream=True, **more) for _ in range(2)]
    assert asked.headers[client.STREAM] == "kubetee.stream-proof.v1"
    envelope, outside = client.check_stream(asked), client.Outside()
    (result,) = await client.check_provider(envelope, outside, scope="model_instance")
    seen = gateway.fake.inference[0]
    assert (result.receipt_id, envelope["exchanges"][0]["response_sha256"]) == (seen["receipt_id"], seen["response_sha256"])
    refused = dict(await client.negative_stream_runs(asked, other, outside))
    assert len(refused) == 13 and "accepted" not in refused.values() and "not_applicable" not in refused.values()
    *text, chunk, _done = client.events(asked.raw)
    assert b" three" in b"".join(text) and b"three" not in chunk and PROMPT.encode() not in chunk


async def test_an_sdk_client_reads_the_chunk_as_one_without_choices(gateway):
    from openai.types.chat import ChatCompletionChunk
    asked = await gateway.ask(headers=STREAMED, stream=True)
    chunks = [ChatCompletionChunk.model_validate_json(event.removeprefix(b"data: "))
              for event in client.events(asked.raw)[:-1]]
    assert chunks[-1].choices == [] and chunks[-1].id == chunks[0].id and chunks[-1].model == chunks[0].model
    assert chunks[-1].kubetee_evidence["spec"] == "kubetee.stream-proof.v1"


async def test_an_encrypted_stream_has_the_chunk_inside_and_a_cut_one_is_still_seen(gateway):
    asked, wire = await gateway.ask_encrypted(headers={"X-KubeTEE-Stream-Evidence": "1"}, stream=True)
    assert b"kubetee_evidence" not in wire.content and client.STREAM not in wire.headers
    assert asked.headers[client.STREAM] == "kubetee.stream-proof.v1"
    (result,) = await client.check_provider(client.check_stream(asked), client.Outside())
    assert result.receipt_id == gateway.fake.inference[0]["receipt_id"]
    *records, end = client.events(wire.content)
    assert json.loads(end.removeprefix(b"data: "))["t"] == "end"
    assert [json.loads(record.removeprefix(b"data: "))["t"] for record in records].count("end") == 0


@pytest.mark.parametrize("path", [TEXT, RESPONSES, ANTHROPIC])
async def test_a_stream_of_another_route_says_why_it_has_no_chunk(gateway, path):
    asked = await gateway.ask(path, headers=STREAMED, stream=True)
    assert asked.headers[client.STREAM] == "not available (only on chat completion streams)"
    assert support.ANSWER in asked.body and "kubetee_evidence" not in asked.body


async def test_the_question_without_a_proof_is_answered_in_the_header(gateway):
    asked = await gateway.ask(headers={"X-KubeTEE-Stream-Evidence": "1"}, stream=True)
    assert asked.headers[client.STREAM] == "not available (send X-KubeTEE-Proof with this header)"
    assert "kubetee_evidence" not in asked.body


async def test_an_answer_that_is_not_streamed_keeps_its_evidence_in_the_headers(gateway):
    asked = await gateway.ask(headers=STREAMED)
    assert client.STREAM not in asked.headers and client.check_gateway(asked)["kind"] == "aci-receipt/1"


async def test_an_attempt_on_the_other_provider_is_in_the_chunk_as_well(gateway, monkeypatch):
    serve(monkeypatch, row(PHALA, "both", order=1), row(REDPILL, "both", order=2))
    gateway.fake.fail[PHALA] = [500] * 9
    asked = await gateway.ask(model="both", headers=STREAMED, stream=True)
    envelope = client.check_stream(asked)
    *failed, served = envelope["exchanges"]
    assert envelope["provider"] == "redpill" and served["host"] == REDPILL and served["answered"]
    assert failed and {exchange["host"] for exchange in failed} == {PHALA}


async def test_the_question_changes_neither_the_usage_nor_the_number_of_log_entries(gateway, monkeypatch):
    logged = []

    class Logs(CustomLogger):
        async def async_log_success_event(self, kwargs: Any, response_obj: Any, start_time: Any, end_time: Any) -> None:
            # A logger gets the accounting of a call, not its response (kubetee_privacy).
            entry = kwargs["standard_logging_object"]
            logged.append({name: entry.get(name) for name in (
                "prompt_tokens", "completion_tokens", "total_tokens", "response_cost", "call_type", "status")})
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, Logs()])
    counts = []
    for headers in ({"X-KubeTEE-Proof": NONCE}, STREAMED):
        logged.clear()
        await gateway.ask(headers=headers, stream=True)
        for _ in range(200):
            if logged:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        counts.append(list(logged))
    assert len(counts[0]) == 1 and counts[0] == counts[1]
    assert counts[0][0]["status"] == "success" and counts[0][0]["total_tokens"] > 0


def test_the_layer_is_the_innermost_one_inside_client_encryption():
    classes = [middleware.cls for middleware in proxy_server.app.user_middleware]
    assert classes[-2:] == [encryption.ClientE2EEMiddleware, stream_evidence.StreamEvidence]
    assert stream_evidence.assert_installed(proxy_server.app) == "stream evidence on"


# --- where there is none ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [RESPONSES, ANTHROPIC])
async def test_a_row_that_is_not_bridged_to_chat_has_none_on_these_routes(gateway, monkeypatch, path):
    """LiteLLM sends them with an HTTP client of its own, to a route the receipts here do not cover."""
    serve(monkeypatch, row(PHALA, bridged=False))
    answer = {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": MODEL,
              "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant", "content": [
                  {"type": "output_text", "text": support.ANSWER, "annotations": []}]}],
              "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
              "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
    real = LiteLLMAiohttpTransport.handle_async_request

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/responses":
            return httpx.Response(200, json=answer, request=request)
        return await real(transport, request)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    none_for(await gateway.ask(path))


@pytest.mark.parametrize("path", [RESPONSES, ANTHROPIC])
async def test_after_an_attempt_that_was_not_captured_the_answer_has_none(gateway, monkeypatch, path):
    """The first row is not bridged: RedPill had the request, and the list would not say so."""
    serve(monkeypatch, row(REDPILL, "both", order=1, bridged=False), row(PHALA, "both", order=2))
    real, uncaptured = LiteLLMAiohttpTransport.handle_async_request, []

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/responses":
            uncaptured.append(request.url.host)
            return httpx.Response(500, json={"error": {"message": "unit"}}, request=request)
        return await real(transport, request)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    none_for(await gateway.ask(path, model="both"))
    assert uncaptured and set(uncaptured) == {REDPILL}


@pytest.mark.parametrize("path", [CHAT, TEXT, EMBEDDINGS])
async def test_a_client_that_does_not_ask_changes_nothing_and_no_receipt_is_read(gateway, path):
    asked = await gateway.ask(path, headers={})
    await receipts.drain()
    assert evidence_headers(asked) == [] and "x-kubetee-backend-attested" not in asked.headers
    assert set(gateway.fake.calls) == {f"{PHALA} {path}"}


@pytest.mark.parametrize("host", [PHALA, REDPILL])
@pytest.mark.parametrize("path", [CHAT, TEXT, EMBEDDINGS])
async def test_off_says_what_it_says_today_and_keeps_no_record(gateway, monkeypatch, host, path):
    monkeypatch.setattr(provider, "MODE", "off")
    before = dict(aci._calls)
    asked = await gateway.ask(path, model=host)
    none_for(asked, "phala" if host == PHALA else "redpill")
    if path == CHAT:
        assert json.loads(asked.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == ""
    else:
        assert asked.headers["x-kubetee-proof-error"] == kubetee_proof.PROOF_ERROR_NO_RECIPE
    assert dict(aci._calls) == before
    assert gateway.fake.calls[f"{PHALA} receipts"] == 0


async def test_an_upstream_cannot_write_the_evidence(gateway, monkeypatch):
    monkeypatch.setattr(provider, "MODE", "off")
    gateway.fake.answer_headers = {"X-KubeTEE-Backend-Attested": "provider-evidence (forged)",
                                   "X-KubeTEE-Backend-Evidence": "forged", "X-KubeTEE-Backend-Evidence-Digest": "00" * 32}
    asked = await gateway.ask()
    none_for(asked)
    assert json.loads(asked.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == ""


async def test_two_clients_at_once_get_each_their_own_receipt(gateway):
    many = await asyncio.gather(*(gateway.ask(messages=[{"role": "user", "content": f"SECRET {n}"}]) for n in range(8)))
    ids = [envelope_of(asked)["exchanges"][0]["receipt_id"] for asked in many]
    assert len(set(ids)) == 8
    for asked in many:
        (exchange,) = client.check_gateway(asked)["exchanges"]
        (seen,) = [item for item in gateway.fake.inference if item["receipt_id"] == exchange["receipt_id"]]
        assert exchange["request_sha256"] == seen["request_sha256"]


# --- the setting and the clients of the rows ------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["off", "on"])
def test_the_overlay_starts_with_either_setting_and_the_clients_match_it(mode):
    code = ("from content_filter_support import load_overlay\nload_overlay()\nimport redpill_tee, kubetee_aci_evidence as a\n"
            "redpill_tee.assert_installed()\nfrom litellm.llms.openai.completion import handler\n"
            "print('text client:', getattr(handler.build_async_openai_client, a.MARK, False))\n"
            "from litellm.proxy.proxy_server import app\nimport kubetee_stream_evidence as s\nprint(s.assert_installed(app))")
    here = str(Path(__file__).resolve().parent)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env={
        **os.environ, "KUBETEE_PROVIDER_EVIDENCE": mode,
        "PYTHONPATH": os.pathsep.join([here, str(support.OVERLAY), os.environ.get("PYTHONPATH", "")])})
    assert done.returncode == 0, done.stderr[-3000:]
    assert f"text client: {mode == 'on'}" in done.stdout and f"stream evidence {mode}" in done.stdout


def test_a_client_that_does_not_match_the_setting_stops_the_start():
    import openai
    aci.assert_installed(redpill_tee.build_public_upstream_client)
    with pytest.raises(RuntimeError, match="chat client of a Phala row does not match KUBETEE_PROVIDER_EVIDENCE=on"):
        aci.assert_installed(lambda **_: openai.AsyncOpenAI(api_key="unit", http_client=httpx.AsyncClient()))
