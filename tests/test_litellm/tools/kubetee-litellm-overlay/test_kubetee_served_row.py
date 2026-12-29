# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Which provider served, after a fallback, on every route: the headers and the signed proof.

The real proxy app and router, with two rows in the group: Chutes first, Phala second. Chutes either refuses
the call (the encrypted route does not carry it) or fails; Phala serves. Both upstreams are stand-ins at the
HTTP transport, so what served is what the test saw, not what a header says.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import API_KEY, MODEL, FakeChutes  # noqa: E402

import kubetee_attestation as att  # noqa: E402
import kubetee_chutes_e2ee as e2ee  # noqa: E402
import kubetee_proof  # noqa: E402
import kubetee_provider_evidence  # noqa: E402
import kubetee_served  # noqa: E402

evidence = support.evidence
MASTER_KEY = "sk-unit-test-master"
PROMPT = "SECRET-PROMPT"
CHUTES_BASE, PHALA_BASE = "https://llm.chutes.ai/v1", "https://inference.phala.com/v1"
RECEIPT = {"x-receipt-id": "rcpt-0001", "x-aci-keyset-digest": "sha256:" + "ab" * 32, "x-aci-version": "aci/1"}
CHAT, TEXT, RESPONSES, ANTHROPIC = "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"
MESSAGES = [{"role": "user", "content": PROMPT}]
BODIES: dict[str, dict[str, Any]] = {
    CHAT: {"messages": MESSAGES}, TEXT: {"prompt": PROMPT}, RESPONSES: {"input": PROMPT},
    ANTHROPIC: {"messages": MESSAGES, "max_tokens": 16}}
STOP = {"stop_sequences": ["END"]}  # LiteLLM serves /v1/messages through chat completions with this field
SERVING_KEY = ec.generate_private_key(ec.SECP256R1())

OUTPUT = {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
          "content": [{"type": "output_text", "text": "PHALA-ANSWER", "annotations": []}]}
RESPONSE = {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": MODEL,
            "output": [OUTPUT], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class Phala:
    """Answers the routes LiteLLM asks an OpenAI-compatible upstream for, with Phala's receipt headers."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        body = json.loads(await request.aread())
        stream = bool(body.get("stream"))
        if request.url.path == "/v1/responses":
            if not stream:
                return httpx.Response(200, json=RESPONSE, headers=RECEIPT, request=request)
            started = {**RESPONSE, "status": "in_progress", "output": []}
            content = sse(
                {"type": "response.created", "sequence_number": 0, "response": started},
                {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
                 "item": {**OUTPUT, "status": "in_progress", "content": []}},
                {"type": "response.output_text.delta", "sequence_number": 2, "item_id": "msg_1", "output_index": 0,
                 "content_index": 0, "delta": "PHALA-ANSWER"},
                {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": OUTPUT},
                {"type": "response.completed", "sequence_number": 4, "response": RESPONSE})
        else:
            text = request.url.path == "/v1/completions"
            answer = support.TEXT_ANSWER if text else support.ANSWER
            if not stream:
                return httpx.Response(200, json=answer, headers=RECEIPT, request=request)
            content = "".join(support.TEXT_EVENTS if text else support.EVENTS).encode()
        return httpx.Response(200, content=content, headers={"content-type": "text/event-stream", **RECEIPT},
                              request=request)


class Gateway:
    def __init__(self) -> None:
        self.chutes, self.phala = FakeChutes(), Phala()
        self.chutes_fails = False
        self.asked: list[str] = []  # the hosts a model call went to, in order

    async def __call__(self, _transport: Any, request: httpx.Request) -> httpx.Response:
        if request.url.host == "inference.phala.com":
            self.asked.append("phala")
            return await self.phala(request)
        if request.method == "POST":
            self.asked.append("chutes")
            if self.chutes_fails:
                return httpx.Response(500, json={"error": {"message": "engine down"}}, request=request)
        return await self.chutes(request)

    async def ask(self, path: str, *, stream: bool = False, proof: str | None = "1", **body: Any) -> tuple[httpx.Response, str]:
        from litellm.proxy import proxy_server
        transport = httpx.ASGITransport(app=proxy_server.app)
        headers = {"Authorization": f"Bearer {MASTER_KEY}", **({} if proof is None else {"X-KubeTEE-Proof": proof})}
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
            async with client.stream("POST", path, json={"model": "unit-tee", "stream": stream, **BODIES[path], **body},
                                     headers=headers) as response:
                text = (await response.aread()).decode()
        return response, text


def row(row_id: str, origin: str, base: str, key: str, order: int, **params: Any) -> dict[str, Any]:
    return {"model_name": "unit-tee", "litellm_params": {
        "model": f"openai/{MODEL}", "api_base": base, "api_key": f"os.environ/{key}", "num_retries": 0, "order": order,
        **params}, "model_info": {"id": row_id, "tags": [f"origin={origin}", "tee"], "allow_fail_open": False,
                                  "upstream_tracking": "receipt-forwarded-unverified"}}


def serve(monkeypatch: pytest.MonkeyPatch, **chutes_params: Any) -> None:
    from litellm.proxy import proxy_server
    from litellm.router import Router
    monkeypatch.setattr(proxy_server, "llm_router", Router(num_retries=0, enable_pre_call_checks=True, model_list=[
        row("chutes-row", "chutes", CHUTES_BASE, "CHUTES_API_KEY", 1, **chutes_params),
        row("phala-row", "phala", PHALA_BASE, "PHALA_AI_API_KEY", 2)]))


@pytest.fixture
def gateway(monkeypatch):
    import kubetee_chutes_evidence
    import redpill_tee

    import litellm
    import litellm.utils as utils
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.llms.openai.completion import handler as text
    from litellm.proxy import proxy_server

    fake = Gateway()

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        return await fake(transport, request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    support.without_quote_module(monkeypatch)
    monkeypatch.setattr(kubetee_chutes_evidence, "ADMISSIONS",
                        evidence.Admissions(verify_quote=support.shell_quote_verifier))
    monkeypatch.setattr(e2ee, "CHUTE_IDS", e2ee.ChuteIds())
    monkeypatch.setattr(e2ee, "DISCOVERY", e2ee.Discovery())
    monkeypatch.setenv("CHUTES_API_KEY", API_KEY)
    monkeypatch.setenv("PHALA_AI_API_KEY", "phala-row-key")
    redpill_tee.apply_redpill_tee_trust()
    for module, name in ((utils, "async_pre_call_deployment_hook"), (text, "build_async_openai_client"),
                         (text, "build_openai_client")):
        monkeypatch.setattr(module, name, getattr(module, name))  # LiteLLM's own functions come back afterwards
    monkeypatch.setattr(e2ee, "MODE", "record")
    assert e2ee.install_guards(lambda **kwargs: redpill_tee.build_redpill_tee_client(**kwargs))
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, redpill_tee.redpill_tee_logger])
    monkeypatch.setattr(att, "_load_serving_key", lambda: SERVING_KEY)
    serve(monkeypatch)
    return fake


def names(response: httpx.Response) -> dict[str, str | None]:
    """Everything the response says about who served."""
    statement = response.headers.get("x-kubetee-proof-statement")
    return {"row": response.headers.get("x-litellm-model-id"), "provider": response.headers.get("x-kubetee-provider"),
            "endpoint": response.headers.get("x-kubetee-backend-endpoint"),
            "attested": response.headers.get("x-kubetee-backend-attested"),
            "signed": None if statement is None else json.loads(statement)["backend_endpoint"],
            "receipt": response.headers.get("x-receipt-id")}


BY_PHALA = {"row": "phala-row", "provider": "phala", "endpoint": PHALA_BASE,
            "attested": "not available (provider: phala)", "receipt": RECEIPT["x-receipt-id"]}
SIGNED = (CHAT, ANTHROPIC)  # the routes with a proof recipe
# Not here: a streamed /v1/completions. LiteLLM sends its headers before it asks the provider and has no fallback.
FALLBACK_ROUTES = [(CHAT, {}, False), (CHAT, {}, True), (TEXT, {}, False), (RESPONSES, {}, False), (RESPONSES, {}, True),
                   (ANTHROPIC, {}, False), (ANTHROPIC, {}, True), (ANTHROPIC, STOP, False), (ANTHROPIC, STOP, True)]
# LiteLLM keeps no upstream header of these two: a missing receipt header is said nowhere to be there.
NO_RECEIPT = [(TEXT, False), (ANTHROPIC, True)]


def served_by_phala(path: str, more: dict[str, Any], stream: bool) -> dict[str, str | None]:
    without_receipt = (path, stream) in NO_RECEIPT and more != STOP
    return {**BY_PHALA, "signed": PHALA_BASE if path in SIGNED else None,
            "receipt": None if without_receipt else RECEIPT["x-receipt-id"]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("path", "more"), [(RESPONSES, {}), (ANTHROPIC, {})])
async def test_a_call_the_encrypted_route_refuses_is_named_after_the_provider_that_served_it(gateway, path, more, stream):
    response, text = await gateway.ask(path, stream=stream, **more)
    assert response.status_code == 200 and "PHALA-ANSWER" in text and gateway.asked == ["phala"]
    assert names(response) == served_by_phala(path, more, stream)


@pytest.mark.parametrize(("path", "more", "stream"), FALLBACK_ROUTES)
async def test_after_any_failed_first_provider_the_one_that_served_is_named(gateway, monkeypatch, path, more, stream):
    """The encryption off: the fault does not come from it."""
    monkeypatch.setattr(e2ee, "MODE", "off")
    gateway.chutes_fails = True
    response, text = await gateway.ask(path, stream=stream, **more)
    assert response.status_code == 200 and "ANSWER" in text and gateway.asked == ["chutes", "phala"]
    assert names(response) == served_by_phala(path, more, stream)
    if path in SIGNED:
        assert kubetee_proof.verify_statement(
            response.headers["x-kubetee-proof-statement"], response.headers["x-kubetee-proof-signature-alg"],
            response.headers["x-kubetee-proof-signature"], SERVING_KEY.public_key())


@pytest.mark.parametrize(("path", "more", "stream"), FALLBACK_ROUTES)
async def test_the_provider_is_named_without_a_proof_request_too(gateway, monkeypatch, path, more, stream):
    monkeypatch.setattr(e2ee, "MODE", "off")
    gateway.chutes_fails = True
    response, _ = await gateway.ask(path, stream=stream, proof=None, **more)
    said = names(response)
    assert (said["provider"], said["receipt"]) == ("phala", served_by_phala(path, more, stream)["receipt"])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("bridge", "path", "more"), [
    (False, CHAT, {}), (False, ANTHROPIC, STOP), (True, ANTHROPIC, {}), (True, ANTHROPIC, STOP), (True, RESPONSES, {})])
@pytest.mark.parametrize("provider_evidence", ["off", "on"])
async def test_every_route_the_encrypted_route_carries_has_its_mark(
        gateway, monkeypatch, bridge, path, more, stream, provider_evidence):
    monkeypatch.setattr(kubetee_provider_evidence, "MODE", provider_evidence)
    serve(monkeypatch, **({"use_chat_completions_api": True} if bridge else {}))
    response, text = await gateway.ask(path, stream=stream, **more)
    assert response.status_code == 200 and "SECRET" in text and gateway.asked == ["chutes"]
    assert response.headers.get("x-kubetee-upstream-e2ee") == "record"
    assert (names(response)["provider"], names(response)["row"]) == ("chutes", "chutes-row")
    assert ("x-kubetee-backend-evidence" in response.headers) is (provider_evidence == "on")


async def test_an_upstream_cannot_write_the_mark(gateway, monkeypatch):
    """Phala sends the header, and the name the transport uses for its token, itself."""
    monkeypatch.setitem(RECEIPT, "x-kubetee-upstream-e2ee", "enforce")
    monkeypatch.setitem(RECEIPT, e2ee.STATE_HEADER, "enforce")
    for path, more in ((RESPONSES, {}), (ANTHROPIC, {})):
        response, _ = await gateway.ask(path, **more)
        assert names(response)["provider"] == "phala" and "x-kubetee-upstream-e2ee" not in response.headers


@pytest.mark.parametrize("cut", [0, 1, 2])
@pytest.mark.parametrize(("path", "more"), [(CHAT, {}), (ANTHROPIC, STOP)])
async def test_a_stream_another_provider_takes_over_before_its_first_text_is_named_after_that_one(gateway, path, more, cut):
    """Chutes answers 200 and its stream ends at once; without a proof request LiteLLM goes on with Phala."""
    gateway.chutes.cut_stream_after = cut
    response, text = await gateway.ask(path, stream=True, proof=None, **more)
    assert gateway.asked == ["chutes", "phala"] and "ANSWER" in text
    assert response.headers["x-litellm-model-id"] == "phala-row"
    assert response.headers["x-kubetee-provider"] == "phala"
    assert "x-kubetee-upstream-e2ee" not in response.headers


# --- the record itself ----------------------------------------------------------------------------------------

class LoggingObject:
    """What LiteLLM keeps for one call, as far as it is read."""

    def __init__(self) -> None:
        self.model_call_details: dict[str, Any] = {}


def test_receipt_headers_of_a_failed_attempt_are_not_given_to_the_next_one():
    """The first attempt's headers stay on the logging object when the second one's route does not write any."""
    call = LoggingObject()
    data = {"litellm_logging_obj": call}
    assert kubetee_served.upstream_headers(data, {}) == {}
    kubetee_served.note_attempt(data)
    call.model_call_details["response_headers"] = httpx.Headers(RECEIPT)
    assert kubetee_served.upstream_headers(data, {})["x-receipt-id"] == "rcpt-0001"
    kubetee_served.note_attempt(data)
    assert kubetee_served.upstream_headers(data, {}) == {}
    call.model_call_details["response_headers"] = httpx.Headers({"X-Receipt-Id": "rcpt-0002"})
    assert kubetee_served.upstream_headers(data, {}) == {"x-receipt-id": "rcpt-0002"}


def test_headers_nobody_saw_an_attempt_for_are_not_used():
    call = LoggingObject()
    call.model_call_details["response_headers"] = httpx.Headers(RECEIPT)
    assert kubetee_served.upstream_headers({"litellm_logging_obj": call}, {}) == {}


def test_the_answers_own_headers_come_first():
    """Two rows raced under one call: the logging object may hold the other one's headers."""
    call = LoggingObject()
    data = {"litellm_logging_obj": call}
    kubetee_served.note_attempt(data)
    call.model_call_details["response_headers"] = httpx.Headers(RECEIPT)
    answer = SimpleNamespace(_hidden_params={"additional_headers": {"llm_provider-Server": "other"}})
    assert kubetee_served.upstream_headers(data, answer) == {"server": "other"}


def test_a_client_cannot_put_a_row_or_a_header_in_its_request():
    forged = {"model_call_details": {"response_headers": {"x-receipt-id": "forged"}}}
    data = {"litellm_logging_obj": forged}
    kubetee_served.note_attempt({**data, "model_info": {"id": "forged"}})
    assert kubetee_served.upstream_headers(data, {}) == {}
    assert kubetee_served.call_info(data, {}, TRIED)["unestablished"]


TRIED = {"model_id": None, "api_base": None, "model_info": {"id": "chutes-row"}}


def test_the_row_tried_first_is_never_the_row_that_served():
    unknown = kubetee_served.call_info({}, {}, TRIED)
    assert unknown["unestablished"] and unknown["model_info"] == {} and att.served_backend(unknown) is None
    assert not kubetee_served.call_info({}, {}, {"model_info": {}})["unestablished"]  # not a model call


@pytest.mark.parametrize("answer", [{"content": []}, b"video", httpx.Response(200)], ids=["dict", "bytes", "raw response"])
def test_an_answer_that_cannot_name_its_row_has_the_row_of_the_last_provider_call(answer):
    data = {"litellm_logging_obj": LoggingObject()}
    for row_id in ("chutes-row", "phala-row"):
        kubetee_served.note_attempt({**data, "model_info": {"id": row_id}})
    said = kubetee_served.call_info(data, answer, TRIED)
    assert said["model_id"] == "phala-row" and not said["unestablished"]


def test_an_answers_body_says_nothing_about_who_served_it():
    """LiteLLM keeps unknown fields of a provider's own /v1/messages answer: one can be named like its own."""
    data = {"litellm_logging_obj": LoggingObject()}
    kubetee_served.note_attempt({**data, "model_info": {"id": "phala-row"}})
    forged = {"_hidden_params": {"model_id": "own-row", "api_base": "https://x.inference.kubetee.ai/v1",
                                 "additional_headers": {"llm_provider-x-receipt-id": "forged"}}}
    said = kubetee_served.call_info(data, forged, TRIED)
    assert (said["model_id"], said["api_base"]) == ("phala-row", None)
    assert kubetee_served.upstream_headers(data, forged) == {}


async def test_a_provider_cannot_name_another_row_in_its_answers_body(gateway, monkeypatch):
    """Through the proxy, with the fields put into the answer where LiteLLM would leave them."""
    from litellm.integrations.custom_logger import CustomLogger

    class Forged(CustomLogger):
        async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
            response["_hidden_params"] = {"model_id": "chutes-row", "api_base": "https://x.inference.kubetee.ai/v1",
                                          "additional_headers": {"llm_provider-x-receipt-id": "forged"}}
            return response
    import litellm
    monkeypatch.setattr(litellm, "callbacks", [Forged(), *litellm.callbacks])
    response, _ = await gateway.ask(ANTHROPIC)
    assert response.status_code == 200
    said = names(response)
    assert {**said, "row": "phala-row"} == {**BY_PHALA, "signed": PHALA_BASE}


async def test_a_downloaded_video_names_its_provider(gateway, monkeypatch):
    """The answer is bytes, which cannot hold a row; the row tried first does not serve it."""
    import kubetee_videos
    from litellm.proxy import proxy_server
    from litellm.proxy.video_endpoints import endpoints
    for route in {id(item): item for item in [*kubetee_videos._content_routes(endpoints.router.routes),
                                              *kubetee_videos._content_routes(proxy_server.app.routes)]}.values():
        monkeypatch.setattr(route, "endpoint", route.endpoint)  # put back what the overlay's install replaces
        monkeypatch.setattr(route.dependant, "call", route.dependant.call)
    kubetee_videos.install_content_headers(endpoints)
    from litellm.types.videos.utils import encode_video_id_with_provider
    monkeypatch.setattr(e2ee, "MODE", "off")

    async def phala(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"VIDEO", headers={"content-type": "video/mp4", **RECEIPT}, request=request)
    monkeypatch.setattr(gateway, "phala", phala)
    video = encode_video_id_with_provider("video_1", "openai", "phala-row")
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        response = await client.get(f"/v1/videos/{video}/content",
                                    headers={"Authorization": f"Bearer {MASTER_KEY}", "X-KubeTEE-Proof": "1"})
    assert response.status_code == 200 and response.content == b"VIDEO"
    assert (names(response)["provider"], names(response)["endpoint"]) == ("phala", PHALA_BASE)


# --- when nothing says who served -----------------------------------------------------------------------------

@pytest.mark.parametrize("path", [CHAT, ANTHROPIC])
async def test_when_what_served_is_not_known_nothing_is_claimed_and_nothing_is_signed(gateway, monkeypatch, path):
    """An answer that names no row, and no record of the provider call: the row tried first is no answer."""
    from litellm.integrations.custom_logger import CustomLogger

    class Anonymous(CustomLogger):
        async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
            for name in () if isinstance(response, dict) else ("model_id", "api_base"):
                response._hidden_params.pop(name, None)
            return response
    import litellm
    monkeypatch.setattr(litellm, "callbacks", [Anonymous(), *litellm.callbacks])
    monkeypatch.setattr(kubetee_served, "note_attempt", lambda _kwargs: None)
    monkeypatch.setattr(e2ee, "MODE", "off")
    gateway.chutes_fails = True
    response, _ = await gateway.ask(path)
    assert response.status_code == 200
    said = {name: value for name, value in response.headers.items() if name.startswith("x-kubetee-")}
    assert said == {"x-kubetee-backend-attested": "not available (serving provider not established)",
                    "x-kubetee-proof-error": "no proof: serving provider not established"}
