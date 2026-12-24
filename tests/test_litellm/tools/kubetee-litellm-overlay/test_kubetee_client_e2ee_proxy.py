# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-to-gateway encryption on the real proxy application.

The real LiteLLM proxy app with every overlay hook as the image registers them
(``sitecustomize``), ``KUBETEE_CLIENT_E2EE=on``, the real router, and a local
model backend that records what it is sent. Each case is sent twice, plain and
encrypted: the gateway must treat the decrypted request like the plain one
(authentication, the content filter on a row, routing, usage, cost, the proof),
and the two answers must be the same once the encrypted one is opened.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The setting and the key file, as the pod spec and the entrypoint give them: before the overlay loads.
os.environ["KUBETEE_CLIENT_E2EE"] = "on"
os.environ["KUBETEE_CLIENT_E2EE_KEY_FILE"] = str(Path(tempfile.mkdtemp(prefix="kubetee-e2ee-")) / "client-e2ee.key")

from content_filter_support import MASTER_KEY, Backend, call, load_overlay  # noqa: E402

load_overlay()

import client_e2ee_support as s  # noqa: E402
import kubetee_client_e2ee as gateway  # noqa: E402

assert gateway.main() == 0  # the entrypoint's key step

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.guardrails import guardrail_registry  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

SECRET = "AKIAIOSFODNN7EXAMPLE"  # AWS's documented example key id
MASKED = "maskedcodename"
FILTER = "outside-content-filter"
GUARDED = "outside/guarded"
PLAIN = "outside/plain"
DOWN = "inside/down"
TEXT = "a lighthouse at dusk, plan 4711"

BACKEND = Backend()


class Usage(CustomLogger):
    """What the gateway's own accounting is handed for each call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        logged = kwargs.get("standard_logging_object") or {}
        self.calls.append(
            {
                "model_group": logged.get("model_group"),
                "model_id": logged.get("model_id"),
                "prompt_tokens": logged.get("prompt_tokens"),
                "completion_tokens": logged.get("completion_tokens"),
                "total_tokens": logged.get("total_tokens"),
                "response_cost": logged.get("response_cost"),
                "call_type": logged.get("call_type"),
                "status": logged.get("status"),
            }
        )


# One instance for the file: LiteLLM keeps the callbacks it has seen.
USAGE = Usage()


@pytest.fixture
def proxy(monkeypatch):
    BACKEND.calls.clear()
    USAGE.calls.clear()
    handler = guardrail_registry.InMemoryGuardrailHandler()
    usage = USAGE
    monkeypatch.setattr(litellm, "callbacks", [usage])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", handler)
    handler.initialize_guardrail(
        {
            "guardrail_id": "g-1",
            "guardrail_name": FILTER,
            "litellm_params": {
                "guardrail": "litellm_content_filter",
                "mode": "pre_call",
                "patterns": [{"pattern_type": "prebuilt", "pattern_name": "aws_access_key", "action": "BLOCK"}],
                "blocked_words": [{"keyword": MASKED, "action": "MASK"}],
            },
        },
        source="db",
    )
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                # A row outside the TEE fleet, with the content filter on it.
                BACKEND.row(GUARDED, "row-guarded", tags=["origin=saygm"], guardrails=[FILTER], input_cost_per_token=0.001),
                BACKEND.row(PLAIN, "row-plain", tags=["origin=saygm"], input_cost_per_token=0.002),
                BACKEND.row(DOWN, "row-down", tags=["origin=saygm"], prefix="down"),
            ],
            num_retries=0,
        ),
    )
    return usage


def _chat(text: str, model: str, **more: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], **more}


def _auth(key: str | None) -> dict[str, str]:
    return {} if key is None else {"Authorization": f"Bearer {key}"}


async def _send(content: bytes, headers: dict[str, str]) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post(s.PATH, content=content, headers=headers)


async def _plain(payload: Any, *, key: str | None = MASTER_KEY, **headers: str) -> httpx.Response:
    return await _send(json.dumps(payload).encode(), {**_auth(key), "Content-Type": "application/json", **headers})


async def _encrypted(payload: Any, *, key: str | None = MASTER_KEY, **headers: str) -> s.Opened:
    pod = gateway.pod_key()
    document, content_key = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    response = await _send(document, {**_auth(key), "Content-Type": s.CONTENT_TYPE, **headers})
    # Nothing of the request or of the answer is readable on the wire.
    for readable in (b"lighthouse", b"4711", b"hello", b"error", SECRET.encode(), MASKED.encode(), b"outside/"):
        assert readable not in response.content, readable
    assert response.headers["x-kubetee-e2ee"] == s.VERSION
    return s.open_http_response(response, content_key)


_VOLATILE = re.compile(rb'"(request_id|created)":\s*("[0-9a-f-]+"|[0-9]+)')


def _stable(body: bytes) -> bytes:
    """A body without the members that differ from one call to the next."""
    return _VOLATILE.sub(b"", body)


# What the application in the middle bills and routes on: the same for both forms of a call.
BILLING = (
    "x-litellm-model-group",
    "x-litellm-model-id",
    "x-litellm-response-cost",
    "x-litellm-response-cost-input",
    "x-litellm-response-cost-output",
    "x-litellm-key-spend",
    "x-litellm-attempted-retries",
    "x-litellm-attempted-fallbacks",
)


async def _both(usage: Usage, payload: Any, *, key: str | None = MASTER_KEY) -> tuple[httpx.Response, s.Opened]:
    """One call plain and once more encrypted; asserts that the two were handled alike."""
    BACKEND.calls.clear()
    usage.calls.clear()
    plain = await _plain(payload, key=key)
    await _settled(usage, plain.status_code)
    plain_backend, plain_usage = list(BACKEND.calls), list(usage.calls)

    BACKEND.calls.clear()
    usage.calls.clear()
    opened = await _encrypted(payload, key=key)
    await _settled(usage, opened.status)

    assert opened.http_status == opened.status == plain.status_code
    assert opened.content_type == plain.headers.get("content-type")
    assert _stable(opened.body) == _stable(plain.content)
    assert BACKEND.calls == plain_backend  # the provider was sent the same bytes, or nothing, both times
    assert usage.calls == plain_usage  # and the gateway accounted the same call
    for name in BILLING:
        assert opened.clear_headers.get(name) == plain.headers.get(name), name
    return plain, opened


async def _settled(usage: Usage, status: int) -> None:
    """The accounting callback runs after the answer is sent: wait for it."""
    if status != 200:
        await asyncio.sleep(0.2)
        return
    for _ in range(200):
        if usage.calls:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the gateway accounted nothing for an answered call")


def _chat_calls() -> list[dict[str, Any]]:
    return [json.loads(body) for _, path, body in BACKEND.calls if path.endswith("/chat/completions")]


# --- installed on the real application -------------------------------------------------------------------


def test_the_real_application_carries_the_middleware_where_the_start_check_wants_it(proxy):
    assert gateway.assert_installed(proxy_server.app) == f"client E2EE on, key {gateway.pod_key().kid}"
    assert gateway.assert_installed() == f"client E2EE on, key {gateway.pod_key().kid}"
    names = [middleware.cls.__name__ for middleware in proxy_server.app.user_middleware]
    assert names.count("ClientE2EEMiddleware") == 1
    assert names.index("ErrorTextMiddleware") < names.index("ClientE2EEMiddleware")


@on_module_loop
async def test_an_answer_is_the_plain_answer_and_is_accounted_the_same(proxy):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN))
    assert plain.status_code == 200 and json.loads(opened.body)["choices"][0]["message"]["content"] == "hello"
    assert _chat_calls() == [{"model": "backend", "messages": [{"role": "user", "content": TEXT}]}]
    assert proxy.calls[0]["model_group"] == PLAIN and proxy.calls[0]["total_tokens"] == 2
    assert proxy.calls[0]["response_cost"] == pytest.approx(0.002)
    assert opened.clear_headers["x-litellm-response-cost"] == "0.002"


@on_module_loop
async def test_a_stream_is_the_plain_stream_and_is_accounted_the_same(proxy):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN, stream=True))
    assert plain.status_code == 200 and opened.content_type.startswith("text/event-stream")
    assert opened.body.endswith(b"data: [DONE]\n\n") and b'"content":"hello"' in opened.body
    assert _chat_calls()[0]["stream"] is True
    assert len(proxy.calls) == 1 and proxy.calls[0]["model_group"] == PLAIN


@on_module_loop
@pytest.mark.parametrize("key", ["sk-not-a-key", None], ids=["a wrong key", "no key"])
async def test_authentication_runs_on_the_authorization_header_as_for_a_plain_call(proxy, key):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN), key=key)
    assert plain.status_code == 401 and json.loads(opened.body)["error"]["type"] == "auth_error"
    assert BACKEND.calls == [] and proxy.calls == []


@on_module_loop
async def test_the_content_filter_of_a_row_blocks_an_encrypted_request_like_a_plain_one(proxy):
    plain, opened = await _both(proxy, _chat(f"use {SECRET} now", GUARDED))
    assert plain.status_code == 400
    error = json.loads(opened.body)["error"]
    assert "aws_access_key" in error["message"] and SECRET not in opened.body.decode()
    assert BACKEND.calls == []


@on_module_loop
async def test_the_content_filter_of_a_row_masks_in_an_encrypted_request_like_in_a_plain_one(proxy):
    plain, _ = await _both(proxy, _chat(f"the {MASKED} lighthouse", GUARDED))
    assert plain.status_code == 200
    sent = _chat_calls()[0]["messages"][0]["content"]
    assert MASKED not in sent and "lighthouse" in sent


@on_module_loop
async def test_a_clean_request_passes_the_content_filter_in_both_forms(proxy):
    plain, _ = await _both(proxy, _chat(TEXT, GUARDED))
    assert plain.status_code == 200 and _chat_calls()[0]["messages"][0]["content"] == TEXT
    assert proxy.calls[0]["model_group"] == GUARDED and proxy.calls[0]["response_cost"] == pytest.approx(0.001)


@on_module_loop
@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (_chat(TEXT, DOWN), 500),
        (_chat(TEXT, "no/such-model"), 400),
        ({"model": PLAIN}, 400),
        (["not", "a", "chat"], None),
    ],
    ids=["the provider fails", "an unknown model", "no messages", "not an object"],
)
async def test_an_error_is_the_plain_error_encrypted(proxy, payload, status):
    plain, opened = await _both(proxy, payload)
    assert plain.status_code >= 400 and (status is None or plain.status_code == status), plain.text
    assert b"error" in opened.body or b"detail" in opened.body


@on_module_loop
async def test_a_replayed_request_is_refused_by_the_real_application(proxy):
    pod = gateway.pod_key()
    document, content_key = s.seal_request(
        json.dumps(_chat(TEXT, PLAIN)).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    headers = {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}
    first = await _send(document, headers)
    again = await _send(document, headers)
    assert s.open_http_response(first, content_key).status == 200
    assert again.status_code == 400 and again.json()["error"]["code"] == gateway.CODE_REPLAY
    assert again.headers["x-kubetee-e2ee-error"] == gateway.CODE_REPLAY and "x-kubetee-e2ee" not in again.headers
    assert again.json()["error"]["message"] == gateway.REFUSALS[gateway.CODE_REPLAY][1]
    assert len(_chat_calls()) == 1


@on_module_loop
async def test_a_request_for_a_key_this_instance_does_not_hold_gets_the_refusal_before_authentication(proxy, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    stranger = gateway.PodKey.from_private(X25519PrivateKey.generate())
    document, _ = s.seal_request(b"{}", {stranger.kid: stranger.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())))
    # No API key and no nonce: the refusal still comes, without an attestation and without a provider call.
    response = await _send(document, {"Content-Type": s.CONTENT_TYPE})
    assert response.status_code == 409 and response.json()["error"]["code"] == gateway.CODE_KEY_UNKNOWN
    assert "attestation" not in response.json() and "attestation_error" in response.json()
    assert BACKEND.calls == []


@on_module_loop
async def test_a_query_string_cannot_change_the_model_of_an_encrypted_request(proxy):
    """The route takes ``model`` from the query before the body: a plain request shows it, an encrypted one is refused."""
    pod = gateway.pod_key()
    payload = _chat("a lighthouse keeper counts ships", PLAIN)
    before = len(_chat_calls())
    plain = await call("POST", f"/v1/chat/completions?model={GUARDED}", json=payload)
    assert plain.status_code == 200 and plain.headers["x-litellm-model-group"] == GUARDED
    assert len(_chat_calls()) == before + 1
    document, _ = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        refused = await client.post(
            f"/v1/chat/completions?model={GUARDED}",
            content=document,
            headers={**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE},
        )
    assert refused.status_code == 400 and refused.json()["error"]["code"] == gateway.CODE_MALFORMED
    assert refused.headers["x-kubetee-e2ee-error"] == gateway.CODE_MALFORMED
    assert len(_chat_calls()) == before + 1
    # The same document without the query is accepted: the refusal ran nothing and recorded nothing.
    accepted = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE})
    assert accepted.status_code == 200 and accepted.headers["x-litellm-model-group"] == PLAIN


@on_module_loop
async def test_other_routes_refuse_the_content_type_and_plain_requests_on_them_are_untouched(proxy):
    pod = gateway.pod_key()
    document, _ = s.seal_request(b"{}", {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())))
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        for path in ("/v1/embeddings", "/v1/responses", "/chat/completions", "/key/generate"):
            refused = await client.post(path, content=document, headers={**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE})
            assert refused.status_code == 415 and refused.json()["error"]["code"] == gateway.CODE_ROUTE, path
    embeddings = await call("POST", "/v1/embeddings", json={"model": PLAIN, "input": "a lighthouse"})
    assert embeddings.status_code == 200 and "x-kubetee-e2ee" not in embeddings.headers
    assert BACKEND.calls[-1][1].endswith("/embeddings")


@on_module_loop
async def test_the_gateway_logs_nothing_of_an_encrypted_call_that_it_does_not_log_of_a_plain_one(proxy, caplog):
    caplog.set_level(logging.INFO, logger="LiteLLM Proxy")
    pod = gateway.pod_key()
    payload = _chat(f"use {SECRET} now, plan 4711", GUARDED)
    document, content_key = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    nonce = s.random_nonce()
    response = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE, "X-KubeTEE-E2EE-Nonce": nonce})
    assert s.open_http_response(response, content_key).status == 400
    text = "\n".join(record.getMessage() for record in caplog.records)
    envelope = json.loads(document)
    for secret in (SECRET, "4711", content_key.hex(), s.b64u(content_key), nonce, envelope["ct"][:40], envelope["recipients"][0]["wk"]):
        assert secret not in text
