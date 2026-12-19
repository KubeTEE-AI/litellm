# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A chat-shaped request that names a decisions model gets a 400 that says what to do.

A decisions row (``model_info.mode`` "decisions") is served only on
``POST /v1/systemone`` and ``/v1/decisions``. On ``/v1/chat/completions``,
``/v1/messages`` and ``/v1/responses`` it got a 400 whose text ("the gateway
could not route the request") did not say why. ``kubetee_route_guard`` now
refuses it before routing, still with a 400, with a message that names the
model kind, the route and the request shape. The check reads the row's mode,
never the model name.

Every request goes through the real proxy app and router; the decisions row
points at a local backend that answers a decision and counts its requests.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text  # noqa: E402
import kubetee_route_guard as guard  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
DECISIONS = "decisionmodels/unit-decisions-tee"
# A chat row whose name looks like a decisions model: the check reads the mode, not the name.
CHAT_NAMED_LIKE_DECISIONS = "decisionmodels/unit-chat-tee"


class Backend:
    def __init__(self) -> None:
        paths: list[str] = []
        self.paths = paths

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                paths.append(self.path)
                payload = json.dumps({
                    "answers": {"q": {"type": "noul", "noul": 0.5}},
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gateway(monkeypatch):
    backend = Backend()
    router = Router(
        model_list=[
            {
                "model_name": DECISIONS,
                "litellm_params": {"model": "eu_jev/unit-decisions", "api_base": backend.api_base,
                                   "api_key": "sk-unit-test-backend", "num_retries": 0},
                "model_info": {"id": "decisions-row", "mode": "decisions"},
            },
            {
                "model_name": CHAT_NAMED_LIKE_DECISIONS,
                "litellm_params": {"model": "openai/unit-chat", "api_key": "sk-unit-test-backend",
                                   "num_retries": 0, "mock_response": "hi"},
                "model_info": {"id": "chat-row", "mode": "chat"},
            },
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [guard.kubetee_route_guard_logger])
    yield backend
    backend.close()


async def _call(path: str, body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})


def _message(response: httpx.Response) -> str:
    body = response.json()
    error = body.get("error", body)
    return error.get("message", "") if isinstance(error, dict) else str(error)


CHAT_ROUTES = {
    "chat": ("/v1/chat/completions", {"model": DECISIONS, "messages": [{"role": "user", "content": "hi"}]}),
    "chat streamed": ("/v1/chat/completions", {"model": DECISIONS, "stream": True,
                                               "messages": [{"role": "user", "content": "hi"}]}),
    "messages": ("/v1/messages", {"model": DECISIONS, "max_tokens": 8,
                                  "messages": [{"role": "user", "content": "hi"}]}),
    "responses": ("/v1/responses", {"model": DECISIONS, "input": "hi"}),
}


@pytest.mark.parametrize("route", list(CHAT_ROUTES.values()), ids=list(CHAT_ROUTES))
async def test_a_chat_shaped_request_to_a_decisions_model_says_what_to_do(gateway, route):
    path, body = route

    response = await _call(path, body)

    assert response.status_code == 400, response.text
    message = _message(response)
    assert message == guard.DECISIONS_MODEL_MESSAGE
    assert "decisions model" in message
    assert "POST /v1/systemone" in message
    assert '{"model", "state", "questions"}' in message
    assert gateway.paths == []  # refused before the backend


async def test_the_400_is_an_openai_style_error(gateway):
    response = await _call(*CHAT_ROUTES["chat"])

    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "model"


async def test_the_correct_route_still_answers(gateway):
    body = {"model": DECISIONS, "state": "the sky is blue",
            "questions": {"q": {"type": "noul", "instructions": "is the sky blue?"}}}

    response = await _call("/v1/systemone", body)

    assert response.status_code == 200, response.text
    assert response.json()["answers"]["q"]["noul"] == 0.5
    assert len(gateway.paths) == 1


async def test_a_chat_row_is_keyed_on_its_mode_not_its_name(gateway):
    response = await _call("/v1/chat/completions",
                           {"model": CHAT_NAMED_LIKE_DECISIONS, "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "hi"


async def test_an_unknown_model_is_left_to_the_router(gateway):
    response = await _call("/v1/chat/completions",
                           {"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code != 200
    assert _message(response) != guard.DECISIONS_MODEL_MESSAGE


def test_the_error_text_middleware_keeps_the_message():
    assert kubetee_error_text.clean_message(guard.DECISIONS_MODEL_MESSAGE) == (guard.DECISIONS_MODEL_MESSAGE, None)


def test_a_mixed_group_is_left_to_the_router(monkeypatch):
    class Registry:
        def deployments(self, model, source):
            return [{"model_info": {"mode": "decisions"}}, {"model_info": {"mode": "chat"}}]

    class FakeRouter:
        def registry(self):
            return Registry()

    monkeypatch.setattr(proxy_server, "llm_router", FakeRouter())
    assert not guard._is_decisions_group("any")
