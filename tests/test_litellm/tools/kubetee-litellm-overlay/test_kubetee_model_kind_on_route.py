# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A request on the wrong kind of route gets a 400 that names the right one, before a provider sees it.

``kubetee_route_guard`` compares the row's ``model_info.mode`` with the route. Every request goes through the real
proxy app and router. The backend answers chat and 404 for everything else.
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
MODES = {
    "unit/chat-tee": "chat",
    "unit/embedding-tee": "embedding",
    "unit/image-tee": "image_generation",
    "unit/video-tee": "video_generation",
    "unit/no-mode-tee": None,
}
CHAT, EMBEDDING, IMAGE, VIDEO, NO_MODE = MODES
ALIAS = "unit/chat-by-another-name"
MESSAGES = [{"role": "user", "content": "hi"}]
ANSWER = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
ROUTES = {
    "/v1/chat/completions": {"messages": MESSAGES},
    "/v1/completions": {"prompt": "hi"},
    "/v1/messages": {"messages": MESSAGES, "max_tokens": 8},
    "/v1/responses": {"input": "hi"},
    "/v1/embeddings": {"input": "hi"},
    "/v1/images/generations": {"prompt": "hi"},
    "/v1/videos": {"prompt": "hi"},
}
CHAT_ROUTES = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
WRONG = [
    *((route, model) for route in CHAT_ROUTES for model in (EMBEDDING, IMAGE, VIDEO)),
    *(("/v1/embeddings", model) for model in (CHAT, IMAGE, VIDEO)),
    *(("/v1/images/generations", model) for model in (CHAT, EMBEDDING, VIDEO)),
    *(("/v1/videos", model) for model in (CHAT, EMBEDDING, IMAGE)),
]


@pytest.fixture
def gateway(monkeypatch):
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            paths.append(self.path)
            known = self.path.endswith("/chat/completions")
            payload = json.dumps(ANSWER if known else {"error": {"message": "no route available"}}).encode()
            self.send_response(200 if known else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    router = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/unit-model", "api_base": base, "api_key": "sk-unit-test-backend",
                                   "num_retries": 0},
                "model_info": {"id": name, "cooldown_time": 300, **({"mode": mode} if mode else {})},
            }
            for name, mode in MODES.items()
        ],
        num_retries=3,
        cooldown_time=5,
        model_group_alias={ALIAS: CHAT},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [guard.kubetee_route_guard_logger])
    yield paths
    server.shutdown()
    server.server_close()


async def _call(path: str, model: str, **fields: object) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json={"model": model, **ROUTES[path], **fields},
                                 headers={"Authorization": f"Bearer {MASTER_KEY}"})


async def test_a_right_request_is_answered_after_a_refused_one(gateway):
    wrong = await _call("/v1/embeddings", CHAT)
    right = await _call("/v1/chat/completions", CHAT)

    assert wrong.status_code == 400, wrong.text
    assert right.status_code == 200, right.text


@pytest.mark.parametrize(("path", "model"), WRONG)
async def test_a_model_on_the_wrong_route_is_refused_before_the_backend(gateway, path, model):
    response = await _call(path, model)

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert guard.wrong_kind_message(MODES[model]) in error["message"]
    assert error["type"] == "invalid_request_error"
    assert gateway == []


async def test_an_alias_is_read_as_the_row_it_leads_to(gateway):
    wrong = await _call("/v1/embeddings", ALIAS)
    right = await _call("/v1/chat/completions", CHAT)

    assert wrong.status_code == 400, wrong.text
    assert right.status_code == 200, right.text


@pytest.mark.parametrize("fallbacks", [[CHAT], [{"model": CHAT}]])
async def test_a_fallback_named_in_the_request_is_checked_too(gateway, fallbacks):
    wrong = await _call("/v1/embeddings", NO_MODE, fallbacks=fallbacks)
    right = await _call("/v1/chat/completions", CHAT)

    assert wrong.status_code != 200, wrong.text
    assert right.status_code == 200, right.text


async def test_a_list_of_models_is_checked_too(gateway):
    # LiteLLM answers a list with 200 and one answer or error for each model.
    answers = (await _call("/v1/chat/completions", f"{EMBEDDING},{IMAGE}")).json()

    assert [answer["status_code"] for answer in answers] == [400, 400]
    assert gateway == []


@pytest.mark.parametrize("path", CHAT_ROUTES)
async def test_a_chat_model_still_answers_the_chat_routes(gateway, path):
    await _call(path, CHAT)

    assert len(gateway) == 1


@pytest.mark.parametrize(("path", "model"), [
    ("/v1/embeddings", EMBEDDING),
    ("/v1/images/generations", IMAGE),
    ("/v1/videos", VIDEO),
    ("/v1/embeddings", NO_MODE),
    ("/v1/images/generations", NO_MODE),
])
async def test_the_right_model_and_a_row_without_a_mode_reach_the_backend(gateway, path, model):
    await _call(path, model)

    assert len(gateway) >= 1


@pytest.mark.parametrize(("mode", "call_type", "refused"), [
    ("chat", "aembedding", True),
    (None, "aembedding", False),
    ("completion", "acompletion", False),
    ("responses", "aresponses", False),
    ("embedding", "agenerate_content", True),
    ("image_edit", "aimage_edit", False),
    ("image_generation", "aimage_edit", False),
    ("embedding", "aimage_edit", True),
    ("chat", "avideo_remix", True),
    ("chat", "aocr", True),
    ("embedding", "arerank", True),
    ("chat", "aspeech", True),
    ("chat", "alist_skills", False),
    ("chat", None, False),
    ("decisions", "aembedding", True),
])
def test_only_a_row_that_declares_another_kind_is_refused(mode, call_type, refused):
    assert guard.is_wrong_kind(call_type, mode) is refused


@pytest.mark.parametrize("path", ["/v1/embeddings", "/v1/images/generations"])
async def test_the_client_reads_the_sentence_alone(gateway, path):
    message = (await _call(path, CHAT)).json()["error"]["message"]

    assert kubetee_error_text.clean_message(message)[0] == guard.wrong_kind_message("chat")
