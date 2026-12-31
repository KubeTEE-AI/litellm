# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Rows tagged ``origin=saygm``: Anthropic ``cache_control`` marks removed on /v1/chat/completions.

That upstream refuses a request that carries a ``cache_control`` mark. LiteLLM keeps the marks
for an ``openai`` row whose api_base is not on openai.com, so a marked chat request failed. For
a row tagged ``origin=saygm`` the gateway now removes the marks on each message, each content
part, each tool call and tool (and its ``function``) and a top-level ``cache_control``; nothing
else in the request changes, and every other row is untouched.

The requests go through the real proxy app and router to a local backend that records the
body it receives.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import redpill_tee  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.types.utils import CallTypes  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
TAGGED = "outside/unit-model"
OTHER = "unit-other-openai-compatible"

MARK = {"type": "ephemeral"}
SCHEMA_WITH_A_CACHE_CONTROL_PROPERTY = {
    "type": "object",
    "properties": {"cache_control": {"type": "string", "description": "a tool argument of that name"}},
}


def _marked_request(model: str, **extra) -> dict:
    return {
        "model": model,
        "max_tokens": 8,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": MARK}]},
            {"role": "user", "content": [
                {"type": "text", "text": "a long document", "cache_control": MARK},
                {"type": "text", "text": "the question"},
            ]},
            {"role": "assistant", "content": "an earlier answer", "cache_control": MARK,
             "tool_calls": [{"id": "call_1", "type": "function", "cache_control": MARK,
                             "function": {"name": "lookup", "arguments": "{}", "cache_control": MARK}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a tool result"},
            {"role": "user", "content": "plain text turn"},
        ],
        "tools": [
            {"type": "function", "cache_control": MARK,
             "function": {"name": "lookup", "parameters": SCHEMA_WITH_A_CACHE_CONTROL_PROPERTY}},
            {"type": "function",
             "function": {"name": "other", "parameters": {"type": "object"}, "cache_control": MARK}},
        ],
        **extra,
    }


def _unmarked_request(model: str, **extra) -> dict:
    """The same request with only the marks removed, written out by hand."""
    return {
        "model": model,
        "max_tokens": 8,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "a long document"},
                {"type": "text", "text": "the question"},
            ]},
            {"role": "assistant", "content": "an earlier answer",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "lookup", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a tool result"},
            {"role": "user", "content": "plain text turn"},
        ],
        "tools": [
            {"type": "function",
             "function": {"name": "lookup", "parameters": SCHEMA_WITH_A_CACHE_CONTROL_PROPERTY}},
            {"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}},
        ],
        **extra,
    }


def _chat_answer(stream: bool) -> tuple[str, bytes]:
    if stream:
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]}
        last = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        text = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n"
        return "text/event-stream", text.encode()
    answer = {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
              "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    return "application/json", json.dumps(answer).encode()


class Backend:
    """Answers chat completions and records each body it receives."""

    def __init__(self) -> None:
        bodies: list[dict] = []
        self.bodies = bodies

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                bodies.append(body)
                content_type, payload = _chat_answer(bool(body.get("stream")))
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _row(name: str, row_id: str, api_base: str, tags: list[str] | None) -> dict:
    params = {"model": f"openai/{name.split('/')[-1]}", "api_base": api_base, "api_key": "sk-unit-test-backend",
              "custom_llm_provider": "openai", "num_retries": 0}
    info: dict = {"id": row_id}
    if tags is not None:
        params["tags"] = list(tags)
        info["tags"] = list(tags)
    return {"model_name": name, "litellm_params": params, "model_info": info}


@pytest.fixture
def gateway(monkeypatch):
    from litellm.router_rust.surface.registry import HostRegistry

    # The origin=saygm row policy refuses a row whose api_base is not that upstream's. The rows here point at
    # the local backend, so its build step is bypassed for this router only (the policy has its own tests), and
    # so is the same check where the client is built.
    monkeypatch.setattr(HostRegistry, "_build_validate", HostRegistry._build_validate._redpill_original)
    monkeypatch.setattr(redpill_tee, "needs_public_client", lambda *_: False)
    backend = Backend()
    router = Router(
        model_list=[
            _row(TAGGED, "saygm-row", backend.api_base, ["origin=saygm"]),
            _row(OTHER, "other-row", backend.api_base, None),
        ],
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [redpill_tee.redpill_tee_logger])
    yield backend
    backend.close()


async def _post(path: str, body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})


def _has_mark(value: object, *, skip_schemas: bool = True) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "cache_control":
                return True
            if skip_schemas and key == "parameters":
                continue
            if _has_mark(item, skip_schemas=skip_schemas):
                return True
    if isinstance(value, list):
        return any(_has_mark(item, skip_schemas=skip_schemas) for item in value)
    return False


@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
async def test_a_saygm_row_gets_no_marks_and_nothing_else_changes(gateway, stream):
    extra = {"stream": True} if stream else {}

    marked = await _post("/v1/chat/completions", _marked_request(TAGGED, **extra))
    unmarked = await _post("/v1/chat/completions", _unmarked_request(TAGGED, **extra))

    assert marked.status_code == 200, marked.text
    assert unmarked.status_code == 200, unmarked.text
    sent_marked, sent_unmarked = gateway.bodies
    # Every place: system prompt, content parts, a whole message, tool calls, tools (and a function).
    assert not _has_mark(sent_marked)
    # Nothing else changed: byte for byte what the same request without marks sends.
    assert sent_marked == sent_unmarked
    # A tool argument named cache_control inside a JSON schema is not a mark and stays.
    assert sent_marked["tools"][0]["function"]["parameters"] == SCHEMA_WITH_A_CACHE_CONTROL_PROPERTY


async def test_another_row_keeps_its_marks(gateway):
    response = await _post("/v1/chat/completions", _marked_request(OTHER))

    assert response.status_code == 200, response.text
    (sent,) = gateway.bodies
    assert sent["messages"][0]["content"][0]["cache_control"] == MARK
    assert sent["messages"][1]["content"][0]["cache_control"] == MARK
    assert sent["tools"][0]["cache_control"] == MARK


async def test_a_client_tag_does_not_make_another_row_a_saygm_row(gateway):
    response = await _post("/v1/chat/completions", _marked_request(OTHER, tags=["origin=saygm"]))

    assert response.status_code == 200, response.text
    (sent,) = gateway.bodies
    assert sent["messages"][1]["content"][0]["cache_control"] == MARK


async def test_a_request_without_marks_is_sent_as_before(gateway):
    response = await _post("/v1/chat/completions", _unmarked_request(TAGGED))

    assert response.status_code == 200, response.text
    (sent,) = gateway.bodies
    assert sent["messages"] == _unmarked_request(TAGGED)["messages"]


# ----------------------------------------------------------------------------- the function itself


def _kwargs(**extra) -> dict:
    request = _marked_request(TAGGED)
    return {
        "model": "unit-model",
        "messages": request["messages"],
        "tools": request["tools"],
        "model_info": {"id": "saygm-row"},
        "proxy_server_request": {"url": "http://gateway.test/v1/chat/completions"},
        **extra,
    }


@pytest.fixture
def registry(monkeypatch):
    rows = {
        "saygm-row": {"litellm_params": {"tags": ["origin=saygm"]}},
        "other-row": {"litellm_params": {"tags": ["origin=redpill", "tee"]}},
    }

    class Registry:
        def deployment_dict(self, row_id):
            return rows.get(row_id)

    class FakeRouter:
        def registry(self):
            return Registry()

    monkeypatch.setattr(proxy_server, "llm_router", FakeRouter())


def test_the_callers_objects_are_not_edited(registry):
    kwargs = _kwargs(cache_control=MARK)
    before = copy.deepcopy(kwargs)

    out = redpill_tee.saygm_chat_without_cache_marks(kwargs, CallTypes.acompletion)

    assert kwargs == before
    assert out is not None and "cache_control" not in out
    assert not _has_mark(out["messages"]) and not _has_mark(out["tools"])
    assert {k: v for k, v in out.items() if k not in ("messages", "tools")} == {
        k: v for k, v in before.items() if k not in ("messages", "tools", "cache_control")
    }


def test_a_top_level_mark_alone_is_removed(registry):
    kwargs = {**_kwargs(), "messages": [{"role": "user", "content": "q"}], "tools": None, "cache_control": MARK}

    out = redpill_tee.saygm_chat_without_cache_marks(kwargs, CallTypes.acompletion)

    assert out is not None and "cache_control" not in out
    assert out["messages"] == [{"role": "user", "content": "q"}]


@pytest.mark.parametrize("call_type", [CallTypes.anthropic_messages, CallTypes.aresponses, CallTypes.aembedding])
def test_other_call_types_are_untouched(registry, call_type):
    assert redpill_tee.saygm_chat_without_cache_marks(_kwargs(), call_type) is None


def test_other_routes_are_untouched(registry):
    kwargs = _kwargs(proxy_server_request={"url": "http://gateway.test/v1/messages"})
    assert redpill_tee.saygm_chat_without_cache_marks(kwargs, CallTypes.acompletion) is None


@pytest.mark.parametrize("model_info", [{"id": "other-row"}, {"id": "missing-row"}, {}, None],
                         ids=["other origin", "unknown row", "no id", "no model_info"])
def test_rows_not_tagged_saygm_are_untouched(registry, model_info):
    assert redpill_tee.saygm_chat_without_cache_marks(_kwargs(model_info=model_info), CallTypes.acompletion) is None


def test_nothing_to_remove_returns_none(registry):
    kwargs = {**_kwargs(), "messages": [{"role": "user", "content": "q"}], "tools": None}
    assert redpill_tee.saygm_chat_without_cache_marks(kwargs, CallTypes.acompletion) is None
