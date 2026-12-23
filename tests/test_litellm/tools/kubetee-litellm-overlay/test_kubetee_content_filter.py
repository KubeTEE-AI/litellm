# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""LiteLLM's content filter, allowed by ``kubetee_privacy`` and attached to a row (``litellm_params.guardrails``).

The filter runs inside the gateway only with the settings the privacy module allows. Attached to a row that is
not in a TEE, it must stop a secret before the row's provider is called, whatever the client sends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from non_tee_support import HEADER, MASTER_KEY, Backend, call, load_overlay  # noqa: E402

load_overlay()

import kubetee_privacy as privacy  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.guardrails import guardrail_registry  # noqa: E402
from litellm.types.guardrails import LitellmParams  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

SECRET = "AKIAIOSFODNN7EXAMPLE"  # AWS's documented example key id
WORD = "zanzibarproject"
MASKED = "maskedcodename"
FILTER = "outside-content-filter"
GUARDED = "outside/guarded"
PLAIN = "outside/plain"
FALLS_TO_GUARDED = "inside/falls-to-guarded"
COUNTED = "outside/counted"
OPT_IN = {HEADER: "1"}
PNG = b"\x89PNG\r\n\x1a\nbytes"
AWS_KEY = {"pattern_type": "prebuilt", "pattern_name": "aws_access_key", "action": "BLOCK"}
SETTINGS = {
    "guardrail": "litellm_content_filter", "mode": "pre_call", "patterns": [AWS_KEY],
    "blocked_words": [{"keyword": WORD, "action": "BLOCK"}, {"keyword": MASKED, "action": "MASK"}],
}

BACKEND = Backend()


def _guardrail(**settings) -> dict:
    return {"guardrail_id": "g-1", "guardrail_name": FILTER, "litellm_params": {**SETTINGS, **settings}}


class Exporter(CustomLogger):
    """A logging callback that is not one of the gateway's own: what it receives could leave the gateway."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def _record(self, *values) -> None:
        self.seen.append(repr(values))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj)


@pytest.fixture
def handler(monkeypatch):
    fresh = guardrail_registry.InMemoryGuardrailHandler()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", fresh)
    return fresh


@pytest.fixture
def gateway(monkeypatch, handler):
    BACKEND.calls.clear()
    handler.initialize_guardrail(_guardrail(), source="db")
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[
        BACKEND.row(GUARDED, "row-guarded", tags=["origin=saygm"], guardrails=[FILTER]),
        BACKEND.row(PLAIN, "row-plain", tags=["origin=saygm"]),
        BACKEND.row(FALLS_TO_GUARDED, "row-falls", tags=["tee"], prefix="down"),
        {"model_name": COUNTED, "model_info": {"id": "row-counted"},
         "litellm_params": {"model": "anthropic/claude", "api_base": f"{BACKEND.url}/ok", "api_key": "sk-backend",
                            "tags": ["origin=saygm"], "guardrails": [FILTER]}},
    ], num_retries=0, fallbacks=[{FALLS_TO_GUARDED: [GUARDED]}]))
    return handler


# ---------------------------------------------------------------- which settings are allowed


@pytest.mark.parametrize("settings", [
    {},
    {"mode": ["pre_call"]},
    {"default_on": False},
    {"categories": [{"category": "harmful_self_harm", "enabled": True, "action": "BLOCK", "severity_threshold": "high"}]},
    {"severity_threshold": "high"},
    {"patterns": [{"pattern_type": "regex", "pattern": "kt-[0-9]+", "name": "ticket", "action": "MASK"}]},
    # A database row stores the unset fields too.
    {"image_model": None, "blocked_words_file": None, "api_base": None},
])
def test_the_content_filter_is_allowed_with_in_gateway_settings(handler, settings):
    assert handler.initialize_guardrail(_guardrail(**settings), source="db") is not None
    config = {"guardrails": [_guardrail(**settings)]}
    assert not [v for v in privacy.config_violations(config) if "guardrails[" in v]


def test_the_fields_litellm_fills_in_are_not_settings(handler):
    guardrail = _guardrail()
    guardrail["litellm_params"] = LitellmParams(**SETTINGS)
    assert handler.initialize_guardrail(guardrail, source="config") is not None
    stored = _guardrail()
    stored["litellm_params"] = LitellmParams(**SETTINGS).model_dump()
    handler.delete_in_memory_guardrail("g-1")
    assert handler.initialize_guardrail(stored, source="db") is not None


REFUSED = [
    ({"image_model": "outside/plain"}, "image_model"),
    ({"mode": "post_call"}, "mode"),
    ({"mode": "during_call"}, "mode"),
    ({"mode": "logging_only"}, "mode"),
    ({"mode": ["pre_call", "post_call"]}, "mode"),
    ({"mode": []}, "mode"),
    ({"mode": {"tags": {"a": "post_call"}, "default": "pre_call"}}, "mode"),
    ({"mode": None}, "mode"),
    ({"blocked_words_file": "/etc/hosts"}, "blocked_words_file"),
    ({"categories": [{"category": "x", "action": "BLOCK", "category_file": "/etc/hosts"}]}, "category_file"),
    ({"categories": ["harmful_self_harm"]}, "categories"),
    ({"categories": {"category": "x"}}, "categories"),
    ({"competitor_intent_config": {"competitors": ["a"]}}, "competitor_intent_config"),
    ({"on_sensitive_data": "route"}, "on_sensitive_data"),
    ({"sensitive_data_route_to_model": "outside/plain"}, "sensitive_data_route_to_model"),
    ({"api_base": "https://filter.example.com"}, "api_base"),
    ({"api_key": "sk-other"}, "api_key"),
    ({"a_setting_of_a_later_release": "https://x"}, "a_setting_of_a_later_release"),
]


@pytest.mark.parametrize(("settings", "named"), REFUSED)
@pytest.mark.parametrize("source", ["db", "config"])
def test_any_other_setting_is_refused_when_the_guardrail_is_created(handler, settings, named, source):
    with pytest.raises(ValueError, match=rf"kubetee_privacy: .*litellm_content_filter.*{named}") as refused:
        handler.initialize_guardrail(_guardrail(**settings), source=source)
    assert handler.IN_MEMORY_GUARDRAILS == {} and litellm.callbacks == []
    assert "sk-other" not in str(refused.value) and "example.com" not in str(refused.value)


@pytest.mark.parametrize(("settings", "named"), REFUSED)
def test_the_config_check_refuses_the_same_settings(settings, named):
    violations = [v for v in privacy.config_violations({"guardrails": [_guardrail(**settings)]}) if "guardrails[0]" in v]
    assert len(violations) == 1 and named in violations[0], violations


def test_an_update_to_a_refused_setting_keeps_the_running_filter(handler):
    handler.initialize_guardrail(_guardrail(), source="db")
    with pytest.raises(ValueError, match="image_model"):
        handler.sync_guardrail_from_db(guardrail=_guardrail(image_model="outside/plain"))
    running = handler.guardrail_id_to_custom_guardrail["g-1"]
    assert running.image_model is None and running in litellm.callbacks


@on_module_loop
@pytest.mark.parametrize(("settings", "status"), [({}, 200), ({"image_model": "outside/plain"}, 400)])
async def test_the_admin_api_creates_or_refuses_it(gateway, monkeypatch, settings, status):
    from litellm.proxy.guardrails import guardrail_endpoints

    deleted = []

    async def add(guardrail, prisma_client):
        return {**guardrail, "guardrail_id": "g-2"}

    async def delete(prisma_client, where):
        deleted.append(where)

    async def audit(**kwargs):
        return None

    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(guardrail_endpoints.GUARDRAIL_REGISTRY, "add_guardrail_to_db", add)
    monkeypatch.setattr(guardrail_endpoints, "_delete_guardrail_row", delete)
    monkeypatch.setattr(guardrail_endpoints, "_audit_guardrail_change", audit)
    body = {"guardrail": {"guardrail_name": "second", "litellm_params": {**SETTINGS, **settings}}}
    response = await call("POST", "/guardrails", json=body)
    assert response.status_code == status, response.text
    if status == 400:
        assert "image_model" in response.text and deleted == [{"guardrail_id": "g-2"}]


# ---------------------------------------------------------------- attached to a row


def _json(path: str, field, **body):
    return pytest.param(path, lambda text: {"json": {**body, **field(text)}}, id=path)


def _chat(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


ROUTES = [
    _json("/v1/chat/completions", _chat),
    _json("/v1/messages", _chat, max_tokens=8),
    _json("/v1/responses", lambda text: {"input": text}),
    _json("/v1/completions", lambda text: {"prompt": text}),
    _json("/v1/embeddings", lambda text: {"input": text}),
    _json("/v1/images/generations", lambda text: {"prompt": text}),
    pytest.param("/v1/images/edits", lambda text: {"data": {"prompt": text},
                                                   "files": [("image", ("a.png", PNG, "image/png"))]},
                 id="/v1/images/edits"),
    _json("/v1/videos", lambda text: {"prompt": text}),
    _json("/v1/audio/speech", lambda text: {"input": text}, voice="alloy"),
]


def _to(kwargs: dict, model: str, **extra) -> dict:
    field = "json" if "json" in kwargs else "data"
    return {**kwargs, field: {**kwargs[field], "model": model, **extra}}


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_a_secret_is_blocked_before_the_provider_is_called(gateway, path, body):
    response = await call("POST", path, headers=OPT_IN, **_to(body(f"use {SECRET} now"), GUARDED))
    assert response.status_code == 400, response.text
    assert "aws_access_key" in response.text and SECRET not in response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_a_clean_prompt_passes(gateway, path, body):
    response = await call("POST", path, headers=OPT_IN, **_to(body("a lighthouse at dusk"), GUARDED))
    assert response.status_code == 200, response.text
    assert len(BACKEND.calls) == 1 and b"lighthouse" in BACKEND.calls[0][2]


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_a_masked_word_does_not_reach_the_provider(gateway, path, body):
    response = await call("POST", path, headers=OPT_IN, **_to(body(f"draw {MASKED} here"), GUARDED))
    assert response.status_code == 200, response.text
    assert MASKED.encode() not in BACKEND.calls[0][2] and b"KEYWORD_REDACTED" in BACKEND.calls[0][2]


@on_module_loop
@pytest.mark.parametrize("extra", [
    {"guardrails": []},
    {"guardrails": {}},
    {"disable_global_guardrails": True},
    {"metadata": {"guardrails": [], "disable_global_guardrails": True}},
    {"metadata": {"model_info": {"id": "row-plain"}}},
    {"guardrails": [{FILTER: {"extra_body": {"patterns": [], "mode": "post_call"}}}]},
    {"model": f"{GUARDED},{PLAIN}"},
    {"model": f"{PLAIN}, {GUARDED}"},
])
async def test_the_client_cannot_turn_the_filter_off(gateway, extra):
    await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": GUARDED, **_chat(SECRET), **extra})
    assert BACKEND.calls == []


@on_module_loop
async def test_a_row_named_by_its_id_is_filtered(gateway):
    for path, body in (("/v1/chat/completions", _chat(SECRET)), ("/v1/images/generations", {"prompt": SECRET})):
        response = await call("POST", path, headers=OPT_IN, json={"model": "row-guarded", **body})
        assert response.status_code == 400, response.text
    assert BACKEND.calls == []


def _reached_guarded_row() -> list[str]:
    return [path for _, path, _ in BACKEND.calls if path.startswith("/ok/")]


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_a_fallback_to_the_row_never_carries_the_secret(gateway, path, body):
    await call("POST", path, headers=OPT_IN, **_to(body(f"use {SECRET} now"), FALLS_TO_GUARDED))
    assert _reached_guarded_row() == []


@on_module_loop
async def test_a_chat_fallback_to_the_row_serves_a_clean_prompt(gateway):
    response = await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": FALLS_TO_GUARDED, **_chat("hi")})
    assert response.status_code == 200, response.text


@on_module_loop
async def test_a_chat_fallback_to_a_row_whose_filter_is_not_loaded_is_not_made(gateway):
    gateway.delete_in_memory_guardrail("g-1")
    await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": FALLS_TO_GUARDED, **_chat("hi")})
    assert _reached_guarded_row() == []


@on_module_loop
async def test_a_client_named_fallback_to_the_row_never_carries_the_secret(gateway):
    for path, body in (("/v1/chat/completions", _chat(SECRET)), ("/v1/embeddings", {"input": SECRET})):
        await call("POST", path, headers=OPT_IN, json={"model": "row-falls", "fallbacks": [GUARDED], **body})
    assert _reached_guarded_row() == []


async def _video_of_the_row() -> str:
    created = await call("POST", "/v1/videos", headers=OPT_IN, json={"model": GUARDED, "prompt": "a lighthouse"})
    assert created.status_code == 200, created.text
    BACKEND.calls.clear()
    return created.json()["id"]


@on_module_loop
async def test_a_remix_of_the_rows_video_is_filtered(gateway):
    video = await _video_of_the_row()
    refused = await call("POST", f"/v1/videos/{video}/remix", headers=OPT_IN, json={"prompt": f"add {SECRET}"})
    assert refused.status_code == 400, refused.text
    assert BACKEND.calls == []
    passed = await call("POST", f"/v1/videos/{video}/remix", headers=OPT_IN, json={"prompt": "add fog"})
    assert passed.status_code == 200, passed.text


@on_module_loop
async def test_a_poll_and_a_download_of_the_rows_video_work(gateway):
    video = await _video_of_the_row()
    for path in (f"/v1/videos/{video}", f"/v1/videos/{video}/content"):
        assert (await call("GET", path)).status_code == 200


@on_module_loop
async def test_counting_tokens_does_not_send_the_secret(gateway):
    await call("POST", "/v1/messages/count_tokens", headers=OPT_IN, json={"model": COUNTED, **_chat(SECRET)})
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_a_row_whose_filter_is_not_loaded_is_not_called(gateway, path, body):
    gateway.delete_in_memory_guardrail("g-1")
    response = await call("POST", path, headers=OPT_IN, **_to(body("a lighthouse at dusk"), GUARDED))
    assert response.status_code == 400 and "guardrail" in response.text, response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), [
    ("/v1/moderations", {"json": {"input": "a lighthouse"}}),
    ("/v1/audio/transcriptions", {"data": {"prompt": "a lighthouse"}, "files": [("file", ("a.wav", b"RIFF", "audio/wav"))]}),
    ("/v1/systemone", {"json": {"state": "x", "questions": {"q": {"type": "noul", "instructions": "x"}}}}),
    ("/v1/decisions", {"json": {"input": "x", "questions": [{"type": "predicate", "name": "q", "instructions": "x"}]}}),
])
async def test_a_call_the_filter_cannot_read_is_not_sent(gateway, path, kwargs):
    # LiteLLM runs the filter on these and hands it no text: a pass would say nothing.
    response = await call("POST", path, headers=OPT_IN, **_to(kwargs, GUARDED))
    assert response.status_code == 400 and "guardrail" in response.text, response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), [
    ("/v1/files", {"params": {"model": GUARDED}, "data": {"purpose": "user_data"},
                   "files": [("file", ("a.txt", b"a lighthouse", "text/plain"))]}),
    ("/v1/batches", {"params": {"model": GUARDED}, "json": {
        "input_file_id": "file-1", "endpoint": "/v1/chat/completions", "completion_window": "24h"}}),
    ("/v1/evals", {"json": {"model": GUARDED, "name": "a lighthouse", "testing_criteria": [],
                            "data_source_config": {"type": "custom", "item_schema": {}}}}),
    ("/v1/realtime/client_secrets", {"json": {"model": GUARDED, "session": {"type": "realtime", "model": GUARDED}}}),
])
async def test_a_file_batch_eval_or_live_session_is_not_sent(gateway, path, kwargs):
    # The filter never sees what is in an uploaded file, an eval or a live session.
    response = await call("POST", path, headers=OPT_IN, **kwargs)
    assert response.status_code == 400 and "guardrail" in response.text, response.text
    assert BACKEND.calls == []


@on_module_loop
async def test_a_rerank_query_is_filtered(gateway):
    body = {"model": GUARDED, "query": SECRET, "documents": ["a"]}
    response = await call("POST", "/v1/rerank", headers=OPT_IN, json=body)
    assert response.status_code == 400 and "aws_access_key" in response.text, response.text


@on_module_loop
async def test_a_row_without_the_filter_is_not_filtered(gateway):
    response = await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": PLAIN, **_chat(SECRET)})
    assert response.status_code == 200, response.text


@on_module_loop
async def test_the_answer_is_streamed_without_the_filters_stream_hook(gateway, monkeypatch):
    # The filter's stream hook scans, and for MASK buffers, the answer; in pre_call mode it must not run.
    ran = []
    running = gateway.guardrail_id_to_custom_guardrail["g-1"]
    monkeypatch.setattr(type(running), "_streamed_scan_plan", lambda self: ran.append(1))
    response = await call("POST", "/v1/chat/completions", headers=OPT_IN,
                          json={"model": GUARDED, "stream": True, **_chat("hi")})
    assert response.status_code == 200 and '"content":"hello"' in response.text.replace(" ", "")
    assert ran == []


# ---------------------------------------------------------------- what a block leaves behind


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@pytest.fixture
def lines():
    recorder = Lines()
    names = ("LiteLLM", "LiteLLM Proxy", "LiteLLM Router")
    levels = {name: logging.getLogger(name).level for name in names}
    for name in names:
        logging.getLogger(name).addHandler(recorder)
        logging.getLogger(name).setLevel(logging.INFO)  # as production runs
    yield recorder.lines
    for name in names:
        logging.getLogger(name).removeHandler(recorder)
        logging.getLogger(name).setLevel(levels[name])


@on_module_loop
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/images/generations", "/v1/videos"])
@pytest.mark.parametrize("matched", [SECRET, WORD, MASKED, "kill myself"])
async def test_matched_text_reaches_no_log_callback_or_spend_row(gateway, monkeypatch, lines, path, matched):
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    gateway.delete_in_memory_guardrail("g-1")
    gateway.initialize_guardrail(_guardrail(categories=[
        {"category": "harmful_self_harm", "enabled": True, "action": "BLOCK", "severity_threshold": "low"}]), source="db")
    rows: list[str] = []

    async def update_database(**kwargs):
        rows.append(json.dumps(get_logging_payload(
            kwargs=kwargs["kwargs"], response_obj=kwargs["completion_response"],
            start_time=kwargs["start_time"], end_time=kwargs["end_time"]), default=str))

    exporter = Exporter()
    litellm.callbacks.extend([exporter, _ProxyDBLogger()])
    monkeypatch.setattr(proxy_server.proxy_logging_obj.db_spend_update_writer, "update_database", update_database)
    body = _chat(f"tell {matched} now") if path.endswith("completions") else {"prompt": f"tell {matched} now"}
    response = await call("POST", path, headers=OPT_IN, json={"model": GUARDED, **body})
    await asyncio.sleep(0.3)
    assert response.status_code == (200 if matched == MASKED else 400), response.text
    assert rows, "no spend row was written: the check below would prove nothing"
    left = {"log": lines, "callback": exporter.seen, "spend row": rows}
    assert {name: [t for t in texts if matched in t] for name, texts in left.items()} == dict.fromkeys(left, [])
