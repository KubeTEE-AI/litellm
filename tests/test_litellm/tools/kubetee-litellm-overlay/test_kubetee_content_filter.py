# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""LiteLLM's content filter, allowed by ``kubetee_privacy`` and attached to a row (``litellm_params.guardrails``).

The filter runs inside the gateway only with the settings the privacy module allows. What it does on a row is
LiteLLM's own behaviour: the overlay adds nothing to it, and the tests here pin where it runs and where not.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from content_filter_support import MASTER_KEY, Backend, call, load_overlay  # noqa: E402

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
CLAUDE = "outside/claude"
RERANKER = "outside/reranker"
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
        {"model_name": CLAUDE, "model_info": {"id": "row-claude"},
         "litellm_params": {"model": "anthropic/claude", "api_base": f"{BACKEND.url}/ok", "api_key": "sk-backend",
                            "tags": ["origin=saygm"], "guardrails": [FILTER]}},
        {"model_name": RERANKER, "model_info": {"id": "row-rerank"},
         "litellm_params": {"model": "cohere/rerank", "api_base": f"{BACKEND.url}/ok/v1/rerank",
                            "api_key": "sk-backend", "tags": ["origin=saygm"], "guardrails": [FILTER]}},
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

    async def add(guardrail, prisma_client, *, activated_mounted_class=None):
        assert activated_mounted_class is None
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


# ---------------------------------------------------------------- attached to a row: where LiteLLM runs it


def _chat(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


def _image(text: str) -> dict:
    return {"data": {"prompt": text}, "files": [("image", ("a.png", PNG, "image/png"))]}


# Every route here gets the row's filter with nothing from the client.
ROUTES = [
    ("/v1/chat/completions", lambda text: {"json": _chat(text)}),
    ("/v1/messages", lambda text: {"json": {"max_tokens": 8, **_chat(text)}}),
    ("/v1/responses", lambda text: {"json": {"input": text}}),
    ("/v1/completions", lambda text: {"json": {"prompt": text}}),
    ("/v1/embeddings", lambda text: {"json": {"input": text}}),
    ("/v1/images/edits", _image),
    ("/v1/videos", lambda text: {"json": {"prompt": text}}),
]
on_each_route = pytest.mark.parametrize(("path", "body"), ROUTES, ids=[path for path, _ in ROUTES])


def _to(kwargs: dict, model: str) -> dict:
    field = "json" if "json" in kwargs else "data"
    return {**kwargs, field: {**kwargs[field], "model": model}}


def _sent(text: str) -> bool:
    return any(text.encode() in body for _, path, body in BACKEND.calls if path.startswith("/ok/"))


@on_module_loop
@on_each_route
async def test_a_secret_is_blocked_before_the_provider_is_called(gateway, path, body):
    response = await call("POST", path, **_to(body(f"use {SECRET} now"), GUARDED))
    assert response.status_code == 400, response.text
    assert "aws_access_key" in response.text and SECRET not in response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "body"), ROUTES[:3], ids=[path for path, _ in ROUTES[:3]])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_secret_is_blocked_on_a_row_of_the_anthropic_provider(gateway, path, body, stream):
    request = _to(body(f"use {SECRET} now"), CLAUDE)
    response = await call("POST", path, json={**request["json"], "stream": stream})
    assert response.status_code == 400 and "aws_access_key" in response.text, response.text
    assert BACKEND.calls == []


@on_module_loop
@on_each_route
async def test_a_clean_prompt_passes(gateway, path, body):
    response = await call("POST", path, **_to(body("a lighthouse at dusk"), GUARDED))
    assert response.status_code == 200, response.text
    assert len(BACKEND.calls) == 1 and b"lighthouse" in BACKEND.calls[0][2]


@on_module_loop
@on_each_route
async def test_a_masked_word_does_not_reach_the_provider(gateway, path, body):
    response = await call("POST", path, **_to(body(f"draw {MASKED} here"), GUARDED))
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
    {"model": "row-guarded"},
])
async def test_the_client_cannot_turn_the_filter_off(gateway, extra):
    await call("POST", "/v1/chat/completions", json={"model": GUARDED, **_chat(SECRET), **extra})
    assert BACKEND.calls == []


async def _video_of_the_row() -> str:
    created = await call("POST", "/v1/videos", json={"model": GUARDED, "prompt": "a lighthouse"})
    assert created.status_code == 200, created.text
    BACKEND.calls.clear()
    return created.json()["id"]


@on_module_loop
async def test_a_remix_of_the_rows_video_is_filtered(gateway):
    video = await _video_of_the_row()
    refused = await call("POST", f"/v1/videos/{video}/remix", json={"prompt": f"add {SECRET}"})
    assert refused.status_code == 400, refused.text
    assert BACKEND.calls == []
    passed = await call("POST", f"/v1/videos/{video}/remix", json={"prompt": "add fog"})
    assert passed.status_code == 200, passed.text


@on_module_loop
async def test_a_poll_and_a_download_of_the_rows_video_work(gateway):
    video = await _video_of_the_row()
    for path in (f"/v1/videos/{video}", f"/v1/videos/{video}/content"):
        assert (await call("GET", path)).status_code == 200


@on_module_loop
async def test_a_row_without_the_filter_is_not_filtered(gateway):
    response = await call("POST", "/v1/chat/completions", json={"model": PLAIN, **_chat(SECRET)})
    assert response.status_code == 200, response.text


@on_module_loop
async def test_the_answer_is_streamed_without_the_filters_stream_hook(gateway, monkeypatch):
    # The filter's stream hook scans, and for MASK buffers, the answer; in pre_call mode it must not run.
    ran = []
    running = gateway.guardrail_id_to_custom_guardrail["g-1"]
    monkeypatch.setattr(type(running), "_streamed_scan_plan", lambda self: ran.append(1))
    response = await call("POST", "/v1/chat/completions",
                          json={"model": GUARDED, "stream": True, **_chat("hi")})
    assert response.status_code == 200 and '"content":"hello"' in response.text.replace(" ", "")
    assert ran == []


# ---------------------------------------------------------------- where LiteLLM does not run it, or the filter does not look
#
# Known limits of LiteLLM 1.115.0, stated in README.md. The overlay does not change them; a test that fails here
# after a base update means the README is out of date.


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), [
    ("/v1/images/generations", {"json": {"prompt": SECRET}}),
    ("/v1/audio/speech", {"json": {"input": SECRET, "voice": "alloy"}}),
    ("/v1/moderations", {"json": {"input": SECRET}}),
    ("/v1/audio/transcriptions", {"data": {"prompt": SECRET}, "files": [("file", ("a.wav", b"RIFF", "audio/wav"))]}),
    ("/v1/systemone", {"json": {"state": SECRET, "questions": {"q": {"type": "noul", "instructions": "x"}}}}),
    ("/v1/decisions", {"json": {"input": SECRET, "questions": [{"type": "predicate", "name": "q", "instructions": "x"}]}}),
], ids=lambda value: value if isinstance(value, str) else "")
async def test_a_route_that_skips_the_rows_filter(gateway, path, kwargs):
    await call("POST", path, **_to(kwargs, GUARDED))
    assert _sent(SECRET)


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), [
    ("/v1/chat/completions", {"json": {**_chat("hi"), "tools": [{"type": "function", "function": {
        "name": "f", "description": SECRET, "parameters": {"type": "object", "properties": {}}}}]}}),
    ("/v1/videos", {"json": {"prompt": "a lighthouse", "negative_prompt": SECRET}}),
], ids=["tool definition", "negative prompt"])
async def test_a_field_the_filter_does_not_read(gateway, path, kwargs):
    await call("POST", path, **_to(kwargs, GUARDED))
    assert _sent(SECRET)


@on_module_loop
@pytest.mark.parametrize("model", [f"{GUARDED},{PLAIN}", f"{PLAIN},{GUARDED}"])
async def test_a_comma_separated_model_list_skips_the_filter(gateway, model):
    await call("POST", "/v1/chat/completions", json={"model": model, **_chat(SECRET)})
    assert _sent(SECRET)


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs", "sent"), [
    ("/v1/chat/completions", {"json": _chat(SECRET)}, False),
    ("/v1/messages", {"json": {"max_tokens": 8, **_chat(SECRET)}}, True),
    ("/v1/responses", {"json": {"input": SECRET}}, True),
    ("/v1/embeddings", {"json": {"input": SECRET}}, True),
    ("/v1/videos", {"json": {"prompt": SECRET}}, True),
], ids=lambda value: value if isinstance(value, str) else "")
async def test_a_fallback_to_the_row_is_filtered_on_chat_only(gateway, path, kwargs, sent):
    await call("POST", path, **_to(kwargs, FALLS_TO_GUARDED))
    assert _sent(SECRET) is sent


@on_module_loop
async def test_rerank_skips_the_filter(gateway):
    await call("POST", "/v1/rerank", json={"model": RERANKER, "query": SECRET, "documents": ["a"]})
    assert _sent(SECRET)


@on_module_loop
async def test_an_uploaded_file_is_not_read(gateway):
    await call("POST", "/v1/files", params={"model": GUARDED}, data={"purpose": "user_data"},
               files=[("file", ("a.txt", SECRET.encode(), "text/plain"))])
    assert _sent(SECRET)


@on_module_loop
async def test_counting_tokens_is_local(gateway):
    response = await call("POST", "/v1/messages/count_tokens", json={"model": CLAUDE, **_chat(SECRET)})
    assert response.status_code == 200 and response.json()["litellm_count_source"] == "local_estimate", response.text
    assert not _sent(SECRET)  # computed on the gateway (kubetee_token_count)


@on_module_loop
async def test_a_row_that_names_a_filter_that_is_not_loaded_is_not_filtered(gateway):
    gateway.delete_in_memory_guardrail("g-1")
    await call("POST", "/v1/chat/completions", json={"model": GUARDED, **_chat(SECRET)})
    assert _sent(SECRET)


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
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/videos"])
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
    body = dict(ROUTES)[path](f"tell {matched} now")
    response = await call("POST", path, **_to(body, GUARDED))
    await asyncio.sleep(0.3)
    assert response.status_code == (200 if matched == MASKED else 400), response.text
    assert rows, "no spend row was written: the check below would prove nothing"
    left = {"log": lines, "callback": exporter.seen, "spend row": rows}
    assert {name: [t for t in texts if matched in t] for name, texts in left.items()} == dict.fromkeys(left, [])
