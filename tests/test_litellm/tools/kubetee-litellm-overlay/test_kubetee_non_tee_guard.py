# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A row that is not in a TEE is called only when the request says so (``X-KubeTEE-Allow-Non-TEE: 1``).

The requests go through the real proxy app, router and provider clients with every always-on overlay
hook installed; the backend is a local HTTP server, so "nothing was sent" is read from what it received.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from non_tee_support import HEADER, MASTER_KEY, Backend, call, load_overlay  # noqa: E402

load_overlay()

import kubetee_non_tee_guard as guard  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

OUTSIDE = "outside/model"
TEE = "inside/model-tee"
MIXED = "inside/mixed"
UNMARKED = "outside/unmarked"
FALLS_OUT = "inside/falls-out-tee"
PLAIN_FALLS_OUT = "inside/falls-out"
MISTAGGED = "inside/mistagged-tee"
COUNTED = "outside/counted"
COUNTED_TEE = "outside/counted-tee"
AUTO = "kubetee/auto-tee"
AUTO_OUT = "kubetee/auto-out-tee"
OPT_IN = {HEADER: "1"}
PROMPT = "a lighthouse at dusk"
CHAT = {"messages": [{"role": "user", "content": PROMPT}]}
PNG = b"\x89PNG\r\n\x1a\nbytes"

BACKEND = Backend()


def _auto(group: str, row_id: str, target: str) -> dict:
    tiers = dict.fromkeys(("SIMPLE", "MEDIUM", "COMPLEX", "REASONING"), target)
    return {
        "model_name": group,
        "litellm_params": {"model": "auto_router/complexity_router", "complexity_router_config": {"tiers": tiers},
                           "complexity_router_default_model": target},
        "model_info": {"id": row_id},
    }


ROWS = [
    BACKEND.row(OUTSIDE, "row-outside", tags=["origin=saygm"], use_in_pass_through=True),
    BACKEND.row(TEE, "row-tee", tags=["origin=redpill", "tee"], use_in_pass_through=True),
    BACKEND.row(MIXED, "row-mixed-tee", tags=["tee"]),
    BACKEND.row(MIXED, "row-mixed-out", tags=["origin=saygm"]),
    BACKEND.row(UNMARKED, "row-unmarked", tags=[]),
    BACKEND.row(FALLS_OUT, "row-falls-out", tags=["tee"], prefix="down"),
    BACKEND.row(PLAIN_FALLS_OUT, "row-plain-falls-out", tags=["tee"], prefix="down"),
    BACKEND.row(MISTAGGED, "row-mistagged", tags=["origin=saygm"]),
    {"model_name": COUNTED, "model_info": {"id": "row-counted"},
     "litellm_params": {"model": "anthropic/claude", "api_base": f"{BACKEND.url}/ok", "api_key": "sk-backend",
                        "tags": ["origin=saygm"]}},
    {"model_name": COUNTED_TEE, "model_info": {"id": "row-counted-tee"},
     "litellm_params": {"model": "anthropic/claude", "api_base": f"{BACKEND.url}/ok", "api_key": "sk-backend",
                        "tags": ["origin=saygm"]}},
    _auto(AUTO, "row-auto", TEE),
    _auto(AUTO_OUT, "row-auto-out", OUTSIDE),
]


class Billed(CustomLogger):
    """Success events: what a spend row is written from."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.records.append(kwargs)


BILLED = Billed()


@pytest.fixture(autouse=True)
def gateway(monkeypatch):
    BACKEND.calls.clear()
    BILLED.records.clear()
    monkeypatch.setattr(litellm, "callbacks", [BILLED])
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "llm_router", Router(
        model_list=[json.loads(json.dumps(row)) for row in ROWS], num_retries=2,
        fallbacks=[{FALLS_OUT: [OUTSIDE]}, {PLAIN_FALLS_OUT: [OUTSIDE]}],
    ))
    return BACKEND


def _json(path: str, **body):
    return pytest.param(path, {"json": body}, id=path)


CONTENT_ROUTES = [
    _json("/v1/chat/completions", **CHAT),
    _json("/v1/completions", prompt=PROMPT),
    _json("/v1/messages", max_tokens=8, **CHAT),
    _json("/v1/responses", input=PROMPT),
    _json("/v1/embeddings", input=PROMPT),
    _json("/v1/images/generations", prompt=PROMPT),
    pytest.param("/v1/images/edits", {"data": {"prompt": PROMPT}, "files": [("image", ("a.png", PNG, "image/png"))]},
                 id="/v1/images/edits"),
    _json("/v1/videos", prompt=PROMPT),
    _json("/v1/audio/speech", input=PROMPT, voice="alloy"),
    pytest.param("/v1/audio/transcriptions", {"data": {}, "files": [("file", ("a.wav", b"RIFF", "audio/wav"))]},
                 id="/v1/audio/transcriptions"),
    _json("/v1/moderations", input=PROMPT),
    _json("/v1/rerank", query=PROMPT, documents=["a"]),
    _json("/v1/systemone", state=PROMPT, questions={"q": {"type": "noul", "instructions": "Is it dark?"}}),
    _json("/v1/decisions", input=PROMPT,
          questions=[{"type": "predicate", "name": "q", "instructions": "Is it dark?"}]),
]
# The local backend serves these; the others need a provider it does not imitate.
SERVED_ROUTES = [route for route in CONTENT_ROUTES if route.values[0] in {
    "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/embeddings",
    "/v1/images/generations", "/v1/images/edits", "/v1/videos", "/v1/audio/speech"}]


def _named(kwargs: dict, model: str) -> dict:
    field = "json" if "json" in kwargs else "data"
    return {**kwargs, field: {**kwargs[field], "model": model}}


def _assert_refused(response, model: str = OUTSIDE) -> None:
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["message"] == (f"Model '{model}' does not run in a TEE: its provider can read your request. "
                                f"To use it anyway, send the header {HEADER}: 1 with the request.")
    assert BACKEND.calls == []
    call_id = error.get("request_id") or response.headers.get("x-litellm-call-id")
    assert call_id not in {record.get("litellm_call_id") for record in BILLED.records}


# ---------------------------------------------------------------- the header, on every route


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), CONTENT_ROUTES)
async def test_a_non_tee_row_is_refused_without_the_header(path, kwargs):
    _assert_refused(await call("POST", path, **_named(kwargs, OUTSIDE)))


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), SERVED_ROUTES)
async def test_the_header_lets_the_call_through(path, kwargs):
    response = await call("POST", path, headers=OPT_IN, **_named(kwargs, OUTSIDE))
    assert response.status_code == 200, response.text
    assert len(BACKEND.calls) == 1


@on_module_loop
@pytest.mark.parametrize(("path", "kwargs"), SERVED_ROUTES)
async def test_a_tee_row_needs_no_header(path, kwargs):
    response = await call("POST", path, **_named(kwargs, TEE))
    assert response.status_code == 200, response.text
    assert len(BACKEND.calls) == 1


@on_module_loop
@pytest.mark.parametrize("value", ["0", "", "false", "true", "yes", "1, 0"])
async def test_only_the_value_1_opts_in(value):
    _assert_refused(await call("POST", "/v1/chat/completions", headers={HEADER: value},
                               json={"model": OUTSIDE, **CHAT}))


@on_module_loop
async def test_the_opt_in_covers_one_request_only():
    assert (await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": OUTSIDE, **CHAT})).status_code == 200
    BACKEND.calls.clear()
    _assert_refused(await call("POST", "/v1/chat/completions", json={"model": OUTSIDE, **CHAT}))


@on_module_loop
async def test_the_header_in_the_body_or_metadata_does_not_opt_in():
    body = {"model": OUTSIDE, **CHAT, "metadata": {"headers": OPT_IN}, "proxy_server_request": {"headers": OPT_IN}}
    _assert_refused(await call("POST", "/v1/chat/completions", json=body))


@on_module_loop
async def test_the_refusal_is_the_openai_error_shape():
    response = await call("POST", "/v1/chat/completions", json={"model": OUTSIDE, "stream": True, **CHAT})
    _assert_refused(response)
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "model"


# ---------------------------------------------------------------- which row is TEE


@on_module_loop
@pytest.mark.parametrize("model", [UNMARKED, MIXED, "row-outside"])
async def test_no_clear_tee_mark_on_every_row_means_not_tee(model):
    # Every time, not only when the router happens to pick the outside row of a mixed group.
    for _ in range(4):
        response = await call("POST", "/v1/chat/completions", json={"model": model, **CHAT})
        assert response.status_code == 400 and HEADER in response.text, response.text
    assert BACKEND.calls == []


@pytest.mark.parametrize(("params", "info", "tee"), [
    ({"tags": ["tee"]}, {}, True),
    ({"tags": ["origin=redpill", "tee"]}, {}, True),
    ({"api_base": "https://m.inference.kubetee.ai/v1"}, {}, True),
    ({"api_base": "https://m.inference.kubetee.ai/v1", "tags": ["origin=saygm"]}, {}, False),
    ({"api_base": "https://api.example.com/v1", "tags": ["origin=saygm"]}, {}, False),
    ({"tags": ["TEE", "not-tee"]}, {}, False),
    ({}, {}, False),
])
def test_the_tee_mark_is_the_tag_or_kubetees_own_domain(params, info, tee):
    row = {"model_name": "looks-like-tee", "litellm_params": params, "model_info": info}
    assert guard.is_tee_row(row) is tee


@pytest.mark.parametrize("row", [None, "row", {}, {"litellm_params": None}])
def test_an_unreadable_row_is_not_tee(row):
    assert guard.is_tee_row(row) is False


# ---------------------------------------------------------------- fallbacks, the auto router, "-tee" names


@on_module_loop
@pytest.mark.parametrize("headers", [{}, OPT_IN], ids=["no header", "opted in"])
async def test_a_tee_model_never_falls_back_to_a_non_tee_row(headers):
    response = await call("POST", "/v1/chat/completions", headers=headers, json={"model": FALLS_OUT, **CHAT})
    assert response.status_code >= 400, response.text
    assert BACKEND.calls and {path.split("/")[1] for _, path, _ in BACKEND.calls} == {"down"}


@on_module_loop
async def test_a_fallback_to_a_non_tee_row_needs_the_header():
    refused = await call("POST", "/v1/chat/completions", json={"model": PLAIN_FALLS_OUT, **CHAT})
    assert refused.status_code >= 400, refused.text
    assert {path.split("/")[1] for _, path, _ in BACKEND.calls} == {"down"}
    # The client gets the error of the model it asked for, not a 400 about a model it did not name.
    assert refused.status_code == 500 and OUTSIDE not in refused.text
    BACKEND.calls.clear()
    served = await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": PLAIN_FALLS_OUT, **CHAT})
    assert served.status_code == 200, served.text


@on_module_loop
async def test_a_client_fallback_to_a_non_tee_row_needs_the_header():
    body = {"model": PLAIN_FALLS_OUT, "fallbacks": [OUTSIDE], **CHAT}
    response = await call("POST", "/v1/chat/completions", json=body)
    assert response.status_code >= 400, response.text
    assert {path.split("/")[1] for _, path, _ in BACKEND.calls} == {"down"}


@on_module_loop
async def test_the_auto_router_works_without_the_header():
    response = await call("POST", "/v1/chat/completions", json={"model": AUTO, **CHAT})
    assert response.status_code == 200, response.text
    assert len(BACKEND.calls) == 1


@on_module_loop
@pytest.mark.parametrize("headers", [{}, OPT_IN], ids=["no header", "opted in"])
async def test_the_auto_router_never_serves_from_a_non_tee_row(headers):
    response = await call("POST", "/v1/chat/completions", headers=headers, json={"model": AUTO_OUT, **CHAT})
    assert response.status_code >= 400, response.text
    assert BACKEND.calls == []


@on_module_loop
async def test_a_tee_name_on_a_non_tee_row_is_refused_even_with_the_header():
    response = await call("POST", "/v1/chat/completions", headers=OPT_IN, json={"model": MISTAGGED, **CHAT})
    assert response.status_code >= 400, response.text
    assert BACKEND.calls == []


@on_module_loop
async def test_several_models_in_one_request_are_each_checked():
    response = await call("POST", "/v1/chat/completions", json={"model": f"{TEE},{OUTSIDE}", **CHAT})
    _assert_refused(response)


# ---------------------------------------------------------------- calls that skip the proxy's hook


@on_module_loop
@pytest.mark.parametrize("method", ["acompletion", "aembedding", "aimage_generation", "amoderation", "arerank"])
async def test_a_router_call_outside_a_request_is_refused(method):
    kwargs = {"acompletion": CHAT, "aembedding": {"input": [PROMPT]}, "aimage_generation": {"prompt": PROMPT},
              "amoderation": {"input": PROMPT}, "arerank": {"query": PROMPT, "documents": ["a"]}}[method]
    with pytest.raises(Exception, match=HEADER):
        await getattr(proxy_server.llm_router, method)(model=OUTSIDE, **kwargs)
    assert BACKEND.calls == []


def test_a_sync_router_call_is_refused():
    with pytest.raises(Exception, match=HEADER):
        proxy_server.llm_router.completion(model=OUTSIDE, **CHAT)
    assert BACKEND.calls == []


# ---------------------------------------------------------------- calls made on a row the router only picked


@on_module_loop
@pytest.mark.parametrize(("path", "body"), [
    ("/v1/messages/count_tokens", CHAT),
    ("/v1/responses/input_tokens", {"input": PROMPT}),
])
async def test_counting_tokens_sends_the_prompt_and_needs_the_header(path, body):
    _assert_refused(await call("POST", path, json={"model": COUNTED, **body}), COUNTED)


@on_module_loop
async def test_counting_tokens_with_the_header_asks_the_provider():
    await call("POST", "/v1/messages/count_tokens", headers=OPT_IN, json={"model": COUNTED, **CHAT})
    assert [path for _, path, _ in BACKEND.calls] == ["/ok/v1/messages/count_tokens"]


@on_module_loop
async def test_counting_tokens_for_a_tee_name_never_asks_a_non_tee_row():
    response = await call("POST", "/v1/messages/count_tokens", headers=OPT_IN, json={"model": COUNTED_TEE, **CHAT})
    assert response.status_code >= 400, response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize("kind", ["pick", "pass_through"])
async def test_a_row_picked_for_a_direct_call_is_checked(kind):
    with pytest.raises(Exception, match=HEADER):
        await proxy_server.llm_router.select(OUTSIDE, {}, kind=kind)
    assert (await proxy_server.llm_router.select(TEE, {}, kind=kind))["model_info"]["id"] == "row-tee"


@on_module_loop
@pytest.mark.parametrize("path", ["/v1/realtime/client_secrets", "/v1/realtime/calls"])
async def test_a_realtime_session_needs_the_header(path):
    response = await call("POST", path, json={"model": OUTSIDE, "session": {"type": "realtime", "model": OUTSIDE}})
    assert response.status_code >= 400, response.text
    assert BACKEND.calls == []


def _open_realtime(headers: dict) -> None:
    from starlette.testclient import TestClient

    client = TestClient(proxy_server.app)
    try:
        with client.websocket_connect(f"/v1/realtime?model={OUTSIDE}",
                                      headers={"Authorization": f"Bearer {MASTER_KEY}", **headers}) as socket:
            socket.receive_text()
    except Exception:  # noqa: BLE001  # the backend speaks no WebSocket; what it received is what counts
        pass


def test_a_realtime_websocket_needs_the_header():
    _open_realtime({})
    assert BACKEND.calls == []
    _open_realtime(OPT_IN)
    assert [path.partition("?")[0] for _, path, _ in BACKEND.calls] == ["/v1/realtime"]


# ---------------------------------------------------------------- files, batches, evals: no router attempt


def _file_id(model: str, kind: str = "file") -> str:
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model

    return encode_file_id_with_model(file_id=f"{kind}-1", model=model, id_type=kind)


def _upload(how: str, model: str) -> dict:
    """An upload naming its model in the query, a header or the form."""
    request = {"files": [("file", ("a.txt", PROMPT.encode(), "text/plain"))], "data": {"purpose": "user_data"}}
    if how == "query":
        return {**request, "params": {"model": model}}
    if how == "header":
        return {**request, "headers": {"x-litellm-model": model}}
    return {**request, "data": {**request["data"], "model": model}}


def _batch(how: str, model: str) -> dict:
    """A batch naming its model in the input file's id, the query, a header or the body."""
    body = {"input_file_id": "file-1", "endpoint": "/v1/chat/completions", "completion_window": "24h"}
    if how == "file id":
        return {"json": {**body, "input_file_id": _file_id(model)}}
    if how == "query":
        return {"json": body, "params": {"model": model}}
    if how == "header":
        return {"json": body, "headers": {"x-litellm-model": model}}
    return {"json": {**body, "model": model}}


def _eval(how: str, model: str) -> dict:
    return {"json": {"model": model, "name": PROMPT, "data_source_config": {"type": "custom", "item_schema": {}},
                     "testing_criteria": []}}


DIRECT = [
    *(pytest.param("/v1/files", _upload, how, id=f"file-{how}") for how in ("query", "header", "form")),
    *(pytest.param("/v1/batches", _batch, how, id=f"batch-{how}") for how in ("file id", "query", "header", "body")),
    pytest.param("/v1/evals", _eval, "body", id="eval"),
]


async def _direct(path: str, build, how: str, model: str, headers: dict | None = None):
    request = build(how, model)
    return await call("POST", path, headers={**request.pop("headers", {}), **(headers or {})}, **request)


@on_module_loop
@pytest.mark.parametrize(("path", "build", "how"), DIRECT)
async def test_a_call_with_the_rows_credentials_needs_the_header(path, build, how):
    refused = await _direct(path, build, how, OUTSIDE)
    assert refused.status_code == 400 and HEADER in refused.text, refused.text
    assert BACKEND.calls == []
    await _direct(path, build, how, OUTSIDE, OPT_IN)
    assert [method for method, _, _ in BACKEND.calls] == ["POST"]


@on_module_loop
@pytest.mark.parametrize(("path", "build", "how"), DIRECT)
async def test_a_tee_name_on_an_outside_row_gets_no_direct_call(path, build, how):
    response = await _direct(path, build, how, MISTAGGED, OPT_IN)
    assert response.status_code >= 400, response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("path", "build", "how"), DIRECT)
async def test_a_direct_call_to_a_tee_row_needs_no_header(path, build, how):
    await _direct(path, build, how, TEE)
    assert [method for method, _, _ in BACKEND.calls] == ["POST"]


@on_module_loop
@pytest.mark.parametrize(("path", "build", "how"), DIRECT)
async def test_a_direct_call_to_a_mixed_group_is_refused(path, build, how):
    response = await _direct(path, build, how, MIXED)
    assert response.status_code == 400 and HEADER in response.text, response.text
    assert BACKEND.calls == []


@on_module_loop
@pytest.mark.parametrize(("method", "path"), [
    ("GET", f"/v1/files/{_file_id(OUTSIDE)}"),
    ("GET", f"/v1/files/{_file_id(OUTSIDE)}/content"),
    ("DELETE", f"/v1/files/{_file_id(OUTSIDE)}"),
    ("GET", f"/v1/batches/{_file_id(OUTSIDE, 'batch')}"),
    ("POST", f"/v1/batches/{_file_id(OUTSIDE, 'batch')}/cancel"),
], ids=["file", "file content", "file delete", "batch", "batch cancel"])
async def test_a_file_or_batch_that_exists_needs_no_header(method, path):
    # These send an id and no content.
    await call(method, path)
    assert len(BACKEND.calls) == 1 and BACKEND.calls[0][0] == method


# ---------------------------------------------------------------- video polls and downloads


@on_module_loop
async def test_a_video_is_created_with_the_header_and_polled_and_downloaded_without():
    created = await call("POST", "/v1/videos", headers=OPT_IN, json={"model": OUTSIDE, "prompt": PROMPT})
    assert created.status_code == 200, created.text
    video_id = created.json()["id"]
    assert (await call("GET", f"/v1/videos/{video_id}")).status_code == 200
    content = await call("GET", f"/v1/videos/{video_id}/content")
    assert content.status_code == 200 and content.content == b"mp4-bytes"


@on_module_loop
@pytest.mark.parametrize("action", ["remix", "edits", "extensions"])
async def test_a_change_to_a_video_sends_a_prompt_and_needs_the_header(action):
    created = await call("POST", "/v1/videos", headers=OPT_IN, json={"model": OUTSIDE, "prompt": PROMPT})
    video_id = created.json()["id"]
    BACKEND.calls.clear()
    if action == "remix":
        response = await call("POST", f"/v1/videos/{video_id}/remix", json={"prompt": PROMPT})
    else:
        response = await call("POST", f"/v1/videos/{action}",
                              json={"prompt": PROMPT, "video": {"id": video_id}, "seconds": "4"})
    _assert_refused(response)


# ---------------------------------------------------------------- always on


def test_the_guard_is_installed_on_the_real_modules():
    guard.assert_installed(proxy_server.app)


@pytest.mark.parametrize("name", ["attempt", "attempt_sync"])
def test_a_missing_attempt_check_stops_the_start(monkeypatch, name):
    from litellm.router_rust import core

    monkeypatch.setattr(core._Driver, name, getattr(core._Driver, name).__wrapped__)
    with pytest.raises(RuntimeError, match="not installed"):
        guard.assert_installed(proxy_server.app)


@pytest.mark.parametrize("target", ["select", "route_count"])
def test_a_missing_check_on_a_picked_row_stops_the_start(monkeypatch, target):
    from litellm.router_rust import core

    owner = core.RustCore if target == "select" else proxy_server
    monkeypatch.setattr(owner, target, getattr(owner, target).__wrapped__)
    with pytest.raises(RuntimeError, match="not installed"):
        guard.assert_installed(proxy_server.app)


def test_a_missing_request_check_stops_the_start(monkeypatch):
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(ProxyLogging, "pre_call_hook", ProxyLogging.pre_call_hook.__wrapped__)
    with pytest.raises(RuntimeError, match="not installed"):
        guard.assert_installed(proxy_server.app)


def test_a_missing_middleware_stops_the_start():
    from fastapi import FastAPI

    with pytest.raises(RuntimeError, match="not installed"):
        guard.assert_installed(FastAPI())
