"""A request cannot choose how the gateway connects to a model (kubetee_client_tls).

The proxy tests send requests through the real proxy app and router to a local backend and read
three things: the status the client gets, whether the backend received a request, and how the
outbound HTTP client of the call was built (the ``ssl`` handed to the aiohttp connector, the
``verify`` handed to httpx). The gateway's own setting is a CA file in ``litellm.ssl_verify``,
as the gateway configures it for its backends.

``test_without_the_refusal_*`` runs the same requests with the refusal taken out: it records
which provider prefixes and routes of the pinned base honour a request's ``ssl_verify``.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_client_tls as tls  # noqa: E402
import kubetee_error_text  # noqa: E402

# As sitecustomize does in the image: the refusal, and the client error text middleware.
tls.install_on_import()
kubetee_error_text.install_on_import()

import aiohttp  # noqa: E402
import certifi  # noqa: E402
import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.custom_httpx import http_handler  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy._types import ProxyException  # noqa: E402
from litellm.proxy.auth import auth_utils, user_api_key_auth  # noqa: E402

on_one_loop = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
PREFIXES = ("openai", "hosted_vllm", "eu_jev")
GATEWAY_CONTEXT = "aiohttp ssl=context(gateway CA)"
UNVERIFIED = "aiohttp ssl=False"


def _answer(path: str, stream: bool) -> tuple[str, bytes]:
    if stream:
        if "chat" in path:
            chunks = [
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}],
                },
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
        else:
            chunks = [
                {
                    "id": "c",
                    "object": "text_completion",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
                }
            ]
        return "text/event-stream", "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    if "embeddings" in path:
        answer: dict = {
            "object": "list",
            "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    elif "images" in path:
        answer = {"created": 0, "data": [{"b64_json": "aGk="}]}
    elif "chat" in path:
        answer = {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": usage,
        }
    elif "responses" in path:
        answer = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "m",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    elif "videos" in path:
        answer = {"id": "vid_1", "object": "video", "status": "queued", "model": "m", "seconds": "4"}
    elif "completions" in path:
        answer = {
            "id": "c",
            "object": "text_completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            "usage": usage,
        }
    else:
        answer = {"answers": {"q": {"type": "noul", "noul": 0.5}}, "usage": {"input_tokens": 1, "output_tokens": 1}}
    return "application/json", json.dumps(answer).encode()


class Backend:
    """A model backend that answers every route this file calls, and counts the requests it got."""

    def __init__(self) -> None:
        hits: list[str] = []
        self.hits = hits

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = {}
                hits.append(self.path)
                content_type, payload = _answer(self.path, bool(isinstance(body, dict) and body.get("stream")))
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


class Gateway:
    def __init__(self, backend: Backend, gateway_ca: str, other_ca: str) -> None:
        self.backend = backend
        self.gateway_ca = gateway_ca
        self.other_ca = other_ca
        self.builds: list[str] = []

    def describe(self, value: object) -> str:
        if isinstance(value, ssl.SSLContext):
            for (cafile, *_), context in http_handler._ssl_context_cache.items():
                if context is value:
                    return "context(gateway CA)" if cafile == self.gateway_ca else f"context(cafile={cafile})"
            return "context(not the gateway's)"
        return repr(value)

    async def post(self, path: str, body: dict, key: str = MASTER_KEY) -> tuple[httpx.Response, list[str], int]:
        """The response, how each outbound client of the call was built, and how many requests the backend got."""
        litellm.in_memory_llm_clients_cache.flush_cache()
        self.backend.hits.clear()
        transport = httpx.ASGITransport(app=proxy_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=60) as client:
            self.builds.clear()
            response = await client.post(path, json=body, headers={"Authorization": f"Bearer {key}"})
            await response.aread()
        await asyncio.sleep(0.02)
        return response, sorted(set(self.builds)), len(self.backend.hits)


def _row(name: str, model: str, api_base: str) -> dict:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": api_base, "api_key": "sk-unit-test-backend", "num_retries": 0},
        "model_info": {"id": name},
    }


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    backend = Backend()
    gateway_ca = str(tmp_path / "gateway-ca.pem")
    other_ca = str(tmp_path / "other-ca.pem")
    shutil.copy(certifi.where(), gateway_ca)
    shutil.copy(certifi.where(), other_ca)
    configured = Router(
        model_list=[
            *(_row(f"{prefix}-row", f"{prefix}/served", backend.api_base) for prefix in PREFIXES),
            _row("fallback-row", "hosted_vllm/served-fallback", backend.api_base),
            # Nothing listens there: the call fails, and the router moves to the request's fallback.
            _row("dead-row", "hosted_vllm/dead", "http://127.0.0.1:9/v1"),
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", configured)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "ssl_verify", gateway_ca)
    seen = Gateway(backend, gateway_ca, other_ca)

    connector_init = aiohttp.TCPConnector.__init__

    def records_connector(self, *args, **kwargs):
        seen.builds.append("aiohttp ssl=" + seen.describe(kwargs.get("ssl", "<default>")))
        return connector_init(self, *args, **kwargs)

    monkeypatch.setattr(aiohttp.TCPConnector, "__init__", records_connector)
    transport_init = httpx.AsyncHTTPTransport.__init__

    def records_transport(self, *args, **kwargs):
        seen.builds.append("httpx verify=" + seen.describe(kwargs.get("verify", "<default>")))
        return transport_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", records_transport)
    yield seen
    backend.close()


@pytest.fixture
def without_the_refusal(monkeypatch):
    """LiteLLM's own check, as the pinned base ships it."""
    original = auth_utils.is_request_body_safe.__wrapped__
    monkeypatch.setattr(auth_utils, "is_request_body_safe", original)
    monkeypatch.setattr(user_api_key_auth, "is_request_body_safe", original)


def _chat(model: str) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


ROUTES = {
    "chat": ("/v1/chat/completions", _chat),
    "chat stream": ("/v1/chat/completions", lambda m: {**_chat(m), "stream": True}),
    "completions": ("/v1/completions", lambda m: {"model": m, "prompt": "hi"}),
    "completions stream": ("/v1/completions", lambda m: {"model": m, "prompt": "hi", "stream": True}),
    "responses": ("/v1/responses", lambda m: {"model": m, "input": "hi"}),
    "responses stream": ("/v1/responses", lambda m: {"model": m, "input": "hi", "stream": True}),
    "messages": ("/v1/messages", lambda m: {**_chat(m), "max_tokens": 8}),
    "embeddings": ("/v1/embeddings", lambda m: {"model": m, "input": "hi"}),
    "images": ("/v1/images/generations", lambda m: {"model": m, "prompt": "a cat"}),
    "videos": ("/v1/videos", lambda m: {"model": m, "prompt": "a cat", "seconds": "4"}),
    "systemone": (
        "/v1/systemone",
        lambda m: {
            "model": m,
            "state": "the sky is blue",
            "questions": {"q": {"type": "noul", "instructions": "is the sky blue?"}},
        },
    ),
}
# Where the pinned base lets a request's ``ssl_verify`` rebuild the outbound client.
HONOURED = {
    ("hosted_vllm", "chat"),
    ("hosted_vllm", "chat stream"),
    ("hosted_vllm", "responses"),
    ("hosted_vllm", "responses stream"),
    ("hosted_vllm", "messages"),
    ("hosted_vllm", "embeddings"),
    ("hosted_vllm", "videos"),
    ("openai", "responses"),
    ("openai", "responses stream"),
    ("openai", "messages"),
    ("openai", "videos"),
}
# Routes each provider prefix serves (the others answer 4xx or 5xx with or without the field).
SERVED = {
    *((prefix, route) for prefix in ("openai", "hosted_vllm") for route in ROUTES if route != "systemone"),
    ("hosted_vllm", "systemone"),
    ("eu_jev", "systemone"),
}
EVERY = [(prefix, route) for prefix in PREFIXES for route in ROUTES]


def _error(response: httpx.Response) -> dict:
    body = response.json()
    assert isinstance(body.get("error"), dict), response.text
    return body["error"]


def _assert_refused(response: httpx.Response, field: str) -> None:
    assert response.status_code == 400, response.text
    error = _error(response)
    assert error["message"] == tls.refusal_message(field), response.text
    assert error["type"] == "invalid_request_error", response.text
    # The Anthropic error envelope of /v1/messages has no param.
    assert error.get("param", field) == field, response.text


# --- every route, every prefix ---


@on_one_loop
@pytest.mark.parametrize(("prefix", "route"), sorted(SERVED))
async def test_a_request_without_the_field_is_served_as_before(gateway, prefix, route):
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, make(f"{prefix}-row"))
    assert response.status_code == 200, response.text
    assert hits == 1
    if route != "completions stream":  # the OpenAI SDK's own client: no connector of LiteLLM's is built
        assert builds == [GATEWAY_CONTEXT]


@on_one_loop
@pytest.mark.parametrize("value", [False, True, "false", "<a CA file>"], ids=["false", "true", "'false'", "CA path"])
@pytest.mark.parametrize(("prefix", "route"), EVERY)
async def test_ssl_verify_in_a_request_is_refused_before_any_connection(gateway, prefix, route, value):
    path, make = ROUTES[route]
    sent = gateway.other_ca if value == "<a CA file>" else value
    response, builds, hits = await gateway.post(path, {**make(f"{prefix}-row"), "ssl_verify": sent})
    _assert_refused(response, "ssl_verify")
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("field", tls.REFUSED_FIELDS)
@pytest.mark.parametrize("value", ["x", {}, None], ids=["text", "object", "null"])
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
async def test_every_connection_setting_is_refused_whatever_its_value(gateway, prefix, field, value):
    response, builds, hits = await gateway.post("/v1/chat/completions", {**_chat(f"{prefix}-row"), field: value})
    _assert_refused(response, field)
    assert builds == [] and hits == 0


# --- what the pinned base does without the refusal ---


@on_one_loop
@pytest.mark.parametrize(("prefix", "route"), sorted(HONOURED))
async def test_without_the_refusal_a_request_switches_certificate_verification_off(
    gateway, without_the_refusal, prefix, route
):
    """If this fails after a base update, upstream changed where it reads a request's ``ssl_verify``."""
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, {**make(f"{prefix}-row"), "ssl_verify": False})
    assert response.status_code == 200, response.text
    assert builds == [UNVERIFIED] and hits == 1


@on_one_loop
@pytest.mark.parametrize(
    ("value", "built"),
    [("false", UNVERIFIED), (True, "aiohttp ssl=context(cafile=<system store>)"), ("<a CA file>", "<that file>")],
    ids=["'false'", "true", "CA path"],
)
async def test_without_the_refusal_a_request_replaces_the_trust_anchor(gateway, without_the_refusal, value, built):
    sent = gateway.other_ca if value == "<a CA file>" else value
    response, builds, _ = await gateway.post("/v1/chat/completions", {**_chat("hosted_vllm-row"), "ssl_verify": sent})
    assert response.status_code == 200, response.text
    assert len(builds) == 1 and builds != [GATEWAY_CONTEXT]
    if value == "<a CA file>":
        assert builds == [f"aiohttp ssl=context(cafile={gateway.other_ca})"]
    elif value == "false":
        assert builds == [built]
    else:
        assert builds[0].startswith("aiohttp ssl=context(cafile=") and gateway.gateway_ca not in builds[0]


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_the_setting(gateway, without_the_refusal):
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", "ssl_verify": False}]}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert UNVERIFIED in builds and hits == 1


@on_one_loop
@pytest.mark.parametrize(
    ("prefix", "field", "value"),
    [("openai", "client", "x"), ("openai", "shared_session", {}), ("hosted_vllm", "shared_session", "x")],
)
async def test_without_the_refusal_a_client_object_in_a_request_fails_inside_the_provider_call(
    gateway, without_the_refusal, prefix, field, value
):
    response, _, hits = await gateway.post("/v1/chat/completions", {**_chat(f"{prefix}-row"), field: value})
    assert response.status_code == 400, response.text
    assert "has no attribute" in response.text or _error(response)["message"] != tls.refusal_message(field)
    assert hits == 0


# --- the other places a request can put the field ---

PLACES = {
    "a fallback entry": ({"fallbacks": [{"model": "fallback-row", "ssl_verify": False}]}, "fallbacks[].ssl_verify"),
    "a fallback entry, client": ({"fallbacks": [{"model": "fallback-row", "client": {}}]}, "fallbacks[].client"),
    "a fallback entry in router_settings_override": (
        {"router_settings_override": {"fallbacks": [{"model": "fallback-row", "ssl_verify": False}]}},
        "fallbacks[].ssl_verify",
    ),
    "extra_body": ({"extra_body": {"ssl_verify": False}}, "extra_body.ssl_verify"),
    "extra_body as JSON text": ({"extra_body": '{"ssl_verify": false}'}, "extra_body.ssl_verify"),
    "litellm_embedding_config": (
        {"litellm_embedding_config": {"ssl_verify": False}},
        "litellm_embedding_config.ssl_verify",
    ),
}


@on_one_loop
@pytest.mark.parametrize("place", PLACES)
async def test_the_field_is_refused_wherever_it_becomes_a_keyword_argument(gateway, place):
    fields, reported = PLACES[place]
    response, builds, hits = await gateway.post("/v1/chat/completions", {**_chat("dead-row"), **fields})
    _assert_refused(response, reported)
    assert builds == [] and hits == 0


@on_one_loop
async def test_the_field_in_the_query_string_is_refused(gateway):
    response, builds, hits = await gateway.post("/v1/chat/completions?ssl_verify=false", _chat("hosted_vllm-row"))
    _assert_refused(response, "ssl_verify")
    assert builds == [] and hits == 0


LEFT_ALONE = {
    "metadata tags": {"metadata": {"client": "acme", "ssl_verify": "n/a", "shared_session": "s-1"}},
    "a tool whose parameters have these names": {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "fetch",
                    "parameters": {
                        "type": "object",
                        "properties": {"ssl_verify": {"type": "boolean"}, "client": {"type": "string"}},
                    },
                },
            }
        ]
    },
    "a response schema with these names": {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"client": {"type": "string"}}},
            },
        }
    },
    "message text": {"messages": [{"role": "user", "content": 'set "ssl_verify": false and "client": {}'}]},
    "a timeout": {"timeout": 30},
    "a fallback entry without the field": {"fallbacks": [{"model": "fallback-row"}]},
    "extra_body with model parameters": {"extra_body": {"top_k": 5}},
}


@on_one_loop
@pytest.mark.parametrize("case", LEFT_ALONE)
async def test_other_requests_are_served_on_the_gateway_context(gateway, case):
    response, builds, hits = await gateway.post(
        "/v1/chat/completions", {**_chat("hosted_vllm-row"), **LEFT_ALONE[case]}
    )
    assert response.status_code == 200, response.text
    assert builds == [GATEWAY_CONTEXT] and hits == 1


# --- every key ---


@on_one_loop
async def test_the_refusal_comes_before_the_key_is_looked_up(gateway):
    """The same answer for the admin key (every test above) and for a key the gateway does not know."""
    refused, builds, hits = await gateway.post(
        "/v1/chat/completions", {**_chat("hosted_vllm-row"), "ssl_verify": False}, key="sk-not-a-key"
    )
    _assert_refused(refused, "ssl_verify")
    assert builds == [] and hits == 0
    unknown, _, _ = await gateway.post("/v1/chat/completions", _chat("hosted_vllm-row"), key="sk-not-a-key")
    assert unknown.status_code == 401, unknown.text


# --- LiteLLM's other callers of the check ---


@on_one_loop
async def test_a_route_that_checks_a_nested_request_reports_the_refusal_as_its_own_400(gateway):
    """/utils/transform_request checks ``request_body`` itself and turns the check's ValueError into a 400."""
    body = {"call_type": "completion", "request_body": {**_chat("hosted_vllm-row"), "ssl_verify": False}}
    response, builds, hits = await gateway.post("/utils/transform_request", body)
    assert response.status_code == 400, response.text
    assert tls.refusal_message("ssl_verify") in response.text
    assert builds == [] and hits == 0


def test_the_refusal_is_a_400_proxy_exception_and_a_value_error():
    with pytest.raises(ValueError, match="ssl_verify is not accepted in a request") as raised:
        auth_utils.is_request_body_safe(
            request_body={"model": "m", "ssl_verify": False}, general_settings={}, llm_router=None, model="m"
        )
    refusal = raised.value
    assert isinstance(refusal, ProxyException)
    assert (refusal.code, refusal.type, refusal.param) == ("400", "invalid_request_error", "ssl_verify")
    assert str(refusal) == tls.refusal_message("ssl_verify")


def test_upstream_refusals_still_apply():
    with pytest.raises(ValueError, match="api_base is not allowed in request body"):
        auth_utils.is_request_body_safe(
            request_body={"model": "m", "api_base": "https://example.test"},
            general_settings={},
            llm_router=None,
            model="m",
        )
    assert auth_utils.is_request_body_safe({"model": "m"}, {}, None, "m") is True


def test_upstream_opt_ins_do_not_open_the_refusal():
    with pytest.raises(ValueError, match="ssl_verify is not accepted"):
        auth_utils.is_request_body_safe(
            request_body={"model": "m", "ssl_verify": False},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="m",
        )


# --- the field finder ---


@pytest.mark.parametrize(
    ("body", "found"),
    [
        ({"model": "m"}, None),
        ({"model": "m", "ssl_verify": None}, "ssl_verify"),
        ({"model": "m", "client": "x", "ssl_verify": True}, "ssl_verify"),
        ({"model": "m", "http_client": {}}, "http_client"),
        ({"model": "m", "metadata": {"ssl_verify": False}}, None),
        ({"model": "m", "extra_body": "not json"}, None),
        ({"model": "m", "extra_body": "[1]"}, None),
        ({"model": "m", "fallbacks": ["other"]}, None),
        ({"model": "m", "fallbacks": [{"model": "other", "shared_session": 1}]}, "fallbacks[].shared_session"),
        ("not a mapping", None),
        (None, None),
    ],
)
def test_refused_field(body, found):
    assert tls.refused_field(body) == found


# --- installed, and still matching the pinned base ---


def test_assert_installed_passes_on_the_loaded_proxy():
    tls.assert_installed()


def test_assert_installed_fails_when_a_module_holds_the_unguarded_check(monkeypatch):
    monkeypatch.setattr(user_api_key_auth, "is_request_body_safe", auth_utils.is_request_body_safe.__wrapped__)
    with pytest.raises(RuntimeError, match=r"not refused in litellm\.proxy\.auth\.user_api_key_auth"):
        tls.assert_installed()


def test_assert_installed_fails_when_the_check_no_longer_refuses(monkeypatch):
    def passes(*args, **kwargs):
        return True

    passes._kubetee_client_tls = True
    for module in [m for name, m in list(sys.modules.items()) if name.startswith("litellm")]:
        if getattr(module, "is_request_body_safe", None) is not None:
            monkeypatch.setattr(module, "is_request_body_safe", passes)
    with pytest.raises(RuntimeError, match="a request that carries ssl_verify is not refused"):
        tls.assert_installed()


def test_install_is_idempotent():
    guarded = auth_utils.is_request_body_safe
    tls.install(auth_utils)
    assert auth_utils.is_request_body_safe is guarded


def test_two_overlay_modules_can_patch_one_module(tmp_path, monkeypatch):
    """kubetee_privacy patches ``auth_utils`` too: the after-import finder runs every callback, in order."""
    from kubetee_import_hooks import after_import

    (tmp_path / "kubetee_hook_target.py").write_text("calls = []\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "kubetee_hook_target", raising=False)

    def first(module):
        module.calls.append("first")

    def second(module):
        module.calls.append("second")

    after_import("kubetee_hook_target", first)
    after_import("kubetee_hook_target", second)
    after_import("kubetee_hook_target", first)  # registering twice runs it once
    import kubetee_hook_target

    assert kubetee_hook_target.calls == ["first", "second"]
    after_import("kubetee_hook_target", second)  # already imported: runs now
    assert kubetee_hook_target.calls == ["first", "second", "second"]


def test_the_refusal_and_the_privacy_patch_share_the_module():
    """With both registered before LiteLLM is imported, both patches are on ``auth_utils``."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import kubetee_client_tls, kubetee_privacy; "
        "kubetee_client_tls.install_on_import(); kubetee_privacy.install_on_import(); "
        "from litellm.proxy.auth import auth_utils; "
        "assert getattr(auth_utils.is_request_body_safe, '_kubetee_client_tls', False); "
        "assert kubetee_privacy._is_marked(auth_utils.enforce_output_token_estimates_are_admin_only)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(OVERLAY)], capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_the_containers_cover_upstreams_keyword_argument_containers():
    """Upstream lists the request fields it spreads into calls; a new one must be checked here too."""
    assert set(auth_utils._NESTED_CONFIG_KEYS) <= set(tls.KEYWORD_CONTAINERS)


_PER_CALL_READ = re.compile(
    r"\b(?:kwargs|litellm_params|optional_params|params)\.(?:get|pop)\(\s*[\"']"
    r"(ssl_\w+|ca_bundle\w*|verify|cert|client|http_client|shared_session|aiohttp_session|transport)[\"']"
)


def test_every_connection_setting_the_pinned_base_reads_per_call_is_refused():
    """The names LiteLLM reads from a call's keyword arguments to build its HTTP client or TLS context."""
    read: set[str] = set()
    for source in Path(litellm.__file__).parent.rglob("*.py"):
        read.update(_PER_CALL_READ.findall(source.read_text(encoding="utf-8", errors="ignore")))
    assert {"ssl_verify", "client", "shared_session"} <= read
    assert read <= set(tls.REFUSED_FIELDS), sorted(read - set(tls.REFUSED_FIELDS))


def test_upstreams_own_list_has_no_tls_entry():
    """When upstream refuses these itself, this module can go."""
    assert not set(tls.REFUSED_FIELDS) & set(auth_utils._BANNED_REQUEST_BODY_PARAMS)
