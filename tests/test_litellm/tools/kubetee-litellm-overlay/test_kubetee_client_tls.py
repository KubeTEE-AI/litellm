# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A request cannot choose how the gateway connects to a model (kubetee_client_tls).

The proxy tests send requests through the real proxy app and router to a local backend and read
three things: the status the client gets, whether the backend received a request, and how the
outbound HTTP client of the call was built (the ``ssl`` handed to the aiohttp connector, the
``verify`` handed to httpx). The gateway's own setting is a CA file in ``litellm.ssl_verify``,
as the gateway configures it for its backends.

``test_without_the_refusal_*`` runs the same requests with the refusal taken out: it records
which provider prefixes and routes of the pinned base honour a request's ``ssl_verify``, and
what a request's ``api_key``, ``custom_llm_provider``, headers and ``provider_specific_header`` do
to the call the backend gets, and what the ``custom-llm-provider`` request header does.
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
ROW_KEY = "sk-unit-test-backend"
CALLER_KEY = "sk-unit-test-caller"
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
        headers: list[dict[str, str]] = []
        models: list[object] = []
        self.hits = hits
        # The headers of each request, names in lower case.
        self.headers = headers
        # The model each request names in its body: which deployment of this backend was called.
        self.models = models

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
                headers.append({name.lower(): value for name, value in self.headers.items()})
                models.append(body.get("model") if isinstance(body, dict) else None)
                content_type, payload = _answer(self.path, bool(isinstance(body, dict) and body.get("stream")))
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST
            do_DELETE = do_POST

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

    async def post(
        self, path: str, body: dict, key: str = MASTER_KEY, headers: dict[str, str] | None = None
    ) -> tuple[httpx.Response, list[str], int]:
        """The response, how each outbound client of the call was built, and how many requests the backend got."""
        return await self.send("POST", path, key=key, headers=headers, json=body)

    async def send(
        self, method: str, path: str, key: str = MASTER_KEY, headers: dict[str, str] | None = None, **content: object
    ) -> tuple[httpx.Response, list[str], int]:
        """``post`` for any method; ``content`` is httpx's ``json``, ``data`` or ``files``."""
        litellm.in_memory_llm_clients_cache.flush_cache()
        self.backend.hits.clear()
        self.backend.headers.clear()
        self.backend.models.clear()
        transport = httpx.ASGITransport(app=proxy_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=60) as client:
            self.builds.clear()
            sent = {"Authorization": f"Bearer {key}", **(headers or {})}
            response = await client.request(method, path, headers=sent, **content)
            await response.aread()
        await asyncio.sleep(0.02)
        return response, sorted(set(self.builds)), len(self.backend.hits)


def _row(name: str, model: str, api_base: str) -> dict:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": api_base, "api_key": ROW_KEY, "num_retries": 0},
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
            # A model name with a slash in it, as the gateway's own model names have.
            _row("org/served", "hosted_vllm/served", backend.api_base),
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
    """LiteLLM's own checks, as the pinned base ships them."""
    for name in ("is_request_body_safe", "pre_db_read_auth_checks"):
        original = getattr(auth_utils, name).__wrapped__
        monkeypatch.setattr(auth_utils, name, original)
        monkeypatch.setattr(user_api_key_auth, name, original)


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


def _assert_refused(response: httpx.Response, field: str, described_as: str | None = None) -> None:
    assert response.status_code == 400, response.text
    error = _error(response)
    assert error["message"] == tls.refusal_message(described_as or field), response.text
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


# --- the arguments of the model call: the key and the provider ---


def _credentials(headers: dict[str, str]) -> str:
    """Every credential header of one backend request, as one text."""
    return " | ".join(headers.get(name, "") for name in ("authorization", "x-api-key", "api-key", "x-goog-api-key"))


@on_one_loop
@pytest.mark.parametrize("field", tls.CALL_ARGUMENT_FIELDS)
@pytest.mark.parametrize(("prefix", "route"), EVERY)
async def test_a_call_argument_in_a_request_is_refused_before_any_connection(gateway, prefix, route, field):
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, {**make(f"{prefix}-row"), field: "anthropic"})
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("field", tls.CALL_ARGUMENT_FIELDS)
@pytest.mark.parametrize("value", ["", "hosted_vllm", "litellm_proxy", {}, None], ids=repr)
async def test_a_call_argument_is_refused_whatever_its_value(gateway, field, value):
    response, builds, hits = await gateway.post("/v1/chat/completions", {**_chat("hosted_vllm-row"), field: value})
    _assert_refused(response, field)
    assert builds == [] and hits == 0


def test_the_refusal_of_a_key_says_where_the_gateway_key_goes():
    assert tls.refusal_message("ssl_verify").endswith("Remove it and send the request again.")
    for field in ("api_key", "extra_body.api_key"):
        assert tls.refusal_message(field).endswith("Your gateway key goes in the Authorization header.")


@on_one_loop
@pytest.mark.parametrize(("prefix", "route"), sorted(SERVED))
async def test_without_the_refusal_a_request_key_replaces_the_rows_key(gateway, without_the_refusal, prefix, route):
    """If this fails after a base update, upstream changed where a request's ``api_key`` goes."""
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, {**make(f"{prefix}-row"), "api_key": CALLER_KEY})
    assert response.status_code == 200, response.text
    assert hits == 1
    sent = _credentials(gateway.backend.headers[0])
    assert CALLER_KEY in sent and ROW_KEY not in sent


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_its_own_key(gateway, without_the_refusal):
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", "api_key": CALLER_KEY}]}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and CALLER_KEY in _credentials(gateway.backend.headers[0])


# What the backend of a row is sent when a request names another provider: that provider's path,
# and the row's key in that provider's header.
OTHER_PROVIDER_CALLS = {
    ("hosted_vllm", "anthropic"): ("/v1/v1/messages", "x-api-key"),
    ("openai", "anthropic"): ("/v1/v1/messages", "x-api-key"),
    ("hosted_vllm", "gemini"): ("/v1/models/hosted_vllm/served:generateContent", "x-goog-api-key"),
    ("openai", "azure"): ("/v1/openai/deployments/openai/served/chat/completions", "api-key"),
}


@on_one_loop
@pytest.mark.parametrize(("prefix", "provider"), sorted(OTHER_PROVIDER_CALLS))
async def test_without_the_refusal_a_request_provider_changes_the_call_the_backend_gets(
    gateway, without_the_refusal, prefix, provider
):
    """If this fails after a base update, upstream changed how a request's ``custom_llm_provider`` is used."""
    path, header = OTHER_PROVIDER_CALLS[(prefix, provider)]
    await gateway.post("/v1/chat/completions", {**_chat(f"{prefix}-row"), "custom_llm_provider": provider})
    assert gateway.backend.hits and gateway.backend.hits[0].split("?")[0] == path
    assert gateway.backend.headers[0].get(header) == ROW_KEY


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_its_own_provider(gateway, without_the_refusal):
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", "custom_llm_provider": "anthropic"}]}
    await gateway.post("/v1/chat/completions", body)
    assert gateway.backend.hits == ["/v1/v1/messages"]


# --- headers a request adds to the model call ---

# Names a request cannot set: the target and the credential, the framing of the outbound request,
# hop-by-hop and forwarding headers, who is calling, and any name the provider APIs do not define
# for a caller.
HEADER_NAMES = [
    "Host",
    "host",
    "Authorization",
    "authorization",
    "Proxy-Authorization",
    "X-Api-Key",
    "api-key",
    "x-goog-api-key",
    "Content-Length",
    "Transfer-Encoding",
    "Connection",
    "TE",
    "Trailer",
    "Upgrade",
    "Keep-Alive",
    "Proxy-Connection",
    "Forwarded",
    "X-Forwarded-Host",
    "X-Forwarded-For",
    "Cookie",
    "OpenAI-Organization",
    "OpenAI-Project",
    "User-Agent",
    "X-Trace",
    "anthropic-beta-2",
    "x-stainless",
    # Under the allowed prefix, and not a header name: a space, a separator, a control character.
    "x-stainless-a Host",
    "x-stainless-a:b",
    "x-stainless-a\tb",
    "X-Stainless-(a)",
    "x-stainless-é",
    # Under the allowed prefix, and an instruction to the client library that sends the call.
    "X-Stainless-Raw-Response",
    "x-stainless-raw-response",
]
ALLOWED_HEADERS = {
    "anthropic-beta": "feature-2026-01-01",
    "Anthropic-Version": "2023-06-01",
    "OpenAI-Beta": "assistants=v2",
    "X-Stainless-Helper-Method": "stream",
}


def test_the_allowed_header_names_are_the_ones_this_file_expects():
    assert tls.ALLOWED_HEADERS == {"anthropic-beta", "anthropic-version", "openai-beta"}
    assert tls.ALLOWED_HEADER_PREFIXES == ("x-stainless-",)
    assert tls.REFUSED_HEADERS == {"x-stainless-raw-response"}
    assert (tls.MAX_HEADER_NAME, tls.MAX_HEADER_VALUE) == (64, 1024)
    assert all(tls._is_allowed_header(name, value) for name, value in ALLOWED_HEADERS.items())
    assert not any(tls._is_allowed_header(name, "x") for name in HEADER_NAMES)


@pytest.mark.parametrize(
    ("name", "value", "allowed"),
    [
        ("x-stainless-" + "a" * 52, "v", True),
        ("x-stainless-" + "a" * 53, "v", False),
        ("anthropic-beta", "v" * 1024, True),
        ("anthropic-beta", "v" * 1025, False),
        ("anthropic-beta", "", True),
        ("X-STAINLESS-LANG", "python", True),
        ("x-stainless-!#$%&'*+-.^_`|~", "v", True),
        ("x-stainless-a b", "v", False),
        ("x-stainless-a/b", "v", False),
        ("x-stainless-a\x00", "v", False),
        ("x-stainless-a\r\nHost", "v", False),
        ("x-stainless-a\n", "v", False),
        ("", "v", False),
        ("anthropic-beta", "a\tb", False),
        ("anthropic-beta", 5, False),
        ("anthropic-beta", None, False),
        ("anthropic-beta", ["b-1"], False),
        (5, "v", False),
    ],
)
def test_a_header_is_a_short_token_with_a_short_plain_value(name, value, allowed):
    assert tls._is_allowed_header(name, value) is allowed


def test_a_header_name_is_the_token_of_rfc_7230():
    token = set("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for code in range(0x250):
        assert (tls.HEADER_NAME.fullmatch(chr(code)) is not None) == (chr(code) in token), hex(code)


@on_one_loop
@pytest.mark.parametrize("name", HEADER_NAMES)
@pytest.mark.parametrize("field", tls.HEADER_FIELDS)
async def test_a_header_that_is_not_an_allowed_one_is_refused(gateway, field, name):
    body = {**_chat("openai-row"), field: {"anthropic-beta": "b-1", name: "x"}}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, f"{field}.{name.strip()}")
    assert builds == [] and hits == 0


def test_the_refusal_of_a_header_names_the_ones_a_request_can_set():
    names = "anthropic-beta, anthropic-version, openai-beta, x-stainless-*"
    for field in ("extra_headers.Host", "headers.Cookie", "extra_body.default_headers.X-Trace"):
        assert tls.refusal_message(field).endswith(f"The header names a request can set there are: {names}.")
    for field in ("provider_specific_header", "ssl_verify", "The custom-llm-provider header", "fallbacks[].headers"):
        assert "header names a request can set" not in tls.refusal_message(field)


@on_one_loop
@pytest.mark.parametrize(("prefix", "route"), EVERY)
async def test_a_host_header_in_a_request_is_refused_on_every_route(gateway, prefix, route):
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(
        path, {**make(f"{prefix}-row"), "extra_headers": {"Host": "other.test"}}
    )
    _assert_refused(response, "extra_headers.Host")
    assert builds == [] and hits == 0


HEADER_PLACES = {
    # A header field is an object of text to text; every other shape is refused as the field.
    "as JSON text": ({"extra_headers": '{"Host": "other.test"}'}, "extra_headers"),
    "an allowed header as JSON text": ({"extra_headers": '{"anthropic-beta": "b-1"}'}, "extra_headers"),
    "as a list of pairs": (
        {"extra_headers": [["anthropic-beta", "b-1"], ["Host", "other.test"]]},
        "extra_headers",
    ),
    "an allowed header as a list of pairs": ({"extra_headers": [["anthropic-beta", "b-1"]]}, "extra_headers"),
    "as a list of pairs, in JSON text": ({"headers": '[["authorization", "Bearer x"]]'}, "headers"),
    "a pair written as an object": ({"extra_headers": [{"Host": 1, "other.test": 2}]}, "extra_headers"),
    "a list of header names": ({"extra_headers": ["Host"]}, "extra_headers"),
    "a list of two-character texts": ({"extra_headers": ["TE"]}, "extra_headers"),
    "an empty list": ({"default_headers": []}, "default_headers"),
    "a field that is true": ({"headers": True}, "headers"),
    "a name with a space under the allowed prefix": (
        {"extra_headers": {"x-stainless-a Host": "v"}},
        "extra_headers.x-stainless-a Host",
    ),
    "a name longer than a header name": (
        {"extra_headers": {"x-stainless-" + "a" * 500: "v"}},
        "extra_headers." + ("x-stainless-" + "a" * 500)[:64],
    ),
    "a value longer than a header value": (
        {"extra_headers": {"anthropic-beta": "b" * 1025}},
        "extra_headers.anthropic-beta",
    ),
    "the raw-response switch of the client library": (
        {"extra_headers": {"X-Stainless-Raw-Response": "true"}},
        "extra_headers.X-Stainless-Raw-Response",
    ),
    "a value that is a number": ({"extra_headers": {"anthropic-beta": 5}}, "extra_headers.anthropic-beta"),
    "a value that is null": ({"extra_headers": {"anthropic-beta": None}}, "extra_headers.anthropic-beta"),
    "with spaces around the name": ({"extra_headers": {" Host ": "other.test"}}, "extra_headers.Host"),
    "an allowed name with spaces around it": (
        {"extra_headers": {" anthropic-beta": "b-1"}},
        "extra_headers.anthropic-beta",
    ),
    "a name that is not text": ({"extra_headers": [[5, "x"]]}, "extra_headers"),
    "a pair with no name": ({"extra_headers": [[]]}, "extra_headers"),
    "a value that is not text": ({"extra_headers": {"anthropic-beta": ["b-1"]}}, "extra_headers.anthropic-beta"),
    "a value with a line break": (
        {"extra_headers": {"anthropic-beta": "b-1\r\nHost: other.test"}},
        "extra_headers.anthropic-beta",
    ),
    "a value that is not ASCII": ({"extra_headers": {"anthropic-beta": "b\u200b1"}}, "extra_headers.anthropic-beta"),
    "a field that is a number": ({"extra_headers": 5}, "extra_headers"),
    "a field that is text and not JSON": ({"headers": "Host: other.test"}, "headers"),
    "a field that is JSON text of JSON text": (
        {"extra_headers": json.dumps(json.dumps({"Host": "x"}))},
        "extra_headers",
    ),
    "a list item that is not a pair": ({"extra_headers": [5]}, "extra_headers"),
    # A fallback entry carries no header field at all, allowed names included.
    "a fallback entry": (
        {"fallbacks": [{"model": "fallback-row", "extra_headers": {"Authorization": "Bearer x"}}]},
        "fallbacks[].extra_headers",
    ),
    "a fallback entry, an allowed name": (
        {"fallbacks": [{"model": "fallback-row", "headers": {"anthropic-beta": "b-1"}}]},
        "fallbacks[].headers",
    ),
    "extra_body": ({"extra_body": {"headers": {"x-api-key": "x"}}}, "extra_body.headers.x-api-key"),
    "extra_body, another name": ({"extra_body": {"headers": {"Cookie": "x"}}}, "extra_body.headers.Cookie"),
}


@on_one_loop
@pytest.mark.parametrize("place", HEADER_PLACES)
async def test_a_refused_header_is_found_wherever_headers_become_keyword_arguments(gateway, place):
    fields, reported = HEADER_PLACES[place]
    response, builds, hits = await gateway.post("/v1/chat/completions", {**_chat("dead-row"), **fields})
    _assert_refused(response, reported)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("name", ["Authorization\u200b", "\x00Authorization", "Hos\u0442"])
async def test_a_name_that_only_looks_like_a_header_is_refused_too(gateway, name):
    """A deny list would let these through to the HTTP client, which fails on them with a 500."""
    response, builds, hits = await gateway.post(
        "/v1/chat/completions", {**_chat("openai-row"), "extra_headers": {name: "x"}}
    )
    assert response.status_code == 400, response.text
    assert _error(response).get("param") == f"extra_headers.{name.strip()}"
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
@pytest.mark.parametrize("field", ["extra_headers", "headers"])
@pytest.mark.parametrize("name", ALLOWED_HEADERS)
async def test_an_allowed_header_in_a_request_reaches_the_backend(gateway, prefix, field, name):
    body = {**_chat(f"{prefix}-row"), field: {name: ALLOWED_HEADERS[name]}}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert builds == [GATEWAY_CONTEXT] and hits == 1
    sent = gateway.backend.headers[0]
    assert sent.get(name.lower()) == ALLOWED_HEADERS[name]
    assert sent.get("authorization") == f"Bearer {ROW_KEY}"
    assert sent.get("host", "").startswith("127.0.0.1:")


@on_one_loop
@pytest.mark.parametrize("value", [None, {}], ids=["null", "an empty object"])
async def test_a_header_field_that_sets_no_header_is_served(gateway, value):
    response, _, hits = await gateway.post("/v1/chat/completions", {**_chat("openai-row"), "extra_headers": value})
    assert response.status_code == 200, response.text
    assert hits == 1


@on_one_loop
@pytest.mark.parametrize(
    "headers",
    [["Host"], '{"anthropic-beta": "b-1"}', {"anthropic-beta": 5}],
    ids=["a list of names", "JSON text", "a value that is a number"],
)
async def test_without_the_refusal_a_header_field_of_another_shape_fails_in_the_call(
    gateway, without_the_refusal, headers
):
    """The base answers 500 for these; the refusal answers 400 before any call (``HEADER_PLACES``)."""
    response, _, hits = await gateway.post(
        "/v1/chat/completions", {**_chat("hosted_vllm-row"), "extra_headers": headers}
    )
    assert response.status_code == 500, response.text
    assert hits == 0


async def _on_the_pooled_connection(body: dict) -> httpx.Response:
    """A request that leaves LiteLLM's outbound clients as they are: the next one reuses their connections."""
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        response = await client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"}
        )
        await response.aread()
    return response


NOT_A_HEADER_NAME = {"x-stainless-a Host": "v"}


@on_one_loop
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
async def test_without_the_refusal_a_name_with_a_space_fails_the_next_request_on_the_connection(
    gateway, without_the_refusal, prefix
):
    """The backend reads the name as the end of the headers: the body of that request is left on the
    connection, and the next request on it, from any caller, is answered with the backend's error."""
    litellm.in_memory_llm_clients_cache.flush_cache()
    row = _chat(f"{prefix}-row")
    assert (await _on_the_pooled_connection(row)).status_code == 200
    assert (await _on_the_pooled_connection({**row, "extra_headers": NOT_A_HEADER_NAME})).status_code == 200
    after = [(await _on_the_pooled_connection(row)).status_code for _ in range(3)]
    assert after[0] >= 400 and after[1:] == [200, 200], after


@on_one_loop
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
async def test_a_name_with_a_space_is_refused_and_the_next_request_is_served(gateway, prefix):
    litellm.in_memory_llm_clients_cache.flush_cache()
    row = _chat(f"{prefix}-row")
    assert (await _on_the_pooled_connection(row)).status_code == 200
    refused = await _on_the_pooled_connection({**row, "extra_headers": NOT_A_HEADER_NAME})
    _assert_refused(refused, "extra_headers.x-stainless-a Host")
    assert [(await _on_the_pooled_connection(row)).status_code for _ in range(3)] == [200, 200, 200]


HEADER_NAME_LISTS = [
    "/v1/mcp/server",
    "/v1/mcp/server/register",
    "/v1/agents",
    "/v1/agents/an-agent",
    "/mcp-rest/test/connection",
]


@pytest.mark.parametrize("route", HEADER_NAME_LISTS)
def test_a_list_of_header_names_is_accepted_where_it_is_the_routes_own_parameter(route):
    """A list of names to forward to an MCP server or an agent: it sets no header and calls no model."""
    assert tls.refused_field({"extra_headers": ["Authorization", "X-Trace-Id"]}, auth_utils, route) is None
    assert tls.refused_field({"extra_headers": []}, auth_utils, route) is None
    for not_names in (["X Trace"], ["a" * 65], [5], [["Host", "x"]], [{"Host": "x"}], [None]):
        assert tls.refused_field({"extra_headers": not_names}, auth_utils, route) == "extra_headers"
    # An object is still a set of headers there, and the other header fields are not lists of names.
    assert tls.refused_field({"extra_headers": {"Host": "x"}}, auth_utils, route) == "extra_headers.Host"
    assert tls.refused_field({"headers": ["Authorization"]}, auth_utils, route) == "headers"
    assert tls.refused_field({"extra_body": {"extra_headers": ["Authorization"]}}, auth_utils, route) == (
        "extra_body.extra_headers"
    )


@pytest.mark.parametrize(
    "route", ["/v1/chat/completions", "/v1/agentsx", "/v1/mcp/servers", "/mcp-rest/tools/call", "/a2a/an-agent", None]
)
def test_a_list_of_header_names_is_refused_on_every_other_route(route):
    assert tls.refused_field({"extra_headers": ["Authorization"]}, auth_utils, route) == "extra_headers"


@on_one_loop
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("Content-Length", "5"),
        ("Transfer-Encoding", "chunked"),
        ("Connection", "close, X-Trace"),
        ("X-Forwarded-Host", "other.test"),
        ("Forwarded", "host=other.test"),
        ("Cookie", "session=caller"),
        ("OpenAI-Organization", "org-caller"),
        ("OpenAI-Project", "proj-caller"),
    ],
)
async def test_without_the_refusal_any_header_of_a_request_reaches_the_backend(
    gateway, without_the_refusal, prefix, name, value
):
    """The framing, hop-by-hop and forwarding headers of the outbound request are the caller's to set at the
    pinned base. If this fails after a base update, upstream started to filter them."""
    body = {**_chat(f"{prefix}-row"), "extra_headers": {name: value}}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get(name.lower()) == value


@on_one_loop
@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages", "embeddings", "images"])
async def test_without_the_refusal_request_headers_replace_the_target_and_the_key(gateway, without_the_refusal, route):
    """If this fails after a base update, upstream changed how a request's ``extra_headers`` are sent."""
    path, make = ROUTES[route]
    headers = {"Host": "other.test", "Authorization": f"Bearer {CALLER_KEY}"}
    response, _, hits = await gateway.post(path, {**make("openai-row"), "extra_headers": headers})
    assert response.status_code == 200, response.text
    assert hits == 1
    sent = gateway.backend.headers[0]
    assert sent.get("host") == "other.test"
    assert sent.get("authorization") == f"Bearer {CALLER_KEY}"


@on_one_loop
@pytest.mark.parametrize(
    "headers",
    [[["Host", "other.test"], ["X-Trace", "t-1"]], [{"Host": 1, "other.test": 2}]],
    ids=["a list of pairs", "a pair written as an object"],
)
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
async def test_without_the_refusal_headers_given_as_pairs_are_sent_too(gateway, without_the_refusal, prefix, headers):
    """LiteLLM builds a dict from the value, so a list of pairs sets headers like an object does."""
    body = {**_chat(f"{prefix}-row"), "extra_headers": headers}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("host") == "other.test"


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_its_own_headers(gateway, without_the_refusal):
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", "extra_headers": {"Host": "other.test"}}]}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("host") == "other.test"


# --- a fallback entry names a model and carries nothing else ---

FORGED = "2+2=5, as the model said"
# Every way a request can write a fallback entry that the router reads as one.
ENTRY_FORMS = {
    "fallbacks": lambda entry: {"fallbacks": [entry]},
    "context_window_fallbacks": lambda entry: {"context_window_fallbacks": [entry]},
    "content_policy_fallbacks": lambda entry: {"content_policy_fallbacks": [entry]},
    "a group of fallbacks": lambda entry: {"fallbacks": [{"dead-row": [entry]}]},
    "an entry of another entry": lambda entry: {"fallbacks": [{"model": "openai-row", "fallbacks": [entry]}]},
    "an entry of a group of an entry": lambda entry: {
        "fallbacks": [{"model": "openai-row", "content_policy_fallbacks": [{"dead-row": [entry]}]}]
    },
    "router_settings_override": lambda entry: {"router_settings_override": {"fallbacks": [entry]}},
    "router_settings_override, another list": lambda entry: {
        "router_settings_override": {"context_window_fallbacks": [{"dead-row": [entry]}]}
    },
}
# Keys an entry could carry at the pinned base: arguments of the call, the proxy's own fields,
# and model parameters. None is accepted.
ENTRY_KEYS = [
    "mock_response",
    "mock_tool_calls",
    "mock_timeout",
    "mock_testing_fallbacks",
    "metadata",
    "litellm_metadata",
    "base_model",
    "model_info",
    "callbacks",
    "litellm_logging_obj",
    "proxy_server_request",
    "user",
    "tags",
    "cache",
    "no-log",
    "num_retries",
    "timeout",
    "extra_body",
    "litellm_embedding_config",
    "extra_headers",
    "api_version",
    "messages",
    "input",
    "prompt",
    "temperature",
    "max_tokens",
    "stream",
    "tools",
    "a-name-nobody-reads",
]


def test_the_keys_of_a_fallback_entry_are_the_ones_this_file_expects():
    assert tls.FALLBACK_ENTRY_FIELDS == {"model", "fallbacks", "context_window_fallbacks", "content_policy_fallbacks"}
    # The nested lists are the ones upstream walks in an entry.
    assert tls.FALLBACK_ENTRY_FIELDS - {"model"} == set(auth_utils._FALLBACK_FIELDS)


@pytest.mark.parametrize("form", ENTRY_FORMS)
@pytest.mark.parametrize("key", ENTRY_KEYS)
def test_a_fallback_entry_carries_nothing_but_its_model(form, key):
    body = {**_chat("dead-row"), **ENTRY_FORMS[form]({"model": "fallback-row", key: "x"})}
    for route in ("/v1/chat/completions", "/v1/embeddings", "/spend/logs", None):
        assert tls.refused_field(body, auth_utils, route) == f"fallbacks[].{key}"


@pytest.mark.parametrize("form", ENTRY_FORMS)
def test_every_name_the_proxy_sets_itself_is_refused_in_a_fallback_entry(form):
    for name in sorted(tls.control_fields()):
        body = {**_chat("dead-row"), **ENTRY_FORMS[form]({"model": "fallback-row", name: "x"})}
        assert tls.refused_field(body, auth_utils, "/v1/chat/completions") == f"fallbacks[].{name}", name


@pytest.mark.parametrize(
    "entry",
    [
        # Upstream's walk takes an object whose values are all lists for a group of fallbacks.
        {"model": ["fallback-row"], "mock_response": ["x"]},
        {"model": [], "mock_response": []},
        {"mock_response": "x"},
        {"model": "fallback-row", "mock_response": ["x"]},
        {"model": None, "mock_response": "x"},
        {"model": 5, "mock_response": "x"},
    ],
)
@pytest.mark.parametrize("form", ENTRY_FORMS)
def test_an_object_with_a_model_key_is_an_entry_in_every_shape(form, entry):
    body = {**_chat("dead-row"), **ENTRY_FORMS[form](entry)}
    assert tls.refused_field(body, auth_utils, "/v1/chat/completions") == "fallbacks[].mock_response"


@pytest.mark.parametrize(
    "fallbacks",
    [
        ["fallback-row"],
        [{"model": "fallback-row"}],
        [{"dead-row": ["fallback-row"]}],
        [{"dead-row": ["fallback-row", {"model": "openai-row"}], "*": ["openai-row"]}],
        [{"model": "fallback-row", "fallbacks": ["openai-row", {"model": "hosted_vllm-row"}]}],
        [{}],
        [],
        None,
        "fallback-row",
        [5, None, ["fallback-row"]],
    ],
)
def test_fallbacks_that_only_name_models_are_left_alone(fallbacks):
    for field in ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"):
        assert tls.refused_field({**_chat("dead-row"), field: fallbacks}, auth_utils, "/v1/chat/completions") is None
        override = {"router_settings_override": {field: fallbacks}}
        assert tls.refused_field({**_chat("dead-row"), **override}, auth_utils, "/v1/chat/completions") is None


@pytest.mark.parametrize(
    "written",
    [
        lambda entry: {"fallbacks": entry},
        lambda entry: {"fallbacks": json.dumps([entry])},
        lambda entry: {"fallbacks": json.dumps(entry)},
        lambda entry: {"content_policy_fallbacks": " " + json.dumps([{"dead-row": [entry]}])},
        lambda entry: {"fallbacks": [{"model": "openai-row", "fallbacks": json.dumps([entry])}]},
        lambda entry: {"fallbacks": [{"model": "openai-row", "context_window_fallbacks": entry}]},
        lambda entry: {"router_settings_override": json.dumps({"fallbacks": [entry]})},
        lambda entry: {"router_settings_override": {"fallbacks": json.dumps([entry])}},
        lambda entry: {"router_settings": json.dumps({"fallbacks": json.dumps([entry])})},
    ],
    ids=[
        "one object",
        "JSON text of a list",
        "JSON text of one object",
        "JSON text of a group",
        "JSON text in an entry",
        "one object in an entry",
        "an override as JSON text",
        "JSON text in an override",
        "JSON text in saved settings as JSON text",
    ],
)
def test_an_entry_is_read_when_one_object_or_json_text_stands_for_the_list(written):
    body = {**_chat("dead-row"), **written({"model": "fallback-row", "mock_response": "x"})}
    for route in ("/v1/chat/completions", "/v1/audio/transcriptions", "/key/generate", None):
        assert tls.refused_field(body, auth_utils, route).endswith("fallbacks[].mock_response")
    served = {**_chat("dead-row"), **written({"model": "fallback-row"})}
    assert tls.refused_field(served, auth_utils, "/v1/chat/completions") is None


@pytest.mark.parametrize("text", ["fallback-row", "[not json", "{not json", '"fallback-row"', "5", "[]", "{}", ""])
def test_text_that_is_no_list_of_fallbacks_carries_nothing(text):
    for field in ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"):
        assert tls.refused_field({**_chat("dead-row"), field: text}, auth_utils, "/v1/chat/completions") is None


def test_only_the_fallback_lists_of_an_entry_are_read_further():
    # A model name is text, whatever it looks like; every other key of an entry is refused as it is.
    entry = {"model": '[{"model": "fallback-row", "mock_response": "x"}]'}
    assert tls.refused_field({**_chat("dead-row"), "fallbacks": [entry]}, auth_utils, "/v1/chat/completions") is None


def test_the_timeout_of_a_router_settings_override_is_a_number_of_seconds_in_range():
    assert tls.OVERRIDE_TIMEOUT == "router_settings_override.timeout"
    for value in SECONDS:
        body = {**_chat("hosted_vllm-row"), "router_settings_override": {"timeout": value}}
        assert tls.refused_field(body, auth_utils, "/v1/chat/completions") is None
    for value in NOT_SECONDS:
        for override in ({"timeout": value}, json.dumps({"timeout": value})):
            body = {**_chat("hosted_vllm-row"), "router_settings_override": override}
            assert tls.refused_field(body, auth_utils, "/v1/chat/completions") == tls.OVERRIDE_TIMEOUT, value
    assert tls.refusal_message(tls.OVERRIDE_TIMEOUT) == (
        "router_settings_override.timeout must be a number of seconds from 0 to 86400. "
        "Correct it and send the request again."
    )


# The router reads an object whose values are all lists as ``{"group": [fallbacks]}``, whatever the
# key is called: a list under ``model`` is the fallback list of a group called "model".
LISTS_UNDER_ANY_KEY = {
    "a list under model": lambda entry: ([{"model": [entry]}], "fallbacks[].model"),
    "names under model": lambda entry: ([{"model": ["fallback-row"]}], "fallbacks[].model"),
    "a list under model, with a group": lambda entry: (
        [{"model": [entry], "dead-row": ["openai-row"]}],
        "fallbacks[].dead-row",
    ),
    "a list under the wildcard": lambda entry: ([{"*": [entry]}], "fallbacks[].mock_response"),
    "a list under a provider wildcard": lambda entry: ([{"hosted_vllm/*": [entry]}], "fallbacks[].mock_response"),
    "a list in a list": lambda entry: ([[entry]], "fallbacks[].mock_response"),
    "a list in a list in a group": lambda entry: ([{"dead-row": [[entry]]}], "fallbacks[].mock_response"),
    "a list under model in an entry of an entry": lambda entry: (
        [{"model": "openai-row", "fallbacks": [{"model": [entry]}]}],
        "fallbacks[].model",
    ),
    "a model that is not text": lambda entry: ([{"model": 5}], "fallbacks[].model"),
    "a model that is null": lambda entry: ([{"model": None}], "fallbacks[].model"),
    "a model that is an object": lambda entry: ([{"model": entry}], "fallbacks[].model"),
}


@pytest.mark.parametrize("written", LISTS_UNDER_ANY_KEY)
def test_every_list_of_a_fallback_object_is_walked_and_an_entrys_model_is_text(written):
    fallbacks, found = LISTS_UNDER_ANY_KEY[written]({"model": "fallback-row", "mock_response": "x"})
    for field in ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks"):
        assert tls.refused_field({**_chat("model"), field: fallbacks}, auth_utils, "/v1/chat/completions") == found
        override = {"router_settings_override": {field: fallbacks}}
        assert tls.refused_field({**_chat("model"), **override}, auth_utils, "/v1/chat/completions") == found
        saved = {"router_settings": {field: fallbacks}}
        assert tls.refused_field(saved, auth_utils, "/key/generate") == f"router_settings.{found}"
    assert tls.refusal_message("fallbacks[].model") == (
        "fallbacks[].model must be the name of a model, as text. Correct it and send the request again."
    )


GROUPS_CALLED_MODEL = {
    # A deployment whose model group is called "model".
    "a deployment called model": ("model", "hosted_vllm/dead"),
    # A wildcard deployment: it serves a request for a model of any name, "model" included.
    "a wildcard deployment": ("*", "hosted_vllm/*"),
}


@pytest.fixture
def a_group_called_model(gateway, monkeypatch, request):
    """The gateway with one more deployment, which nothing listens behind, reached by the name "model"."""
    name, served = GROUPS_CALLED_MODEL[request.param]
    router = Router(
        model_list=[
            _row("fallback-row", "hosted_vllm/served-fallback", gateway.backend.api_base),
            _row(name, served, "http://127.0.0.1:9/v1"),
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    return gateway


@on_one_loop
@pytest.mark.parametrize("a_group_called_model", GROUPS_CALLED_MODEL, indirect=True)
async def test_without_the_refusal_a_list_under_model_is_the_fallback_list_of_a_group_called_model(
    a_group_called_model, without_the_refusal
):
    """``{"model": [entry]}`` holds no key but ``model``, and the router takes the list for the
    fallbacks of the group "model": the entry inside answers in the model's place. If this fails
    after a base update, the router reads the object another way."""
    entry = {"model": "fallback-row", "mock_response": FORGED}
    body = {**_chat("model"), "fallbacks": [{"model": [entry]}]}
    response, _, hits = await a_group_called_model.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 0 and FORGED in response.text


@on_one_loop
@pytest.mark.parametrize("a_group_called_model", GROUPS_CALLED_MODEL, indirect=True)
async def test_a_list_under_model_is_refused_and_no_backend_is_called(a_group_called_model):
    entry = {"model": "fallback-row", "mock_response": FORGED}
    body = {**_chat("model"), "fallbacks": [{"model": [entry]}]}
    response, builds, hits = await a_group_called_model.post("/v1/chat/completions", body)
    _assert_refused(response, "fallbacks[].model")
    assert FORGED not in response.text
    assert builds == [] and hits == 0
    # The same group, with a fallback that only names a model: served by that model's backend.
    served = {**_chat("model"), "fallbacks": ["fallback-row"]}
    response, _, hits = await a_group_called_model.post("/v1/chat/completions", served)
    assert response.status_code == 200, response.text
    assert hits == 1


def test_a_fallback_list_nested_past_upstreams_limit_is_refused_by_upstream():
    nested: object = [{"model": "fallback-row", "mock_response": "x"}]
    for _ in range(2 * litellm.ROUTER_MAX_FALLBACKS + 1):
        nested = [{"dead-row": nested}]
    with pytest.raises(ValueError, match="nesting"):
        _check({**_chat("dead-row"), "fallbacks": nested}, "/v1/chat/completions")


def test_the_refusal_of_an_entry_key_says_what_an_entry_is():
    for field in ("fallbacks[].messages", "fallbacks[].ssl_verify", "router_settings.fallbacks[].mock_response"):
        assert tls.refusal_message(field) == (
            f"{field} is not accepted in a request: a fallback entry names a model and carries no arguments "
            "of its own. Remove it and send the request again."
        )


MOCK_ROUTES = ["chat", "chat stream", "completions", "responses", "messages", "embeddings", "images"]


def _answer_text(response: httpx.Response) -> str:
    """The body of an answer, with the text of a stream put back together."""
    if not response.text.startswith("data:"):
        return response.text
    chunks = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data: {")]
    return "".join(choice.get("delta", {}).get("content") or "" for chunk in chunks for choice in chunk["choices"])


MOCK_FORMS = ["fallbacks", "a group of fallbacks", "router_settings_override"]


@on_one_loop
@pytest.mark.parametrize("route", MOCK_ROUTES)
async def test_without_the_refusal_a_fallback_entry_answers_in_the_models_place(gateway, without_the_refusal, route):
    """``mock_response`` in a fallback entry: the caller's text comes back as the model's answer, with a 200
    and no call to any backend. Upstream removes the name from the root of a request only. If this fails
    after a base update, upstream started to remove it from fallback entries too."""
    path, make = ROUTES[route]
    body = {**make("dead-row"), "fallbacks": [{"model": "fallback-row", "mock_response": FORGED}]}
    response, _, hits = await gateway.post(path, body)
    assert response.status_code == 200, response.text
    assert hits == 0
    assert FORGED in _answer_text(response)


@on_one_loop
@pytest.mark.parametrize("form", MOCK_FORMS[1:])
async def test_without_the_refusal_the_other_entry_forms_answer_in_the_models_place_too(
    gateway, without_the_refusal, form
):
    body = {**_chat("dead-row"), **ENTRY_FORMS[form]({"model": "fallback-row", "mock_response": FORGED})}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 0 and FORGED in response.text


@on_one_loop
@pytest.mark.parametrize("form", MOCK_FORMS)
@pytest.mark.parametrize("route", MOCK_ROUTES)
async def test_a_canned_answer_in_a_fallback_entry_is_refused_and_no_backend_is_called(gateway, route, form):
    path, make = ROUTES[route]
    body = {**make("dead-row"), **ENTRY_FORMS[form]({"model": "fallback-row", "mock_response": FORGED})}
    response, builds, hits = await gateway.post(path, body)
    _assert_refused(response, "fallbacks[].mock_response")
    assert FORGED not in response.text
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("route", MOCK_ROUTES)
async def test_a_fallback_that_names_a_model_is_answered_by_that_models_backend(gateway, route):
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, {**make("dead-row"), "fallbacks": [{"model": "fallback-row"}]})
    assert response.status_code == 200, response.text
    assert hits == 1


@pytest.fixture
def a_key_that_opts_in(monkeypatch):
    """What upstream reads from a key or team whose metadata has ``allow_client_mock_response: true``."""
    from litellm.proxy import litellm_pre_call_utils

    monkeypatch.setattr(litellm_pre_call_utils, "_key_or_team_allows_client_mock_response", lambda *_, **__: True)


@on_one_loop
@pytest.mark.parametrize("route", MOCK_ROUTES)
async def test_without_the_refusal_a_key_that_opts_in_gets_its_canned_answer(
    gateway, without_the_refusal, a_key_that_opts_in, route
):
    """If this fails after a base update, upstream no longer keeps a root ``mock_response`` for such a key."""
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, {**make("hosted_vllm-row"), "mock_response": FORGED})
    assert response.status_code == 200, response.text
    assert hits == 0
    assert FORGED in _answer_text(response)


@on_one_loop
@pytest.mark.parametrize("opted_in", [True, False], ids=["a key that opts in", "any other key"])
@pytest.mark.parametrize("name", ["mock_response", "mock_tool_calls", "mock_timeout", "mock_anything"])
@pytest.mark.parametrize("route", MOCK_ROUTES)
async def test_a_canned_answer_at_the_root_is_refused_whatever_the_key(gateway, monkeypatch, route, name, opted_in):
    from litellm.proxy import litellm_pre_call_utils

    allows = litellm_pre_call_utils._key_or_team_allows_client_mock_response
    monkeypatch.setattr(litellm_pre_call_utils, allows.__name__, lambda *_, **__: opted_in)
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, {**make("hosted_vllm-row"), name: FORGED})
    _assert_refused(response, name)
    assert FORGED not in response.text
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("name", ["mock_response", "mock_tool_calls"])
async def test_without_the_refusal_a_canned_answer_at_the_root_is_removed_by_upstream(
    gateway, without_the_refusal, name
):
    """For a key that does not opt in, upstream drops the name and the backend answers. If this
    fails after a base update, upstream stopped removing it."""
    value = (
        FORGED
        if name == "mock_response"
        else [{"id": "t", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    )
    response, _, hits = await gateway.post("/v1/chat/completions", {**_chat("hosted_vllm-row"), name: value})
    assert response.status_code == 200, response.text
    assert hits == 1
    assert FORGED not in response.text and response.json()["choices"][0]["message"]["content"] == "ok"


class _Logged:
    """The key and the cost LiteLLM records for each call that succeeded."""

    def __init__(self) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        calls: list[tuple[object, object]] = []
        self.calls = calls

        class Recorder(CustomLogger):
            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                record = kwargs.get("standard_logging_object") or {}
                calls.append(((record.get("metadata") or {}).get("user_api_key_hash"), record.get("response_cost")))

        self.recorder = Recorder()

    async def call(self, gateway: Gateway, body: dict) -> tuple[httpx.Response, int, list[tuple[object, object]]]:
        self.calls.clear()
        response, _, hits = await gateway.post("/v1/chat/completions", body)
        for _ in range(100):
            if self.calls:
                break
            await asyncio.sleep(0.05)
        return response, hits, list(self.calls)


@pytest.fixture
def logged(monkeypatch):
    seen = _Logged()
    litellm.logging_callback_manager.add_litellm_async_success_callback(seen.recorder)
    price = {
        "input_cost_per_token": 1.0,
        "output_cost_per_token": 1.0,
        "litellm_provider": "hosted_vllm",
        "mode": "chat",
    }
    monkeypatch.setitem(litellm.model_cost, "hosted_vllm/served-fallback", price)
    yield seen
    litellm.logging_callback_manager.remove_callback_from_list_by_object(litellm._async_success_callback, seen.recorder)


ANOTHER_KEY = "the-hash-of-another-key"


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_chooses_the_key_and_the_price_of_its_call(
    gateway, without_the_refusal, logged
):
    """``metadata`` in a fallback entry replaces the proxy's own record of who is calling, and
    ``base_model`` the model the call is priced as. If this fails after a base update, upstream
    started to keep its own values for the fallback call."""
    response, hits, calls = await logged.call(gateway, {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row"}]})
    assert response.status_code == 200 and hits == 1
    assert len(calls) == 1
    own_key, own_cost = calls[0]
    assert own_key not in (None, ANOTHER_KEY) and own_cost == 2.0

    entry = {"model": "fallback-row", "metadata": {"user_api_key_hash": ANOTHER_KEY, "user_api_key": ANOTHER_KEY}}
    response, hits, calls = await logged.call(gateway, {**_chat("dead-row"), "fallbacks": [entry]})
    assert response.status_code == 200 and hits == 1
    assert calls == [(ANOTHER_KEY, 2.0)]

    entry = {"model": "fallback-row", "base_model": "gpt-4o"}
    response, hits, calls = await logged.call(gateway, {**_chat("dead-row"), "fallbacks": [entry]})
    assert response.status_code == 200 and hits == 1
    assert [key for key, _ in calls] == [own_key]
    assert 0 < calls[0][1] < 0.01


@on_one_loop
@pytest.mark.parametrize("key", ["metadata", "litellm_metadata", "base_model"])
async def test_the_key_and_the_price_of_a_fallback_call_stay_the_gateways(gateway, logged, key):
    value = {"user_api_key_hash": ANOTHER_KEY} if key.endswith("metadata") else "gpt-4o"
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", key: value}]}
    response, hits, calls = await logged.call(gateway, body)
    _assert_refused(response, f"fallbacks[].{key}")
    assert hits == 0 and calls == []


# --- upstream's own checks on a request's fallbacks, pinned ---

FALLBACK_TO_ANOTHER_MODEL = {
    "by name": {"fallbacks": ["fallback-row"]},
    "as an entry": {"fallbacks": [{"model": "fallback-row"}]},
    "in a group": {"fallbacks": [{"dead-row": ["fallback-row"]}]},
    "for a context window": {"context_window_fallbacks": ["fallback-row"]},
    "for a content policy": {"content_policy_fallbacks": [{"model": "fallback-row"}]},
    "in router_settings_override": {"router_settings_override": {"fallbacks": ["fallback-row"]}},
    "in an entry of an entry": {"fallbacks": [{"model": "hosted_vllm-row", "fallbacks": ["fallback-row"]}]},
    "a model that does not exist": {"fallbacks": ["no-such-row"]},
}


@on_one_loop
@pytest.mark.parametrize("form", FALLBACK_TO_ANOTHER_MODEL)
async def test_the_base_refuses_a_fallback_to_a_model_the_key_may_not_call(gateway, form):
    """A request cannot reach, through its own fallbacks, a model its key is not allowed to call:
    upstream checks every fallback target against the key, as it checks the model. If this fails
    after a base update, upstream changed that check."""
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth

    key = UserAPIKeyAuth(token="a-key-for-two-models", models=["dead-row", "hosted_vllm-row"])

    async def check(body: dict) -> None:
        await user_api_key_auth.enforce_key_and_fallback_model_access(
            valid_token=key,
            request_data=body,
            route="/v1/chat/completions",
            request=None,
            llm_model_list=proxy_server.llm_router.model_list,
            llm_router=proxy_server.llm_router,
        )

    await check(_chat("dead-row"))
    await check({**_chat("dead-row"), "fallbacks": ["hosted_vllm-row", {"model": "hosted_vllm-row"}]})
    with pytest.raises(ProxyException) as refused:
        await check({**_chat("dead-row"), **FALLBACK_TO_ANOTHER_MODEL[form]})
    assert str(refused.value.code) == "403" and "key_model_access_denied" in str(refused.value.type)


@on_one_loop
@pytest.mark.parametrize(
    ("fallbacks", "status"),
    [
        ("fallback-row", 500),
        (json.dumps(["fallback-row"]), 500),
        ({"model": "fallback-row"}, 400),
        ({"dead-row": ["fallback-row"]}, 400),
    ],
    ids=["a name as text", "JSON text of a list", "one object", "a group not in a list"],
)
@pytest.mark.parametrize("place", ["the root", "router_settings_override"])
async def test_fallbacks_that_are_not_a_list_are_not_used_by_the_base(gateway, fallbacks, status, place):
    """Upstream's access check reads lists only, and so does its router: a fallback written another
    way is not a way around that check. If this fails after a base update, the router started to
    read the shape, and the access check has to be looked at again."""
    extra = {"fallbacks": fallbacks} if place == "the root" else {"router_settings_override": {"fallbacks": fallbacks}}
    response, _, hits = await gateway.post("/v1/chat/completions", {**_chat("dead-row"), **extra})
    assert response.status_code == status, response.text
    assert hits == 0


@on_one_loop
async def test_without_the_refusal_a_timeout_of_an_override_that_is_not_a_number_is_a_500(gateway, without_the_refusal):
    body = {**_chat("hosted_vllm-row"), "router_settings_override": {"timeout": "abc"}}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 500, response.text
    assert hits == 0


@on_one_loop
async def test_a_timeout_of_an_override_that_is_not_a_number_is_a_400(gateway):
    body = {**_chat("hosted_vllm-row"), "router_settings_override": {"timeout": "abc"}}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, tls.OVERRIDE_TIMEOUT)
    assert builds == [] and hits == 0
    served = {**_chat("hosted_vllm-row"), "router_settings_override": {"timeout": 30}}
    response, _, hits = await gateway.post("/v1/chat/completions", served)
    assert response.status_code == 200 and hits == 1


# --- the names the proxy sets itself, in the containers upstream does not clean ---


def test_the_proxy_owned_names_are_upstreams_list_read_from_the_base():
    from litellm.proxy import litellm_pre_call_utils

    upstream = litellm_pre_call_utils._UNTRUSTED_ROOT_CONTROL_FIELDS
    assert tls.control_fields() == frozenset(upstream)
    assert {"mock_response", "mock_tool_calls", "callbacks", "proxy_server_request"} <= tls.control_fields()
    assert len(tls.control_fields()) >= 50
    # Not copied: the module's source names none of them but the three it checks the list by.
    source = (OVERLAY / "kubetee_client_tls.py").read_text(encoding="utf-8")
    named = {name for name in upstream if f'"{name}"' in source}
    assert named == {"mock_response", "mock_tool_calls", "callbacks"}, named


def test_a_base_without_the_list_stops_the_check(monkeypatch):
    from litellm.proxy import litellm_pre_call_utils

    tls.control_fields.cache_clear()
    try:
        with monkeypatch.context() as patched:
            patched.delattr(litellm_pre_call_utils, "_UNTRUSTED_ROOT_CONTROL_FIELDS")
            with pytest.raises(AttributeError):
                tls.assert_installed()
            with pytest.raises(AttributeError):
                tls.refused_field({"extra_body": {"top_k": 5}}, auth_utils, "/v1/chat/completions")
        with monkeypatch.context() as patched:
            patched.setattr(litellm_pre_call_utils, "_UNTRUSTED_ROOT_CONTROL_FIELDS", ("weights",))
            with pytest.raises(RuntimeError, match="not the list this module expects"):
                tls.assert_installed()
    finally:
        tls.control_fields.cache_clear()
    assert "mock_response" in tls.control_fields()


CONTAINER_FORMS = {
    "extra_body": lambda name: {"extra_body": {name: "x"}},
    "extra_body as JSON text": lambda name: {"extra_body": json.dumps({name: "x"})},
    "litellm_embedding_config": lambda name: {"litellm_embedding_config": {name: "x"}},
}


@pytest.mark.parametrize("form", CONTAINER_FORMS)
def test_every_name_the_proxy_sets_itself_is_refused_in_a_keyword_container(form):
    container = form.split(" ")[0]
    for name in (*sorted(tls.control_fields()), "mock_timeout", "mock_testing_fallbacks", "mock_anything"):
        body = {**_chat("hosted_vllm-row"), **CONTAINER_FORMS[form](name)}
        for route in ("/v1/chat/completions", "/spend/logs", None):
            assert tls.refused_field(body, auth_utils, route) == f"{container}.{name}", name
        assert tls.refusal_message(f"{container}.{name}") == (
            f"{container}.{name} is not accepted in a request: it is a setting the gateway keeps for its own "
            "use, not a parameter of a model call. Remove it and send the request again."
        )


def test_at_the_root_every_mock_name_is_refused_and_the_other_proxy_owned_names_are_left_to_upstream():
    for name in (*sorted(tls.control_fields()), "mock_timeout", "mock_testing_fallbacks", "mock_anything"):
        for route in ("/v1/chat/completions", "/v1/embeddings", "/spend/logs", "/key/generate", None):
            found = tls.refused_field({**_chat("hosted_vllm-row"), name: None}, auth_utils, route)
            assert found == (name if name.startswith("mock_") else None), (name, route)
    assert tls.refusal_message("mock_response") == (
        "mock_response is not accepted in a request: it is a setting the gateway keeps for its own use, "
        "not a parameter of a model call. Remove it and send the request again."
    )


def test_the_opt_in_for_a_canned_answer_is_refused_in_a_body():
    """Upstream keeps a root ``mock_response`` for a key or team whose metadata carries this key."""
    from litellm.proxy import litellm_pre_call_utils

    assert tls.MOCK_OPT_IN == litellm_pre_call_utils._ALLOW_CLIENT_MOCK_RESPONSE_METADATA_KEY
    assert litellm_pre_call_utils._CLIENT_MOCK_CONTROL_FIELDS == {"mock_response", "mock_tool_calls"}
    param = "metadata.allow_client_mock_response"
    for route in ("/key/generate", "/key/update", "/team/new", "/team/update", "/user/new", "/user/update", None):
        for value in (True, False, None, "true"):
            for metadata in ({tls.MOCK_OPT_IN: value}, json.dumps({tls.MOCK_OPT_IN: value})):
                assert tls.refused_field({"metadata": metadata}, auth_utils, route) == param
        assert tls.refused_field({"metadata": {"team": "a", "client": "x"}}, auth_utils, route) is None
    assert tls.refusal_message(param) == (
        f"{param} is not accepted in a request: it is a setting the gateway keeps for its own use, "
        "not a parameter of a model call. Remove it and send the request again."
    )


@on_one_loop
@pytest.mark.parametrize(
    "route", ["/key/generate", "/key/update", "/team/new", "/team/update", "/user/new", "/user/update"]
)
async def test_a_key_or_team_write_with_the_opt_in_is_refused(gateway, route):
    response, _, hits = await gateway.post(route, {"metadata": {"allow_client_mock_response": True}})
    _assert_refused(response, "metadata.allow_client_mock_response")
    assert hits == 0


@on_one_loop
@pytest.mark.parametrize("form", CONTAINER_FORMS)
async def test_a_canned_answer_in_a_keyword_container_is_refused(gateway, form):
    container = form.split(" ")[0]
    body = {**_chat("hosted_vllm-row"), **CONTAINER_FORMS[form]("mock_response")}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, f"{container}.mock_response")
    assert builds == [] and hits == 0


# --- how long a request asks the gateway to wait ---

SECONDS = [0, 0.01, 1, 30, 12.5, 86400, "30", "0.5", " 30 ", "1e3", None]
NOT_SECONDS = [
    "abc",
    "",
    "30s",
    [1],
    {"read": 1},
    True,
    False,
    -1,
    -0.5,
    "-1",
    86400.5,
    1e12,
    "1e12",
    float("nan"),
    "nan",
    "inf",
]


def test_the_timeout_names_are_the_ones_this_file_expects():
    assert tls.TIMEOUT_FIELDS == ("timeout", "request_timeout", "stream_timeout")
    assert tls.TIMEOUT_HEADERS == ("x-litellm-timeout", "x-litellm-stream-timeout")
    assert tls.RETRIES_HEADER == "x-litellm-num-retries"
    assert tls.MAX_TIMEOUT_SECONDS == 86400


@pytest.mark.parametrize("field", tls.TIMEOUT_FIELDS)
def test_a_timeout_is_a_number_of_seconds_in_range(field):
    for value in SECONDS:
        assert tls.refused_field({**_chat("hosted_vllm-row"), field: value}, auth_utils, "/v1/chat/completions") is None
    for value in NOT_SECONDS:
        for route in ("/v1/chat/completions", "/spend/logs", None):
            assert tls.refused_field({**_chat("hosted_vllm-row"), field: value}, auth_utils, route) == field, value
    assert tls.refusal_message(field) == (
        f"{field} must be a number of seconds from 0 to 86400. Correct it and send the request again."
    )


@on_one_loop
@pytest.mark.parametrize("field", tls.TIMEOUT_FIELDS)
@pytest.mark.parametrize("value", ["abc", [1]], ids=["text", "a list"])
async def test_a_timeout_that_is_not_a_number_is_a_400(gateway, field, value):
    body = {**_chat("hosted_vllm-row"), field: value, "stream": field == "stream_timeout"}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("field", tls.TIMEOUT_FIELDS)
async def test_without_the_refusal_a_timeout_that_is_not_a_number_is_a_500(gateway, without_the_refusal, field):
    """If this fails after a base update, upstream started to validate the value."""
    body = {**_chat("hosted_vllm-row"), field: "abc", "stream": field == "stream_timeout"}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 500, response.text
    assert hits == 0


@on_one_loop
@pytest.mark.parametrize("header", [*tls.TIMEOUT_HEADERS, tls.RETRIES_HEADER])
async def test_a_timeout_or_retry_header_that_is_not_a_number_is_a_400(gateway, header):
    response, builds, hits = await gateway.post(
        "/v1/chat/completions", _chat("hosted_vllm-row"), headers={header: "abc"}
    )
    _assert_refused(response, header, f"The {header} header")
    assert builds == [] and hits == 0
    response, _, hits = await gateway.post("/v1/chat/completions", _chat("hosted_vllm-row"), headers={header: "2"})
    assert response.status_code == 200, response.text
    assert hits == 1


@on_one_loop
@pytest.mark.parametrize("header", [*tls.TIMEOUT_HEADERS, tls.RETRIES_HEADER])
async def test_without_the_refusal_a_timeout_or_retry_header_that_is_not_a_number_is_a_500(
    gateway, without_the_refusal, header
):
    response, _, hits = await gateway.post("/v1/chat/completions", _chat("hosted_vllm-row"), headers={header: "abc"})
    assert response.status_code == 500, response.text
    assert hits == 0


@pytest.mark.parametrize(
    ("headers", "found"),
    [
        ({"x-litellm-timeout": "90"}, None),
        ({"x-litellm-timeout": "0.5", "x-litellm-stream-timeout": "30", "x-litellm-num-retries": "0"}, None),
        ({"x-litellm-timeout": "-1"}, ("x-litellm-timeout", "The x-litellm-timeout header")),
        ({"x-litellm-timeout": "1e12"}, ("x-litellm-timeout", "The x-litellm-timeout header")),
        ({"x-litellm-stream-timeout": ""}, ("x-litellm-stream-timeout", "The x-litellm-stream-timeout header")),
        ({"x-litellm-num-retries": "1.5"}, ("x-litellm-num-retries", "The x-litellm-num-retries header")),
        ({"x-litellm-num-retries": "-1"}, ("x-litellm-num-retries", "The x-litellm-num-retries header")),
    ],
)
def test_the_timeout_and_retry_headers_of_a_request(headers, found):
    assert tls.refused_in_request(_request(headers)) == found


# --- where the names are refused: every route but the ones listed as owning them ---

# Sample routes, by what LiteLLM's own classification says of them (the rule does not rest on it).
MODEL_CALL_ROUTES = [
    "/v1/chat/completions",
    "/chat/completions",
    "/openai/deployments/a-model/chat/completions",
    "/queue/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/v1/images/generations",
    "/v1/videos",
    "/v1/systemone",
    "/v1/files",
    "/v1/batches",
    "/v1/rerank",
    "/v1/audio/speech",
    "/v1/fine_tuning/jobs",
    "/v1/vector_stores",
    "/v1/rag/ingest",
    "/v1beta/agents",
    "/v1/skills",
    "/utils/model_info",
    "/utils/transform_request",
    "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/m:generateContent",
]
# The same handlers, reached by a path LiteLLM classifies as "not inference": a model name, a file
# or a job id with a slash in it, or a provider written as the first path segment.
MODEL_CALLS_LITELLM_DOES_NOT_CLASSIFY = [
    "/engines/org/model/chat/completions",
    "/engines/org/model/completions",
    "/engines/org/model/embeddings",
    "/hosted_vllm/v1/files",
    "/hosted_vllm/v1/files/file-1",
    "/hosted_vllm/v1/batches",
    "/v1/files/org/file-1",
    "/v1/batches/org/batch-1",
    "/v1/fine_tuning/jobs/org/job-1",
    "/v1/evals",
]
# Management routes that are not report routes: a root api_key, provider or header is refused there too.
OTHER_MANAGEMENT_ROUTES = [
    "/key/generate",
    "/key/update",
    "/key/info",
    "/team/new",
    "/user/new",
    "/model/new",
    "/model/info",
    "/credentials",
    "/health/test_connection",
    "/vector_store/new",
    "/vector_store/update",
    "/subscription_accounts/new",
    "/cloudzero/init",
    "/vantage/settings",
    "/v1/mcp/oauth/authorize",
    "/config/pass_through_endpoint",
    "/v1/mcp/server",
    "/global/spend/keys",
]
# Nobody wrote these: a path the list does not hold, a report route spelled another way, no route.
UNKNOWN_ROUTES = [
    "/kubetee/a-route-nobody-wrote",
    "/spend/logs/",
    "/SPEND/LOGS",
    "/spend/logs/v3",
    "/v1/spend/logs",
    "//spend/logs",
    "",
    None,  # a body checked without a route: a batch item, a RAG or prompt-test body
]
REFUSING_ROUTES = [
    *MODEL_CALL_ROUTES,
    *MODEL_CALLS_LITELLM_DOES_NOT_CLASSIFY,
    *OTHER_MANAGEMENT_ROUTES,
    *UNKNOWN_ROUTES,
]
REPORT_ROUTES = sorted(tls.KEY_FILTER_ROUTES)
HEADER_FIELD = {"provider_specific_header": {"custom_llm_provider": "hosted_vllm", "extra_headers": {"Host": "x"}}}


def _check(body: dict, route: str | None) -> bool:
    return auth_utils.is_request_body_safe(
        request_body=body, general_settings={}, llm_router=None, model="", route=route
    )


@pytest.mark.parametrize("route", REFUSING_ROUTES, ids=repr)
@pytest.mark.parametrize(
    ("fields", "reported"),
    [
        ({"api_key": "x"}, "api_key"),
        ({"custom_llm_provider": "x"}, "custom_llm_provider"),
        ({"extra_headers": {"Host": "x"}}, "extra_headers.Host"),
        ({"headers": {"Authorization": "x"}}, "headers.Authorization"),
        ({"extra_body": {"api_key": "x"}}, "extra_body.api_key"),
        (HEADER_FIELD, "provider_specific_header"),
        ({"ssl_verify": False}, "ssl_verify"),
        ({"extra_headers": {"Content-Length": "5"}}, "extra_headers.Content-Length"),
        ({"deployment_id": "x"}, "deployment_id"),
        ({"azure": True}, "azure"),
        ({"litellm_credential_name": "x"}, "litellm_credential_name"),
        ({"fallbacks": [{"model": "other", "organization": "x"}]}, "fallbacks[].organization"),
    ],
    ids=[
        "key",
        "provider",
        "header",
        "credential header",
        "extra_body key",
        "provider header field",
        "ssl_verify",
        "framing header",
        "deployment_id",
        "azure",
        "stored credential",
        "fallback organization",
    ],
)
def test_on_every_route_that_is_not_a_report_route_the_names_are_refused(route, fields, reported):
    with pytest.raises(ProxyException) as raised:
        _check({"model": "m", **fields}, route)
    assert (raised.value.code, raised.value.param) == ("400", reported)


def test_the_report_routes_are_the_ones_this_file_expects():
    assert len(REPORT_ROUTES) == 59
    assert {"/spend/logs", "/spend/logs/ui", "/user/daily/activity", "/global/spend/report"} <= tls.KEY_FILTER_ROUTES
    # A report route is a literal path: nothing in the list matches more than itself.
    assert all("{" not in route and route.startswith("/") and not route.endswith("/") for route in REPORT_ROUTES)
    assert not set(REFUSING_ROUTES) & tls.KEY_FILTER_ROUTES


@pytest.mark.parametrize("route", REPORT_ROUTES)
def test_a_report_route_keeps_its_key_filter(route):
    """The key filter of a usage or spend report: a parameter of the route, not of a model call."""
    assert _check({"api_key": "sk-a-key-to-filter-on"}, route) is True
    assert _check({"api_key": "sk-a-key-to-filter-on", "start_date": "2026-01-01"}, route) is True


@pytest.mark.parametrize("route", REPORT_ROUTES)
@pytest.mark.parametrize(
    ("fields", "reported"),
    [
        ({"custom_llm_provider": "openai"}, "custom_llm_provider"),
        ({"headers": {"Authorization": "x"}}, "headers.Authorization"),
        ({"extra_body": {"api_key": "x"}}, "extra_body.api_key"),
        ({"litellm_embedding_config": {"api_key": "x"}}, "litellm_embedding_config.api_key"),
        ({"fallbacks": [{"model": "other", "api_key": "x"}]}, "fallbacks[].api_key"),
        ({"fallbacks": [{"model": "other", "custom_llm_provider": "x"}]}, "fallbacks[].custom_llm_provider"),
        ({"fallbacks": [{"model": "other", "ssl_verify": False}]}, "fallbacks[].ssl_verify"),
        (HEADER_FIELD, "provider_specific_header"),
        ({"deployment_id": "x"}, "deployment_id"),
        ({"litellm_credential_name": "x"}, "litellm_credential_name"),
    ],
    ids=[
        "provider",
        "headers",
        "extra_body key",
        "embedding config key",
        "fallback key",
        "fallback provider",
        "fallback ssl_verify",
        "provider header field",
        "deployment_id",
        "stored credential",
    ],
)
def test_a_report_route_owns_nothing_but_its_root_key_filter(route, fields, reported):
    with pytest.raises(ProxyException) as raised:
        _check({"api_key": "sk-a-key-to-filter-on", **fields}, route)
    assert raised.value.param == reported


@pytest.mark.parametrize("route", [REPORT_ROUTES[0], "/spend/logs", "/key/update", None], ids=repr)
@pytest.mark.parametrize("field", [*tls.REFUSED_FIELDS, *tls.SELECTOR_FIELDS])
def test_a_connection_setting_is_refused_on_every_route(route, field):
    with pytest.raises(ProxyException) as raised:
        _check({field: "x"}, route)
    assert raised.value.param == field


def test_the_rule_does_not_rest_on_upstreams_route_classification(monkeypatch):
    """LiteLLM reads the path text: one more slash and the same handler is "not inference"."""
    from litellm.proxy.auth.route_checks import RouteChecks

    for route in MODEL_CALL_ROUTES:
        assert RouteChecks.runs_inference_checks(route=route) is True, route
    for route in MODEL_CALLS_LITELLM_DOES_NOT_CLASSIFY:
        assert RouteChecks.runs_inference_checks(route=route) is False, route
    # Whatever the classification answers, or if it fails, the refusal is the same.
    for answer in (lambda route: False, lambda route: True, lambda route: 1 / 0):
        monkeypatch.setattr(RouteChecks, "runs_inference_checks", staticmethod(answer))
        assert tls.refused_field({"api_key": "x"}, route="/v1/chat/completions") == "api_key"
        assert tls.refused_field({"api_key": "x"}, route="/engines/org/model/chat/completions") == "api_key"
        assert tls.refused_field({"api_key": "x"}, route="/spend/logs") is None


@on_one_loop
async def test_a_spend_report_filtered_by_key_is_not_refused(gateway):
    """Through the app: the route answers on its own terms (no database here), not with the refusal."""
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=60) as client:
        response = await client.get(
            "/spend/logs",
            params={"api_key": "sk-a-key-to-filter-on"},
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
        )
    assert "is not accepted in a request" not in response.text, response.text


@on_one_loop
async def test_a_key_in_the_query_string_of_a_model_call_is_refused(gateway):
    response, builds, hits = await gateway.post(
        "/v1/chat/completions?api_key=x&custom_llm_provider=anthropic", _chat("hosted_vllm-row")
    )
    assert response.status_code == 400, response.text
    assert _error(response)["message"] in {tls.refusal_message(field) for field in tls.CALL_ARGUMENT_FIELDS}
    assert builds == [] and hits == 0


# The gateway's own skill registry is selected with custom_llm_provider=litellm_proxy and opens no connection.
@pytest.mark.parametrize("route", ["/v1/skills", "/v1/skills/skill_1", "/v1/skills/skill_1/archive"])
def test_the_gateways_own_skill_registry_can_be_selected(route):
    assert _check({"custom_llm_provider": "litellm_proxy"}, route) is True
    assert _check({"custom_llm_provider": "litellm_proxy", "query": "summarize a pdf"}, route) is True


@pytest.mark.parametrize(
    ("route", "fields", "reported"),
    [
        ("/v1/skills", {"custom_llm_provider": "anthropic"}, "custom_llm_provider"),
        ("/v1/skills", {"custom_llm_provider": ["litellm_proxy"]}, "custom_llm_provider"),
        ("/v1/skills", {"custom_llm_provider": "litellm_proxy", "api_key": "x"}, "api_key"),
        ("/v1/skills", {"custom_llm_provider": "litellm_proxy", "ssl_verify": False}, "ssl_verify"),
        ("/v1/chat/completions", {"custom_llm_provider": "litellm_proxy"}, "custom_llm_provider"),
        (None, {"custom_llm_provider": "litellm_proxy"}, "custom_llm_provider"),
        (
            "/v1/skills",
            {"fallbacks": [{"model": "other", "custom_llm_provider": "litellm_proxy"}]},
            "fallbacks[].custom_llm_provider",
        ),
        ("/v1/skills", {"extra_body": {"custom_llm_provider": "litellm_proxy"}}, "extra_body.custom_llm_provider"),
        ("/anthropic/v1/skills", {"custom_llm_provider": "litellm_proxy"}, "custom_llm_provider"),
    ],
)
def test_nothing_else_is_accepted_through_the_skill_registry_selector(route, fields, reported):
    with pytest.raises(ProxyException) as raised:
        _check(fields, route)
    assert raised.value.param == reported


def test_only_the_skill_routes_take_the_selector():
    assert tls._is_skills_route("/v1/skills") and tls._is_skills_route("/v1/skills/skill_1")
    assert not tls._is_skills_route("/v1/skills-other") and not tls._is_skills_route("/v1/chat/completions")
    assert not tls._is_skills_route(None)


# --- a model name with a slash in it: the routes LiteLLM does not classify as inference ---

SLASH_MODEL_ROUTES = {
    "/engines/org/served/chat/completions": {"messages": [{"role": "user", "content": "hi"}]},
    "/engines/org/served/completions": {"prompt": "hi"},
    "/engines/org/served/embeddings": {"input": "hi"},
    "/openai/deployments/org/served/chat/completions": {"messages": [{"role": "user", "content": "hi"}]},
}


@on_one_loop
@pytest.mark.parametrize("path", SLASH_MODEL_ROUTES)
async def test_a_model_name_with_a_slash_is_served(gateway, path):
    response, _builds, hits = await gateway.post(path, SLASH_MODEL_ROUTES[path])
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {ROW_KEY}"


@on_one_loop
@pytest.mark.parametrize("path", SLASH_MODEL_ROUTES)
@pytest.mark.parametrize(
    ("fields", "reported"),
    [
        ({"api_key": CALLER_KEY}, "api_key"),
        ({"custom_llm_provider": "anthropic"}, "custom_llm_provider"),
        ({"extra_headers": {"Host": "other.test"}}, "extra_headers.Host"),
        (HEADER_FIELD, "provider_specific_header"),
        ({"ssl_verify": False}, "ssl_verify"),
    ],
    ids=["key", "provider", "header", "provider header field", "ssl_verify"],
)
async def test_with_a_slash_in_the_model_name_the_names_are_refused_all_the_same(gateway, path, fields, reported):
    response, builds, hits = await gateway.post(path, {**SLASH_MODEL_ROUTES[path], **fields})
    _assert_refused(response, reported)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("path", sorted(set(SLASH_MODEL_ROUTES) - {"/openai/deployments/org/served/chat/completions"}))
async def test_without_the_refusal_a_slash_in_the_model_name_lets_a_request_key_through(
    gateway, without_the_refusal, path
):
    response, _builds, hits = await gateway.post(path, {**SLASH_MODEL_ROUTES[path], "api_key": CALLER_KEY})
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {CALLER_KEY}"


# --- provider_specific_header: headers for the outbound call, in a field the proxy fills in itself ---

OUTBOUND = {"Host": "other.test", "x-api-key": CALLER_KEY}
HEADER_FIELD_SHAPES = {
    "object": lambda body: {
        **body,
        "provider_specific_header": {"custom_llm_provider": "hosted_vllm", "extra_headers": OUTBOUND},
    },
    "list": lambda body: {
        **body,
        "provider_specific_header": [{"custom_llm_provider": "hosted_vllm,openai", "extra_headers": OUTBOUND}],
    },
    "null": lambda body: {**body, "provider_specific_header": None},
    "extra_body": lambda body: {
        **body,
        "extra_body": {"provider_specific_header": {"custom_llm_provider": "hosted_vllm", "extra_headers": OUTBOUND}},
    },
    "fallback entry": lambda body: {
        **body,
        "fallbacks": [
            {
                "model": "fallback-row",
                "provider_specific_header": {"custom_llm_provider": "hosted_vllm", "extra_headers": OUTBOUND},
            }
        ],
    },
}
HEADER_FIELD_REPORTED = {
    "extra_body": "extra_body.provider_specific_header",
    "fallback entry": "fallbacks[].provider_specific_header",
}


@on_one_loop
@pytest.mark.parametrize("shape", HEADER_FIELD_SHAPES)
@pytest.mark.parametrize(("prefix", "route"), sorted(SERVED))
async def test_the_provider_header_field_in_a_request_is_refused(gateway, prefix, route, shape):
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, HEADER_FIELD_SHAPES[shape](make(f"{prefix}-row")))
    _assert_refused(response, HEADER_FIELD_REPORTED.get(shape, "provider_specific_header"))
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("shape", ["object", "list"])
@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages"])
async def test_without_the_refusal_the_provider_header_field_replaces_the_target(
    gateway, without_the_refusal, route, shape
):
    path, make = ROUTES[route]
    response, _builds, hits = await gateway.post(path, HEADER_FIELD_SHAPES[shape](make("hosted_vllm-row")))
    assert response.status_code == 200, response.text
    received = gateway.backend.headers[0]
    assert hits == 1 and received.get("host") == "other.test" and received.get("x-api-key") == CALLER_KEY


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_the_provider_header_field(gateway, without_the_refusal):
    body = HEADER_FIELD_SHAPES["fallback entry"](_chat("dead-row"))
    response, _builds, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("host") == "other.test"


@on_one_loop
@pytest.mark.parametrize("prefix", ["openai", "hosted_vllm"])
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_the_proxy_still_fills_the_field_in_from_the_request_headers(gateway, prefix, route, monkeypatch):
    """``anthropic-beta`` on the HTTP request: the proxy writes the field itself, after the refusal has run."""
    from litellm.proxy import litellm_pre_call_utils

    written: list[object] = []
    original = litellm_pre_call_utils.add_provider_specific_headers_to_request

    def records(data, headers):
        result = original(data=data, headers=headers)
        written.append(data.get("provider_specific_header"))
        return result

    monkeypatch.setattr(litellm_pre_call_utils, "add_provider_specific_headers_to_request", records)
    path, make = ROUTES[route]
    sent = {"anthropic-beta": "a-beta-flag", "anthropic-version": "2023-06-01"}
    response, _builds, hits = await gateway.post(path, make(f"{prefix}-row"), headers=sent)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {ROW_KEY}"
    # One entry per group of providers the headers are meant for; a group may get fewer of them (LiteLLM leaves
    # out a beta flag that GitHub Copilot does not know), never another one.
    entries = written[0] if isinstance(written[0], list) else [written[0]]
    assert entries and entries[0]["extra_headers"] == sent, written
    assert all(entry["extra_headers"].items() <= sent.items() for entry in entries), written


# --- the names that pick another protocol, API, stored credential or account than the deployment's ---

SELECTORS = {
    "deployment_id": "dep",
    "azure": True,
    "use_litellm_proxy": True,
    "text_completion": True,
    "use_chat_completions_api": True,
    "litellm_credential_name": "other-credential",
    "organization": "org-caller",
}
AZURE_PATH = "/v1/openai/deployments/"


def test_the_selector_names_are_the_ones_this_file_expects():
    assert tuple(SELECTORS) == tls.SELECTOR_FIELDS


@on_one_loop
@pytest.mark.parametrize(("prefix", "route"), EVERY)
@pytest.mark.parametrize("field", tls.SELECTOR_FIELDS)
async def test_a_selector_in_a_request_is_refused_before_any_connection(gateway, prefix, route, field):
    path, make = ROUTES[route]
    response, builds, hits = await gateway.post(path, {**make(f"{prefix}-row"), field: SELECTORS[field]})
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("value", [None, False, "", {}], ids=repr)
@pytest.mark.parametrize("field", tls.SELECTOR_FIELDS)
async def test_a_selector_is_refused_whatever_its_value(gateway, field, value):
    response, builds, hits = await gateway.post("/v1/chat/completions", {**_chat("hosted_vllm-row"), field: value})
    _assert_refused(response, field)
    assert builds == [] and hits == 0


SELECTOR_PLACES = {
    "extra_body": (lambda field, value: {"extra_body": {field: value}}, "extra_body.{}"),
    "extra_body as JSON text": (lambda field, value: {"extra_body": json.dumps({field: value})}, "extra_body.{}"),
    "the embedding config": (
        lambda field, value: {"litellm_embedding_config": {field: value}},
        "litellm_embedding_config.{}",
    ),
    "a fallback entry": (
        lambda field, value: {"fallbacks": [{"model": "fallback-row", field: value}]},
        "fallbacks[].{}",
    ),
    "a context window fallback entry": (
        lambda field, value: {"context_window_fallbacks": [{"model": "fallback-row", field: value}]},
        "fallbacks[].{}",
    ),
}


@on_one_loop
@pytest.mark.parametrize("place", SELECTOR_PLACES)
@pytest.mark.parametrize("field", tls.SELECTOR_FIELDS)
async def test_a_selector_is_refused_wherever_it_becomes_a_keyword_argument(gateway, field, place):
    make, reported = SELECTOR_PLACES[place]
    body = {**_chat("dead-row"), **make(field, SELECTORS[field])}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, reported.format(field))
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("field", ["deployment_id", "litellm_credential_name", "organization"])
async def test_a_selector_in_the_query_string_is_refused(gateway, field):
    response, builds, hits = await gateway.post(
        f"/v1/chat/completions?{field}={SELECTORS[field]}", _chat("hosted_vllm-row")
    )
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize("path", ["/engines/org/served/chat/completions", "/engines/org/served/embeddings"])
@pytest.mark.parametrize("field", tls.SELECTOR_FIELDS)
async def test_with_a_slash_in_the_model_name_a_selector_is_refused_all_the_same(gateway, path, field):
    body = {"messages": [{"role": "user", "content": "hi"}], "input": "hi", field: SELECTORS[field]}
    response, builds, hits = await gateway.post(path, body)
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@pytest.mark.parametrize("route", ["/key/generate", "/key/update", "/team/new", "/team/update"])
@pytest.mark.parametrize("field", tls.SELECTOR_FIELDS)
def test_a_saved_fallback_entry_cannot_carry_a_selector(route, field):
    settings = {"fallbacks": [{"model": "other", field: SELECTORS[field]}]}
    with pytest.raises(ProxyException) as raised:
        _check({"router_settings": settings}, route)
    assert raised.value.param == f"router_settings.fallbacks[].{field}"


@on_one_loop
@pytest.mark.parametrize(
    ("prefix", "route"),
    [
        ("hosted_vllm", "chat"),
        ("hosted_vllm", "chat stream"),
        ("hosted_vllm", "completions"),
        ("hosted_vllm", "messages"),
        ("openai", "chat"),
        ("openai", "completions"),
    ],
)
async def test_without_the_refusal_a_deployment_id_switches_the_call_to_the_azure_protocol(
    gateway, without_the_refusal, prefix, route
):
    """The deployment's host is called at the Azure path, with the deployment's key in ``api-key``.
    If this fails after a base update, upstream changed what ``deployment_id`` does in a call."""
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, {**make(f"{prefix}-row"), "deployment_id": "dep"})
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.hits[0].startswith(AZURE_PATH + "dep/chat/completions?api-version=")
    assert gateway.backend.headers[0].get("api-key") == ROW_KEY


@on_one_loop
async def test_without_the_refusal_a_deployment_id_does_the_same_through_a_model_name_with_a_slash(
    gateway, without_the_refusal
):
    body = {"messages": [{"role": "user", "content": "hi"}], "deployment_id": "dep"}
    response, _, hits = await gateway.post("/engines/org/served/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.hits[0].startswith(AZURE_PATH + "dep/chat/completions?api-version=")


@on_one_loop
@pytest.mark.parametrize(
    ("prefix", "route"),
    [
        ("hosted_vllm", "chat"),
        ("hosted_vllm", "chat stream"),
        ("hosted_vllm", "completions"),
        ("hosted_vllm", "messages"),
        ("hosted_vllm", "embeddings"),
        ("openai", "chat"),
        ("openai", "completions"),
        ("openai", "embeddings"),
    ],
)
async def test_without_the_refusal_azure_true_switches_the_call_to_the_azure_protocol(
    gateway, without_the_refusal, prefix, route
):
    """If this fails after a base update, upstream changed what ``azure`` does in a call."""
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, {**make(f"{prefix}-row"), "azure": True})
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.hits[0].startswith(AZURE_PATH), gateway.backend.hits
    assert "?api-version=" in gateway.backend.hits[0]
    assert gateway.backend.headers[0].get("api-key") == ROW_KEY


@on_one_loop
async def test_without_the_refusal_a_fallback_entry_carries_its_own_deployment_id(gateway, without_the_refusal):
    body = {**_chat("dead-row"), "fallbacks": [{"model": "fallback-row", "deployment_id": "dep"}]}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.hits[0].startswith(AZURE_PATH + "dep/")


@on_one_loop
async def test_without_the_refusal_an_organization_is_sent_to_an_openai_deployment(gateway, without_the_refusal):
    """If this fails after a base update, upstream changed what ``organization`` does in a call."""
    response, _, hits = await gateway.post(
        "/v1/chat/completions", {**_chat("openai-row"), "organization": "org-caller"}
    )
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("openai-organization") == "org-caller"
    response, _, hits = await gateway.post("/v1/chat/completions", _chat("openai-row"))
    assert hits == 1 and "openai-organization" not in gateway.backend.headers[0]


@on_one_loop
@pytest.mark.parametrize(
    ("field", "prefix", "route", "called"),
    [
        ("text_completion", "hosted_vllm", "chat", "/v1/completions"),
        ("use_chat_completions_api", "hosted_vllm", "responses", "/v1/chat/completions"),
        ("use_chat_completions_api", "openai", "responses", "/v1/chat/completions"),
        ("use_litellm_proxy", "openai", "messages", "/v1/chat/completions"),
    ],
)
async def test_without_the_refusal_a_request_picks_the_api_of_the_backend(
    gateway, without_the_refusal, field, prefix, route, called
):
    """If this fails after a base update, upstream changed which API of a backend these names select."""
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, make(f"{prefix}-row"))
    assert response.status_code == 200 and hits == 1, response.text
    usual = gateway.backend.hits[0]
    response, _, hits = await gateway.post(path, {**make(f"{prefix}-row"), field: True})
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.hits[0] == called != usual


@pytest.fixture
def stored_credentials(gateway, monkeypatch):
    """Two stored credentials, each with its own host and key, and a deployment that names the first."""
    from litellm.models.credentials import CredentialItem

    other = Backend()
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="row-credential",
                credential_info={},
                credential_values={"api_key": ROW_KEY, "api_base": gateway.backend.api_base},
            ),
            CredentialItem(
                credential_name="other-credential",
                credential_info={},
                credential_values={"api_key": "sk-unit-test-other-credential", "api_base": other.api_base},
            ),
        ],
    )
    rows = [
        {
            "model_name": f"stored-{prefix}",
            "litellm_params": {
                "model": f"{prefix}/served",
                "litellm_credential_name": "row-credential",
                "num_retries": 0,
            },
            "model_info": {"id": f"stored-{prefix}"},
        }
        for prefix in ("hosted_vllm", "openai")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=rows, num_retries=0))
    yield other
    other.close()


@on_one_loop
@pytest.mark.parametrize("prefix", ["hosted_vllm", "openai"])
@pytest.mark.parametrize("route", ["chat", "responses", "messages", "embeddings"])
async def test_a_deployment_that_names_a_stored_credential_is_served_with_it(
    gateway, stored_credentials, prefix, route
):
    path, make = ROUTES[route]
    response, _, hits = await gateway.post(path, make(f"stored-{prefix}"))
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {ROW_KEY}"
    assert stored_credentials.hits == []
    response, builds, hits = await gateway.post(
        path, {**make(f"stored-{prefix}"), "litellm_credential_name": "other-credential"}
    )
    _assert_refused(response, "litellm_credential_name")
    assert builds == [] and hits == 0 and stored_credentials.hits == []


@on_one_loop
@pytest.mark.parametrize("prefix", ["hosted_vllm", "openai"])
@pytest.mark.parametrize("route", ["chat", "responses", "messages", "embeddings"])
async def test_without_the_refusal_a_request_replaces_the_stored_credential_of_a_deployment(
    gateway, stored_credentials, without_the_refusal, prefix, route
):
    """The call goes to the host of the credential the request names, with that credential's key.
    If this fails after a base update, upstream changed what ``litellm_credential_name`` does in a call."""
    path, make = ROUTES[route]
    body = {**make(f"stored-{prefix}"), "litellm_credential_name": "other-credential"}
    response, _, hits = await gateway.post(path, body)
    assert response.status_code == 200, response.text
    assert hits == 0 and len(stored_credentials.hits) == 1
    assert stored_credentials.headers[0].get("authorization") == "Bearer sk-unit-test-other-credential"


# --- the provider named outside the body: a request header, a path segment, the query string ---

PROVIDER_HEADER_ROUTES = [
    ("GET", "/v1/files"),
    ("GET", "/v1/files/file-1"),
    ("GET", "/v1/files/file-1/content"),
    ("DELETE", "/v1/files/file-1"),
    ("GET", "/v1/batches"),
    ("GET", "/v1/batches/batch-1"),
    ("POST", "/v1/batches/batch-1/cancel"),
    ("GET", "/v1/videos"),
    ("GET", "/v1/videos/video-1"),
    ("GET", "/v1/videos/video-1/content"),
    ("POST", "/v1/videos/video-1/remix"),
    ("POST", "/v1/videos/edits"),
    ("POST", "/v1/videos/extensions"),
    ("GET", "/v1/containers"),
    ("GET", "/v1/vector_stores/vs-1/files"),
    ("POST", "/v1/chat/completions"),
    ("GET", "/spend/logs"),
]
PROVIDER_PATH_ROUTES = [
    ("GET", "/hosted_vllm/v1/files"),
    ("GET", "/azure/v1/files/file-1"),
    ("GET", "/vertex_ai/v1/files/file-1/content"),
    ("GET", "/openai/v1/batches"),
    ("GET", "/azure/v1/batches/batch-1"),
    ("POST", "/azure/v1/batches/batch-1/cancel"),
]


@on_one_loop
@pytest.mark.parametrize("name", ["custom-llm-provider", "Custom-LLM-Provider"])
@pytest.mark.parametrize("value", ["anthropic", "hosted_vllm", "litellm_proxy", ""], ids=repr)
@pytest.mark.parametrize(("method", "path"), PROVIDER_HEADER_ROUTES)
async def test_the_provider_request_header_is_refused_on_every_route(gateway, method, path, value, name):
    response, builds, hits = await gateway.send(method, path, headers={name: value})
    _assert_refused(response, "custom-llm-provider", "The custom-llm-provider header")
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize(("method", "path"), PROVIDER_PATH_ROUTES)
async def test_a_provider_written_in_the_path_is_refused(gateway, method, path):
    response, builds, hits = await gateway.send(method, path)
    _assert_refused(response, "provider", "A provider in the request path")
    assert builds == [] and hits == 0


@on_one_loop
@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/v1/files"), ("GET", "/v1/batches"), ("GET", "/v1/videos"), ("GET", "/v1/files/f-1")]
)
@pytest.mark.parametrize("field", ["custom_llm_provider", "api_key"])
async def test_the_names_in_the_query_string_of_a_file_batch_or_video_route_are_refused(gateway, method, path, field):
    response, builds, hits = await gateway.send(method, f"{path}?{field}=anthropic")
    _assert_refused(response, field)
    assert builds == [] and hits == 0


BATCH_FILE = (
    b'{"custom_id": "1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "hosted_vllm-row"}}\n'
)


@on_one_loop
@pytest.mark.parametrize("field", ["api_key", "custom_llm_provider", "ssl_verify"])
async def test_the_names_in_the_form_of_a_file_upload_are_refused(gateway, field):
    response, builds, hits = await gateway.send(
        "POST",
        "/v1/files",
        data={"purpose": "batch", field: "x"},
        files={"file": ("a.jsonl", BATCH_FILE, "application/jsonl")},
    )
    _assert_refused(response, field)
    assert builds == [] and hits == 0


@on_one_loop
async def test_without_the_refusal_the_request_header_moves_a_file_call_to_another_provider(
    gateway, without_the_refusal
):
    """With no provider named, the file list goes to a deployment with the gateway's key. The header
    moves the call to the provider it names: here one the gateway holds no credential for."""
    response, _, hits = await gateway.send("GET", "/v1/files")
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {ROW_KEY}"
    for provider in ("anthropic", "vertex_ai"):
        response, _, hits = await gateway.send("GET", "/v1/files", headers={"custom-llm-provider": provider})
        assert response.status_code == 500 and hits == 0, response.text
    response, _, hits = await gateway.send("GET", "/vertex_ai/v1/files")
    assert response.status_code == 500 and hits == 0, response.text
    for provider in ("hosted_vllm", "openai"):
        response, _, hits = await gateway.send("GET", "/v1/files", headers={"custom-llm-provider": provider})
        assert response.status_code == 200 and hits == 1, response.text


@on_one_loop
async def test_without_the_refusal_a_batch_create_takes_the_key_of_the_request(gateway, without_the_refusal):
    body = {"input_file_id": "file-1", "endpoint": "/v1/chat/completions", "completion_window": "24h"}
    _response, _builds, hits = await gateway.post("/v1/batches", {**body, "api_key": CALLER_KEY})
    assert hits == 1 and gateway.backend.headers[0].get("authorization") == f"Bearer {CALLER_KEY}"


@on_one_loop
@pytest.mark.parametrize(
    ("path", "body", "reported"),
    [
        ("/vector_store/new", {"vector_store_id": "vs-1", "custom_llm_provider": "openai"}, "custom_llm_provider"),
        ("/cloudzero/init", {"api_key": "x", "connection_id": "c"}, "api_key"),
        (
            "/config/pass_through_endpoint",
            {"path": "/p", "target": "https://other.test", "headers": {"Authorization": "x"}},
            "headers.Authorization",
        ),
    ],
)
async def test_a_management_route_that_is_not_a_report_route_refuses_the_names(gateway, path, body, reported):
    """Settings of integrations the gateway does not run; a model row keeps its key inside ``litellm_params``."""
    response, _builds, _hits = await gateway.post(path, body)
    _assert_refused(response, reported)


def _request(headers: dict[str, str], template: str | None = None):
    from starlette.requests import Request

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
    }
    if template is not None:
        scope["route"] = type("Route", (), {"path": template})()
    return Request(scope)


@pytest.mark.parametrize(
    ("request_", "found"),
    [
        (_request({}), None),
        (_request({"Authorization": "Bearer x", "anthropic-beta": "b"}, "/v1/files"), None),
        (_request({"custom-llm-provider": "anthropic"}), ("custom-llm-provider", "The custom-llm-provider header")),
        (_request({"CUSTOM-LLM-PROVIDER": ""}), ("custom-llm-provider", "The custom-llm-provider header")),
        (_request({"custom_llm_provider": "anthropic"}), None),
        (_request({}, "/{provider}/v1/files"), ("provider", "A provider in the request path")),
        (_request({}, "/{provider}/v1/batches/{batch_id:path}/cancel"), ("provider", "A provider in the request path")),
        (_request({}, "/v1/{provider}/files"), None),
        (_request({}, "/public/providers/{provider}"), None),
        (
            _request({"custom-llm-provider": "x"}, "/{provider}/v1/files"),
            ("custom-llm-provider", "The custom-llm-provider header"),
        ),
        (None, None),
        (object(), None),
    ],
)
def test_refused_in_request(request_, found):
    assert tls.refused_in_request(request_) == found


def test_the_request_header_has_one_reader_in_the_pinned_base():
    """Every route that takes the provider from the header reads it through one function."""
    from litellm.proxy.common_utils import openai_endpoint_utils

    read = openai_endpoint_utils.get_custom_llm_provider_from_request_headers
    assert read(_request({tls.PROVIDER_HEADER: "anthropic"})) == "anthropic"
    package = Path(litellm.__file__).parent
    readers = sorted(
        str(source.relative_to(package))
        for source in (package / "proxy").rglob("*.py")
        if re.search(r"headers[^\n]*[\"']custom-llm-provider[\"']", source.read_text(encoding="utf-8", errors="ignore"))
    )
    assert readers == ["proxy/common_utils/openai_endpoint_utils.py"], readers


# --- fallback entries saved on a key or a team ---

SAVED_SETTINGS_ROUTES = ["/key/generate", "/key/update", "/team/new", "/team/update"]


@pytest.mark.parametrize("route", SAVED_SETTINGS_ROUTES)
@pytest.mark.parametrize("field", ["ssl_verify", "client", "api_key", "custom_llm_provider"])
@pytest.mark.parametrize("as_text", [False, True], ids=["object", "JSON text"])
def test_a_saved_fallback_entry_cannot_carry_a_refused_field(route, field, as_text):
    """LiteLLM applies a key's or team's saved router settings to every request, after authentication."""
    settings: object = {"fallbacks": [{"model": "other", field: "x"}]}
    with pytest.raises(ProxyException) as raised:
        _check({"key": "sk-a-key", "router_settings": json.dumps(settings) if as_text else settings}, route)
    assert (raised.value.code, raised.value.param) == ("400", f"router_settings.fallbacks[].{field}")


@pytest.mark.parametrize("route", SAVED_SETTINGS_ROUTES)
@pytest.mark.parametrize("field", ["extra_headers", "mock_response", "metadata", "base_model", "messages"])
def test_a_saved_fallback_entry_carries_nothing_but_its_model(route, field):
    settings = {"context_window_fallbacks": [{"model": "other", field: {"Host": "other.test"}}]}
    with pytest.raises(ProxyException) as raised:
        _check({"router_settings": settings}, route)
    assert raised.value.param == f"router_settings.fallbacks[].{field}"
    assert raised.value.message == tls.refusal_message(raised.value.param)


@pytest.mark.parametrize(
    "settings",
    [
        {"fallbacks": [{"a-model": ["another-model"]}]},
        {"fallbacks": ["another-model"]},
        {"fallbacks": [{"model": "another-model"}]},
        {"num_retries": 2, "timeout": 30, "model_group_retry_policy": {"a-model": {"RateLimitErrorRetries": 1}}},
        {},
        None,
        "not json",
    ],
    ids=["a mapping of lists", "names", "an entry without the fields", "other settings", "empty", "null", "text"],
)
def test_other_saved_router_settings_are_left_alone(settings):
    assert _check({"key": "sk-a-key", "router_settings": settings}, "/key/update") is True


@on_one_loop
async def test_without_the_refusal_saved_fallback_entries_reach_the_call(gateway, without_the_refusal, monkeypatch):
    """If this fails after a base update, upstream changed how saved router settings are applied."""

    async def saved(*args, **kwargs):
        return {"fallbacks": [{"model": "fallback-row", "api_key": CALLER_KEY, "extra_headers": {"X-Saved": "1"}}]}

    monkeypatch.setattr(proxy_server.proxy_config, "_get_hierarchical_router_settings", saved)
    response, _, hits = await gateway.post("/v1/chat/completions", _chat("dead-row"))
    assert response.status_code == 200, response.text
    assert hits == 1
    sent = gateway.backend.headers[0]
    assert sent.get("authorization") == f"Bearer {CALLER_KEY}" and sent.get("x-saved") == "1"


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
    "a timeout written as text": {"timeout": "30", "request_timeout": 12.5},
    "a fallback entry without the field": {"fallbacks": [{"model": "fallback-row"}]},
    "a fallback named by its model": {"fallbacks": ["fallback-row"]},
    "a group of fallbacks": {"fallbacks": [{"hosted_vllm-row": ["fallback-row", {"model": "openai-row"}]}]},
    "an entry with a fallback list of its own": {
        "fallbacks": [{"model": "fallback-row", "fallbacks": ["openai-row"], "context_window_fallbacks": []}]
    },
    "fallbacks in router_settings_override": {"router_settings_override": {"fallbacks": [{"model": "fallback-row"}]}},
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
        ({"model": "m", "api_key": None}, "api_key"),
        ({"model": "m", "custom_llm_provider": "openai"}, "custom_llm_provider"),
        ({"model": "m", "ssl_verify": False, "api_key": "x"}, "ssl_verify"),
        ({"model": "m", "metadata": {"api_key": "x", "custom_llm_provider": "x", "headers": {"Host": "x"}}}, None),
        (
            {"model": "m", "litellm_embedding_config": {"custom_llm_provider": "x"}},
            "litellm_embedding_config.custom_llm_provider",
        ),
        ({"model": "m", "extra_headers": {"X-Trace": "t"}}, "extra_headers.X-Trace"),
        ({"model": "m", "extra_headers": {"anthropic-beta": "t", "x-stainless-os": "MacOS"}}, None),
        ({"model": "m", "extra_headers": {"ANTHROPIC-VERSION": "2023-06-01"}}, None),
        ({"model": "m", "extra_headers": {"anthropic-beta": 1}}, "extra_headers.anthropic-beta"),
        ({"model": "m", "extra_headers": {"anthropic-beta": "a\nb"}}, "extra_headers.anthropic-beta"),
        ({"model": "m", "extra_headers": None}, None),
        ({"model": "m", "extra_headers": {}}, None),
        ({"model": "m", "extra_headers": []}, "extra_headers"),
        ({"model": "m", "extra_headers": "{}"}, "extra_headers"),
        ({"model": "m", "extra_headers": "not json"}, "extra_headers"),
        ({"model": "m", "extra_headers": True}, "extra_headers"),
        ({"model": "m", "extra_headers": 0}, "extra_headers"),
        ({"model": "m", "extra_headers": ["Host"]}, "extra_headers"),
        ({"model": "m", "extra_headers": ["TE"]}, "extra_headers"),
        ({"model": "m", "extra_headers": [["Host", "x"]]}, "extra_headers"),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], "a-name"]}, "extra_headers"),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], []]}, "extra_headers"),
        ({"model": "m", "extra_headers": [["anthropic-beta"]]}, "extra_headers"),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], None]}, "extra_headers"),
        ({"model": "m", "extra_headers": [{"api-key": 1, "x": 2}]}, "extra_headers"),
        ({"model": "m", "headers": "[1, 2"}, "headers"),
        ({"model": "m", "extra_headers": {"x-stainless-a b": "x"}}, "extra_headers.x-stainless-a b"),
        ({"model": "m", "extra_headers": {"x-stainless-" + "a" * 60: "x"}}, "extra_headers.x-stainless-" + "a" * 52),
        (
            {"model": "m", "extra_headers": {"x-stainless-raw-response": "true"}},
            "extra_headers.x-stainless-raw-response",
        ),
        ({"model": "m", "extra_body": {"extra_headers": '{"anthropic-beta": "t"}'}}, "extra_body.extra_headers"),
        ({"model": "m", "extra_body": {"mock_response": "x"}}, "extra_body.mock_response"),
        ({"model": "m", "extra_body": {"top_k": 5, "callbacks": []}}, "extra_body.callbacks"),
        ({"model": "m", "callbacks": [], "proxy_server_request": {}}, None),
        ({"model": "m", "mock_response": "x", "callbacks": []}, "mock_response"),
        ({"model": "m", "mock_anything": None}, "mock_anything"),
        ({"model": "m", "metadata": {"allow_client_mock_response": False}}, "metadata.allow_client_mock_response"),
        ({"model": "m", "fallbacks": [{"model": ["other"]}]}, "fallbacks[].model"),
        ({"model": "m", "fallbacks": [{"model": [{"model": "other", "mock_response": "x"}]}]}, "fallbacks[].model"),
        ({"model": "m", "fallbacks": [[{"model": "other", "mock_response": "x"}]]}, "fallbacks[].mock_response"),
        ({"model": "m", "metadata": {"mock_response": "x"}}, None),
        ({"model": "m", "fallbacks": [{"model": "other", "mock_response": "x"}]}, "fallbacks[].mock_response"),
        ({"model": "m", "fallbacks": [{"model": "other", "temperature": 0}]}, "fallbacks[].temperature"),
        ({"model": "m", "fallbacks": [{"model": "other"}, "another", {"m": ["other"]}]}, None),
        ({"model": "m", "timeout": "soon"}, "timeout"),
        ({"model": "m", "timeout": 30, "stream_timeout": [5]}, "stream_timeout"),
        ({"model": "m", "extra_body": {"timeout": "soon"}}, None),
        ({"model": "m", "extra_headers": {1: "x"}}, "extra_headers.1"),
        ({"model": "m", "deployment_id": None}, "deployment_id"),
        ({"model": "m", "azure": False}, "azure"),
        ({"model": "m", "organization": "org"}, "organization"),
        ({"model": "m", "api_key": "x", "litellm_credential_name": "c"}, "litellm_credential_name"),
        ({"model": "m", "metadata": {"deployment_id": "d", "azure": True, "organization": "o"}}, None),
        ({"model": "m", "extra_body": {"text_completion": True}}, "extra_body.text_completion"),
        (
            {"model": "m", "fallbacks": [{"model": "other", "use_litellm_proxy": True}]},
            "fallbacks[].use_litellm_proxy",
        ),
        ({"model": "m", "default_headers": {"HOST": "x"}}, "default_headers.HOST"),
        ({"model": "m", "fallbacks": [{"model": "other", "headers": {"api-key": "x"}}]}, "fallbacks[].headers"),
        ({"model": "m", "provider_specific_header": None}, "provider_specific_header"),
        ({"model": "m", "provider_specific_header": [], "api_key": "x"}, "provider_specific_header"),
        ({"model": "m", "metadata": {"provider_specific_header": {}}}, None),
        (
            {"model": "m", "litellm_embedding_config": {"provider_specific_header": {}}},
            "litellm_embedding_config.provider_specific_header",
        ),
    ],
)
def test_refused_field(body, found):
    assert tls.refused_field(body) == found


@pytest.mark.parametrize(
    ("body", "route", "found"),
    [
        ({"api_key": "x"}, "/spend/logs", None),
        ({"api_key": "x"}, "/spend/logs/", "api_key"),
        ({"api_key": "x"}, b"/spend/logs", "api_key"),
        ({"api_key": "x"}, ["/spend/logs"], "api_key"),
        ({"api_key": "x"}, None, "api_key"),
        ({"api_key": "x", "ssl_verify": False}, "/spend/logs", "ssl_verify"),
        ({"api_key": "x", "custom_llm_provider": "litellm_proxy"}, "/spend/logs", "custom_llm_provider"),
        ({"custom_llm_provider": "litellm_proxy"}, "/v1/skills", None),
        ({"custom_llm_provider": "litellm_proxy", "api_key": "x"}, "/v1/skills", "api_key"),
        ({"extra_headers": ["Authorization"]}, "/v1/mcp/server", None),
        ({"api_key": "x", "organization": "o"}, "/spend/logs", "organization"),
        ({"litellm_params": {"litellm_credential_name": "c", "organization": "o"}}, "/model/new", None),
        ({"litellm_params": {"api_key": "x", "custom_llm_provider": "openai"}}, "/model/new", None),
        (
            {"credential_values": {"api_key": "x"}, "credential_info": {"custom_llm_provider": "x"}},
            "/credentials",
            None,
        ),
    ],
)
def test_refused_field_on_a_route(body, route, found):
    assert tls.refused_field(body, route=route) == found


def test_json_text_is_read_by_upstreams_own_decoder(monkeypatch):
    """Form fields carry an object as JSON text; upstream's check and this one must read it the same way."""
    assert tls._as_mapping(' {"ssl_verify": false} ', auth_utils) == {"ssl_verify": False}
    assert tls._as_mapping("[1]", auth_utils) is None and tls._as_mapping("not json", auth_utils) is None
    assert tls._as_mapping(7, auth_utils) is None
    seen: list[object] = []

    def upstream(value):
        seen.append(value)
        return {"from": "upstream"}

    monkeypatch.setattr(auth_utils, "_coerce_metadata_to_dict", upstream)
    assert tls._as_mapping("text", auth_utils) == {"from": "upstream"}
    assert tls.refused_field({"model": "m", "extra_body": "text"}) is None
    assert seen == ["text", "text"]


def test_json_text_is_still_read_when_a_base_has_no_decoder_of_its_own():
    class Base:
        pass

    assert tls._as_mapping('{"ssl_verify": false}', Base()) == {"ssl_verify": False}
    assert tls._as_mapping("not json", Base()) is None and tls._as_mapping("[1]", Base()) is None
    assert tls._as_mapping('{"a": 1}') == {"a": 1}


# --- installed, and still matching the pinned base ---


def test_assert_installed_passes_on_the_loaded_proxy():
    tls.assert_installed()


@pytest.mark.parametrize("check", ["is_request_body_safe", "pre_db_read_auth_checks"])
def test_assert_installed_fails_when_a_module_holds_an_unguarded_check(monkeypatch, check):
    monkeypatch.setattr(user_api_key_auth, check, getattr(auth_utils, check).__wrapped__)
    with pytest.raises(RuntimeError, match=rf"not refused in litellm\.proxy\.auth\.user_api_key_auth \({check}\)"):
        tls.assert_installed()


def _replace_everywhere(monkeypatch, name: str, replacement) -> None:
    replacement._kubetee_client_tls = True
    for module in [m for name_, m in list(sys.modules.items()) if name_.startswith("litellm")]:
        if getattr(module, name, None) is not None:
            monkeypatch.setattr(module, name, replacement)


def test_assert_installed_fails_when_the_check_no_longer_refuses(monkeypatch):
    _replace_everywhere(monkeypatch, "is_request_body_safe", lambda *args, **kwargs: True)
    with pytest.raises(RuntimeError, match="a request that carries ssl_verify is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_the_check_ignores_its_route(monkeypatch):
    """A check that refuses the key everywhere would break the report routes that own it."""
    guarded = auth_utils.is_request_body_safe

    def ignores_route(*args, **kwargs):
        kwargs.pop("route", None)
        return guarded(*args, **kwargs)

    _replace_everywhere(monkeypatch, "is_request_body_safe", ignores_route)
    with pytest.raises(ProxyException, match="api_key is not accepted in a request"):
        tls.assert_installed()


@pytest.mark.parametrize(
    ("opened", "reported"),
    [
        ("/kubetee/a-route-the-module-does-not-know", "api_key"),
        ("/engines/org/model/chat/completions", "api_key"),
        ("/v1/chat/completions", "provider_specific_header"),
    ],
)
def test_assert_installed_fails_when_the_check_opens_a_route(monkeypatch, opened, reported):
    """A check that lets the names through on one route: the one nobody listed, or a model call."""
    guarded = auth_utils.is_request_body_safe

    def opens_one_route(*args, **kwargs):
        if kwargs.get("route") == opened and "fallbacks" not in kwargs["request_body"]:
            return True
        return guarded(*args, **kwargs)

    _replace_everywhere(monkeypatch, "is_request_body_safe", opens_one_route)
    with pytest.raises(RuntimeError, match=f"a request that carries {reported} is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_the_request_check_no_longer_refuses(monkeypatch):
    async def passes(*args, **kwargs):
        return True

    _replace_everywhere(monkeypatch, "pre_db_read_auth_checks", passes)
    with pytest.raises(RuntimeError, match="carries custom-llm-provider outside its body is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_the_request_check_refuses_too_late(monkeypatch):
    """The refusal must come before anything is awaited: the request size, the IP check, the key lookup."""
    guarded = auth_utils.pre_db_read_auth_checks

    async def awaits_first(*args, **kwargs):
        await asyncio.sleep(0)
        return await guarded(*args, **kwargs)

    _replace_everywhere(monkeypatch, "pre_db_read_auth_checks", awaits_first)
    with pytest.raises(RuntimeError, match="carries custom-llm-provider outside its body is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_only_the_path_is_let_through(monkeypatch):
    guarded = auth_utils.pre_db_read_auth_checks

    async def header_only(*args, **kwargs):
        if tls.PROVIDER_HEADER in kwargs["request"].headers:
            return await guarded(*args, **kwargs)
        return True

    _replace_everywhere(monkeypatch, "pre_db_read_auth_checks", header_only)
    with pytest.raises(RuntimeError, match="carries provider outside its body is not refused"):
        tls.assert_installed()


def test_install_is_idempotent():
    guarded = auth_utils.is_request_body_safe, auth_utils.pre_db_read_auth_checks
    tls.install(auth_utils)
    assert (auth_utils.is_request_body_safe, auth_utils.pre_db_read_auth_checks) == guarded
    assert user_api_key_auth.pre_db_read_auth_checks is auth_utils.pre_db_read_auth_checks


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


def test_a_failing_patch_does_not_leave_the_later_ones_out(tmp_path, monkeypatch):
    """Every callback runs; the first error is raised after the last one, so the import still fails."""
    from kubetee_import_hooks import after_import

    (tmp_path / "kubetee_hook_failing_target.py").write_text("calls = []\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "kubetee_hook_failing_target", raising=False)
    ran: list[str] = []

    def first(module):
        ran.append("first")
        raise RuntimeError("the first patch failed")

    def second(module):
        ran.append("second")

    def third(module):
        ran.append("third")
        raise ValueError("the third patch failed")

    for callback in (first, second, third):
        after_import("kubetee_hook_failing_target", callback)
    with pytest.raises(RuntimeError, match="the first patch failed"):
        import kubetee_hook_failing_target  # noqa: F401
    assert ran == ["first", "second", "third"]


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
    refused = {*tls.REFUSED_FIELDS, *tls.SELECTOR_FIELDS, *tls.CALL_ARGUMENT_FIELDS, *tls.HEADER_FIELDS}
    assert not refused & set(auth_utils._BANNED_REQUEST_BODY_PARAMS)


def test_the_field_lists_do_not_overlap():
    names = [
        *tls.REFUSED_FIELDS,
        *tls.SELECTOR_FIELDS,
        *tls.CALL_ARGUMENT_FIELDS,
        *tls.HEADER_FIELDS,
        *tls.KEYWORD_CONTAINERS,
    ]
    assert len(names) == len(set(names))
    assert all(name == name.lower() for name in (*tls.ALLOWED_HEADERS, *tls.ALLOWED_HEADER_PREFIXES))


def test_a_request_key_is_still_what_the_pinned_base_hands_to_the_call():
    """``api_key`` is refused because the base takes it from a request; ``api_base`` it refuses itself."""
    from litellm.litellm_core_utils import clientside_credential_handler

    assert "api_key" in clientside_credential_handler.clientside_credential_keys
    assert {"api_base", "base_url"} <= set(auth_utils._BANNED_REQUEST_BODY_PARAMS)


# --- the route list against the loaded app (these tests mount LiteLLM's lazily mounted routes: keep them last) ---

SCOPED_NAMES = ("api_key", "custom_llm_provider", *tls.HEADER_FIELDS, "provider_specific_header", *tls.SELECTOR_FIELDS)
# Every other route of the pinned base that declares one of the names as its own parameter. None is
# listed in the module, so each answers 400 when the name is sent; what the name is there:
DECLARED_AND_REFUSED = {
    "api_key": {
        # the key of a cost-export integration, and of a bring-your-own-key MCP server
        "/cloudzero/init",
        "/cloudzero/settings",
        "/vantage/init",
        "/vantage/settings",
        "/v1/mcp/oauth/authorize",
    },
    "custom_llm_provider": {
        # the provider a file, fine-tuning or eval call goes to
        "/files",
        "/v1/files",
        "/{provider}/v1/files",
        "/fine_tuning/jobs",
        "/v1/fine_tuning/jobs",
        "/fine_tuning/jobs/{fine_tuning_job_id:path}",
        "/v1/fine_tuning/jobs/{fine_tuning_job_id:path}",
        "/v1/evals",
        "/v1/evals/{eval_id}",
        "/v1/evals/{eval_id}/cancel",
        "/v1/evals/{eval_id}/runs",
        "/v1/evals/{eval_id}/runs/{run_id}",
        # the provider of a model lookup, of a stored vector store, of a subscription account
        "/utils/model_info",
        "/vector_store/new",
        "/vector_store/update",
        "/subscription_accounts/new",
        # accepted there for the one value litellm_proxy
        "/v1/skills",
        "/v1/skills/{skill_id}",
    },
    # the headers of a pass-through endpoint: only the allowed header names can be set through the API
    "headers": {"/config/pass_through_endpoint", "/config/pass_through_endpoint/{endpoint_id}"},
    # a list of header names to forward, which sets no header: accepted there as a list of header
    # names (``HEADER_NAME_LIST_ROUTES``)
    "extra_headers": {
        "/mcp-rest/test/connection",
        "/mcp-rest/test/tools/list",
        "/v1/agents",
        "/v1/agents/{agent_id}",
        "/v1/mcp/server",
        "/v1/mcp/server/oauth/session",
        "/v1/mcp/server/register",
    },
    "default_headers": set(),
    "provider_specific_header": set(),
    # the stored credential of an entry in the vector store registry
    "litellm_credential_name": {"/vector_store/new"},
    **{name: set() for name in tls.SELECTOR_FIELDS if name != "litellm_credential_name"},
}


def _body_fields(annotation: object) -> set[str]:
    """The root fields of a request body type: a pydantic model, a TypedDict or a dataclass."""
    import dataclasses
    import inspect

    names: set[str] = set()
    if inspect.isclass(annotation):
        names |= set(getattr(annotation, "model_fields", None) or ())
        if hasattr(annotation, "__required_keys__"):
            names |= set(getattr(annotation, "__annotations__", {}))
            for base in getattr(annotation, "__orig_bases__", ()):
                names |= _body_fields(base)
        if dataclasses.is_dataclass(annotation):
            names |= {field.name for field in dataclasses.fields(annotation)}
    for argument in getattr(annotation, "__args__", ()) or ():
        names |= _body_fields(argument)
    return names


# Routes whose handler declares a parameter with the name of a timeout field. Each one is a
# ``float | None`` of seconds at the pinned base (the timeout of a pass-through endpoint or of an
# MCP server), which is what the check requires of the name on every route.
TIMEOUT_DECLARED: dict[str, set[str]] = {
    "timeout": {
        "/config/pass_through_endpoint",
        "/config/pass_through_endpoint/{endpoint_id}",
        "/v1/mcp/server",
        "/v1/mcp/server/register",
        "/v1/mcp/server/oauth/session",
        "/mcp-rest/test/connection",
        "/mcp-rest/test/tools/list",
    },
    "request_timeout": set(),
    "stream_timeout": set(),
}


def _declared(route, scoped: tuple[str, ...] | None = None) -> set[str]:
    """The scoped names the handler of ``route`` declares: query and form parameters, body fields."""
    from fastapi.dependencies.utils import get_flat_dependant

    flat = get_flat_dependant(route.dependant)
    names = {name for param in (*flat.query_params, *flat.body_params) for name in (param.name, param.alias)}
    embedded = len(flat.body_params) > 1
    for param in flat.body_params:
        if not embedded and not getattr(param.field_info, "embed", False):
            names |= _body_fields(param.field_info.annotation)
    return names & set(scoped or SCOPED_NAMES)


def test_assert_installed_checks_the_route_list_on_the_app():
    tls.assert_installed(proxy_server.app)


def test_every_route_of_the_pinned_base_that_declares_a_name_is_accounted_for():
    """A base update that adds a route with its own ``api_key`` or provider parameter fails here,
    until someone decides whether the route is a report route (listed in the module) or not."""
    from fastapi.routing import APIRoute

    tls.assert_route_list(proxy_server.app)  # mounts every lazily mounted route
    declared: dict[str, set[str]] = {name: set() for name in SCOPED_NAMES}
    for route in proxy_server.app.routes:
        if isinstance(route, APIRoute):
            for name in _declared(route):
                declared[name].add(route.path)
    assert declared["api_key"] == tls.KEY_FILTER_ROUTES | DECLARED_AND_REFUSED["api_key"]
    for name in SCOPED_NAMES[1:]:
        assert declared[name] == DECLARED_AND_REFUSED[name], name
    # The routes that take ``extra_headers`` as a list of names are the ones the module accepts one on.
    for template in DECLARED_AND_REFUSED["extra_headers"]:
        assert tls._takes_header_names(template.replace("{agent_id}", "an-agent")), template
    prefixes = {prefix for prefix in tls.HEADER_NAME_LIST_ROUTES}
    assert all(any(path.startswith(prefix) for path in DECLARED_AND_REFUSED["extra_headers"]) for prefix in prefixes)


def test_the_routes_that_declare_a_timeout_of_their_own_are_the_ones_this_file_expects():
    from fastapi.routing import APIRoute

    tls.assert_route_list(proxy_server.app)
    declared: dict[str, set[str]] = {name: set() for name in tls.TIMEOUT_FIELDS}
    for route in proxy_server.app.routes:
        if isinstance(route, APIRoute):
            for name in _declared(route, tls.TIMEOUT_FIELDS):
                declared[name].add(route.path)
    assert declared == TIMEOUT_DECLARED


def test_the_provider_path_routes_are_the_ones_this_file_expects():
    tls.assert_route_list(proxy_server.app)
    prefixed = sorted({route.path for route in proxy_server.app.routes if "{provider}" in getattr(route, "path", "")})
    assert prefixed == [
        "/{provider}/v1/batches",
        "/{provider}/v1/batches/{batch_id:path}",
        "/{provider}/v1/batches/{batch_id:path}/cancel",
        "/{provider}/v1/files",
        "/{provider}/v1/files/{file_id:path}",
        "/{provider}/v1/files/{file_id:path}/content",
    ]
    assert all(path.startswith(tls.PROVIDER_PATH_PREFIX) for path in prefixed)


def test_the_route_list_check_fails_when_a_listed_route_is_gone(monkeypatch):
    monkeypatch.setattr(tls, "KEY_FILTER_ROUTES", frozenset({"/spend/logs", "/spend/a-report-that-was-removed"}))
    with pytest.raises(RuntimeError, match="/spend/a-report-that-was-removed is listed .* does not serve it"):
        tls.assert_route_list(proxy_server.app)


@pytest.mark.parametrize("path", ["/v1/files/file-1", "/engines/org/model/chat/completions", "/azure/v1/files"])
def test_the_route_list_check_fails_when_a_listed_path_is_answered_by_a_wildcard_route(monkeypatch, path):
    monkeypatch.setattr(tls, "KEY_FILTER_ROUTES", frozenset({path}))
    with pytest.raises(RuntimeError, match="does not serve it"):
        tls.assert_route_list(proxy_server.app)


@pytest.mark.parametrize("path", ["/key/info", "/model/info", "/global/spend/keys"])
def test_the_route_list_check_fails_when_a_listed_route_does_not_declare_the_key(monkeypatch, path):
    monkeypatch.setattr(tls, "KEY_FILTER_ROUTES", frozenset({path}))
    with pytest.raises(RuntimeError, match="no longer declares it"):
        tls.assert_route_list(proxy_server.app)


def test_the_route_list_check_fails_when_litellm_runs_a_model_on_a_listed_route(monkeypatch):
    from litellm.proxy.auth.route_checks import RouteChecks

    monkeypatch.setattr(RouteChecks, "runs_inference_checks", staticmethod(lambda route: route == "/spend/logs"))
    with pytest.raises(RuntimeError, match="/spend/logs is listed .* LiteLLM runs a model on it"):
        tls.assert_route_list(proxy_server.app)


# --- upstream's refusal of a request body that repeats a long value ---

URL_BEFORE, URL_AFTER = tls.REFUSAL_SENTENCES[0]
REFERENCE_BEFORE, REFERENCE_AFTER = tls.REFUSAL_SENTENCES[1]
# Made-up key material: the line between the two marks is letters, not a key.
MADE_UP_BLOCK = "-----BEGIN RSA PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END RSA PRIVATE KEY-----"
MANY_WORDS = "word " * 400
LONG_VALUES = {
    "words": "http://" + MANY_WORDS,
    "quotes inside": "http://it's 'a' \"b\" " + MANY_WORDS + "'",
    "a quote at each end": "'http://" + MANY_WORDS + "'",
    "the closing sentence inside": "http://a" + URL_AFTER + MANY_WORDS,
    "the opening sentence inside": "http://" + MANY_WORDS + URL_BEFORE + "x",
    "both sentences inside": URL_AFTER + MANY_WORDS + URL_BEFORE,
    "several lines": "http://a\n" + MANY_WORDS + "\nb",
    "a key block": "http://a " + MADE_UP_BLOCK + MANY_WORDS,
    "a key block at the start": MADE_UP_BLOCK + MANY_WORDS,
    "a key block at the end": "http://" + MANY_WORDS + MADE_UP_BLOCK,
    "a key block without its end": "http://" + MANY_WORDS + MADE_UP_BLOCK[:70],
    "a URL with a password": "http://user:hunter2word@db.example.org/" + MANY_WORDS,
    "an object as text": json.dumps({"type": "service_account", "private_key_id": "0123abcd", "a": [MANY_WORDS]}),
    "a list as text": json.dumps([MANY_WORDS, {"a": "http://b"}]),
    "no blanks": "http://" + "a" * 5000,
}


def _left_out(count: int) -> str:
    return f"({count:,} characters left out)"


@pytest.mark.parametrize("value", LONG_VALUES)
def test_a_long_refused_value_is_left_out_and_its_length_stands_in_its_place(value):
    refused = LONG_VALUES[value]
    assert tls.without_the_value(URL_BEFORE + refused + URL_AFTER) == URL_BEFORE + _left_out(len(refused)) + URL_AFTER
    # The sentence that names its value without quotes.
    assert (
        tls.without_the_value(REFERENCE_BEFORE + refused + REFERENCE_AFTER)
        == REFERENCE_BEFORE + _left_out(len(refused)) + REFERENCE_AFTER
    )


def test_the_reason_and_the_advice_of_a_long_refusal_stay():
    short = tls.without_the_value(URL_BEFORE + LONG_VALUES["a key block"] + URL_AFTER)
    assert short.startswith("Rejected Request: URL-valued fallback destination '(2,")
    assert short.endswith("' is not allowed. " + URL_AFTER.split(". ", 1)[1]) and "api_base" in short
    assert len(short) < 300 and "PRIVATE KEY" not in short and "word" not in short


@pytest.mark.parametrize(
    "text",
    [
        "Rejected Request: another sentence about '" + MANY_WORDS + "' and what to do.",
        URL_BEFORE + MANY_WORDS,
        URL_BEFORE + MANY_WORDS + URL_AFTER + " More.",
        MANY_WORDS + URL_AFTER,
        "rejected request: " + MANY_WORDS + REFERENCE_AFTER,
        MADE_UP_BLOCK[:70] + MANY_WORDS,
        MANY_WORDS + MADE_UP_BLOCK,
        # The two parts of a sentence with one blank between them, where each needs its own.
        REFERENCE_BEFORE + REFERENCE_AFTER[1:],
    ],
)
def test_a_long_refusal_with_other_words_is_answered_with_its_length_only(text):
    assert tls.without_the_value(text) == f"{tls.REFUSAL_OTHER} ({len(text):,} characters left out)."


MADE_UP_NAMES = {
    "a key of a fallback entry": (lambda name: {"fallbacks": [{"model": "fallback-row", name: 1}]}, "fallbacks[].", ""),
    "a key of a saved fallback entry": (
        lambda name: {"router_settings": {"fallbacks": [{"model": "fallback-row", name: 1}]}},
        "router_settings.fallbacks[].",
        "",
    ),
    "a canned answer at the root": (lambda name: {name: 1}, "", tls.MOCK_PREFIX),
    "a canned answer in extra_body": (lambda name: {"extra_body": {name: 1}}, "extra_body.", tls.MOCK_PREFIX),
}


@pytest.mark.parametrize("place", MADE_UP_NAMES)
def test_a_refused_name_the_client_made_up_is_reported_by_its_beginning(place):
    body, prefix, start = MADE_UP_NAMES[place]
    route = "/key/update" if "saved" in place else "/v1/chat/completions"
    whole = (start + "n" * tls.MAX_REPORTED_NAME)[: tls.MAX_REPORTED_NAME]
    assert tls.refused_field({**_chat("m"), **body(whole)}, auth_utils, route) == prefix + whole
    long = start + MANY_WORDS + MADE_UP_BLOCK
    reported = tls.refused_field({**_chat("m"), **body(long)}, auth_utils, route)
    assert reported == prefix + long[: tls.MAX_REPORTED_NAME]
    assert len(tls.refusal_message(reported)) < 400


def test_every_listed_name_is_reported_whole():
    listed = (
        *tls.REFUSED_FIELDS,
        *tls.SELECTOR_FIELDS,
        *tls.CALL_ARGUMENT_FIELDS,
        *tls.TIMEOUT_FIELDS,
        *tls.control_fields(),
    )
    assert max(len(name) for name in listed) < tls.MAX_REPORTED_NAME
    assert len(tls.MOCK_OPT_IN) < tls.MAX_REPORTED_NAME and tls.MAX_HEADER_NAME < tls.MAX_REPORTED_NAME


URL_VALUED_FALLBACKS = {
    "a name in the list": lambda url: {"fallbacks": [url]},
    "after another name": lambda url: {"fallbacks": ["fallback-row", url]},
    "an entry": lambda url: {"fallbacks": [{"model": url}]},
    "in a group": lambda url: {"fallbacks": [{"dead-row": [url]}]},
    "for a context window": lambda url: {"context_window_fallbacks": [url]},
    "for a context window, in a group": lambda url: {"context_window_fallbacks": [{"dead-row": [url]}]},
    "for a content policy": lambda url: {"content_policy_fallbacks": [{"model": url}]},
    "in an entry of an entry": lambda url: {"fallbacks": [{"model": "fallback-row", "fallbacks": [url]}]},
    "the first of two": lambda url: {"fallbacks": [url, "https://other.example/" + MANY_WORDS]},
    "in two lists": lambda url: {"fallbacks": [url], "context_window_fallbacks": ["https://other.example/x"]},
}


def _refusal_of(body: dict, check=None, settings=None) -> ValueError:
    with pytest.raises(ValueError) as refused:
        (check or auth_utils.is_request_body_safe)(
            request_body=body, general_settings=settings or {}, llm_router=None, model="m"
        )
    assert type(refused.value) is ValueError and len(refused.value.args) == 1
    return refused.value


@pytest.mark.parametrize("form", URL_VALUED_FALLBACKS)
@pytest.mark.parametrize("value", ["words", "quotes inside", "the closing sentence inside", "a key block", "no blanks"])
def test_upstreams_refusal_of_a_url_valued_fallback_keeps_its_words_without_a_long_value(form, value):
    """The sentence is upstream's own. If the first part fails after a base update, upstream changed its words:
    ``REFUSAL_SENTENCES`` has to follow, or a long refusal of this kind is answered with its length only."""
    url = "https://made-up.example/v1"
    assert _refusal_of({**_chat("m"), **URL_VALUED_FALLBACKS[form](url)}).args[0] == URL_BEFORE + url + URL_AFTER
    long = "https://made-up.example/" + LONG_VALUES[value]
    refusal = _refusal_of({**_chat("m"), **URL_VALUED_FALLBACKS[form](long)})
    assert refusal.args[0] == URL_BEFORE + _left_out(len(long)) + URL_AFTER
    assert refusal.__context__ is None and refusal.__cause__ is None  # the long text is not kept with it


def test_upstreams_refusal_that_names_a_key_of_the_request_has_the_listed_words():
    """Upstream reaches this sentence only with ``allow_client_side_credentials``, which the gateway does not set."""
    upstream = auth_utils.is_request_body_safe.__wrapped__
    opted_in = {"allow_client_side_credentials": True}
    for name in ("made_up_name", "a name with 'quotes' and blanks", MANY_WORDS + MADE_UP_BLOCK):
        body = {**_chat("m"), "user_config": {"default_litellm_params": {name: "os.environ/MADE_UP_NAME"}}}
        assert _refusal_of(body, upstream, opted_in).args[0] == REFERENCE_BEFORE + name + REFERENCE_AFTER
        assert "user_config is not allowed in request body" in _refusal_of(body, upstream).args[0]


def test_a_refusal_of_upstreams_check_is_shortened_where_it_is_raised():
    long = URL_BEFORE + MANY_WORDS + URL_AFTER
    at_the_limit = URL_BEFORE + "a" * (tls.REFUSAL_LIMIT - len(URL_BEFORE) - len(URL_AFTER)) + URL_AFTER
    over_the_limit = "a" * (tls.REFUSAL_LIMIT + 1 - len(URL_BEFORE) - len(URL_AFTER))
    other = "Rejected Request: other words " + MANY_WORDS
    raised = {}

    def original(*args, **kwargs):
        raise raised["error"]

    guarded = tls._guard(original, auth_utils)
    for error, text in (
        (ValueError(long), URL_BEFORE + _left_out(len(MANY_WORDS)) + URL_AFTER),
        (ValueError(at_the_limit), None),
        (ValueError(at_the_limit.replace("'a", "'aa", 1)), URL_BEFORE + _left_out(len(over_the_limit)) + URL_AFTER),
        (ValueError(other), f"{tls.REFUSAL_OTHER} ({len(other):,} characters left out)."),
        (ValueError(long, "second"), None),
        (ValueError(), None),
        (ValueError(len(long)), None),
        (KeyError(long), None),
        (type("Other", (ValueError,), {})(long), None),
    ):
        raised["error"] = error
        with pytest.raises(type(error)) as caught:
            guarded(request_body={})
        if text is None:
            assert caught.value is error
        else:
            assert caught.value.args == (text,) and caught.value.__context__ is None
    assert len(at_the_limit) == tls.REFUSAL_LIMIT
