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
        self.hits = hits
        # The headers of each request, names in lower case.
        self.headers = headers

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
    for field in ("api_key", "fallbacks[].api_key", "extra_body.api_key"):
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
    assert all(tls._is_allowed_header(name, value) for name, value in ALLOWED_HEADERS.items())
    assert not any(tls._is_allowed_header(name, "x") for name in HEADER_NAMES)


@on_one_loop
@pytest.mark.parametrize("name", HEADER_NAMES)
@pytest.mark.parametrize("field", tls.HEADER_FIELDS)
async def test_a_header_that_is_not_an_allowed_one_is_refused(gateway, field, name):
    body = {**_chat("openai-row"), field: {"anthropic-beta": "b-1", name: "x"}}
    response, builds, hits = await gateway.post("/v1/chat/completions", body)
    _assert_refused(response, f"{field}.{name}")
    assert builds == [] and hits == 0


def test_the_refusal_of_a_header_names_the_ones_a_request_can_set():
    names = "anthropic-beta, anthropic-version, openai-beta, x-stainless-*"
    for field in ("extra_headers.Host", "fallbacks[].headers.Cookie", "extra_body.default_headers.X-Trace"):
        assert tls.refusal_message(field).endswith(f"The header names a request can set there are: {names}.")
    for field in ("provider_specific_header", "ssl_verify", "The custom-llm-provider header"):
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
    "as JSON text": ({"extra_headers": '{"Host": "other.test"}'}, "extra_headers.Host"),
    "as a list of pairs": (
        {"extra_headers": [["anthropic-beta", "b-1"], ["Host", "other.test"]]},
        "extra_headers.Host",
    ),
    "as a list of pairs, in JSON text": ({"headers": '[["authorization", "Bearer x"]]'}, "headers.authorization"),
    "a pair written as an object": ({"extra_headers": [{"Host": 1, "other.test": 2}]}, "extra_headers.Host"),
    "with spaces around the name": ({"extra_headers": {" Host ": "other.test"}}, "extra_headers.Host"),
    "an allowed name with spaces around it": (
        {"extra_headers": {" anthropic-beta": "b-1"}},
        "extra_headers.anthropic-beta",
    ),
    "a name that is not text": ({"extra_headers": [[5, "x"]]}, "extra_headers.5"),
    "a pair with no name": ({"extra_headers": [[]]}, "extra_headers.None"),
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
    "a fallback entry": (
        {"fallbacks": [{"model": "fallback-row", "extra_headers": {"Authorization": "Bearer x"}}]},
        "fallbacks[].extra_headers.Authorization",
    ),
    "a fallback entry, another name": (
        {"fallbacks": [{"model": "fallback-row", "extra_headers": {"Content-Length": "5"}}]},
        "fallbacks[].extra_headers.Content-Length",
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
async def test_an_allowed_header_given_as_a_pair_reaches_the_backend(gateway):
    body = {**_chat("openai-row"), "extra_headers": [["anthropic-beta", "b-1"]]}
    response, _, hits = await gateway.post("/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    assert hits == 1 and gateway.backend.headers[0].get("anthropic-beta") == "b-1"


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
    # One entry per group of providers the headers are meant for.
    entries = written[0] if isinstance(written[0], list) else [written[0]]
    assert entries and all(entry["extra_headers"] == sent for entry in entries), written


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
def test_a_saved_fallback_entry_cannot_carry_a_refused_header(route):
    settings = {"context_window_fallbacks": [{"model": "other", "extra_headers": {"Host": "other.test"}}]}
    with pytest.raises(ProxyException) as raised:
        _check({"router_settings": settings}, route)
    assert raised.value.param == "router_settings.fallbacks[].extra_headers.Host"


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
        ({"model": "m", "extra_headers": []}, None),
        ({"model": "m", "extra_headers": "{}"}, None),
        ({"model": "m", "extra_headers": "not json"}, "extra_headers"),
        ({"model": "m", "extra_headers": True}, "extra_headers"),
        ({"model": "m", "extra_headers": ["Host"]}, None),
        ({"model": "m", "extra_headers": ["TE"]}, "extra_headers.T"),
        ({"model": "m", "extra_headers": [["Host", "x"]]}, "extra_headers.Host"),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], "a-name"]}, None),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], []]}, "extra_headers.None"),
        ({"model": "m", "extra_headers": [["anthropic-beta"]]}, "extra_headers.anthropic-beta"),
        ({"model": "m", "extra_headers": [["anthropic-beta", "x"], None]}, "extra_headers"),
        ({"model": "m", "extra_headers": [{"api-key": 1, "x": 2}]}, "extra_headers.api-key"),
        ({"model": "m", "headers": "[1, 2"}, "headers"),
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
        ({"model": "m", "fallbacks": [{"model": "other", "headers": {"api-key": "x"}}]}, "fallbacks[].headers.api-key"),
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
    with pytest.raises(RuntimeError, match="names the provider through custom-llm-provider is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_the_request_check_refuses_too_late(monkeypatch):
    """The refusal must come before anything is awaited: the request size, the IP check, the key lookup."""
    guarded = auth_utils.pre_db_read_auth_checks

    async def awaits_first(*args, **kwargs):
        await asyncio.sleep(0)
        return await guarded(*args, **kwargs)

    _replace_everywhere(monkeypatch, "pre_db_read_auth_checks", awaits_first)
    with pytest.raises(RuntimeError, match="names the provider through custom-llm-provider is not refused"):
        tls.assert_installed()


def test_assert_installed_fails_when_only_the_path_is_let_through(monkeypatch):
    guarded = auth_utils.pre_db_read_auth_checks

    async def header_only(*args, **kwargs):
        if tls.PROVIDER_HEADER in kwargs["request"].headers:
            return await guarded(*args, **kwargs)
        return True

    _replace_everywhere(monkeypatch, "pre_db_read_auth_checks", header_only)
    with pytest.raises(RuntimeError, match="names the provider through provider is not refused"):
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
    # a list of header names to forward, which sets no header and is never refused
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


def _declared(route) -> set[str]:
    """The scoped names the handler of ``route`` declares: query and form parameters, body fields."""
    from fastapi.dependencies.utils import get_flat_dependant

    flat = get_flat_dependant(route.dependant)
    names = {name for param in (*flat.query_params, *flat.body_params) for name in (param.name, param.alias)}
    embedded = len(flat.body_params) > 1
    for param in flat.body_params:
        if not embedded and not getattr(param.field_info, "embed", False):
            names |= _body_fields(param.field_info.annotation)
    return names & set(SCOPED_NAMES)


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
