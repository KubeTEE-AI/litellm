# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import bittensor as bt
import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "kubetee-litellm-overlay"))
import kubetee_gamma_hotkey_auth as hotkey_auth
from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

NATIVE_CREDENTIAL_HEADERS = frozenset(
    {
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "ocp-apim-subscription-key",
        "x-litellm-api-key",
    }
)
DERIVED_KEY = "sk-synthetic-mapped-key"
PUBLIC_BASE_URL = "https://llm.gateway.test"
RECONCILER_URL = "https://reconciler.test"


def native_openapi():
    """A small spec in the shape LiteLLM 1.110.2 generates (inline LLM bodies, $ref responses)."""
    api_key = [{"APIKeyHeader": []}]
    header_param = {"name": "x-litellm-api-key", "in": "header", "required": False, "schema": {"type": "string"}}

    def llm(operation_id, required, response=None):
        return {
            "operationId": operation_id,
            "summary": "native summary",
            "description": "Native description.",
            "security": api_key,
            "parameters": [header_param],
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "required": required,
                            "properties": {name: {"type": "string"} for name in required},
                        }
                    }
                },
            },
            "responses": {
                "200": {
                    "description": "Successful Response",
                    "content": {"application/json": {"schema": response or {}}},
                },
                "422": {
                    "description": "Validation Error",
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}},
                },
            },
        }

    def bodyless(operation_id, method_parameters=()):
        """A native route documented without a request body or answer schema (images, videos in 1.112.9)."""
        return {
            "operationId": operation_id,
            "security": api_key,
            "parameters": [*method_parameters, header_param],
            "responses": {"200": {"description": "Successful Response", "content": {"application/json": {"schema": {}}}}},
        }

    video_id = {"name": "video_id", "in": "path", "required": True, "schema": {"type": "string"}}
    model_query = {"name": "model", "in": "query", "required": False, "schema": {"type": "string"}}

    return {
        "openapi": "3.1.0",
        "info": {"title": "LiteLLM API", "version": "1.110.2"},
        "paths": {
            "/v1/chat/completions": {"post": llm("chat_completion_v1_chat_completions_post", ["model", "messages"])},
            "/v1/responses": {"post": llm("responses_api_v1_responses_post", ["model", "input"])},
            "/v1/messages": {
                "post": {
                    "operationId": "anthropic_response_v1_messages_post",
                    "security": api_key,
                    "responses": {"200": {"description": "Successful Response"}},
                }
            },
            "/v1/embeddings": {"post": llm("embeddings_v1_embeddings_post", ["model"])},
            "/v1/systemone": {
                "post": llm(
                    "systemone_v1_systemone_post",
                    ["state", "questions", "model"],
                    {"$ref": "#/components/schemas/DecisionsResponse"},
                )
            },
            "/v1/decisions": {
                "post": llm(
                    "decisions_v1_decisions_post",
                    ["input", "questions", "model"],
                    {"$ref": "#/components/schemas/OpenAIDecisionResponse"},
                )
            },
            "/v1/images/generations": {"post": bodyless("image_generation_v1_images_generations_post", [model_query])},
            "/v1/images/edits": {"post": bodyless("image_edit_api_v1_images_edits_post")},
            "/v1/videos": {
                "get": bodyless("video_list_v1_videos_get"),
                "post": bodyless("video_generation_v1_videos_post"),
            },
            "/v1/videos/{video_id}": {"get": bodyless("video_status_v1_videos__video_id__get", [video_id])},
            "/v1/videos/{video_id}/content": {
                "get": bodyless("video_content_v1_videos__video_id__content_get", [video_id])
            },
            "/v1/videos/{video_id}/remix": {"post": bodyless("video_remix_v1_videos__video_id__remix_post", [video_id])},
            "/v1/models": {
                "get": {
                    "operationId": "model_list_v1_models_get",
                    "security": api_key,
                    "parameters": [
                        {"name": "team_id", "in": "query", "required": False, "schema": {"type": "string"}},
                        header_param,
                    ],
                    "responses": {
                        "200": {
                            "description": "Successful Response",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ModelList"}}},
                        }
                    },
                }
            },
            "/key/generate": {
                "post": {
                    "operationId": "generate_key_fn_key_generate_post",
                    "security": api_key,
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/GenerateKeyRequest"}}}
                    },
                    "responses": {"200": {"description": "ok"}},
                }
            },
            "/team/new": {"post": {"operationId": "new_team", "responses": {"200": {"description": "ok"}}}},
        },
        "components": {
            "schemas": {
                "ModelList": {
                    "type": "object",
                    "properties": {"data": {"items": {"$ref": "#/components/schemas/ModelCard"}}},
                },
                "ModelCard": {"type": "object", "properties": {"id": {"type": "string"}}},
                "DecisionsResponse": {"type": "object", "properties": {"answers": {"type": "object"}}},
                "OpenAIDecisionResponse": {"type": "object", "properties": {"answers": {"type": "array"}}},
                "HTTPValidationError": {"type": "object"},
                "GenerateKeyRequest": {"type": "object", "properties": {"team_id": {"type": "string"}}},
                "NewTeamRequest": {"type": "object"},
            },
            "securitySchemes": {"APIKeyHeader": {"type": "apiKey", "in": "header", "name": "x-litellm-api-key"}},
        },
    }


def public_hubs():
    """LiteLLM's public hub bodies, shaped as /public/model_hub, mcp_hub, skill_hub and agent_hub answer them."""
    return {
        "model_hub": (
            200,
            [
                {
                    "model_group": "synthetic/chat-model",
                    "mode": None,
                    "max_input_tokens": 1000,
                    "max_output_tokens": 100,
                    "input_cost_per_token": 2e-06,
                    "output_cost_per_token": 8e-06,
                    "deployment_pricing": [
                        {
                            "provider": "openai",
                            "costs": {
                                "input_cost_per_token": 2e-06,
                                "cache_read_input_token_cost": 2e-07,
                                "output_cost_per_token": 8e-06,
                            },
                            "tiered_pricing": [],
                        },
                        {
                            "provider": "openai",
                            "costs": {
                                "input_cost_per_token": 2e-06,
                                "cache_read_input_token_cost": 2e-07,
                                "output_cost_per_token": 8e-06,
                            },
                            "tiered_pricing": [],
                        },
                    ],
                },
                {
                    "model_group": "synthetic/embedding-model",
                    "mode": "embedding",
                    "max_input_tokens": 512,
                    "max_output_tokens": None,
                    "input_cost_per_token": 5e-09,
                    "output_cost_per_token": 0.0,
                    "deployment_pricing": [],
                },
            ],
        ),
        "mcp_hub": (
            200,
            [
                {
                    "server_id": "1",
                    "name": "per-call",
                    "alias": "per_call",
                    "transport": "http",
                    "mcp_info": {"description": "Fixed price", "mcp_server_cost_info": {"default_cost_per_query": 0.01}},
                },
                {
                    "server_id": "2",
                    "name": "credits",
                    "server_name": "credits",
                    "transport": "http",
                    "mcp_info": {
                        "mcp_server_cost_info": {
                            "credit_rate_usd": 0.0003,
                            "response_cost_field": "creditsUsed",
                            "fallback_credits_by_tool": {"map": 1},
                            "tool_name_to_cost_per_query": {"status": 0.0},
                        },
                    },
                },
                {
                    "server_id": "3",
                    "name": "reported",
                    "transport": "http",
                    "mcp_info": {"mcp_server_cost_info": {"response_cost_field": "cost_usd"}},
                },
                {"server_id": "4", "name": "free-server", "transport": "http", "mcp_info": {"is_public": True}},
            ],
        ),
        "skill_hub": (200, {"plugins": [{"id": "p", "name": "synthetic-skill", "version": "1.0.0"}], "count": 1}),
        "agent_hub": (200, [{"name": "synthetic-agent", "url": "https://llm.gateway.test/a2a/agent-1"}]),
    }


class SignedGatewayFixture:
    receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-receiver").ss58_address
    caller = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-sender")
    other = bt.sp_core.Keypair.create_from_uri("//Gamma-only-other-sender")
    now_ns = 2_000_000_000_000

    def __init__(self):
        self.nonces = bt.http_auth.InMemoryNonceStore()
        self.verifications = []
        self.derivations = []
        self.forwarded = []
        self.reconciler_response = httpx.Response(200, json={"token": "a" * 64, "status": "ok"})
        self.openapi_calls = 0
        self.native_spec = native_openapi()
        self.teams = {}
        self.team_info_requests = []
        self.hubs = public_hubs()
        self.hub_requests = []
        self.hub_needs_lifespan_state = False

    def headers(self, method: str, path: str, body: bytes, keypair=None):
        return bt.http_auth.sign(
            keypair or self.caller,
            method=method,
            path=path,
            body=body,
            receiver_ss58=self.receiver,
            nonce_ns=self.now_ns,
        )

    def raw_headers(self, method: str, path: str, body: bytes):
        return [(name.lower().encode(), value.encode()) for name, value in self.headers(method, path, body).items()]

    async def verify(self, method, target, headers, body):
        self.verifications.append((method, target, body))
        caller = await asyncio.to_thread(
            bt.http_auth.verify,
            headers,
            body,
            method=method,
            path=target,
            self_hotkey_ss58=self.receiver,
            expected_crypto_type=bt.sp_core.CRYPTO_SR25519,
            nonce_store=self.nonces,
            now_ns=self.now_ns,
        )
        return caller.hotkey_ss58

    def derive(self, hotkey: str) -> str:
        self.derivations.append(hotkey)
        return DERIVED_KEY if hotkey == self.caller.ss58_address else f"sk-derived-{len(hotkey)}"

    def reconciler_client(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.forwarded.append(request)
            response = self.reconciler_response
            if isinstance(response, Exception):
                raise response
            return response

        return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)

    def openapi(self):
        self.openapi_calls += 1
        return self.native_spec


def middleware_options(fixture, **overrides):
    options = {
        "verify_identity": fixture.verify,
        "key_for_hotkey": fixture.derive,
        "receiver_hotkey": fixture.receiver,
        "netuid": 90,
        "reconciler_url": RECONCILER_URL,
        "reconciler_client": fixture.reconciler_client,
        "public_base_url": PUBLIC_BASE_URL,
        "native_credential_headers": lambda: NATIVE_CREDENTIAL_HEADERS | {"x-runtime-native-key"},
        "openapi_source": fixture.openapi,
    }
    options.update(overrides)
    return options


def native_application(fixture: SignedGatewayFixture, **overrides):
    app = FastAPI()

    @app.post("/embeddings")
    async def embeddings(request: Request):
        assert request.headers["authorization"] == f"Bearer {DERIVED_KEY}"
        return JSONResponse({"model": "synthetic-test-model", "body": (await request.body()).decode()})

    @app.post("/headers")
    async def headers_route(request: Request):
        return JSONResponse(
            {
                "authorization": request.headers.get("authorization"),
                "x_litellm_api_key": request.headers.get("x-litellm-api-key"),
                "x_goog_api_key": request.headers.get("x-goog-api-key"),
                "ocp_apim_subscription_key": request.headers.get("ocp-apim-subscription-key"),
                "x_runtime_native_key": request.headers.get("x-runtime-native-key"),
                "x_mcp_servers": request.headers.get("x-mcp-servers"),
                "bt_hotkey": request.headers.get("x-bittensor-hotkey"),
                "bt_signature": request.headers.get("x-bittensor-signature"),
            }
        )

    @app.post("/signed-stream")
    async def signed_stream(request: Request):
        body = await request.body()

        async def chunks():
            yield body[:7]
            await asyncio.sleep(0)
            yield body[7:]

        return StreamingResponse(chunks())

    @app.post("/v1/chat/completions")
    async def sse_chat(request: Request):
        assert request.headers["authorization"] == f"Bearer {DERIVED_KEY}"

        async def events():
            for index in range(3):
                yield f'data: {{"index": {index}}}\n\n'.encode()
                await asyncio.sleep(0)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/team/info")
    async def team_info(request: Request, team_id: str):
        fixture.team_info_requests.append((dict(request.headers), team_id))
        authorization = request.headers.get("authorization", "")
        status, payload = fixture.teams.get(
            (authorization, team_id), (401, {"error": {"type": "auth_error", "message": "Invalid key"}})
        )
        if isinstance(payload, bytes):
            return Response(content=payload, status_code=status, media_type="application/json")
        return JSONResponse(payload, status_code=status)

    @app.get("/public/{hub}")
    async def public_hub(hub: str, request: Request):
        fixture.hub_requests.append(hub)
        if fixture.hub_needs_lifespan_state and request.scope.get("state", {}).get("database") is None:
            return JSONResponse({"detail": "The proxy lifespan did not publish a Database"}, status_code=500)
        status, payload = fixture.hubs.get(hub, (404, {"detail": "Not Found"}))
        return JSONResponse(payload, status_code=status)

    @app.websocket("/ws")
    async def websocket_route(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_json(
            {
                "authorization": websocket.headers.get("authorization"),
                "litellm_key": websocket.headers.get("x-litellm-api-key"),
            }
        )
        await websocket.close()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def catch_all(path: str, request: Request):
        return JSONResponse(
            {"native_path": f"/{path}", "authorization": request.headers.get("authorization")},
            headers={"x-native-response": "preserved"},
        )

    app.add_middleware(GammaHotkeyMiddleware, **middleware_options(fixture, **overrides))
    return app


async def call(app, method, target, *, content=b"", headers=None):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        return await client.request(method, target, content=content, headers=headers or {})


async def signed_call(fixture, app, method, target, content=b"", extra_headers=None, keypair=None):
    headers = {**fixture.headers(method, target, content, keypair), **(extra_headers or {})}
    return await call(app, method, target, content=content, headers=headers)


async def asgi_http_request(app, *, method, path, headers, chunks=(b"",)):
    request_messages = iter(
        [
            {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
            for index, chunk in enumerate(chunks)
        ]
    )
    received = []
    sent = []

    async def receive():
        message = next(request_messages, {"type": "http.disconnect"})
        received.append(message)
        return message

    async def send(message):
        sent.append(message)

    raw_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": raw_path,
        "raw_path": raw_path.encode(),
        "query_string": query.encode(),
        "headers": headers,
        "server": ("gateway.test", 443),
        "client": ("client.test", 1234),
        "root_path": "",
    }
    await app(scope, receive, send)
    return sent, received


async def asgi_websocket_handshake(app, headers, *, http_response=False, path="/ws"):
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers,
        "scheme": "wss",
        "server": ("gateway.test", 443),
        "client": ("client.test", 1234),
        "subprotocols": [],
        "extensions": {"websocket.http.response": {}} if http_response else {},
    }
    await app(scope, receive, send)
    return sent


def middleware_around(fixture, app, **overrides):
    return GammaHotkeyMiddleware(app=app, **middleware_options(fixture, **overrides))


def body_of(sent):
    return b"".join(message.get("body", b"") for message in sent)


# sk- and unsigned traffic is native and untouched -----------------------------------------------


def native_control_application(credential_headers=NATIVE_CREDENTIAL_HEADERS):
    async def unexpected_callback(*args):
        raise AssertionError("native traffic must not invoke Gamma callbacks")

    def unexpected_sync(*args):
        raise AssertionError("native traffic must not invoke Gamma callbacks")

    app = FastAPI()

    @app.post("/native")
    async def native_stream(request: Request):
        body = await request.body()
        return StreamingResponse(
            iter((body[:7], body[7:])),
            headers={
                "x-seen-authorization": request.headers.get("authorization", ""),
                "x-seen-litellm-key": request.headers.get("x-litellm-api-key", ""),
            },
        )

    @app.get("/native")
    async def native_get():
        return Response(content=b"native-get-response")

    @app.post("/key/generate")
    async def native_key_generate(request: Request):
        return JSONResponse(
            {"error": {"type": "auth_error", "message": "native refusal"}},
            status_code=401,
            headers={"x-seen-authorization": request.headers.get("authorization", "")},
        )

    @app.post("/v1/chat/completions")
    async def native_budget():
        return JSONResponse({"error": {"type": "budget_exceeded", "message": "Budget has been exceeded!"}}, 402)

    app.add_middleware(
        GammaHotkeyMiddleware,
        verify_identity=unexpected_callback,
        key_for_hotkey=unexpected_sync,
        receiver_hotkey="native-control-receiver",
        netuid=90,
        reconciler_url=RECONCILER_URL,
        reconciler_client=unexpected_sync,
        public_base_url=PUBLIC_BASE_URL,
        native_credential_headers=lambda: credential_headers,
        openapi_source=unexpected_sync,
    )
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header", "value"),
    [("authorization", "Bearer sk-native-key"), ("x-litellm-api-key", "sk-native-secondary-key")],
)
async def test_sk_credentials_preserve_streaming_and_body_without_gamma_callbacks(header, value):
    payload = b'{"model":"native-model","input":"unchanged native bytes"}'
    response = await call(native_control_application(), "POST", "/native", content=payload, headers={header: value})

    assert response.status_code == 200, response.text
    assert response.content == payload
    assert response.headers["x-seen-authorization"] == (value if header == "authorization" else "")
    assert response.headers["x-seen-litellm-key"] == (value if header == "x-litellm-api-key" else "")


@pytest.mark.asyncio
async def test_request_without_payment_headers_passes_through_without_gamma_callbacks():
    response = await call(native_control_application(), "GET", "/native")

    assert response.status_code == 200, response.text
    assert response.content == b"native-get-response"


@pytest.mark.asyncio
async def test_sk_key_management_stays_native_and_is_not_forwarded():
    response = await call(
        native_control_application(),
        "POST",
        "/key/generate",
        content=b'{"key_alias":"x"}',
        headers={"Authorization": "Bearer sk-agent"},
    )

    assert response.status_code == 401
    assert response.json() == {"error": {"type": "auth_error", "message": "native refusal"}}
    assert response.headers["x-seen-authorization"] == "Bearer sk-agent"


@pytest.mark.asyncio
async def test_sk_budget_refusal_keeps_the_native_body():
    response = await call(
        native_control_application(),
        "POST",
        "/v1/chat/completions",
        content=b"{}",
        headers={"Authorization": "Bearer sk-agent"},
    )

    assert response.status_code == 402
    assert response.json() == {"error": {"type": "budget_exceeded", "message": "Budget has been exceeded!"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_type", ["lifespan", "http"])
async def test_native_header_provider_is_not_called_without_bt_headers(scope_type):
    fixture = SignedGatewayFixture()
    forwarded = []

    def provider():
        raise AssertionError("provider must not be called for this scope")

    async def downstream(scope, receive, send):
        forwarded.append(scope)

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {"type": scope_type, "headers": [], "path": "/v1/models", "method": "GET"}
    await middleware_around(fixture, downstream, native_credential_headers=provider)(scope, receive, send)

    assert forwarded == [scope]


@pytest.mark.parametrize(
    ("header", "value"),
    [("authorization", "Bearer native-websocket-key"), ("x-litellm-api-key", "native-websocket-secondary")],
)
def test_native_websocket_credentials_pass_through_without_signed_verification(header, value):
    fixture = SignedGatewayFixture()
    with TestClient(native_application(fixture)) as client:
        with client.websocket_connect("/ws", headers={header: value}) as websocket:
            message = websocket.receive_json()

    assert message == {
        "authorization": value if header == "authorization" else None,
        "litellm_key": value if header == "x-litellm-api-key" else None,
    }
    assert fixture.verifications == []
    assert fixture.derivations == []


# btauth/1 verification and injection ------------------------------------------------------------


@pytest.mark.asyncio
async def test_signed_hotkey_uses_native_bearer_authorization_on_a_paid_route():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"signed"}'
    response = await signed_call(fixture, native_application(fixture), "POST", "/embeddings", payload)

    assert response.status_code == 200, response.text
    assert response.json() == {"model": "synthetic-test-model", "body": payload.decode()}
    assert fixture.verifications == [("POST", "/embeddings", payload)]
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.asyncio
async def test_signed_request_strips_every_caller_credential_and_bt_header():
    fixture = SignedGatewayFixture()
    payload = b'{"headers":true}'
    response = await signed_call(
        fixture,
        native_application(fixture),
        "POST",
        "/headers",
        payload,
        extra_headers={
            "Authorization": "Bearer sk-caller-supplied",
            "x-litellm-api-key": "sk-caller-secondary",
            "x-goog-api-key": "caller-google",
            "Ocp-Apim-Subscription-Key": "caller-azure",
            "x-runtime-native-key": "caller-runtime",
            "x-mcp-servers": "kept-non-credential",
        },
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "authorization": f"Bearer {DERIVED_KEY}",
        "x_litellm_api_key": None,
        "x_goog_api_key": None,
        "ocp_apim_subscription_key": None,
        "x_runtime_native_key": None,
        "x_mcp_servers": "kept-non-credential",
        "bt_hotkey": None,
        "bt_signature": None,
    }


@pytest.mark.asyncio
async def test_signed_mapping_replaces_authorization_when_provider_omits_it():
    fixture = SignedGatewayFixture()

    async def downstream(scope, receive, send):
        forwarded_headers = scope["headers"]
        response = JSONResponse(
            {
                "authorization_values": [
                    value.decode() for name, value in forwarded_headers if name == b"authorization"
                ],
                "bt_headers": [name.decode() for name, _ in forwarded_headers if name.startswith(b"x-bittensor-")],
            }
        )
        await response(scope, receive, send)

    headers = fixture.raw_headers("POST", "/headers", b"payload")
    headers.append((b"authorization", b"Bearer sk-caller"))
    sent, _ = await asgi_http_request(
        middleware_around(
            fixture, downstream, native_credential_headers=lambda: NATIVE_CREDENTIAL_HEADERS - {"authorization"}
        ),
        method="POST",
        path="/headers",
        headers=headers,
        chunks=(b"payload",),
    )

    assert sent[0]["status"] == 200, sent
    assert json.loads(body_of(sent)) == {"authorization_values": [f"Bearer {DERIVED_KEY}"], "bt_headers": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["signature", "body", "query"])
async def test_tampered_signed_http_requests_are_rejected_as_unauthorized(attack):
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"signed"}'
    received_payload = payload
    target = "/embeddings?attempt=original"
    received_target = target
    headers = fixture.headers("POST", target, payload)
    if attack == "signature":
        headers["X-Bittensor-Signature"] = "00"
    elif attack == "body":
        received_payload = payload.replace(b"signed", b"forged")
    else:
        received_target = "/embeddings?attempt=tampered"
    response = await call(
        native_application(fixture), "POST", received_target, content=received_payload, headers=headers
    )

    assert response.status_code == 401, response.text
    assert response.json() == {"error": "gamma_auth_failed"}
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_signature_for_another_receiver_is_refused_before_verification():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model"}'
    other_receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-wrong-receiver").ss58_address
    headers = bt.http_auth.sign(
        fixture.caller,
        method="POST",
        path="/embeddings",
        body=payload,
        receiver_ss58=other_receiver,
        nonce_ns=fixture.now_ns,
    )
    response = await call(native_application(fixture), "POST", "/embeddings", content=payload, headers=headers)

    assert response.status_code == 401, response.text
    assert response.json() == {"error": "gamma_auth_failed"}
    assert fixture.verifications == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_exact_signed_query_target_is_accepted():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"signed-query"}'
    target = "/embeddings?variant=one%20two&variant=three"
    response = await signed_call(fixture, native_application(fixture), "POST", target, payload)

    assert response.status_code == 200, response.text
    assert response.json()["body"] == payload.decode()
    assert fixture.verifications == [("POST", target, payload)]


@pytest.mark.asyncio
async def test_nonce_replay_is_rejected_after_one_successful_request():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"one-shot"}'
    headers = fixture.headers("POST", "/embeddings", payload)
    app = native_application(fixture)
    first = await call(app, "POST", "/embeddings", content=payload, headers=headers)
    replay = await call(app, "POST", "/embeddings", content=payload, headers=headers)

    assert first.status_code == 200, first.text
    assert replay.status_code == 401, replay.text
    assert replay.json() == {"error": "gamma_auth_failed"}
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.asyncio
async def test_any_exception_class_named_auth_error_is_a_401():
    fixture = SignedGatewayFixture()

    class GammaAuthError(Exception):
        pass

    async def refuse(method, target, headers, body):
        raise GammaAuthError("stale nonce for db.internal")

    response = await signed_call(
        fixture, native_application(fixture, verify_identity=refuse), "POST", "/embeddings", b"{}"
    )

    assert response.status_code == 401
    assert response.json() == {"error": "gamma_auth_failed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raises", "empty", "not_a_string", "http_exception"])
async def test_unavailable_or_malformed_verifier_fails_closed_with_503(failure):
    fixture = SignedGatewayFixture()

    async def verifier(method, target, headers, body):
        if failure == "raises":
            raise RuntimeError("shared nonce store unavailable at redis.internal")
        if failure == "http_exception":
            raise HTTPException(status_code=418, detail="secret db.internal:5432")
        return "" if failure == "empty" else object()

    payload = b'{"model":"synthetic-test-model"}'
    response = await signed_call(
        fixture, native_application(fixture, verify_identity=verifier), "POST", "/embeddings", payload
    )

    assert response.status_code == 503, response.text
    assert response.json() == {"error": "gamma_auth_unavailable"}
    assert "internal" not in response.text
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_native_header_provider_failure_returns_safe_503_for_bt_request():
    fixture = SignedGatewayFixture()
    forwarded = []

    def provider():
        raise RuntimeError("native header registry unavailable")

    async def downstream(scope, receive, send):
        forwarded.append(scope)

    sent, _ = await asgi_http_request(
        middleware_around(fixture, downstream, native_credential_headers=provider),
        method="GET",
        path="/headers",
        headers=fixture.raw_headers("GET", "/headers", b""),
    )

    assert sent[0]["status"] == 503, sent
    assert json.loads(body_of(sent)) == {"error": "gamma_auth_unavailable"}
    assert forwarded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raises", "empty", "awaitable"])
async def test_key_derivation_failure_is_a_safe_503(failure):
    fixture = SignedGatewayFixture()

    def derive(hotkey):
        if failure == "raises":
            raise RuntimeError("secret backend host must not be exposed")
        if failure == "awaitable":
            return asyncio.sleep(0, result=DERIVED_KEY)
        return ""

    async def app(scope, receive, send):
        raise AssertionError("native app must not run without a derived key")

    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        middleware_around(fixture, app, key_for_hotkey=derive),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 503, sent
    assert json.loads(body_of(sent)) == {"error": "gamma_auth_unavailable"}
    assert b"secret backend" not in body_of(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["method", "percent_path", "stale_nonce", "future_nonce"])
async def test_wire_target_and_nonce_adversaries_are_rejected_by_real_sdk_verification(attack):
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"wire-target"}'
    method = "POST"
    signed_target = "/embeddings"
    received_target = signed_target
    nonce_ns = fixture.now_ns
    if attack == "method":
        method = "PUT"
    elif attack == "percent_path":
        signed_target = "/embeddings%2Fsigned"
        received_target = "/embeddings/signed"
    elif attack == "stale_nonce":
        nonce_ns -= 11_000_000_000
    else:
        nonce_ns += 3_000_000_000
    headers = [
        (name.lower().encode(), value.encode())
        for name, value in bt.http_auth.sign(
            fixture.caller,
            method="POST",
            path=signed_target,
            body=payload,
            receiver_ss58=fixture.receiver,
            nonce_ns=nonce_ns,
        ).items()
    ]

    sent, _ = await asgi_http_request(
        native_application(fixture), method=method, path=received_target, headers=headers, chunks=(payload,)
    )

    assert sent[0]["status"] == 401, sent
    assert json.loads(body_of(sent)) == {"error": "gamma_auth_failed"}
    assert fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_shape", ["missing", "repeated", "malformed_nonce", "malformed_signature", "stray_only"]
)
async def test_invalid_bt_headers_are_rejected_before_request_body_is_read(invalid_shape):
    fixture = SignedGatewayFixture()
    raw_headers = fixture.raw_headers("POST", "/headers", b"must-not-be-read")
    if invalid_shape == "missing":
        raw_headers = [pair for pair in raw_headers if pair[0] != b"x-bittensor-hotkey"]
    elif invalid_shape == "repeated":
        raw_headers.append((b"x-bittensor-nonce", str(fixture.now_ns).encode()))
    elif invalid_shape == "malformed_nonce":
        raw_headers = [(name, b"not-a-nonce" if name == b"x-bittensor-nonce" else value) for name, value in raw_headers]
    elif invalid_shape == "malformed_signature":
        raw_headers = [(name, b"not-hex" if name == b"x-bittensor-signature" else value) for name, value in raw_headers]
    else:
        raw_headers = [(b"authorization", b"Bearer sk-native"), (b"x-bittensor-hotkey", b"stray")]

    sent, received = await asgi_http_request(
        native_application(fixture),
        method="POST",
        path="/headers",
        headers=raw_headers,
        chunks=(b"must-not-be-read", b"must-not-be-buffered"),
    )

    assert sent[0]["status"] == 401, sent
    assert json.loads(body_of(sent)) == {"error": "gamma_auth_failed"}
    assert received == []
    assert fixture.verifications == []


@pytest.mark.asyncio
async def test_signed_body_larger_than_one_mib_is_verified_and_replayed_without_truncation():
    fixture = SignedGatewayFixture()
    payload = b"x" * (1024 * 1024 + 65_537)
    response = await signed_call(fixture, native_application(fixture), "POST", "/embeddings", payload)

    assert response.status_code == 200, response.text[:500]
    assert response.json()["body"].encode() == payload


@pytest.mark.asyncio
async def test_large_multipart_body_is_exact_across_multiple_replayed_chunks():
    fixture = SignedGatewayFixture()
    payload = (
        b'--gamma-boundary\r\nContent-Disposition: form-data; name="file"; filename="payload.bin"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n" + b"0123456789abcdef" * 65_537 + b"\r\n--gamma-boundary--\r\n"
    )
    raw_headers = fixture.raw_headers("POST", "/embeddings", payload)
    raw_headers.append((b"content-type", b"multipart/form-data; boundary=gamma-boundary"))

    sent, received = await asgi_http_request(
        native_application(fixture),
        method="POST",
        path="/embeddings",
        headers=raw_headers,
        chunks=(payload[:13], payload[13:500_000], payload[500_000:]),
    )

    assert sent[0]["status"] == 200, sent[:1]
    assert json.loads(body_of(sent))["body"].encode() == payload
    assert [message for message in received if message["type"] == "http.request"] == [
        {"type": "http.request", "body": payload[:13], "more_body": True},
        {"type": "http.request", "body": payload[13:500_000], "more_body": True},
        {"type": "http.request", "body": payload[500_000:], "more_body": False},
    ]


@pytest.mark.asyncio
async def test_downstream_receives_original_chunk_boundaries_before_real_disconnect():
    fixture = SignedGatewayFixture()
    observed = {}
    payload = b"chunk-one-chunk-two-chunk-three"
    chunks = (payload[:9], payload[9:19], payload[19:])

    async def app(scope, receive, send):
        request = Request(scope, receive)
        messages = []
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                break
            messages.append(message)
            if not message.get("more_body", False):
                break
        observed["messages"] = messages
        observed["disconnected"] = await request.is_disconnected()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"complete"})

    sent, _ = await asgi_http_request(
        middleware_around(fixture, app),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=chunks,
    )

    assert sent[0]["status"] == 200, sent
    assert observed == {
        "messages": [
            {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
            for index, chunk in enumerate(chunks)
        ],
        "disconnected": True,
    }


@pytest.mark.asyncio
async def test_signed_streaming_response_is_not_cancelled_by_replay_disconnect():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"streamed-response"}'
    app = native_application(fixture)

    async def asgi_2_3(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "asgi": {**scope.get("asgi", {}), "spec_version": "2.3"}}
        await app(scope, receive, send)

    response = await signed_call(fixture, asgi_2_3, "POST", "/signed-stream", payload)

    assert response.status_code == 200, response.text
    assert response.content == payload


@pytest.mark.asyncio
async def test_signed_sse_stream_reaches_the_client_unchanged():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","stream":true}'
    response = await signed_call(fixture, native_application(fixture), "POST", "/v1/chat/completions", payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == (b'data: {"index": 0}\n\ndata: {"index": 1}\n\ndata: {"index": 2}\n\ndata: [DONE]\n\n')


def test_signed_websocket_handshake_uses_the_same_native_key_mapping():
    fixture = SignedGatewayFixture()
    target = "/ws?mode=gamma"
    with TestClient(native_application(fixture)) as client:
        with client.websocket_connect(target, headers=fixture.headers("GET", target, b"")) as websocket:
            message = websocket.receive_json()

    assert message == {"authorization": f"Bearer {DERIVED_KEY}", "litellm_key": None}
    assert fixture.verifications == [("GET", target, b"")]
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["invalid_signature", "replay"])
@pytest.mark.parametrize("http_response", [False, True])
async def test_websocket_invalid_signature_and_replay_denials_are_explicit(attack, http_response):
    fixture = SignedGatewayFixture()

    async def downstream(scope, receive, send):
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.send", "text": "connected"})
        await send({"type": "websocket.close", "code": 1000})

    app = middleware_around(fixture, downstream)
    headers = fixture.raw_headers("GET", "/ws", b"")
    if attack == "invalid_signature":
        headers = [(name, b"00" if name == b"x-bittensor-signature" else value) for name, value in headers]
    else:
        accepted = await asgi_websocket_handshake(app, headers, http_response=http_response)
        assert accepted[0] == {"type": "websocket.accept"}

    denied = await asgi_websocket_handshake(app, headers, http_response=http_response)

    if http_response:
        assert denied[0]["status"] == 401, denied
        assert json.loads(body_of(denied)) == {"error": "gamma_auth_failed"}
    else:
        assert denied == [{"type": "websocket.close", "code": 1008, "reason": "gamma_auth_failed"}]
    assert len(fixture.derivations) == (1 if attack == "replay" else 0)


# Key management is forwarded to the reconciler ---------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "action", "payload"),
    [
        ("POST", "/key/generate", "generate", b'{"key_alias":"agent-a","max_budget":1.5}'),
        ("GET", "/key/list", "list", b""),
        ("POST", "/key/update", "update", b'{"key":"' + b"a" * 64 + b'","key_alias":"agent-b"}'),
        ("POST", "/key/block", "block", b'{"key":"' + b"a" * 64 + b'"}'),
        ("POST", "/key/unblock", "unblock", b'{"key":"' + b"a" * 64 + b'"}'),
        ("POST", "/key/delete", "delete", b'{"key":"' + b"a" * 64 + b'"}'),
    ],
)
async def test_signed_key_management_is_forwarded_with_the_verified_hotkey_only(method, path, action, payload):
    fixture = SignedGatewayFixture()
    fixture.reconciler_response = httpx.Response(
        200, json={"token": "a" * 64, "status": "ok"}, headers={"x-reconciler-internal": "dropped"}
    )
    response = await signed_call(
        fixture,
        native_application(fixture),
        method,
        path,
        payload,
        extra_headers={"Authorization": "Bearer sk-caller", "x-litellm-api-key": "sk-caller"},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"token": "a" * 64, "status": "ok"}
    assert "x-reconciler-internal" not in response.headers
    assert len(fixture.forwarded) == 1
    forwarded = fixture.forwarded[0]
    assert forwarded.method == "POST"
    assert str(forwarded.url) == f"{RECONCILER_URL}/v1/key-admin/{action}"
    assert forwarded.content == (b"{}" if action == "list" else payload)
    assert forwarded.headers["x-kubetee-gamma-hotkey"] == fixture.caller.ss58_address
    assert forwarded.headers["content-type"] == "application/json"
    request_id = forwarded.headers["x-kubetee-request-id"]
    assert len(request_id) == 36 and response.headers["x-kubetee-request-id"] == request_id
    assert not any(name.lower().startswith("x-bittensor-") for name in forwarded.headers)
    assert "authorization" not in forwarded.headers
    assert "x-litellm-api-key" not in forwarded.headers
    assert fixture.derivations == []
    assert fixture.verifications == [(method, path, payload)]


@pytest.mark.asyncio
async def test_empty_generate_body_is_forwarded_as_an_empty_object():
    fixture = SignedGatewayFixture()
    await signed_call(fixture, native_application(fixture), "POST", "/key/generate", b"")

    assert fixture.forwarded[0].content == b"{}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (403, {"error": {"code": "forbidden", "message": "refused field team_id"}}),
        (401, {"error": {"code": "unknown_account", "message": "no team"}}),
        (429, {"error": {"code": "limit_reached", "message": "50 keys"}}),
    ],
)
async def test_reconciler_refusals_reach_the_caller_unchanged(status, body):
    fixture = SignedGatewayFixture()
    fixture.reconciler_response = httpx.Response(status, json=body)
    response = await signed_call(fixture, native_application(fixture), "POST", "/key/generate", b'{"team_id":"x"}')

    assert response.status_code == status
    assert response.json() == body


@pytest.mark.asyncio
async def test_unreachable_reconciler_is_a_503():
    fixture = SignedGatewayFixture()
    fixture.reconciler_response = httpx.ConnectError("reconciler.internal refused")
    response = await signed_call(fixture, native_application(fixture), "POST", "/key/block", b'{"key":"x"}')

    assert response.status_code == 503
    assert response.json() == {"error": "unavailable"}
    assert "internal" not in response.text


@pytest.mark.asyncio
async def test_bad_signature_on_key_management_never_reaches_the_reconciler():
    fixture = SignedGatewayFixture()
    headers = fixture.headers("POST", "/key/generate", b'{"key_alias":"a"}')
    headers["X-Bittensor-Signature"] = "00"
    response = await call(
        native_application(fixture), "POST", "/key/generate", content=b'{"key_alias":"a"}', headers=headers
    )

    assert response.status_code == 401
    assert fixture.forwarded == []


# Management routes are refused for btauth/1 callers ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "target"),
    [
        ("GET", "/key/info"),
        ("GET", "/key/generate"),
        ("POST", "/key/list"),
        ("POST", "/key/regenerate"),
        ("POST", "/key/sk-abc/regenerate"),
        ("POST", "/key/sk-abc/reset_spend"),
        ("POST", "/team/new"),
        ("POST", "/team/update"),
        ("GET", "/team/info?team_id=5Other"),
        ("POST", "/user/new"),
        ("POST", "/model/new"),
        ("POST", "/model/info"),
        ("POST", "/v1/model/info"),
        ("GET", "/model/info/extra"),
        ("POST", "/model/delete"),
        ("POST", "/model/update"),
        ("POST", "/global/spend/reset"),
        ("POST", "/config/update"),
        ("POST", "/organization/new"),
        ("POST", "/customer/new"),
        ("POST", "/end_user/new"),
        ("POST", "/budget/new"),
        ("POST", "/tag/new"),
        ("POST", "/credentials"),
        ("GET", "/spend/logs"),
        ("POST", "/invitation/new"),
        ("POST", "/cache/flushall"),
    ],
)
async def test_signed_management_routes_are_forbidden(method, target):
    fixture = SignedGatewayFixture()
    response = await signed_call(
        fixture, native_application(fixture), method, target, b"{}" if method == "POST" else b""
    )

    assert response.status_code == 403, response.text
    assert response.json() == {"error": "forbidden"}
    assert "x-native-response" not in response.headers
    assert fixture.derivations == []
    assert fixture.forwarded == []


def test_signed_management_websocket_is_closed():
    fixture = SignedGatewayFixture()

    async def downstream(scope, receive, send):
        raise AssertionError("native app must not run")

    sent = asyncio.run(
        asgi_websocket_handshake(
            middleware_around(fixture, downstream),
            fixture.raw_headers("GET", "/team/ws", b""),
            path="/team/ws",
        )
    )

    assert sent == [{"type": "websocket.close", "code": 1008, "reason": "forbidden"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "target"),
    [
        ("POST", "/v1/chat/completions/x"),
        ("POST", "/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/embeddings"),
        ("GET", "/v1/models"),
        ("GET", "/models"),
        ("POST", "/mcp/"),
        ("GET", "/mcp-rest/tools/list"),
        ("GET", "/model_group/info"),
        ("GET", "/model/info"),
        ("GET", "/v1/model/info"),
        ("GET", "/model/info?litellm_model_id=abc"),
    ],
)
async def test_signed_inference_routes_reach_native_litellm_with_the_derived_key(method, target):
    fixture = SignedGatewayFixture()
    response = await signed_call(
        fixture, native_application(fixture), method, target, b"{}" if method == "POST" else b""
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"native_path": target.split("?")[0], "authorization": f"Bearer {DERIVED_KEY}"}
    assert response.headers["x-native-response"] == "preserved"


# Native refusals become insufficient_balance for btauth/1 callers only ----------------------------

OPENAI_BUDGET = {
    "error": {
        "message": "Budget has been exceeded! Team=5Hk Current cost: 0.144, Max budget: 0.138",
        "type": "budget_exceeded",
        "param": None,
        "code": "402",
    }
}
ANTHROPIC_BUDGET = {
    "type": "error",
    "error": {
        "type": "billing_error",
        "message": "Budget has been exceeded! Team=5Hk Current cost: 0.144, Max budget: 0.138",
        "litellm_error_type": "budget_exceeded",
    },
}
ANTHROPIC_BILLING_ONLY = {"type": "error", "error": {"type": "billing_error", "message": "Budget has been exceeded!"}}
MCP_BUDGET = {"detail": "Budget has been exceeded! Team=5Hk Current cost: 0.144, Max budget: 0.138"}
OPENAI_UNKNOWN_KEY = {
    "error": {
        "message": "Authentication Error, Invalid proxy server token passed. key=sk-...hash db.internal",
        "type": "auth_error",
        "param": None,
        "code": "401",
    }
}
OPENAI_BLOCKED = {
    "error": {"message": "Authentication Error, Team=5Hk is blocked", "type": "auth_error", "code": "401"}
}
ANTHROPIC_UNKNOWN_KEY = {
    "type": "error",
    "error": {"type": "authentication_error", "message": "Invalid key", "litellm_error_type": "auth_error"},
}
# A per-server MCP route whose server does not advertise gateway sign-in renders LiteLLM's own refusal of
# the injected key as {"detail": "<ProxyException message>"} (server._proxy_exception_to_http_exception).
MCP_UNKNOWN_KEY = {"detail": "Authentication Error, Invalid proxy server token passed."}
# The aggregate MCP endpoint (/mcp, /mcp/, an x-mcp-servers scope) and per-server routes of servers that
# advertise gateway sign-in answer a presented bearer that fails admission (an injected key that does not
# exist: a hotkey that never paid) with LiteLLM's RFC 9728 sign-in challenge instead
# (user_api_key_auth_mcp._gateway_dcr_challenge, invalid_token=True), rendered by FastAPI as {"detail": {...}}.
MCP_SIGN_IN_CHALLENGE = {
    "detail": {
        "error": "authentication_required",
        "message": "Authenticate with the gateway to use the MCP endpoint.",
    }
}
MCP_INVALID_TOKEN_CHALLENGE = (
    b'Bearer error="invalid_token", '
    b'resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/mcp"'
)
MCP_BARE_CHALLENGE = b'Bearer resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/mcp"'
# Exact bodies LiteLLM 1.110.2 returns for a derived key that does not exist (a never-funded hotkey),
# captured on the local Gamma V1.3 e2e stack: the type is token_not_found_in_db, not auth_error.
OPENAI_TOKEN_NOT_IN_DB = {
    "error": {
        "message": "Authentication Error, Invalid API key provided.",
        "type": "token_not_found_in_db",
        "param": "key",
        "code": "401",
    }
}
ANTHROPIC_TOKEN_NOT_IN_DB = {
    "type": "error",
    "error": {
        "type": "authentication_error",
        "message": "Authentication Error, Invalid API key provided.",
        "litellm_error_type": "token_not_found_in_db",
    },
}


def native_response_application(fixture, messages):
    async def app(scope, receive, send):
        for message in messages:
            await send(message)

    return middleware_around(fixture, app)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "native"),
    [
        (402, OPENAI_BUDGET),
        (402, ANTHROPIC_BUDGET),
        (402, ANTHROPIC_BILLING_ONLY),
        (402, MCP_BUDGET),
        (402, {"detail": "ExceededBudget: User=x over budget"}),
        (402, {"detail": "exceeded budget for model=glm"}),
        (401, OPENAI_UNKNOWN_KEY),
        (401, OPENAI_BLOCKED),
        (401, ANTHROPIC_UNKNOWN_KEY),
        (401, MCP_UNKNOWN_KEY),
        (401, OPENAI_TOKEN_NOT_IN_DB),
        (401, ANTHROPIC_TOKEN_NOT_IN_DB),
    ],
)
async def test_signed_native_refusal_maps_to_insufficient_balance_without_internal_details(status, native):
    fixture = SignedGatewayFixture()
    body = json.dumps(native, separators=(",", ":")).encode()
    messages = [
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"x-litellm-call-id", b"trace-123"),
                (b"x-litellm-key-spend", b"0.144"),
            ],
        },
        {"type": "http.response.body", "body": body[:17], "more_body": True},
        {"type": "http.response.body", "body": body[17:43], "more_body": True},
        {"type": "http.response.body", "body": body[43:]},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 402, sent
    assert sent[0]["headers"].count((b"x-litellm-call-id", b"trace-123")) == 1
    assert not any(name == b"x-litellm-key-spend" for name, _ in sent[0]["headers"])
    assert json.loads(body_of(sent)) == {"error": "insufficient_balance"}
    assert b"Budget" not in body_of(sent) and b"db.internal" not in body_of(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (402, b'{"error":{"type":"invalid_request_error","message":"provider says payment required"}}'),
        (402, b'{"detail":"upstream wants payment"}'),
        (401, b'{"error":{"type":"authentication_error","message":"provider key rejected"}}'),
        (401, b'{"detail":"a","extra":1}'),
        (402, b'{"error":{"type":"budget_exceeded","type":"budget_exceeded","message":"duplicate"}}'),
        (402, b'{"error":{"type":"budget_exceeded"}} trailing'),
        (402, b"not json"),
        (422, json.dumps(OPENAI_BUDGET).encode()),
        (403, json.dumps(OPENAI_UNKNOWN_KEY).encode()),
        (429, b'{"error":{"type":"rate_limit_error"}}'),
        (500, b'{"error":{"type":"auth_error"}}'),
    ],
)
async def test_other_native_errors_keep_their_original_asgi_events(status, body):
    fixture = SignedGatewayFixture()
    messages = [
        {"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]},
        {"type": "http.response.body", "body": body[:9], "more_body": True},
        {"type": "http.response.body", "body": b"", "more_body": True},
        {"type": "http.response.body", "body": body[9:]},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=(payload,),
    )

    assert sent == messages


# MCP: a signed hotkey that never paid gets the API's 402, not LiteLLM's sign-in challenge ---------------

MCP_PATHS = ("/mcp", "/mcp/", "/mcp/firecrawl", "/firecrawl/mcp", "/toolset/research/mcp", "/mcp/proxy")
MCP_REQUESTS = (
    ("POST", {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
    ("POST", {"jsonrpc": "2.0", "method": "notifications/initialized"}),
    ("POST", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    ("POST", {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search", "arguments": {}}}),
    ("POST", {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "kubetee://r"}}),
    ("POST", {"jsonrpc": "2.0", "id": 5, "method": "prompts/get", "params": {"name": "p"}}),
    ("GET", None),
    ("DELETE", None),
)


def mcp_refusal_messages(body: bytes, *www_authenticate: bytes, status: int = 401):
    """The ASGI events LiteLLM sends for an MCP admission refusal, body split across chunks."""
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        *((b"www-authenticate", value) for value in www_authenticate),
        (b"x-litellm-call-id", b"trace-mcp"),
    ]
    return [
        {"type": "http.response.start", "status": status, "headers": headers},
        {"type": "http.response.body", "body": body[:11], "more_body": True},
        {"type": "http.response.body", "body": body[11:40], "more_body": True},
        {"type": "http.response.body", "body": body[40:]},
    ]


async def signed_asgi(fixture, app, method, path, rpc=None, keypair=None):
    payload = b"" if rpc is None else json.dumps(rpc, separators=(",", ":")).encode()
    headers = [
        (name.lower().encode(), value.encode())
        for name, value in fixture.headers(method, path, payload, keypair).items()
    ]
    headers += [(b"accept", b"application/json, text/event-stream"), (b"content-type", b"application/json")]
    sent, _ = await asgi_http_request(app, method=method, path=path, headers=headers, chunks=(payload,))
    return sent


def assert_insufficient_balance(sent):
    assert sent[0]["status"] == 402, sent
    assert len(sent) == 2, sent
    assert body_of(sent) == b'{"error":"insufficient_balance"}'
    names = [name for name, _ in sent[0]["headers"]]
    assert b"www-authenticate" not in names
    assert sent[0]["headers"].count((b"x-litellm-call-id", b"trace-mcp")) == 1
    assert (b"content-type", b"application/json") in sent[0]["headers"]
    assert b"Authenticate" not in body_of(sent) and b"resource_metadata" not in b"".join(
        value for _, value in sent[0]["headers"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", MCP_PATHS)
@pytest.mark.parametrize(("method", "rpc"), MCP_REQUESTS)
async def test_signed_mcp_sign_in_challenge_maps_to_insufficient_balance(path, method, rpc):
    fixture = SignedGatewayFixture()
    body = json.dumps(MCP_SIGN_IN_CHALLENGE, separators=(",", ":")).encode()
    app = native_response_application(fixture, mcp_refusal_messages(body, MCP_INVALID_TOKEN_CHALLENGE))

    sent = await signed_asgi(fixture, app, method, path, rpc)

    assert_insufficient_balance(sent)
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "challenge",
    [
        MCP_INVALID_TOKEN_CHALLENGE + b', scope="mcp:firecrawl"',
        b'bearer resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/mcp",'
        b" error=invalid_token",
    ],
)
async def test_signed_mcp_sign_in_challenge_variants_that_upstream_emits_still_map(challenge):
    fixture = SignedGatewayFixture()
    body = json.dumps(MCP_SIGN_IN_CHALLENGE).encode()  # FastAPI's default separators
    app = native_response_application(fixture, mcp_refusal_messages(body, challenge))

    assert_insufficient_balance(await signed_asgi(fixture, app, "POST", "/mcp/", MCP_REQUESTS[0][1]))


CHALLENGE_MESSAGE = MCP_SIGN_IN_CHALLENGE["detail"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "www_authenticate"),
    [
        # Header near misses, real body.
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), ()),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (MCP_BARE_CHALLENGE,)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (MCP_INVALID_TOKEN_CHALLENGE, MCP_INVALID_TOKEN_CHALLENGE)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Basic error="invalid_token", resource_metadata="x"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_request", resource_metadata="x"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token"',)),
        (
            json.dumps(MCP_SIGN_IN_CHALLENGE).encode(),
            (b'Bearer error="invalid_token", error="invalid_token", resource_metadata="x"',),
        ),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token" resource_metadata="x"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token", resource_metadata="x',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearererror="invalid_token", resource_metadata="x"',)),
        # Malformed or empty elements after valid ones: the whole challenge is refused, not cut short.
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token", resource_metadata="u",',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token", resource_metadata="u", ',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token",, resource_metadata="u"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (MCP_INVALID_TOKEN_CHALLENGE + b", junk",)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (MCP_INVALID_TOKEN_CHALLENGE + b', scope="a" "b"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer junk, error="invalid_token", resource_metadata="u"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b"Bearer ",)),
        # error is compared for equality, not as a substring.
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="xinvalid_tokenx", resource_metadata="u"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="invalid_token2", resource_metadata="u"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error=not_invalid_token, resource_metadata="u"',)),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), (b'Bearer error="", resource_metadata="u"',)),
        # Body near misses, real header.
        (json.dumps({**MCP_SIGN_IN_CHALLENGE, "extra": 1}).encode(), (MCP_INVALID_TOKEN_CHALLENGE,)),
        (
            json.dumps({"detail": {**MCP_SIGN_IN_CHALLENGE["detail"], "hint": "x"}}).encode(),
            (MCP_INVALID_TOKEN_CHALLENGE,),
        ),
        (
            json.dumps({"detail": {"error": "authorization_required", "message": CHALLENGE_MESSAGE}}).encode(),
            (MCP_INVALID_TOKEN_CHALLENGE,),
        ),
        (
            json.dumps({"detail": {"error": "authentication_required", "message": "Sign in elsewhere."}}).encode(),
            (MCP_INVALID_TOKEN_CHALLENGE,),
        ),
        (json.dumps({"detail": {"error": "authentication_required"}}).encode(), (MCP_INVALID_TOKEN_CHALLENGE,)),
        (
            json.dumps({"detail": {"error": "authentication_required", "message": None}}).encode(),
            (MCP_INVALID_TOKEN_CHALLENGE,),
        ),
        (json.dumps({"detail": [MCP_SIGN_IN_CHALLENGE["detail"]]}).encode(), (MCP_INVALID_TOKEN_CHALLENGE,)),
        (json.dumps({"detail": "authentication_required"}).encode(), (MCP_INVALID_TOKEN_CHALLENGE,)),
        (
            b'{"detail":{"error":"authentication_required","error":"authentication_required","message":"'
            + CHALLENGE_MESSAGE.encode()
            + b'"}}',
            (MCP_INVALID_TOKEN_CHALLENGE,),
        ),
        (json.dumps(MCP_SIGN_IN_CHALLENGE).encode() + b" trailing", (MCP_INVALID_TOKEN_CHALLENGE,)),
        (b"not json", (MCP_INVALID_TOKEN_CHALLENGE,)),
    ],
)
async def test_mcp_challenge_near_misses_keep_their_original_asgi_events(body, www_authenticate):
    fixture = SignedGatewayFixture()
    messages = mcp_refusal_messages(body, *www_authenticate)

    sent = await signed_asgi(
        fixture, native_response_application(fixture, messages), "POST", "/mcp/", MCP_REQUESTS[0][1]
    )

    assert sent == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 403, 500])
async def test_mcp_challenge_with_another_status_is_unchanged(status):
    fixture = SignedGatewayFixture()
    messages = mcp_refusal_messages(
        json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), MCP_INVALID_TOKEN_CHALLENGE, status=status
    )

    sent = await signed_asgi(
        fixture, native_response_application(fixture, messages), "POST", "/mcp/", MCP_REQUESTS[0][1]
    )

    assert sent == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("www_authenticate", [MCP_BARE_CHALLENGE, MCP_INVALID_TOKEN_CHALLENGE])
@pytest.mark.parametrize("path", ["/mcp", "/mcp/", "/mcp/firecrawl"])
async def test_unsigned_mcp_challenge_passes_through_byte_for_byte(path, www_authenticate):
    fixture = SignedGatewayFixture()
    messages = mcp_refusal_messages(json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), www_authenticate)
    payload = json.dumps(MCP_REQUESTS[0][1]).encode()

    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path=path,
        headers=[(b"content-type", b"application/json"), (b"authorization", b"Bearer sk-not-a-gamma-key")],
        chunks=(payload,),
    )

    assert sent == messages
    assert fixture.verifications == [] and fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["signature", "receiver", "replay"])
async def test_bad_signed_mcp_requests_stay_gamma_auth_failed_never_402(attack):
    fixture = SignedGatewayFixture()
    app = native_response_application(
        fixture, mcp_refusal_messages(json.dumps(MCP_SIGN_IN_CHALLENGE).encode(), MCP_INVALID_TOKEN_CHALLENGE)
    )
    payload = json.dumps(MCP_REQUESTS[0][1]).encode()
    headers = fixture.headers("POST", "/mcp/", payload)
    if attack == "signature":
        headers["X-Bittensor-Signature"] = "00"
    elif attack == "receiver":
        other_receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-wrong-receiver").ss58_address
        headers = bt.http_auth.sign(
            fixture.caller,
            method="POST",
            path="/mcp/",
            body=payload,
            receiver_ss58=other_receiver,
            nonce_ns=fixture.now_ns,
        )
    else:
        first = await call(app, "POST", "/mcp/", content=payload, headers=headers)
        assert first.status_code == 402, first.text

    response = await call(app, "POST", "/mcp/", content=payload, headers=headers)

    assert response.status_code == 401, response.text
    assert response.json() == {"error": "gamma_auth_failed"}
    assert "www-authenticate" not in response.headers


@pytest.mark.asyncio
async def test_funded_hotkey_mcp_success_is_untouched():
    fixture = SignedGatewayFixture()
    body = b'{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{}}}'
    messages = [
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json"), (b"mcp-session-id", b"session-1")],
        },
        {"type": "http.response.body", "body": body},
    ]

    sent = await signed_asgi(
        fixture, native_response_application(fixture, messages), "POST", "/mcp/", MCP_REQUESTS[0][1]
    )

    assert sent == messages


@pytest.mark.asyncio
async def test_signed_mcp_event_stream_is_forwarded_chunk_by_chunk_not_buffered():
    """A 200 text/event-stream MCP response reaches the client event by event while the server is still
    producing it: the next event is only produced after the previous one was delivered."""
    fixture = SignedGatewayFixture()
    delivered = []
    events = [b'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'] * 3
    events.append(b'event: message\ndata: {"jsonrpc":"2.0","id":3,"result":{"content":[]}}\n\n')
    seen = asyncio.Event()

    async def mcp_stream(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream"), (b"mcp-session-id", b"session-1")],
            }
        )
        for index, event in enumerate(events):
            seen.clear()
            await send({"type": "http.response.body", "body": event, "more_body": index < len(events) - 1})
            if index < len(events) - 1:
                await asyncio.wait_for(seen.wait(), timeout=2)
                assert delivered[-1]["body"] == event

    async def client_send(message):
        delivered.append(message)
        seen.set()

    app = middleware_around(fixture, mcp_stream)
    payload = json.dumps(MCP_REQUESTS[3][1]).encode()
    headers = [
        (name.lower().encode(), value.encode()) for name, value in fixture.headers("POST", "/mcp/", payload).items()
    ]
    request_messages = iter([{"type": "http.request", "body": payload, "more_body": False}])

    async def receive():
        return next(request_messages, {"type": "http.disconnect"})

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/mcp/",
        "raw_path": b"/mcp/",
        "query_string": b"",
        "headers": headers,
        "server": ("gateway.test", 443),
        "client": ("client.test", 1234),
        "root_path": "",
    }
    await app(scope, receive, client_send)

    assert delivered[0]["status"] == 200
    assert [message["body"] for message in delivered[1:]] == events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native",
    [
        {"detail": "Authentication Error, Invalid API key provided."},
        {"detail": "Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin."},
        {"detail": "Authentication Error, Team=5Hk is blocked. Update via `/team/unblock` if you're an admin."},
    ],
)
async def test_per_server_mcp_key_refusal_texts_still_map_to_insufficient_balance(native):
    fixture = SignedGatewayFixture()
    app = native_response_application(fixture, mcp_refusal_messages(json.dumps(native).encode()))

    assert_insufficient_balance(await signed_asgi(fixture, app, "POST", "/mcp/firecrawl", MCP_REQUESTS[3][1]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("native", "www_authenticate"),
    [
        # Gateway-managed OAuth server with no stored token for the (funded) caller: server.py:2000-2040.
        (
            {"detail": "Unauthorized"},
            b'Bearer authorization_uri="https://llm.gateway.test/.well-known/oauth-authorization-server/oauth-srv"',
        ),
        (
            {"detail": "Unauthorized"},
            b'Bearer resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/oauth-srv/mcp"',
        ),
        # An upstream that delegates OAuth answered 401 (MCPUpstreamAuthError.to_http_exception).
        (
            {"detail": "Unauthorized"},
            b'Bearer error="invalid_token", resource_metadata="https://upstream.test/.well-known/oauth-protected-resource"',
        ),
        # Token exchange without a subject token (exceptions.TOKEN_EXCHANGE_SUBJECT_ERROR).
        (
            {
                "detail": "Missing or invalid subject token. Authenticate with your identity provider and send its "
                "token in the Authorization Bearer header. LiteLLM API keys and Admin UI sessions cannot be "
                "used for token exchange."
            },
            b'Bearer resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/obo/mcp"',
        ),
        # An expired key is expired_key, not a refusal the API maps (user_api_key_auth.py).
        (
            {"detail": "Authentication Error - Expired Key. Key Expiry time 2026-01-01 and current time 2026-12-08"},
            None,
        ),
        ({"detail": "Authentication Error"}, None),
        # The key-text prefix must lead the string, not merely appear in it.
        ({"detail": "Upstream said: Authentication Error, Invalid API key provided."}, None),
        ({"detail": " Authentication Error, Invalid API key provided."}, None),
        # A DCR-bridge server refusing a bearer that failed admission (a never-paid hotkey included):
        # user_api_key_auth_mcp._dcr_bridge_invalid_token_challenge. No server in the Gamma group is a DCR
        # bridge today, so this stays a 401 until there is evidence of its exact challenge.
        (
            {"detail": "Invalid or expired credential"},
            b'Bearer error="invalid_token", resource_metadata="https://llm.gateway.test/.well-known/oauth-protected-resource/mcp/bridge"',
        ),
    ],
)
async def test_mcp_server_oauth_401s_for_a_signed_hotkey_stay_401(native, www_authenticate):
    """Open question 3: the {"detail": "<string>"} rule used to turn these into 402 although the hotkey may be
    funded; they are the MCP server's own sign-in challenge, which a btauth/1 client cannot satisfy anyway."""
    fixture = SignedGatewayFixture()
    challenge = () if www_authenticate is None else (www_authenticate,)
    messages = mcp_refusal_messages(json.dumps(native).encode(), *challenge)

    sent = await signed_asgi(
        fixture, native_response_application(fixture, messages), "POST", "/mcp/oauth-srv", MCP_REQUESTS[2][1]
    )

    assert sent == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 402])
@pytest.mark.parametrize(
    "body",
    [
        b'{"error":{"type":[]}}',
        b'{"error":{"type":"auth_error","litellm_error_type":{"nested":true}}}',
        b"[" * 20_000 + b"]" * 20_000,
        b'{"":' * 12_000 + b"1" + b"}" * 12_000,
    ],
    ids=["unhashable-type", "unhashable-litellm-type", "deep-list", "deep-object"],
)
async def test_a_body_the_mapping_cannot_judge_is_sent_unchanged(status, body, caplog):
    """is_native_refusal raising (TypeError, RecursionError) must not break the response: the caller gets
    LiteLLM's own events, as for any body that is not a refusal."""
    assert len(body) <= hotkey_auth._MAX_MAPPED_ERROR_BYTES
    fixture = SignedGatewayFixture()
    messages = mcp_refusal_messages(body, MCP_INVALID_TOKEN_CHALLENGE, status=status)

    with caplog.at_level(logging.WARNING, logger="kubetee.gamma"):
        sent = await signed_asgi(
            fixture, native_response_application(fixture, messages), "POST", "/mcp/", MCP_REQUESTS[0][1]
        )

    assert sent == messages
    assert "not judged" in caplog.text
    assert body[:40].decode() not in caplog.text


@pytest.mark.parametrize("body", [b'{"error":{"type":[]}}', b"[" * 20_000 + b"]" * 20_000], ids=["unhashable", "deep"])
def test_the_unguarded_predicate_really_raises_on_these_bodies(body):
    """Keeps the fallback test honest: without the wrapper these bodies raise."""
    with pytest.raises((TypeError, RecursionError)):
        hotkey_auth.is_native_refusal(401, body, ())


async def upstream_sign_in_challenge_events(path):
    """The installed LiteLLM's own refusal of a missing key on an MCP path, as the proxy renders it."""
    from fastapi.exception_handlers import http_exception_handler
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.requests import Request as StarletteRequest

    from litellm.constants import INVALID_API_KEY_ERROR_MESSAGE
    from litellm.proxy._types import ProxyErrorTypes, ProxyException
    from litellm.proxy.mcp_server.auth import user_api_key_auth_mcp

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"llm.gateway.test"), (b"authorization", b"Bearer sk-kubetee-gamma-v1-synthetic")],
        "server": ("llm.gateway.test", 443),
        "client": ("203.0.113.7", 1234),
    }
    request = StarletteRequest(scope)
    refusal = ProxyException(
        message=INVALID_API_KEY_ERROR_MESSAGE, type=ProxyErrorTypes.token_not_found_in_db, param="key", code=401
    )
    with pytest.raises(StarletteHTTPException) as raised:
        user_api_key_auth_mcp._admission_failure_fallback(
            request=request,
            request_route=path,
            mcp_servers=None,
            mcp_auth_header=None,
            mcp_server_auth_headers=None,
            exc=refusal,
            bearer_presented=True,
        )
    response = await http_exception_handler(request, raised.value)
    events = []

    async def collect(message):
        events.append(message)

    await response(scope, _empty_asgi_receive, collect)
    return events


async def _empty_asgi_receive():
    return {"type": "http.disconnect"}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
async def test_installed_litellm_mcp_challenge_for_a_missing_key_maps_to_insufficient_balance(path):
    """Pins the upstream body and header: a LiteLLM upgrade that changes the challenge fails here."""
    events = await upstream_sign_in_challenge_events(path)
    assert events[0]["status"] == 401
    assert json.loads(body_of(events)) == MCP_SIGN_IN_CHALLENGE
    challenges = [value for name, value in events[0]["headers"] if name == b"www-authenticate"]
    assert len(challenges) == 1 and challenges[0].startswith(b'Bearer error="invalid_token", resource_metadata="')

    fixture = SignedGatewayFixture()
    events[0]["headers"] = [*events[0]["headers"], (b"x-litellm-call-id", b"trace-mcp")]
    sent = await signed_asgi(fixture, native_response_application(fixture, events), "POST", path, MCP_REQUESTS[0][1])

    assert_insufficient_balance(sent)


@pytest.mark.asyncio
async def test_oversized_error_candidate_is_streamed_unchanged_instead_of_buffered():
    fixture = SignedGatewayFixture()
    body = b'{"error":{"type":"budget_exceeded"}}' + b" " * 65_537
    messages = [
        {"type": "http.response.start", "status": 402, "headers": [(b"content-type", b"application/json")]},
        {"type": "http.response.body", "body": body[:32_768], "more_body": True},
        {"type": "http.response.body", "body": body[32_768:], "more_body": True},
        {"type": "http.response.body", "body": b"tail"},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=(payload,),
    )

    assert sent == messages


@pytest.mark.asyncio
async def test_success_events_are_passed_through_exactly():
    fixture = SignedGatewayFixture()
    messages = [
        {"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]},
        {"type": "http.response.body", "body": b"data: first\n\n", "more_body": True},
        {"type": "http.response.body", "body": b"", "more_body": True},
        {"type": "http.response.body", "body": b"data: [DONE]\n\n"},
    ]
    payload = b'{"model":"synthetic-test-model","stream":true}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=fixture.raw_headers("POST", "/embeddings", payload),
        chunks=(payload,),
    )

    assert sent == messages


@pytest.mark.asyncio
async def test_native_websocket_budget_http_response_maps_to_insufficient_balance():
    fixture = SignedGatewayFixture()
    messages = [
        {
            "type": "websocket.http.response.start",
            "status": 402,
            "headers": [(b"content-type", b"application/json"), (b"x-litellm-call-id", b"ws-trace")],
        },
        {"type": "websocket.http.response.body", "body": json.dumps(OPENAI_BUDGET).encode()},
    ]

    sent = await asgi_websocket_handshake(
        native_response_application(fixture, messages),
        fixture.raw_headers("GET", "/ws", b""),
        http_response=True,
    )

    assert sent[0]["type"] == "websocket.http.response.start"
    assert sent[0]["status"] == 402, sent
    assert sent[-1]["type"] == "websocket.http.response.body"
    assert json.loads(body_of(sent)) == {"error": "insufficient_balance"}
    assert sent[0]["headers"].count((b"x-litellm-call-id", b"ws-trace")) == 1


@pytest.mark.asyncio
async def test_native_websocket_error_frame_without_http_extension_is_unchanged():
    fixture = SignedGatewayFixture()
    messages = [
        {"type": "websocket.accept"},
        {
            "type": "websocket.send",
            "bytes": None,
            "text": '{"type":"error","error":{"type":"budget_exceeded","message":"native-ws-detail"}}',
        },
        {"type": "websocket.close", "code": 1008, "reason": "Policy violation"},
    ]

    sent = await asgi_websocket_handshake(
        native_response_application(fixture, messages), fixture.raw_headers("GET", "/ws", b"")
    )

    assert sent == messages


@pytest.mark.asyncio
async def test_never_funded_hotkey_gets_insufficient_balance_from_the_native_unknown_key_401():
    fixture = SignedGatewayFixture()

    async def native_refuses_unknown_key(scope, receive, send):
        await JSONResponse(OPENAI_UNKNOWN_KEY, status_code=401)(scope, receive, send)

    payload = b'{"model":"m","messages":[]}'
    response = await signed_call(
        fixture, middleware_around(fixture, native_refuses_unknown_key), "POST", "/v1/chat/completions", payload
    )

    assert response.status_code == 402
    assert response.json() == {"error": "insufficient_balance"}


@pytest.mark.asyncio
async def test_never_funded_hotkey_gets_insufficient_balance_from_litellm_1_110_token_not_found_401():
    fixture = SignedGatewayFixture()

    async def native_refuses_unknown_key(scope, receive, send):
        await JSONResponse(OPENAI_TOKEN_NOT_IN_DB, status_code=401)(scope, receive, send)

    payload = b'{"model":"m","messages":[]}'
    response = await signed_call(
        fixture, middleware_around(fixture, native_refuses_unknown_key), "POST", "/v1/chat/completions", payload
    )

    assert response.status_code == 402
    assert response.json() == {"error": "insufficient_balance"}


# GET /gamma/balance -----------------------------------------------------------------------------


def balance_target(hotkey):
    return f"/gamma/balance?{urlencode({'hotkey': hotkey})}"


def team_info_body(hotkey, max_budget, spend):
    return (
        f'{{"team_id":"{hotkey}","team_info":{{"team_id":"{hotkey}","team_alias":"{hotkey}",'
        f'"max_budget":{max_budget},"spend":{spend}}},"keys":[{{"token":"{"a" * 64}","key_name":"sk-...abcd"}}]}}'
    ).encode()


@pytest.mark.asyncio
async def test_signed_balance_reads_the_callers_own_team_with_exact_decimals():
    fixture = SignedGatewayFixture()
    hotkey = fixture.caller.ss58_address
    fixture.teams[(f"Bearer {DERIVED_KEY}", hotkey)] = (200, team_info_body(hotkey, "1.0", "0.30000000000000004"))
    target = balance_target(hotkey)
    response = await signed_call(
        fixture, native_application(fixture), "GET", target, extra_headers={"Authorization": "Bearer sk-caller"}
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "hotkey": hotkey,
        "credited_usd": "1",
        "used_usd": "0.3",
        "remaining_usd": "0.7",
    }
    assert fixture.verifications == [("GET", target, b"")]
    [(headers, team_id)] = fixture.team_info_requests
    assert team_id == hotkey
    assert headers["authorization"] == f"Bearer {DERIVED_KEY}"
    assert not any(name.startswith("x-bittensor-") for name in headers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_budget", "spend", "expected"),
    [
        ("5", "1.25", ("5", "1.25", "3.75")),
        ("1.6", "1.6", ("1.6", "1.6", "0")),
        ("1", "1.6", ("1", "1.6", "0")),
        ("0", "0.0", ("0", "0", "0")),
        ("1.2500", "0", ("1.25", "0", "1.25")),
        (
            "123456789012345678901234567890",
            "0.12345678901234567",
            (
                "123456789012345678901234567890",
                "0.123457",
                "123456789012345678901234567889.876543",
            ),
        ),
        ("1e-07", "0", ("0", "0", "0")),
        ("2.0000015", "0.0000005", ("2.000002", "0", "2.000002")),
        ("1", "0.3140000000000001", ("1", "0.314", "0.686")),
    ],
)
async def test_balance_amounts_are_micro_usd_decimal_strings(max_budget, spend, expected):
    fixture = SignedGatewayFixture()
    hotkey = fixture.caller.ss58_address
    fixture.teams[(f"Bearer {DERIVED_KEY}", hotkey)] = (200, team_info_body(hotkey, max_budget, spend))
    response = await signed_call(fixture, native_application(fixture), "GET", balance_target(hotkey))

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["credited_usd"], body["used_usd"], body["remaining_usd"]) == expected


def test_balance_projection_fails_closed_beyond_the_exact_context():
    with pytest.raises(ValueError, match="exact arithmetic"):
        hotkey_auth.balance_from_team_info(
            "hk",
            {
                "team_id": "hk",
                "team_info": {"team_id": "hk", "max_budget": Decimal("9" * 5000), "spend": Decimal("0.123")},
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("native_status", [401, 404])
async def test_balance_of_an_unknown_hotkey_reads_zeros(native_status):
    fixture = SignedGatewayFixture()
    hotkey = fixture.caller.ss58_address
    if native_status == 404:
        fixture.teams[(f"Bearer {DERIVED_KEY}", hotkey)] = (404, {"detail": "team not found"})
    response = await signed_call(fixture, native_application(fixture), "GET", balance_target(hotkey))

    assert response.status_code == 200, response.text
    assert response.json() == {"hotkey": hotkey, "credited_usd": "0", "used_usd": "0", "remaining_usd": "0"}


@pytest.mark.asyncio
async def test_balance_signed_by_another_hotkey_is_forbidden():
    fixture = SignedGatewayFixture()
    target = balance_target(fixture.caller.ss58_address)
    response = await signed_call(fixture, native_application(fixture), "GET", target, keypair=fixture.other)

    assert response.status_code == 403, response.text
    assert response.json() == {"error": "forbidden"}
    assert fixture.team_info_requests == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_unsigned_balance_asks_for_a_signature():
    fixture = SignedGatewayFixture()
    response = await call(
        native_application(fixture),
        "GET",
        balance_target(fixture.caller.ss58_address),
        headers={"Authorization": "Bearer sk-agent"},
    )

    assert response.status_code == 401
    assert response.json() == {"error": "signature_required"}
    assert fixture.team_info_requests == []


@pytest.mark.asyncio
async def test_badly_signed_balance_is_refused():
    fixture = SignedGatewayFixture()
    target = balance_target(fixture.caller.ss58_address)
    headers = fixture.headers("GET", target, b"")
    headers["X-Bittensor-Signature"] = "00"
    response = await call(native_application(fixture), "GET", target, headers=headers)

    assert response.status_code == 401
    assert response.json() == {"error": "gamma_auth_failed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["/gamma/balance", "/gamma/balance?hotkey=", "/gamma/balance?hotkey=a&hotkey=b"])
async def test_balance_needs_exactly_one_hotkey(target):
    fixture = SignedGatewayFixture()
    response = await signed_call(fixture, native_application(fixture), "GET", target)

    assert response.status_code == 400
    assert response.json() == {"error": "invalid_request"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (500, {"error": "db down at db.internal"}),
        (403, {"error": "other team"}),
        (200, b'{"team_id":"OTHER","team_info":{"team_id":"OTHER","max_budget":1,"spend":0}}'),
        (200, b'{"team_id":"HK","team_info":{"team_id":"HK","max_budget":null,"spend":0}}'),
        (200, b'{"team_id":"HK","team_info":{"team_id":"HK","max_budget":-1,"spend":0}}'),
        (200, b'{"team_id":"HK","team_info":{"team_id":"HK","max_budget":true,"spend":0}}'),
        (200, b'{"team_id":"HK","team_info":{"team_id":"HK","max_budget":NaN,"spend":0}}'),
        (200, b'{"team_id":"HK","team_id":"HK","team_info":{"team_id":"HK","max_budget":1,"spend":0}}'),
    ],
)
async def test_unexpected_native_team_info_is_a_503(status, payload):
    fixture = SignedGatewayFixture()
    hotkey = fixture.caller.ss58_address
    if isinstance(payload, bytes):
        payload = payload.replace(b"HK", hotkey.encode())
    fixture.teams[(f"Bearer {DERIVED_KEY}", hotkey)] = (status, payload)
    response = await signed_call(fixture, native_application(fixture), "GET", balance_target(hotkey))

    assert response.status_code == 503, response.text
    assert response.json() == {"error": "unavailable"}
    assert "internal" not in response.text


@pytest.mark.asyncio
async def test_balance_only_answers_get():
    fixture = SignedGatewayFixture()
    response = await call(native_application(fixture), "POST", "/gamma/balance?hotkey=x")

    assert response.status_code == 405


# The onboarding page on kubetee.ai signs in the visitor's browser -----------------------------------

WEB_ORIGIN = {"Origin": "https://kubetee.ai"}


def cors_headers(response):
    return {name: value for name, value in response.headers.items() if name.startswith("access-control-")}


@pytest.mark.asyncio
async def test_web_page_can_read_its_signed_balance_and_new_key():
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    balance = await signed_call(
        fixture, app, "GET", balance_target(fixture.caller.ss58_address), extra_headers=WEB_ORIGIN
    )
    fixture.now_ns += 1
    key = await signed_call(fixture, app, "POST", "/key/generate", b'{"key_alias":"web"}', extra_headers=WEB_ORIGIN)

    for response in (balance, key):
        assert response.status_code == 200, response.text
        assert cors_headers(response) == {"access-control-allow-origin": "https://kubetee.ai"}
        assert response.headers["vary"] == "Origin"
    assert "origin" not in fixture.forwarded[0].headers


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path"), [("GET", "/key/list"), ("POST", "/key/block")])
async def test_web_page_can_list_and_block_the_visitors_keys(method, path):
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    response = await signed_call(fixture, app, method, path, b"" if method == "GET" else b"{}", extra_headers=WEB_ORIGIN)
    unsigned = await call(app, method, path, headers={**WEB_ORIGIN, "X-Bittensor-Hotkey": "x"})

    assert (response.status_code, unsigned.status_code) == (200, 401)
    for reply in (response, unsigned):
        assert cors_headers(reply) == {"access-control-allow-origin": "https://kubetee.ai"}


@pytest.mark.asyncio
async def test_web_page_can_read_why_it_was_refused():
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    target = balance_target(fixture.caller.ss58_address)
    unsigned = await call(app, "GET", target, headers=WEB_ORIGIN)
    badly_signed = await call(
        app,
        "POST",
        "/key/generate",
        content=b"{}",
        headers={**fixture.headers("POST", "/key/generate", b"{}"), "X-Bittensor-Signature": "00", **WEB_ORIGIN},
    )
    fixture.reconciler_response = httpx.Response(429, json={"error": {"code": "limit_reached"}})
    limited = await signed_call(fixture, app, "POST", "/key/generate", b"{}", extra_headers=WEB_ORIGIN)

    assert [unsigned.status_code, badly_signed.status_code, limited.status_code] == [401, 401, 429]
    for response in (unsigned, badly_signed, limited):
        assert response.headers.get_list("access-control-allow-origin") == ["https://kubetee.ai"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        None,
        "null",
        "http://kubetee.ai",
        "https://kubetee.ai:8443",
        "https://kubetee.ai.evil.test",
        "https://www.kubetee.ai",
        "https://llm.kubetee.ai",
        "https://KUBETEE.ai",
    ],
)
async def test_no_other_origin_gets_cors(origin):
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    target = balance_target(fixture.caller.ss58_address)
    extra = {"Origin": origin} if origin else {}
    balance = await signed_call(fixture, app, "GET", target, extra_headers=extra)
    fixture.now_ns += 1
    key = await signed_call(fixture, app, "POST", "/key/generate", b"{}", extra_headers=extra)
    preflight = await call(app, "OPTIONS", target, headers=extra)

    assert [balance.status_code, key.status_code, preflight.status_code] == [200, 200, 405]
    assert [cors_headers(response) for response in (balance, key, preflight)] == [{}, {}, {}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/key/update"),
        ("POST", "/key/unblock"),
        ("POST", "/key/delete"),
        ("POST", "/key/list"),
        ("GET", "/key/block"),
        ("POST", "/team/new"),
        ("POST", "/headers"),
    ],
)
async def test_web_page_reads_no_other_signed_route(method, path):
    fixture = SignedGatewayFixture()
    response = await signed_call(fixture, native_application(fixture), method, path, b"", extra_headers=WEB_ORIGIN)

    assert cors_headers(response) == {}


@pytest.mark.asyncio
async def test_balance_preflight_allows_the_signature_headers_and_nothing_else():
    fixture = SignedGatewayFixture()
    preflight = await call(
        native_application(fixture),
        "OPTIONS",
        "/gamma/balance?hotkey=x",
        headers={
            **WEB_ORIGIN,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization,x-bittensor-hotkey",
        },
    )

    assert preflight.status_code == 204
    assert preflight.content == b""
    assert cors_headers(preflight) == {
        "access-control-allow-origin": "https://kubetee.ai",
        "access-control-allow-methods": "GET",
        "access-control-allow-headers": (
            "x-bittensor-hotkey, x-bittensor-nonce, x-bittensor-receiver, x-bittensor-signature, x-bittensor-version"
        ),
    }
    assert fixture.verifications == []


@pytest.mark.asyncio
async def test_unsigned_key_generate_keeps_only_litellms_own_cors_header():
    """LiteLLM answers it with its own CORS layer; a second header would make browsers refuse the reply."""
    native = FastAPI()

    @native.post("/key/generate")
    async def generate():
        return JSONResponse({"native": True})

    native.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app = GammaHotkeyMiddleware(native, **middleware_options(SignedGatewayFixture()))
    response = await call(app, "POST", "/key/generate", content=b"{}", headers=WEB_ORIGIN)

    assert response.json() == {"native": True}
    assert response.headers.get_list("access-control-allow-origin") == ["*"]


_WEB_PAGE_PROBE = textwrap.dedent(
    r"""
    import asyncio, json, time
    import bittensor as bt
    import httpx
    import litellm.proxy.proxy_server as proxy_server
    import kubetee_client_e2ee, kubetee_error_text, kubetee_gamma_hotkey_bindings, kubetee_request_size
    import web_page_factory as factory

    app = proxy_server.app
    for module in (kubetee_request_size, kubetee_error_text, kubetee_gamma_hotkey_bindings):
        module.assert_installed(app)
    proxy_server.master_key = "sk-unit-web-page"
    proxy_server.general_settings["master_key"] = "sk-unit-web-page"

    ORIGIN = {"Origin": "https://kubetee.ai"}
    SIGNATURE = ("hotkey", "nonce", "receiver", "signature", "version")
    page = bt.sp_core.Keypair.create_from_uri("//Web-page-only-test-account")
    report = {"layers": [type(layer).__name__ for layer in kubetee_request_size.built_layers(app)]}

    def signed(method, path, body=b""):
        headers = bt.http_auth.sign(
            page, method=method, path=path, body=body, receiver_ss58=factory.RECEIVER, nonce_ns=time.time_ns()
        )
        return {**headers, **ORIGIN}

    def told(response):
        cors = [(name, value) for name, value in response.headers.multi_items() if name.startswith("access-control-")]
        return {"status": response.status_code, "cors": cors, "body": response.text}

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as browser:
            balance, generate = "/gamma/balance?hotkey=" + page.ss58_address, "/key/generate"
            routes = {
                "balance": ("GET", balance),
                "generate": ("POST", generate),
                "list": ("GET", "/key/list"),
                "block": ("POST", "/key/block"),
            }
            asked = {"Access-Control-Request-Headers": ",".join("x-bittensor-" + name for name in SIGNATURE)}
            for name, (method, path) in routes.items():
                preflight = {**ORIGIN, **asked, "Access-Control-Request-Method": method}
                report["preflight_" + name] = told(await browser.options(path, headers=preflight))
            report["balance"] = told(await browser.get(balance, headers=signed("GET", balance)))
            body = b'{"key_alias":"web"}'
            json_type = {"content-type": "application/json"}
            report["generate"] = told(
                await browser.post(generate, content=body, headers={**signed("POST", generate, body), **json_type})
            )
            report["list"] = told(await browser.get("/key/list", headers=signed("GET", "/key/list")))
            token = json.dumps({"key": "0" * 64}).encode()
            report["block"] = told(
                await browser.post("/key/block", content=token, headers={**signed("POST", "/key/block", token), **json_type})
            )
            wrong = {**signed("POST", generate, body), **json_type}
            report["changed_body"] = told(await browser.post(generate, content=body + b" ", headers=wrong))
            # Over 1 MB: the layer that looks at the size asks who is calling before it reads the body.
            large = b'{"key_alias":"' + b"a" * (2 * 1024 * 1024) + b'"}'
            report["large"] = told(
                await browser.post(generate, content=large, headers={**signed("POST", generate, large), **json_type})
            )

    asyncio.run(main())
    report["forwarded"] = factory.forwarded
    print("WEBPAGE " + json.dumps(report))
    """
)

_WEB_PAGE_FACTORY = textwrap.dedent(
    """
    import asyncio
    import bittensor as bt
    import httpx

    RECEIVER = bt.sp_core.Keypair.create_from_uri("//Web-page-only-test-receiver").ss58_address
    nonces = bt.http_auth.InMemoryNonceStore()
    forwarded = []

    async def verify(method, target, headers, body):
        caller = await asyncio.to_thread(
            bt.http_auth.verify, headers, body, method=method, path=target, self_hotkey_ss58=RECEIVER,
            expected_crypto_type=bt.sp_core.CRYPTO_SR25519, nonce_store=nonces,
        )
        return caller.hotkey_ss58

    def reconciler(request):
        forwarded.append([request.url.path, len(request.content)])
        return httpx.Response(200, json={"key": "sk-made-for-the-page"})

    def build():
        return {
            "verify_identity": verify,
            "key_for_hotkey": lambda hotkey: "sk-unit-never-funded",
            "receiver_hotkey": RECEIVER,
            "netuid": 90,
            "reconciler_url": "https://reconciler.test",
            "reconciler_client": lambda: httpx.AsyncClient(transport=httpx.MockTransport(reconciler)),
            "public_base_url": "https://gateway.test",
        }
    """
)


@pytest.fixture(scope="module")
def web_page_report(tmp_path_factory):
    """The page's calls against the real proxy application with every overlay layer in its place."""
    folder = tmp_path_factory.mktemp("web-page")
    (folder / "web_page_factory.py").write_text(_WEB_PAGE_FACTORY)
    env = {name: value for name, value in os.environ.items() if not name.startswith("KUBETEE_")}
    overlay = str(ROOT / "tools" / "kubetee-litellm-overlay")
    env["PYTHONPATH"] = os.pathsep.join([str(folder), overlay, env.get("PYTHONPATH", "")])
    env["KUBETEE_GAMMA_AUTH_FACTORY"] = "web_page_factory:build"
    env["KUBETEE_CLIENT_E2EE"] = "on"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-c", _WEB_PAGE_PROBE]
    result = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("WEBPAGE "))
    return json.loads(line.removeprefix("WEBPAGE "))


ONLY_THE_PAGE = [["access-control-allow-origin", "https://kubetee.ai"]]


def test_real_proxy_layers_around_the_web_page_calls(web_page_report):
    layers = web_page_report["layers"]
    assert layers[:3] == ["ServerErrorMiddleware", "ErrorTextMiddleware", "RequestSizeMiddleware"]
    assert layers.index("RequestSizeMiddleware") < layers.index("GammaHotkeyMiddleware") < layers.index("CORSMiddleware")


def test_real_proxy_answers_every_preflight_of_the_web_page(web_page_report):
    balance = web_page_report["preflight_balance"]
    assert (balance["status"], balance["body"]) == (204, "")
    for name, method in (("balance", "GET"), ("generate", "POST"), ("list", "GET"), ("block", "POST")):
        preflight = web_page_report["preflight_" + name]
        assert preflight["status"] in (200, 204), name
        cors = dict(preflight["cors"])
        assert len(cors) == len(preflight["cors"]), "a header sent twice makes a browser refuse the reply"
        assert cors["access-control-allow-origin"] in ("*", "https://kubetee.ai")
        assert method in cors["access-control-allow-methods"]
        for name in ("hotkey", "nonce", "receiver", "signature", "version"):
            assert f"x-bittensor-{name}" in cors["access-control-allow-headers"]


def test_real_proxy_lets_the_web_page_read_every_signed_reply(web_page_report):
    balance, generate = web_page_report["balance"], web_page_report["generate"]
    assert (balance["status"], balance["cors"]) == (200, ONLY_THE_PAGE), balance
    assert json.loads(balance["body"])["credited_usd"] == "0", balance
    assert (generate["status"], generate["cors"]) == (200, ONLY_THE_PAGE), generate
    assert json.loads(generate["body"]) == {"key": "sk-made-for-the-page"}
    for name in ("list", "block"):
        assert (web_page_report[name]["status"], web_page_report[name]["cors"]) == (200, ONLY_THE_PAGE), name
    refused = web_page_report["changed_body"]
    assert (refused["status"], refused["cors"]) == (401, ONLY_THE_PAGE), refused


def test_real_proxy_verifies_a_signed_body_over_the_free_size_too(web_page_report):
    large = web_page_report["large"]
    assert (large["status"], large["cors"]) == (200, ONLY_THE_PAGE), large
    assert [path.rpartition("/")[2] for path, _ in web_page_report["forwarded"]] == ["generate", "list", "block", "generate"]


# Discovery documents ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_services_document_is_public_with_cors():
    fixture = SignedGatewayFixture()
    response = await call(native_application(fixture), "GET", "/gamma/services.json")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["content-type"] == "application/json"
    document = response.json()
    assert document["description"]
    assert document == {
        "version": 1,
        "name": "KubeTEE",
        "description": document["description"],
        "publishers": [{"netuid": 90, "hotkey": fixture.receiver}],
        "services": [
            {"type": "openapi", "endpoint": f"{PUBLIC_BASE_URL}/gamma/openapi.json"},
            {"type": "mcp", "endpoint": f"{PUBLIC_BASE_URL}/mcp/"},
        ],
        "payments": [{"type": "gamma", "signature": "btauth/1", "balance": f"{PUBLIC_BASE_URL}/gamma/balance"}],
        "keys": {
            "create": {"operationId": "generateKey"},
            "list": {"operationId": "listKeys"},
            "revoke": {"operationId": "deleteKey"},
        },
        "pricing": f"{PUBLIC_BASE_URL}/gamma/pricing.json",
        "docs": "https://kubetee.ai",
    }
    assert fixture.verifications == []


@pytest.mark.asyncio
async def test_services_document_keys_name_signed_key_operations_of_the_spec():
    """The contract of ``btcli service key`` (bittensor 11.3.11, services.Service.resolve_key_operations):
    each ``keys.<action>.operationId`` names exactly one operation of the loaded specs, that operation
    accepts btauth/1, and ``create`` is present. btcli then calls it like ``service call``, with the
    operation's own inputs, so these stay the operations the onboarding calls by name."""
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    document = (await call(app, "GET", "/gamma/services.json")).json()
    spec = (await call(app, "GET", "/gamma/openapi.json")).json()

    keys = document["keys"]
    assert set(keys) == {"create", "list", "revoke"}
    by_id: dict[str, list] = {}
    for (path, method), operation in operations_of(spec).items():
        by_id.setdefault(operation["operationId"], []).append((path, method, operation))
    found = {}
    for action, entry in keys.items():
        assert set(entry) == {"operationId"}, action
        matches = by_id.get(entry["operationId"], [])
        assert len(matches) == 1, (action, entry)
        path, method, operation = matches[0]
        assert operation["security"] == [{"btauth": []}], action
        assert operation["tags"] == ["keys"], action
        found[action] = (method, path, operation)

    assert {action: (method, path) for action, (method, path, _) in found.items()} == {
        "create": ("post", "/key/generate"),
        "list": ("get", "/key/list"),
        "revoke": ("post", "/key/delete"),
    }
    # The routes the middleware forwards to the reconciler, so a key command never reaches native LiteLLM.
    for method, path, _ in found.values():
        assert (method.upper(), path) in hotkey_auth.KEY_ADMIN_ACTIONS

    def body(operation):
        return operation["requestBody"]["content"]["application/json"]["schema"]

    assert body(found["create"][2])["required"] == ["key_alias"]
    assert "requestBody" not in found["list"][2] and "parameters" not in found["list"][2]
    assert body(found["revoke"][2])["required"] == ["key"]
    assert set(body(found["revoke"][2])["properties"]) == {"key"}


@pytest.mark.asyncio
async def test_btcli_resolves_the_service_key_operations():
    """btcli's own resolver, where the installed bittensor has it (11.3.11 and later), reads the documents
    the gateway serves: three signed key actions and no key errors."""
    services = pytest.importorskip("bittensor.services")
    if not hasattr(services.Service, "resolve_key_operations"):
        pytest.skip(f"bittensor {bt.__version__} has no `service key` (11.3.11 added it)")
    import http.server
    import threading

    served: dict[str, dict] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            content = json.dumps(served[self.path]).encode() if self.path in served else b""
            self.send_response(200 if content else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    served["/gamma/services.json"] = hotkey_auth.build_services_document(base, 90, SignedGatewayFixture().receiver)
    served["/gamma/openapi.json"] = hotkey_auth.build_customer_openapi(native_openapi(), base)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        service = await services.load_url(f"{base}/gamma/services.json")
    finally:
        server.shutdown()
        server.server_close()

    actions, problems = service.resolve_key_operations()
    assert problems == {}
    assert {action: op.id for action, op in actions.items()} == {
        "create": "generateKey",
        "list": "listKeys",
        "revoke": "deleteKey",
    }
    assert all(op.auth == "hotkey" for op in actions.values())
    assert [(item.name, item.must_supply) for item in actions["revoke"].inputs] == [("key", True)]
    assert ("key_alias", True) in [(item.name, item.must_supply) for item in actions["create"].inputs]


@pytest.mark.asyncio
async def test_pricing_document_prices_every_paid_surface_from_the_public_hubs():
    fixture = SignedGatewayFixture()
    response = await call(native_application(fixture), "GET", "/gamma/pricing.json")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["content-type"] == "application/json"
    document = response.json()
    assert document["description"]
    assert document == {
        "version": 1,
        "currency": "USD",
        "description": document["description"],
        "models": [
            {
                "model": "synthetic/chat-model",
                "mode": "chat",
                "max_input_tokens": 1000,
                "max_output_tokens": 100,
                "usd_per_token": [
                    {
                        "input_cost_per_token": 2e-06,
                        "cache_read_input_token_cost": 2e-07,
                        "output_cost_per_token": 8e-06,
                    }
                ],
            },
            {
                "model": "synthetic/embedding-model",
                "mode": "embedding",
                "max_input_tokens": 512,
                "max_output_tokens": None,
                "usd_per_token": [{"input_cost_per_token": 5e-09, "output_cost_per_token": 0.0}],
            },
        ],
        "mcp_servers": [
            {"server": "per_call", "description": "Fixed price", "pricing": {"usd_per_call": 0.01}},
            {
                "server": "credits",
                "description": None,
                "pricing": {
                    "usd_per_call_by_tool": {"status": 0.0},
                    "metered": {
                        "tool_result_field": "creditsUsed",
                        "usd_per_unit": 0.0003,
                        "units_when_not_reported": {"map": 1},
                    },
                },
            },
            {
                "server": "reported",
                "description": None,
                "pricing": {"metered": {"tool_result_field": "cost_usd", "usd_per_unit": 1}},
            },
            {"server": "free-server", "description": None, "pricing": {"free": True}},
        ],
        "skills": [{"name": "synthetic-skill", "version": "1.0.0", "pricing": {"free": True}}],
        "agents": [{"name": "synthetic-agent", "url": "https://llm.gateway.test/a2a/agent-1"}],
        "sources": {
            "models": f"{PUBLIC_BASE_URL}/public/model_hub",
            "mcp_servers": f"{PUBLIC_BASE_URL}/public/mcp_hub",
            "skills": f"{PUBLIC_BASE_URL}/public/skill_hub",
            "agents": f"{PUBLIC_BASE_URL}/public/agent_hub",
        },
    }
    assert sorted(fixture.hub_requests) == ["agent_hub", "mcp_hub", "model_hub", "skill_hub"]
    assert fixture.verifications == []


@pytest.mark.asyncio
async def test_pricing_hub_calls_carry_the_servers_lifespan_state():
    fixture = SignedGatewayFixture()
    fixture.hub_needs_lifespan_state = True
    app = native_application(fixture)

    async def server(scope, receive, send):
        await app({**scope, "state": {"database": "lifespan-database"}}, receive, send)

    response = await call(server, "GET", "/gamma/pricing.json")

    assert response.status_code == 200, response.text
    assert response.json()["skills"] == [{"name": "synthetic-skill", "version": "1.0.0", "pricing": {"free": True}}]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
async def test_pricing_document_follows_hub_changes_within_a_minute():
    fixture = SignedGatewayFixture()
    clock = Clock()
    app = native_application(fixture, clock=clock)
    first = await call(app, "GET", "/gamma/pricing.json")
    fixture.hubs["model_hub"][1][0]["input_cost_per_token"] = 3e-06
    fixture.hubs["model_hub"][1][0]["deployment_pricing"] = []
    clock.now += 59
    cached = await call(app, "GET", "/gamma/pricing.json")
    clock.now += 2
    refreshed = await call(app, "GET", "/gamma/pricing.json")

    assert cached.json() == first.json()
    assert first.json()["models"][0]["usd_per_token"][0]["input_cost_per_token"] == 2e-06
    assert refreshed.json()["models"][0]["usd_per_token"] == [
        {"input_cost_per_token": 3e-06, "output_cost_per_token": 8e-06}
    ]


@pytest.mark.asyncio
async def test_pricing_hub_failure_is_a_503_and_is_retried(caplog):
    fixture = SignedGatewayFixture()
    fixture.hubs["skill_hub"] = (500, {"detail": "Failed to list skills"})
    app = native_application(fixture)
    with caplog.at_level(logging.WARNING, logger="kubetee.gamma"):
        failed = await call(app, "GET", "/gamma/pricing.json")
    fixture.hubs = public_hubs()
    recovered = await call(app, "GET", "/gamma/pricing.json")

    assert failed.status_code == 503
    assert failed.json() == {"error": "unavailable"}
    assert failed.headers["access-control-allow-origin"] == "*"
    assert recovered.status_code == 200
    assert "public hubs answered {'skills': 500}" in caplog.records[0].getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/gamma/services.json", "/gamma/openapi.json", "/gamma/pricing.json"])
async def test_discovery_answers_cors_preflight_and_refuses_writes(path):
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    preflight = await call(app, "OPTIONS", path)
    write = await call(app, "POST", path, content=b"{}")

    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == "*"
    assert write.status_code == 405
    assert write.headers["access-control-allow-origin"] == "*"


EXPECTED_OPERATIONS = {
    ("/v1/chat/completions", "post"): "createChatCompletion",
    ("/v1/responses", "post"): "createResponse",
    ("/v1/messages", "post"): "createMessage",
    ("/v1/embeddings", "post"): "createEmbedding",
    ("/v1/systemone", "post"): "createSystemOneDecision",
    ("/v1/decisions", "post"): "createDecision",
    ("/v1/images/generations", "post"): "createImage",
    ("/v1/images/edits", "post"): "editImage",
    ("/v1/videos", "post"): "createVideo",
    ("/v1/videos/{video_id}", "get"): "getVideo",
    ("/v1/videos/{video_id}/content", "get"): "downloadVideo",
    ("/v1/models", "get"): "listModels",
    ("/key/generate", "post"): "generateKey",
    ("/key/list", "get"): "listKeys",
    ("/key/update", "post"): "renameKey",
    ("/key/block", "post"): "blockKey",
    ("/key/unblock", "post"): "unblockKey",
    ("/key/delete", "post"): "deleteKey",
    ("/gamma/balance", "get"): "getBalance",
}


def operations_of(spec):
    return {(path, method): operation for path, item in spec["paths"].items() for method, operation in item.items()}


def assert_customer_spec(spec, public_base_url):
    """Checks shared with the real-LiteLLM spec test in test_kubetee_gamma_hotkey_bindings.py."""
    from openapi_spec_validator import validate

    validate(spec)
    operations = operations_of(spec)
    assert {key: operation["operationId"] for key, operation in operations.items()} == EXPECTED_OPERATIONS
    assert spec["servers"] == [{"url": public_base_url}]
    text = json.dumps(spec)
    assert text.count("X-KubeTEE-Nonce:") == 1 and text.count("X-KubeTEE-Proof:") == 1
    assert "X-KubeTEE-Nonce: exactly 64 hex characters" in spec["info"]["description"]
    assert "X-KubeTEE-Evidence-Format: compact" in spec["info"]["description"]
    assert spec["components"]["securitySchemes"] == {"btauth": hotkey_auth.BTAUTH_SCHEME}
    assert spec["security"] == [{"btauth": []}]
    for (path, _method), operation in operations.items():
        assert operation["security"] == [{"btauth": []}], path
        assert operation["summary"]
        names = [parameter["name"] for parameter in operation.get("parameters", [])]
        assert all(parameter["in"] in ("query", "path") for parameter in operation.get("parameters", []))
        body = operation.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
        if "$ref" in body:
            body = spec["components"]["schemas"][body["$ref"].rsplit("/", 1)[1]]
        names += list(body.get("properties", {}))
        assert len({name.lower() for name in names}) == len(names), (path, names)
        assert "402" in operation["responses"] or path == "/gamma/balance"
    references = []
    hotkey_auth._collect_refs(spec, references)
    for reference in references:
        assert reference.startswith("#/components/schemas/"), reference
        assert reference.rsplit("/", 1)[1] in spec["components"]["schemas"], reference
    assert "APIKeyHeader" not in json.dumps(spec)
    assert "x-litellm-api-key" not in json.dumps(spec)
    key_bodies = {
        path: set(operations[(path, "post")]["requestBody"]["content"]["application/json"]["schema"]["properties"])
        for path in ("/key/generate", "/key/update", "/key/block", "/key/unblock", "/key/delete")
    }
    assert key_bodies == {
        "/key/generate": {"key_alias", "max_budget", "duration", "models"},
        "/key/update": {"key", "key_alias"},
        "/key/block": {"key"},
        "/key/unblock": {"key"},
        "/key/delete": {"key"},
    }
    for path in key_bodies:
        schema = operations[(path, "post")]["requestBody"]["content"]["application/json"]["schema"]
        assert schema["additionalProperties"] is False
    assert "requestBody" not in operations[("/key/list", "get")]
    assert "parameters" not in operations[("/key/list", "get")]
    assert [parameter["name"] for parameter in operations[("/gamma/balance", "get")]["parameters"]] == ["hotkey"]
    refused = customer_refused_body_fields()
    for (path, _method), operation in operations.items():
        for media in operation.get("requestBody", {}).get("content", {}).values():
            body = media.get("schema", {})
            if "$ref" in body:
                body = spec["components"]["schemas"][body["$ref"].rsplit("/", 1)[1]]
            assert not refused & set(body.get("properties", {})), (path, sorted(refused & set(body["properties"])))
            assert not refused & set(body.get("required", [])), path


def customer_refused_body_fields():
    """Body fields native LiteLLM refuses, ignores or overwrites for a customer, read from litellm itself."""
    from litellm.litellm_core_utils.clientside_credential_handler import clientside_credential_keys
    from litellm.proxy.auth.auth_utils import _BANNED_REQUEST_BODY_PARAMS
    from litellm.proxy.litellm_pre_call_utils import _UNTRUSTED_ROOT_CONTROL_FIELDS
    from litellm.types.router import CredentialLiteLLMParams

    return (
        frozenset(_BANNED_REQUEST_BODY_PARAMS)
        | frozenset(clientside_credential_keys)
        | frozenset(CredentialLiteLLMParams.model_fields)
        | frozenset(_UNTRUSTED_ROOT_CONTROL_FIELDS)
        | {"custom_llm_provider", "api_type", "litellm_call_id", "litellm_logging_obj"}
    )


@pytest.mark.asyncio
async def test_openapi_drops_body_fields_native_litellm_refuses_for_customers():
    fixture = SignedGatewayFixture()
    refused_inline = [
        "api_base",
        "base_url",
        "api_key",
        "api_type",
        "api_version",
        "custom_llm_provider",
        "litellm_call_id",
        "litellm_logging_obj",
        "logger_fn",
        "user_config",
        "vertex_project",
        "aws_region_name",
    ]
    embeddings = fixture.native_spec["paths"]["/v1/embeddings"]["post"]["requestBody"]["content"]["application/json"]
    embeddings["schema"]["properties"].update({name: {"type": "string"} for name in refused_inline})
    embeddings["schema"]["properties"]["timeout"] = {"type": "number"}
    embeddings["schema"]["required"] = ["model", "api_base", "custom_llm_provider"]
    responses = fixture.native_spec["paths"]["/v1/responses"]["post"]["requestBody"]["content"]["application/json"]
    fixture.native_spec["components"]["schemas"]["ResponsesBody"] = {
        "type": "object",
        "required": ["model", "input", "api_key"],
        "properties": {
            "model": {"type": "string"},
            "input": {"type": "string"},
            "api_key": {"type": "string"},
            "base_url": {"type": "string"},
            "aws_web_identity_token": {"type": "string"},
            "store": {"type": "boolean"},
        },
    }
    responses["schema"] = {"$ref": "#/components/schemas/ResponsesBody"}
    fixture.native_spec["components"]["schemas"]["ModelCard"]["properties"]["api_base"] = {"type": "string"}
    native_before = json.dumps(fixture.native_spec, sort_keys=True)

    response = await call(native_application(fixture), "GET", "/gamma/openapi.json")

    assert response.status_code == 200, response.text
    spec = response.json()
    assert_customer_spec(spec, PUBLIC_BASE_URL)
    operations = operations_of(spec)
    embedding_body = operations[("/v1/embeddings", "post")]["requestBody"]["content"]["application/json"]["schema"]
    assert sorted(embedding_body["properties"]) == ["model", "timeout"]
    assert embedding_body["required"] == ["model"]
    responses_body = spec["components"]["schemas"]["ResponsesBody"]
    assert sorted(responses_body["properties"]) == ["input", "model", "store"]
    assert responses_body["required"] == ["model", "input"]
    assert "api_base" in spec["components"]["schemas"]["ModelCard"]["properties"], "response schemas stay native"
    assert json.dumps(fixture.native_spec, sort_keys=True) == native_before, "the native spec must not be mutated"


@pytest.mark.asyncio
async def test_openapi_chat_body_lists_every_chat_parameter_native_litellm_accepts():
    from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS, OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS

    fixture = SignedGatewayFixture()
    chat = fixture.native_spec["paths"]["/v1/chat/completions"]["post"]["requestBody"]["content"]["application/json"]
    chat["schema"]["properties"]["temperature"] = {"type": "number", "description": "native"}

    response = await call(native_application(fixture), "GET", "/gamma/openapi.json")

    assert response.status_code == 200, response.text
    spec = response.json()
    assert_customer_spec(spec, PUBLIC_BASE_URL)
    body = operations_of(spec)[("/v1/chat/completions", "post")]["requestBody"]["content"]["application/json"]["schema"]
    accepted = set(OPENAI_CHAT_COMPLETION_PARAMS) - OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS - customer_refused_body_fields()
    assert {"reasoning_effort", "max_completion_tokens"} <= accepted
    assert accepted <= set(body["properties"])
    assert not set(body["properties"]) & customer_refused_body_fields()
    assert body["properties"]["temperature"] == {"type": "number", "description": "native"}
    assert body["required"] == ["model", "messages"]
    embeddings = operations_of(spec)[("/v1/embeddings", "post")]["requestBody"]["content"]["application/json"]
    assert "reasoning_effort" not in embeddings["schema"]["properties"]


@pytest.mark.asyncio
async def test_openapi_messages_body_lists_every_messages_parameter_native_litellm_accepts():
    from litellm.llms.anthropic.messages.native.utils import anthropic_messages_optional_param_keys

    fixture = SignedGatewayFixture()

    response = await call(native_application(fixture), "GET", "/gamma/openapi.json")

    assert response.status_code == 200, response.text
    spec = response.json()
    assert_customer_spec(spec, PUBLIC_BASE_URL)
    body = operations_of(spec)[("/v1/messages", "post")]["requestBody"]["content"]["application/json"]["schema"]
    accepted = anthropic_messages_optional_param_keys() - customer_refused_body_fields()
    assert {"tools", "tool_choice", "thinking", "stop_sequences", "top_p", "top_k"} <= accepted
    assert accepted <= set(body["properties"])
    assert not set(body["properties"]) & customer_refused_body_fields()
    assert set(body["properties"]) == accepted | {"model", "messages"}
    assert body["properties"]["max_tokens"] == {"type": "integer", "minimum": 1}
    assert body["properties"]["temperature"] == {"type": "number"}
    assert body["required"] == ["model", "messages", "max_tokens"]
    assert body["additionalProperties"] is True
    assert hotkey_auth._MESSAGES_BODY["content"]["application/json"]["schema"]["properties"].keys() == {
        "model",
        "messages",
        "max_tokens",
        "system",
        "stream",
        "temperature",
    }, "the module-level body must not be mutated"


@pytest.mark.asyncio
async def test_openapi_document_is_the_filtered_native_spec_signed_with_btauth():
    fixture = SignedGatewayFixture()
    app = native_application(fixture)
    response = await call(app, "GET", "/gamma/openapi.json")
    again = await call(app, "GET", "/gamma/openapi.json", headers=fixture.headers("GET", "/gamma/openapi.json", b""))

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["content-type"] == "application/json"
    assert again.content == response.content
    assert fixture.openapi_calls == 1
    assert fixture.verifications == []
    spec = response.json()
    assert_customer_spec(spec, PUBLIC_BASE_URL)
    assert set(spec["components"]["schemas"]) == {
        "ModelList",
        "ModelCard",
        "DecisionsResponse",
        "OpenAIDecisionResponse",
        *hotkey_auth._GAMMA_COMPONENTS,
    }
    operations = operations_of(spec)
    chat = operations[("/v1/chat/completions", "post")]
    native_chat = fixture.native_spec["paths"]["/v1/chat/completions"]["post"]["requestBody"]
    native_schema = native_chat["content"]["application/json"]["schema"]
    chat_schema = chat["requestBody"]["content"]["application/json"]["schema"]
    assert chat["requestBody"]["required"] == native_chat["required"]
    assert chat_schema["required"] == native_schema["required"]
    assert {name: chat_schema["properties"][name] for name in native_schema["properties"]} == native_schema["properties"]
    assert chat["description"] == "Native description."
    assert [parameter["name"] for parameter in operations[("/v1/models", "get")]["parameters"]] == ["team_id"]
    assert operations[("/v1/messages", "post")]["requestBody"]["content"]["application/json"]["schema"]["required"] == [
        "model",
        "messages",
        "max_tokens",
    ]
    assert [tag["name"] for tag in spec["tags"]] == ["inference", "decisions", "images", "videos", "keys", "balance"]
    assert fixture.native_spec == native_openapi(), "the native spec must not be mutated"


@pytest.mark.asyncio
async def test_openapi_build_failure_is_a_503_and_is_retried(caplog):
    fixture = SignedGatewayFixture()
    del fixture.native_spec["paths"]["/v1/embeddings"]
    app = native_application(fixture)
    with caplog.at_level(logging.WARNING, logger="kubetee.gamma"):
        failed = await call(app, "GET", "/gamma/openapi.json")
        fixture.native_spec = native_openapi()
        recovered = await call(app, "GET", "/gamma/openapi.json")

    assert failed.status_code == 503
    assert failed.json() == {"error": "unavailable"}
    assert failed.headers["access-control-allow-origin"] == "*"
    assert recovered.status_code == 200
    assert fixture.openapi_calls == 2
    # The 503 body stays generic, but the gateway log names the cause once per failed build.
    records = [record for record in caplog.records if record.name == "kubetee.gamma"]
    assert [record.levelno for record in records] == [logging.WARNING]
    assert "/gamma/openapi.json" in records[0].getMessage()
    assert "ValueError: native OpenAPI spec has no POST /v1/embeddings" in records[0].getMessage()


def test_spec_builder_refuses_external_or_unresolved_references():
    spec = native_openapi()
    spec["paths"]["/v1/models"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
        "$ref": "other.json#/Model"
    }
    with pytest.raises(ValueError, match="unsupported"):
        hotkey_auth.build_customer_openapi(spec, PUBLIC_BASE_URL)
    spec = native_openapi()
    del spec["components"]["schemas"]["ModelCard"]
    with pytest.raises(ValueError, match="unresolved"):
        hotkey_auth.build_customer_openapi(spec, PUBLIC_BASE_URL)


# The route of every model kind the gateway sells (pricing.json "mode"), and the operations a caller of that kind needs.
MODE_OPERATIONS = {
    "chat": {"createChatCompletion", "createResponse", "createMessage"},
    "embedding": {"createEmbedding"},
    "decisions": {"createSystemOneDecision", "createDecision"},
    "image_generation": {"createImage", "editImage"},
    "video_generation": {"createVideo", "getVideo", "downloadVideo"},
}


def test_openapi_lists_the_operations_of_every_model_kind():
    spec = hotkey_auth.build_customer_openapi(native_openapi(), PUBLIC_BASE_URL)
    advertised = {operation["operationId"] for operation in operations_of(spec).values()}

    for mode, needed in MODE_OPERATIONS.items():
        assert needed <= advertised, (mode, sorted(needed - advertised))
    for prose in (spec["info"]["description"], hotkey_auth.build_services_document(PUBLIC_BASE_URL, 90, "5x")["description"]):
        assert all(word in prose for word in ("decision", "image", "video")), prose


def test_media_operations_keep_the_signed_scheme_and_the_balance_refusal():
    spec = hotkey_auth.build_customer_openapi(native_openapi(), PUBLIC_BASE_URL)
    operations = operations_of(spec)

    systemone = operations[("/v1/systemone", "post")]
    body = systemone["requestBody"]["content"]["application/json"]["schema"]
    assert body["required"] == ["state", "questions", "model"]
    assert systemone["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/DecisionsResponse"
    }
    image = operations[("/v1/images/generations", "post")]
    assert image["requestBody"]["content"]["application/json"]["schema"]["required"] == ["model", "prompt"]
    assert "parameters" not in image, "the native model query parameter is not part of the customer body"
    video = operations[("/v1/videos", "post")]["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert video["required"] == ["model", "prompt", "seconds"]
    assert {"aspect_ratio", "size", "input_reference", "input_references", "extra_params"} <= set(video["properties"])
    assert video["properties"]["seconds"]["pattern"] == "^[1-9][0-9]*$"
    download = operations[("/v1/videos/{video_id}/content", "get")]
    assert list(download["responses"]["200"]["content"]) == ["video/mp4"]
    for key in [("/v1/videos/{video_id}", "get"), ("/v1/videos/{video_id}/content", "get")]:
        assert [parameter["name"] for parameter in operations[key]["parameters"]] == ["video_id"]
    for key in EXPECTED_OPERATIONS:
        if key[0].startswith("/v1/") and key != ("/v1/models", "get"):
            operation = operations[key]
            assert operation["security"] == [{"btauth": []}], key
            assert operation["responses"]["402"]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/KubeTEEGammaError"
            }, key
            assert "429" in operation["responses"], key
    for key in [("/v1/models", "get"), ("/gamma/balance", "get")]:
        assert "429" not in operations[key]["responses"], key
    # The key operations keep their own 429 (key management rate limit), not the fresh-evidence one.
    assert "X-KubeTEE-Nonce" not in operations[("/key/generate", "post")]["responses"]["429"]["description"]
    assert "calibrated" not in json.dumps(spec)


def test_video_seconds_pattern_is_the_form_the_gateway_accepts():
    import re

    import kubetee_videos

    pattern = hotkey_auth._MEDIA_OPERATIONS[("/v1/videos", "post")]["requestBody"]["content"]["multipart/form-data"][
        "schema"
    ]["properties"]["seconds"]["pattern"]
    for value in ("4", "6", "15", "120", "0", "04", "6.0", " 6", "-5", ""):
        assert bool(re.fullmatch(pattern, value)) == bool(kubetee_videos._WHOLE_SECONDS.fullmatch(value)), value
    assert kubetee_videos.MIN_SECONDS == 4.0


def test_documented_media_reference_form_is_the_one_the_gateway_forwards():
    """image_reference etc.: one form field holding a JSON list; a repeated field keeps only its last value."""
    from litellm.llms.hosted_vllm.videos.transformation import HostedVLLMVideoConfig
    from litellm.types.router import GenericLiteLLMParams
    from starlette.datastructures import FormData

    assert "JSON list" in hotkey_auth._MEDIA_REFERENCE["description"]
    # The proxy reads a multipart body as dict(FormData) (read_request_body): a repeated field keeps its last value.
    form = FormData([("image_reference", '{"image_url": "data:a"}'), ("image_reference", '{"image_url": "data:b"}')])
    assert dict(form)["image_reference"] == '{"image_url": "data:b"}'

    def transform(value):
        data, _files, _url = HostedVLLMVideoConfig().transform_video_create_request(
            model="m",
            prompt="p",
            api_base="https://video-backend.invalid/v1/videos",
            video_create_optional_request_params={"seconds": "6", "image_reference": value},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        return data

    listed = json.dumps([{"image_url": "data:image/png;base64,AAAA"}, {"image_url": "data:image/png;base64,BBBB"}])
    assert transform(listed)["image_reference"] == listed, "a JSON list is forwarded unchanged, in order"
    # The list is parsed, not passed blind: each entry's URL is checked.
    with pytest.raises(Exception, match="scheme"):
        transform(json.dumps([{"image_url": "data:image/png;base64,AAAA"}, {"image_url": "file:///etc/passwd"}]))


@pytest.mark.parametrize(
    ("path", "method"), [("/v1/images/generations", "post"), ("/v1/videos", "post"), ("/v1/videos/{video_id}", "get")]
)
def test_spec_builder_refuses_a_media_route_native_litellm_does_not_serve(path, method):
    spec = native_openapi()
    del spec["paths"][path][method]

    with pytest.raises(ValueError, match=f"native OpenAPI spec has no {method.upper()} {path}"):
        hotkey_auth.build_customer_openapi(spec, PUBLIC_BASE_URL)


@pytest.mark.asyncio
async def test_every_advertised_inference_route_reaches_native_litellm_with_the_hotkey_key():
    """Each advertised inference route, signed, is forwarded by the middleware with the hotkey's key.

    A fake native app answers; this proves the middleware's routing, not what LiteLLM or a backend does.
    """
    fixture = SignedGatewayFixture()
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def native(path: str, request: Request):
        return JSONResponse({"native_path": f"/{path}", "authorization": request.headers.get("authorization")})

    app.add_middleware(GammaHotkeyMiddleware, **middleware_options(fixture))
    spec = hotkey_auth.build_customer_openapi(native_openapi(), PUBLIC_BASE_URL)

    for (path, method), operation in operations_of(spec).items():
        if operation["tags"] == ["keys"] or path == "/gamma/balance":
            assert (method.upper(), path) in hotkey_auth.KEY_ADMIN_ACTIONS or path == "/gamma/balance"
            continue
        target = path.replace("{video_id}", "video_abc")
        segments = target.removeprefix("/v1").strip("/").split("/")
        assert segments[0] not in hotkey_auth._MANAGEMENT_SEGMENTS, path
        body = b"{}" if method == "post" else b""
        fixture.now_ns += 1  # a fresh btauth/1 nonce per request
        response = await signed_call(fixture, app, method.upper(), target, body)
        assert response.status_code == 200, (path, response.text)
        assert response.json() == {"native_path": target, "authorization": f"Bearer {DERIVED_KEY}"}, path
    # The video list is blocked for every key (kubetee_route_guard), so it is never advertised.
    assert "get" not in spec["paths"]["/v1/videos"]
    assert "/v1/videos/{video_id}/remix" not in spec["paths"]


@pytest.mark.asyncio
async def test_unknown_gamma_path_is_not_found():
    fixture = SignedGatewayFixture()
    response = await call(native_application(fixture), "GET", "/gamma/credit-guard/status")

    assert response.status_code == 404
    assert "x-native-response" not in response.headers
