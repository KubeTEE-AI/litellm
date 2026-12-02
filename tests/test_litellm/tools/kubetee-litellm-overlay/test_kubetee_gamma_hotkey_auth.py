import asyncio
import copy
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import bittensor as bt
import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "kubetee-litellm-overlay"))
import kubetee_gamma_hotkey_auth as hotkey_auth
from kubetee_gamma_hotkey_auth import GammaAccountScope, GammaHotkeyMiddleware, VerifiedIdentity, project_balance

FIXTURES = json.loads(
    (ROOT / "tests" / "test_litellm" / "tools" / "kubetee-litellm-overlay" / "gamma_litellm_key_info.json").read_text()
)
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


def test_balance_projects_the_actual_native_key_info_with_exact_usage():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["spend"] = 0.30000000000000004

    assert project_balance(native["info"]["key_alias"], native) == {
        "hotkey": native["info"]["key_alias"],
        "credited_usd": "1",
        "used_usd": "0.30000000000000004",
        "remaining_usd": "0.69999999999999996",
    }


@pytest.mark.parametrize("spend", [True, float("nan"), float("inf"), -0.1])
def test_balance_rejects_invalid_spend(spend):
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["spend"] = spend

    with pytest.raises(ValueError, match="native spend"):
        project_balance(native["info"]["key_alias"], native)


def test_balance_clamps_only_remaining_after_actual_overspend():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["spend"] = 1.6

    assert project_balance(native["info"]["key_alias"], native)["used_usd"] == "1.6"
    assert project_balance(native["info"]["key_alias"], native)["remaining_usd"] == "0"


class SignedGatewayFixture:
    receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-receiver").ss58_address
    caller = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-sender")
    now_ns = 2_000_000_000_000

    def __init__(self):
        self.nonces = bt.http_auth.InMemoryNonceStore()
        self.record = copy.deepcopy(FIXTURES["funded_create"][0])
        self.record["key"] = hashlib.sha256(b"synthetic-mapped-key").hexdigest()
        self.record["info"]["key_alias"] = self.caller.ss58_address
        self.record["info"]["metadata"]["gamma_v1_3"]["customer_hotkey"] = self.caller.ss58_address
        self.record["info"]["metadata"]["gamma_v1_3"]["receiver_hotkey"] = self.receiver
        self.verified_receiver = self.receiver
        self.lookups = []
        self.derivations = []

    def headers(self, method: str, path: str, body: bytes):
        return bt.http_auth.sign(
            self.caller,
            method=method,
            path=path,
            body=body,
            receiver_ss58=self.receiver,
            nonce_ns=self.now_ns,
        )

    async def sdk_caller(self, request: Request, body: bytes):
        return await asyncio.to_thread(
            bt.http_auth.verify,
            request.headers,
            body,
            method=request.method,
            path=request.scope["raw_path"].decode("ascii")
            + (f"?{request.scope['query_string'].decode('ascii')}" if request.scope["query_string"] else ""),
            self_hotkey_ss58=self.receiver,
            expected_crypto_type=bt.sp_core.CRYPTO_SR25519,
            nonce_store=self.nonces,
            now_ns=self.now_ns,
        )

    async def verify(self, request: Request, body: bytes):
        identity = await self.sdk_caller(request, body)
        return VerifiedIdentity(hotkey=identity.hotkey_ss58, receiver=self.verified_receiver)

    async def lookup(self, hotkey: str):
        self.lookups.append(hotkey)
        return copy.deepcopy(self.record) if hotkey == self.caller.ss58_address else None

    async def derive(self, hotkey: str) -> str:
        self.derivations.append(hotkey)
        assert hotkey == self.caller.ss58_address
        return "synthetic-mapped-key"


def native_application(fixture: SignedGatewayFixture, verify_identity=None, **middleware_options):
    app = FastAPI()

    @app.post("/embeddings")
    async def embeddings(request: Request):
        assert request.headers["authorization"] == "Bearer synthetic-mapped-key"
        return JSONResponse(
            {
                "model": "synthetic-test-model",
                "body": (await request.body()).decode(),
                "hotkey_authenticated": True,
            }
        )

    @app.post("/headers")
    async def headers_route(request: Request):
        return JSONResponse(
            {
                "authorization": request.headers.get("authorization"),
                "x_goog_api_key": request.headers.get("x-goog-api-key"),
                "ocp_apim_subscription_key": request.headers.get("ocp-apim-subscription-key"),
                "x_runtime_native_key": request.headers.get("x-runtime-native-key"),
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

    @app.get("/key/info")
    async def key_info():
        return Response(
            content=b'{"info":{"key":"native-value"},"spend":0.30000000000000004}',
            media_type="application/json",
            headers={"x-native-response": "preserved"},
        )

    app.add_middleware(
        GammaHotkeyMiddleware,
        verify_identity=fixture.verify if verify_identity is None else verify_identity,
        lookup_account=fixture.lookup,
        key_for_hotkey=fixture.derive,
        native_credential_headers=lambda: NATIVE_CREDENTIAL_HEADERS | {"x-runtime-native-key"},
        account_scope=GammaAccountScope(
            receiver=fixture.receiver,
            netuid=90,
            service_generation=7,
            service_namespace="test-gamma-accounting",
            team_id="test-gamma-team",
        ),
        **middleware_options,
    )
    return app


@pytest.mark.asyncio
async def test_signed_hotkey_uses_native_bearer_authorization_on_a_paid_route():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"signed"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers={
                "Content-Type": "application/json",
                **fixture.headers("POST", "/embeddings", payload),
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "model": "synthetic-test-model",
        "body": payload.decode(),
        "hotkey_authenticated": True,
    }
    assert fixture.lookups == [fixture.caller.ss58_address]


@pytest.mark.asyncio
async def test_signed_balance_query_returns_exact_actual_spend_projection():
    fixture = SignedGatewayFixture()
    fixture.record["info"]["spend"] = 0.30000000000000004
    target = f"/key/info?{urlencode({'hotkey': fixture.caller.ss58_address})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            target,
            headers=fixture.headers("GET", target, b""),
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "hotkey": fixture.caller.ss58_address,
        "credited_usd": "1",
        "used_usd": "0.30000000000000004",
        "remaining_usd": "0.69999999999999996",
    }
    assert "notice" not in response.json()
    assert not any(name.lower().startswith("x-gamma") for name in response.headers)
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_signed_balance_query_for_unknown_hotkey_returns_zeros_without_derivation():
    fixture = SignedGatewayFixture()
    fixture.record = None
    target = f"/key/info?{urlencode({'hotkey': fixture.caller.ss58_address})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            target,
            headers=fixture.headers("GET", target, b""),
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "hotkey": fixture.caller.ss58_address,
        "credited_usd": "0",
        "used_usd": "0",
        "remaining_usd": "0",
    }
    assert fixture.lookups == [fixture.caller.ss58_address]
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_signed_balance_query_cannot_name_another_account():
    fixture = SignedGatewayFixture()
    other = bt.sp_core.Keypair.create_from_uri("//Gamma-only-other-sender").ss58_address
    target = f"/key/info?{urlencode({'hotkey': other})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            target,
            headers=fixture.headers("GET", target, b""),
        )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "permission_denied"
    assert other not in response.text
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_native_key_info_response_is_preserved_byte_for_byte():
    fixture = SignedGatewayFixture()
    other = bt.sp_core.Keypair.create_from_uri("//Gamma-only-other-sender").ss58_address
    target = f"/key/info?{urlencode({'hotkey': other})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            target,
            headers={
                "Authorization": "Bearer native-key",
                **fixture.headers("GET", target, b"not-the-received-body"),
            },
        )

    assert response.status_code == 200, response.text
    assert response.content == b'{"info":{"key":"native-value"},"spend":0.30000000000000004}'
    assert response.headers["x-native-response"] == "preserved"
    assert fixture.lookups == []
    assert fixture.derivations == []


def native_control_application(credential_headers=NATIVE_CREDENTIAL_HEADERS):
    async def unexpected_callback(*args):
        raise AssertionError("native traffic must not invoke Gamma account authentication")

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

    @app.post("/native-headers")
    async def native_headers(request: Request):
        return JSONResponse(
            {
                "x_goog_api_key": request.headers.get("x-goog-api-key"),
                "ocp_apim_subscription_key": request.headers.get("ocp-apim-subscription-key"),
                "x_runtime_native_key": request.headers.get("x-runtime-native-key"),
                "body": (await request.body()).decode(),
            }
        )

    @app.get("/native")
    async def native_get():
        return Response(content=b"native-get-response")

    app.add_middleware(
        GammaHotkeyMiddleware,
        verify_identity=unexpected_callback,
        lookup_account=unexpected_callback,
        key_for_hotkey=unexpected_callback,
        native_credential_headers=lambda: credential_headers,
        account_scope=GammaAccountScope(
            receiver="native-control-receiver",
            netuid=0,
            service_generation=0,
            service_namespace="native-control",
            team_id="native-control-team",
        ),
    )
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header", "value"),
    [("authorization", "Bearer native-key"), ("x-litellm-api-key", "native-secondary-key")],
)
async def test_native_credentials_preserve_streaming_and_body_without_gamma_callbacks(header, value):
    payload = b'{"model":"native-model","input":"unchanged native bytes"}'
    transport = httpx.ASGITransport(app=native_control_application())
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/native",
            content=payload,
            headers={header: value, "X-Bittensor-Hotkey": "must-not-be-verified"},
        )

    assert response.status_code == 200, response.text
    assert response.content == payload
    assert response.headers["x-seen-authorization"] == (value if header == "authorization" else "")
    assert response.headers["x-seen-litellm-key"] == (value if header == "x-litellm-api-key" else "")


@pytest.mark.asyncio
async def test_request_without_payment_headers_passes_through_without_gamma_callbacks():
    transport = httpx.ASGITransport(app=native_control_application())
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get("/native")

    assert response.status_code == 200, response.text
    assert response.content == b"native-get-response"


@pytest.mark.asyncio
@pytest.mark.parametrize(("spend", "expected_status"), [(0.9995, 200), (1.0, 402), (1.0005, 402)])
async def test_signed_inference_admission_uses_actual_spend_without_estimates(spend, expected_status):
    fixture = SignedGatewayFixture()
    fixture.record["info"]["spend"] = spend
    payload = b'{"model":"synthetic-test-model","input":"actual-spend-only"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == expected_status, response.text
    if expected_status == 200:
        assert response.json()["body"] == payload.decode()
        assert fixture.derivations == [fixture.caller.ss58_address]
    else:
        assert response.json()["error"]["code"] == "insufficient_balance"
        assert fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("known_unfunded", [False, True])
async def test_unknown_or_unfunded_sender_is_refused_before_inference_or_derivation(known_unfunded):
    fixture = SignedGatewayFixture()
    if known_unfunded:
        fixture.record["info"]["max_budget"] = 0.0
        fixture.record["info"]["blocked"] = True
        fixture.record["info"]["status"] = "revoked"
        fixture.record["info"]["metadata"]["gamma_v1_3"]["credit_units"] = "0"
        fixture.record["info"]["metadata"]["gamma_v1_3"]["zero_credit_block"] = True
    else:
        fixture.record = None
    payload = b'{"model":"synthetic-test-model","input":"must-not-run"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 402, response.text
    assert response.json()["error"]["code"] == "insufficient_balance"
    assert fixture.lookups == [fixture.caller.ss58_address]
    assert fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["signature", "body", "query", "receiver"])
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
    elif attack == "query":
        received_target = "/embeddings?attempt=tampered"
    elif attack == "receiver":
        other_receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-wrong-receiver").ss58_address
        headers = bt.http_auth.sign(
            fixture.caller,
            method="POST",
            path=target,
            body=payload,
            receiver_ss58=other_receiver,
            nonce_ns=fixture.now_ns,
        )
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(received_target, content=received_payload, headers=headers)

    assert response.status_code == 401, response.text
    assert response.json()["error"]["code"] == "gamma_auth_failed"
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_exact_signed_query_target_is_accepted():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"signed-query"}'
    target = "/embeddings?variant=one%20two&variant=three"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            target,
            content=payload,
            headers=fixture.headers("POST", target, payload),
        )

    assert response.status_code == 200, response.text
    assert response.json()["body"] == payload.decode()


@pytest.mark.asyncio
async def test_nonce_replay_is_rejected_after_one_successful_request():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"one-shot"}'
    headers = fixture.headers("POST", "/embeddings", payload)
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        first = await client.post("/embeddings", content=payload, headers=headers)
        replay = await client.post("/embeddings", content=payload, headers=headers)

    assert first.status_code == 200, first.text
    assert replay.status_code == 401, replay.text
    assert replay.json()["error"]["code"] == "gamma_auth_failed"
    assert fixture.lookups == [fixture.caller.ss58_address]
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_dependency", ["replay", "ledger"])
async def test_unavailable_shared_auth_dependencies_fail_closed(unavailable_dependency):
    fixture = SignedGatewayFixture()

    async def unavailable(*args):
        raise RuntimeError("shared dependency unavailable")

    if unavailable_dependency == "replay":
        fixture.verify = unavailable
    else:
        fixture.lookup = unavailable
    payload = b'{"model":"synthetic-test-model","input":"fail-closed"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_signed_body_larger_than_one_mib_is_verified_and_replayed_without_truncation():
    fixture = SignedGatewayFixture()
    payload = b"x" * (1024 * 1024 + 65_537)
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 200, response.text[:500]
    assert response.json()["body"].encode() == payload


def test_signed_websocket_handshake_uses_the_same_native_key_mapping():
    fixture = SignedGatewayFixture()
    target = "/ws?mode=gamma"
    with TestClient(native_application(fixture)) as client:
        with client.websocket_connect(
            target,
            headers=fixture.headers("GET", target, b""),
        ) as websocket:
            message = websocket.receive_json()

    assert message == {"authorization": "Bearer synthetic-mapped-key", "litellm_key": None}
    assert fixture.lookups == [fixture.caller.ss58_address]
    assert fixture.derivations == [fixture.caller.ss58_address]


@pytest.mark.parametrize(
    ("header", "value"),
    [("authorization", "Bearer native-websocket-key"), ("x-litellm-api-key", "native-websocket-secondary")],
)
def test_native_websocket_credentials_pass_through_without_signed_verification(header, value):
    fixture = SignedGatewayFixture()
    with TestClient(native_application(fixture)) as client:
        with client.websocket_connect(
            "/ws",
            headers={header: value, "X-Bittensor-Hotkey": "must-not-be-verified"},
        ) as websocket:
            message = websocket.receive_json()

    assert message == {
        "authorization": value if header == "authorization" else None,
        "litellm_key": value if header == "x-litellm-api-key" else None,
    }
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_signed_streaming_response_is_not_cancelled_by_replay_disconnect():
    fixture = SignedGatewayFixture()
    payload = b'{"model":"synthetic-test-model","input":"streamed-response"}'
    app = native_application(fixture)

    async def asgi_2_3(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "asgi": {**scope.get("asgi", {}), "spec_version": "2.3"}}
        await app(scope, receive, send)

    transport = httpx.ASGITransport(app=asgi_2_3)
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/signed-stream",
            content=payload,
            headers=fixture.headers("POST", "/signed-stream", payload),
        )

    assert response.status_code == 200, response.text
    assert response.content == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["x-goog-api-key", "ocp-apim-subscription-key", "x-runtime-native-key"])
async def test_complete_native_header_family_bypasses_signed_verification(header):
    app = native_control_application(NATIVE_CREDENTIAL_HEADERS | {header})
    payload = b'{"native":true}'
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/native-headers",
            content=payload,
            headers={header: "native-key", "X-Bittensor-Hotkey": "must-not-be-verified"},
        )

    assert response.status_code == 200, response.text
    assert response.json()[header.replace("-", "_")] == "native-key"
    assert response.json()["body"] == payload.decode()


@pytest.mark.asyncio
async def test_signed_mapping_removes_native_credentials_and_bt_trace_headers():
    fixture = SignedGatewayFixture()
    payload = b'{"headers":true}'
    signed_headers = fixture.headers("POST", "/headers", payload)
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/headers",
            content=payload,
            headers={
                **signed_headers,
                "Authorization": "",
                "x-goog-api-key": "",
                "Ocp-Apim-Subscription-Key": "",
                "x-runtime-native-key": "",
            },
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "authorization": "Bearer synthetic-mapped-key",
        "x_goog_api_key": None,
        "ocp_apim_subscription_key": None,
        "x_runtime_native_key": None,
        "bt_hotkey": None,
        "bt_signature": None,
    }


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


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_shape", ["missing", "repeated", "malformed_nonce", "malformed_signature"])
async def test_invalid_bt_headers_are_rejected_before_request_body_is_read(invalid_shape):
    fixture = SignedGatewayFixture()
    signed_headers = fixture.headers("POST", "/headers", b"must-not-be-read")
    raw_headers = [(name.lower().encode(), value.encode()) for name, value in signed_headers.items()]
    if invalid_shape == "missing":
        raw_headers = [pair for pair in raw_headers if pair[0] != b"x-bittensor-hotkey"]
    elif invalid_shape == "repeated":
        raw_headers.append((b"x-bittensor-nonce", str(fixture.now_ns).encode()))
    elif invalid_shape == "malformed_nonce":
        raw_headers = [(name, b"not-a-nonce" if name == b"x-bittensor-nonce" else value) for name, value in raw_headers]
    else:
        raw_headers = [(name, b"not-hex" if name == b"x-bittensor-signature" else value) for name, value in raw_headers]

    sent, received = await asgi_http_request(
        native_application(fixture),
        method="POST",
        path="/headers",
        headers=raw_headers,
        chunks=(b"must-not-be-read", b"must-not-be-buffered"),
    )

    assert sent[0]["status"] == 401, sent
    assert received == []
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_explicit_body_limit_stops_buffering_before_authentication():
    fixture = SignedGatewayFixture()
    payload = b"123456789"
    raw_headers = [
        (name.lower().encode(), value.encode()) for name, value in fixture.headers("POST", "/headers", payload).items()
    ]

    sent, received = await asgi_http_request(
        native_application(fixture, max_body_bytes=8),
        method="POST",
        path="/headers",
        headers=raw_headers,
        chunks=(payload, b"unread-second-chunk"),
    )

    assert sent[0]["status"] == 413, sent
    assert json.loads(sent[-1]["body"])["error"]["code"] == "payload_too_large"
    assert len(received) == 1
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_large_multipart_body_is_exact_across_multiple_replayed_chunks():
    fixture = SignedGatewayFixture()
    payload = (
        b'--gamma-boundary\r\nContent-Disposition: form-data; name="file"; filename="payload.bin"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n" + b"0123456789abcdef" * 65_537 + b"\r\n--gamma-boundary--\r\n"
    )
    raw_headers = [
        (name.lower().encode(), value.encode())
        for name, value in fixture.headers("POST", "/embeddings", payload).items()
    ]
    raw_headers.append((b"content-type", b"multipart/form-data; boundary=gamma-boundary"))

    sent, received = await asgi_http_request(
        native_application(fixture),
        method="POST",
        path="/embeddings",
        headers=raw_headers,
        chunks=(payload[:13], payload[13:500_000], payload[500_000:]),
    )

    assert sent[0]["status"] == 200, sent[:1]
    response_body = b"".join(message.get("body", b"") for message in sent)
    assert json.loads(response_body)["body"].encode() == payload
    assert [message for message in received if message["type"] == "http.request"] == [
        {"type": "http.request", "body": payload[:13], "more_body": True},
        {"type": "http.request", "body": payload[13:500_000], "more_body": True},
        {"type": "http.request", "body": payload[500_000:], "more_body": False},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_hash", [None, "0" * 64])
async def test_derived_secret_must_hash_to_the_exact_native_record(stored_hash):
    fixture = SignedGatewayFixture()
    if stored_hash is None:
        del fixture.record["key"]
    else:
        fixture.record["key"] = stored_hash
    payload = b'{"model":"synthetic-test-model","input":"wrong-secret-binding"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert "synthetic-mapped-key" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("receiver_hotkey", "another-receiver"),
        ("netuid", 91),
        ("service_generation", 8),
        ("service_namespace", "another-service"),
        ("team_id", "another-team"),
        ("key_type", "management"),
        ("status", "revoked"),
        ("last_finalized_block", -1),
        ("zero_credit_block", True),
    ],
)
async def test_signed_inference_requires_the_exact_trusted_account_record(field, invalid_value):
    fixture = SignedGatewayFixture()
    if field in {"team_id", "key_type", "status"}:
        fixture.record["info"][field] = invalid_value
    else:
        fixture.record["info"]["metadata"]["gamma_v1_3"][field] = invalid_value
    payload = b'{"model":"synthetic-test-model","input":"wrong-account-scope"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_funded_balance_requires_the_exact_trusted_account_record():
    fixture = SignedGatewayFixture()
    fixture.record["info"]["metadata"]["gamma_v1_3"]["service_namespace"] = "another-service"
    target = f"/key/info?{urlencode({'hotkey': fixture.caller.ss58_address})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(target, headers=fixture.headers("GET", target, b""))

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"


@pytest.mark.asyncio
async def test_authenticated_receiver_must_match_the_trusted_configuration():
    fixture = SignedGatewayFixture()
    fixture.verified_receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-wrong-config-receiver").ss58_address
    payload = b'{"model":"synthetic-test-model","input":"wrong-verified-receiver"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.parametrize("credit_units", ["00", "01"])
def test_balance_requires_canonical_unsigned_credit_units(credit_units):
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["metadata"]["gamma_v1_3"]["credit_units"] = credit_units
    native["info"]["max_budget"] = int(credit_units) / 1_000_000_000

    with pytest.raises(ValueError, match="canonical nonnegative decimal"):
        project_balance(native["info"]["key_alias"], native)


def test_balance_rejects_unsupported_generation_baseline_metadata():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["metadata"]["gamma_v1_3"]["generation_base_spend_units"] = "1000000000"
    native["info"]["max_budget"] = 2.0

    with pytest.raises(ValueError, match="supported Gamma proof fields"):
        project_balance(native["info"]["key_alias"], native)


def test_balance_subtraction_is_exact_beyond_the_default_decimal_precision():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    cap = Decimal("123456789012345678901234567890")
    native["info"]["max_budget"] = cap
    native["info"]["spend"] = Decimal("0.12345678901234567")
    native["info"]["metadata"]["gamma_v1_3"]["credit_units"] = str(int(cap) * 1_000_000_000)

    assert project_balance(native["info"]["key_alias"], native) == {
        "hotkey": native["info"]["key_alias"],
        "credited_usd": "123456789012345678901234567890",
        "used_usd": "0.12345678901234567",
        "remaining_usd": "123456789012345678901234567889.87654321098765433",
    }


def test_balance_fails_closed_instead_of_rounding_beyond_exact_context():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    cap = Decimal("9" * 5000)
    native["info"]["max_budget"] = cap
    native["info"]["spend"] = Decimal("0.12345678901234567")
    native["info"]["metadata"]["gamma_v1_3"]["credit_units"] = "9" * 5000 + "0" * 9

    with pytest.raises(ValueError, match="exact arithmetic"):
        project_balance(native["info"]["key_alias"], native)


@pytest.mark.asyncio
async def test_exhausted_signed_account_is_also_refused_on_key_catalog_routes():
    fixture = SignedGatewayFixture()
    fixture.record["info"]["spend"] = 1.0
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            "/v1/models",
            headers=fixture.headers("GET", "/v1/models", b""),
        )

    assert response.status_code == 402, response.text
    assert response.json()["error"]["code"] == "insufficient_balance"
    assert fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("http_response_extension", [False, True])
async def test_exhausted_websocket_denial_reports_insufficient_balance(http_response_extension):
    fixture = SignedGatewayFixture()
    fixture.record["info"]["spend"] = 1.0
    headers = [(name.lower().encode(), value.encode()) for name, value in fixture.headers("GET", "/ws", b"").items()]
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "path": "/ws",
        "raw_path": b"/ws",
        "query_string": b"",
        "headers": headers,
        "scheme": "wss",
        "server": ("gateway.test", 443),
        "client": ("client.test", 1234),
        "subprotocols": [],
        "extensions": {"websocket.http.response": {}} if http_response_extension else {},
    }
    await native_application(fixture)(scope, receive, send)

    if http_response_extension:
        assert sent[0]["type"] == "websocket.http.response.start"
        assert sent[0]["status"] == 402
        body = b"".join(message.get("body", b"") for message in sent)
        assert json.loads(body)["error"]["code"] == "insufficient_balance"
    else:
        assert sent == [{"type": "websocket.close", "code": 1008, "reason": "insufficient_balance"}]
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_private_verifier_adapter_passes_large_raw_body_and_verifies_once():
    fixture = SignedGatewayFixture()

    class PrivateVerifier:
        receiver_hotkey = fixture.receiver

        def __init__(self):
            self.calls = []

        async def verify(self, request, raw_body=None):
            assert raw_body is not None
            self.calls.append((request, raw_body))
            return await fixture.sdk_caller(request, raw_body)

    private_verifier = PrivateVerifier()
    verify_identity = hotkey_auth.adapt_hotkey_identity_verifier(private_verifier)
    payload = b"z" * (1024 * 1024 + 31)
    transport = httpx.ASGITransport(app=native_application(fixture, verify_identity=verify_identity))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 200, response.text[:500]
    assert response.json()["body"].encode() == payload
    assert len(private_verifier.calls) == 1
    assert private_verifier.calls[0][1] == payload


def middleware_with_header_provider(fixture, app, provider, max_body_bytes=None):
    return GammaHotkeyMiddleware(
        app=app,
        verify_identity=fixture.verify,
        lookup_account=fixture.lookup,
        key_for_hotkey=fixture.derive,
        native_credential_headers=provider,
        account_scope=GammaAccountScope(
            receiver=fixture.receiver,
            netuid=90,
            service_generation=7,
            service_namespace="test-gamma-accounting",
            team_id="test-gamma-team",
        ),
        max_body_bytes=max_body_bytes,
    )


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

    scope = {"type": scope_type, "headers": []}
    await middleware_with_header_provider(fixture, downstream, provider)(scope, receive, send)

    assert forwarded == [scope]


@pytest.mark.asyncio
async def test_native_header_provider_failure_returns_safe_503_for_bt_request():
    fixture = SignedGatewayFixture()
    forwarded = []

    def provider():
        raise RuntimeError("native header registry unavailable")

    async def downstream(scope, receive, send):
        forwarded.append(scope)

    headers = [
        (name.lower().encode(), value.encode()) for name, value in fixture.headers("GET", "/headers", b"").items()
    ]
    sent, _ = await asgi_http_request(
        middleware_with_header_provider(fixture, downstream, provider),
        method="GET",
        path="/headers",
        headers=headers,
    )

    assert sent[0]["status"] == 503, sent
    assert b"gamma_auth_unavailable" in sent[-1]["body"]
    assert forwarded == []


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

    headers = [
        (name.lower().encode(), value.encode())
        for name, value in fixture.headers("POST", "/headers", b"payload").items()
    ]
    headers.append((b"authorization", b""))
    sent, _ = await asgi_http_request(
        middleware_with_header_provider(
            fixture,
            downstream,
            lambda: NATIVE_CREDENTIAL_HEADERS - {"authorization"},
        ),
        method="POST",
        path="/headers",
        headers=headers,
        chunks=(b"payload",),
    )

    assert sent[0]["status"] == 200, sent
    assert json.loads(sent[-1]["body"]) == {
        "authorization_values": ["Bearer synthetic-mapped-key"],
        "bt_headers": [],
    }


@pytest.mark.parametrize("invalid_limit", [0, -1, True, False, 1.5, "1024"])
def test_body_limit_must_be_none_or_a_positive_integer(invalid_limit):
    fixture = SignedGatewayFixture()

    with pytest.raises(ValueError, match="None or a positive integer"):
        middleware_with_header_provider(
            fixture,
            object(),
            lambda: NATIVE_CREDENTIAL_HEADERS,
            max_body_bytes=invalid_limit,
        )


@pytest.mark.asyncio
async def test_signed_balance_query_without_hotkey_is_an_invalid_request():
    fixture = SignedGatewayFixture()
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(
            "/key/info",
            headers=fixture.headers("GET", "/key/info", b""),
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "invalid_request"
    assert fixture.lookups == []
    assert fixture.derivations == []


def test_balance_recorded_zero_amounts_use_canonical_zero_strings():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["max_budget"] = 0.0
    native["info"]["spend"] = 0.0
    native["info"]["metadata"]["gamma_v1_3"]["credit_units"] = "0"
    native["info"]["metadata"]["gamma_v1_3"]["zero_credit_block"] = True

    assert project_balance(native["info"]["key_alias"], native) == {
        "hotkey": native["info"]["key_alias"],
        "credited_usd": "0",
        "used_usd": "0",
        "remaining_usd": "0",
    }


def test_balance_strips_only_fractional_trailing_zeroes():
    native = copy.deepcopy(FIXTURES["funded_create"][0])
    native["info"]["max_budget"] = Decimal("1.2500")
    native["info"]["metadata"]["gamma_v1_3"]["credit_units"] = "1250000000"

    assert project_balance(native["info"]["key_alias"], native) == {
        "hotkey": native["info"]["key_alias"],
        "credited_usd": "1.25",
        "used_usd": "0",
        "remaining_usd": "1.25",
    }


def native_response_application(fixture, messages):
    async def app(scope, receive, send):
        for message in messages:
            await send(message)

    return middleware_with_header_provider(fixture, app, lambda: NATIVE_CREDENTIAL_HEADERS)


def signed_headers_for(fixture, payload=b'{"model":"synthetic-test-model"}', *, method="POST", path="/embeddings"):
    return [(name.lower().encode(), value.encode()) for name, value in fixture.headers(method, path, payload).items()]


@pytest.mark.asyncio
async def test_signed_native_budget_refusal_maps_to_safe_402_without_internal_details():
    fixture = SignedGatewayFixture()
    body = json.dumps(
        {
            "error": {
                "message": "Budget exceeded for hash abc123 at /key/info on db.internal:5432",
                "type": "budget_exceeded",
                "param": None,
                "code": "422",
            }
        },
        separators=(",", ":"),
    ).encode()
    messages = [
        {
            "type": "http.response.start",
            "status": 422,
            "headers": [
                (b"content-type", b"application/json"),
                (b"x-litellm-call-id", b"trace-123"),
                (b"x-gamma-notice", b"must-not-forward"),
                (b"x-gamma-remaining-usd", b"0"),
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
        headers=signed_headers_for(fixture, payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 402, sent
    assert sent[0]["headers"].count((b"x-litellm-call-id", b"trace-123")) == 1
    assert not any(name.startswith(b"x-gamma-") or name == b"notice" for name, _ in sent[0]["headers"])
    assert json.loads(sent[-1]["body"]) == {"error": {"code": "insufficient_balance"}}
    assert b"abc123" not in sent[-1]["body"]
    assert b"db.internal" not in sent[-1]["body"]
    assert b"/key/info" not in sent[-1]["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b'{"error":{"type":"budget_exceeded","type":"budget_exceeded","message":"secret-duplicate"}}',
        b'{"error":{"type":"budget_exceeded"}} trailing-secret',
    ],
)
async def test_malformed_budget_candidate_fails_closed_without_native_body(body):
    fixture = SignedGatewayFixture()
    messages = [
        {"type": "http.response.start", "status": 422, "headers": [(b"content-type", b"application/json")]},
        {"type": "http.response.body", "body": body},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=signed_headers_for(fixture, payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 503, sent
    assert json.loads(sent[-1]["body"]) == {"error": {"code": "gamma_auth_unavailable"}}
    assert b"secret" not in sent[-1]["body"]


@pytest.mark.asyncio
async def test_oversized_budget_candidate_fails_closed_instead_of_buffering_unboundedly():
    fixture = SignedGatewayFixture()
    body = b'{"error":{"type":"budget_exceeded"}}' + b" " * 65_537
    messages = [
        {"type": "http.response.start", "status": 422, "headers": [(b"content-type", b"application/json")]},
        {"type": "http.response.body", "body": body[:32_768], "more_body": True},
        {"type": "http.response.body", "body": body[32_768:]},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=signed_headers_for(fixture, payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 503, sent
    assert json.loads(sent[-1]["body"]) == {"error": {"code": "gamma_auth_unavailable"}}


@pytest.mark.asyncio
async def test_non_budget_error_and_success_stream_keep_their_original_asgi_events():
    split_body = b'{"error":{"type":"permission_denied","message":"native-detail"}}'
    for status, first_chunk, second_chunk in [
        (422, split_body[:9], split_body[9:]),
        (200, b"first", b"second"),
    ]:
        fixture = SignedGatewayFixture()
        messages = [
            {"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]},
            {"type": "http.response.body", "body": first_chunk, "more_body": True},
            {"type": "http.response.body", "body": b"", "more_body": True},
            {"type": "http.response.body", "body": second_chunk},
        ]
        payload = b'{"model":"synthetic-test-model"}'
        sent, _ = await asgi_http_request(
            native_response_application(fixture, messages),
            method="POST",
            path="/embeddings",
            headers=signed_headers_for(fixture, payload),
            chunks=(payload,),
        )

        assert sent == messages


async def asgi_websocket_handshake(app, headers, *, http_response=False):
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "path": "/ws",
        "raw_path": b"/ws",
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


@pytest.mark.asyncio
async def test_native_websocket_budget_http_response_maps_to_safe_402():
    fixture = SignedGatewayFixture()
    messages = [
        {
            "type": "websocket.http.response.start",
            "status": 422,
            "headers": [(b"content-type", b"application/json"), (b"x-litellm-call-id", b"ws-trace")],
        },
        {
            "type": "websocket.http.response.body",
            "body": b'{"error":{"message":"hash abc /admin on db.internal","type":"budget_exceeded"}}',
        },
    ]

    sent = await asgi_websocket_handshake(
        native_response_application(fixture, messages),
        signed_headers_for(fixture, b"", method="GET", path="/ws"),
        http_response=True,
    )

    assert sent[0]["status"] == 402, sent
    assert json.loads(sent[-1]["body"]) == {"error": {"code": "insufficient_balance"}}
    assert b"abc" not in sent[-1]["body"]
    assert b"db.internal" not in sent[-1]["body"]
    assert sent[0]["headers"].count((b"x-litellm-call-id", b"ws-trace")) == 1


@pytest.mark.asyncio
async def test_native_websocket_error_frame_without_http_extension_is_unchanged():
    fixture = SignedGatewayFixture()
    messages = [
        {"type": "websocket.accept"},
        {
            "type": "websocket.send",
            "bytes": None,
            "text": '{"type":"error","error":{"type":"invalid_request_error","message":"native-ws-detail"}}',
        },
        {"type": "websocket.close", "code": 1008, "reason": "Policy violation"},
    ]

    sent = await asgi_websocket_handshake(
        native_response_application(fixture, messages),
        signed_headers_for(fixture, b"", method="GET", path="/ws"),
    )

    assert sent == messages


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_state", ["revoked_blocked", "operator_hold_revoked", "operator_hold_unblocked"])
async def test_funded_blocked_or_held_account_is_refused_before_derivation(blocked_state):
    fixture = SignedGatewayFixture()
    if blocked_state == "revoked_blocked":
        fixture.record["info"]["blocked"] = True
        fixture.record["info"]["status"] = "revoked"
    elif blocked_state == "operator_hold_revoked":
        fixture.record["info"]["blocked"] = True
        fixture.record["info"]["status"] = "revoked"
        fixture.record["info"]["metadata"]["kubetee_operator_hold"] = True
    else:
        fixture.record["info"]["metadata"]["kubetee_operator_hold"] = True
    payload = b'{"model":"synthetic-test-model","input":"account-blocked"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "account_blocked"
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_zero_revoked_record_has_read_only_zero_balance_without_created_credit():
    fixture = SignedGatewayFixture()
    fixture.record["info"]["blocked"] = True
    fixture.record["info"]["status"] = "revoked"
    fixture.record["info"]["max_budget"] = 0.0
    fixture.record["info"]["metadata"]["gamma_v1_3"]["credit_units"] = "0"
    fixture.record["info"]["metadata"]["gamma_v1_3"]["zero_credit_block"] = True
    target = f"/key/info?{urlencode({'hotkey': fixture.caller.ss58_address})}"
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.get(target, headers=fixture.headers("GET", target, b""))

    assert response.status_code == 200, response.text
    assert response.json() == {
        "hotkey": fixture.caller.ss58_address,
        "credited_usd": "0",
        "used_usd": "0",
        "remaining_usd": "0",
    }


@pytest.mark.asyncio
async def test_malformed_operator_hold_remains_fail_closed_503():
    fixture = SignedGatewayFixture()
    fixture.record["info"]["metadata"]["kubetee_operator_hold"] = "true"
    payload = b'{"model":"synthetic-test-model","input":"bad-hold"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert fixture.derivations == []


@pytest.mark.asyncio
async def test_nonempty_authorization_bypasses_gamma_even_when_provider_omits_it():
    payload = b'{"model":"native-model","input":"native-authorization"}'
    transport = httpx.ASGITransport(app=native_control_application(NATIVE_CREDENTIAL_HEADERS - {"authorization"}))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/native",
            content=payload,
            headers={"Authorization": "Bearer nonempty-native", "X-Bittensor-Hotkey": "do-not-verify"},
        )

    assert response.status_code == 200, response.text
    assert response.content == payload
    assert response.headers["x-seen-authorization"] == "Bearer nonempty-native"


@pytest.mark.asyncio
async def test_unknown_callback_http_status_is_sanitized_to_503():
    fixture = SignedGatewayFixture()

    async def unknown_failure(request, body):
        raise HTTPException(status_code=418, detail="secret db.internal:5432 and sk-do-not-leak")

    payload = b'{"model":"synthetic-test-model","input":"unknown-callback-failure"}'
    transport = httpx.ASGITransport(app=native_application(fixture, verify_identity=unknown_failure))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json() == {"error": {"code": "gamma_auth_unavailable"}}
    assert "secret" not in response.text
    assert "sk-do-not-leak" not in response.text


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
        native_application(fixture),
        method=method,
        path=received_target,
        headers=headers,
        chunks=(payload,),
    )

    assert sent[0]["status"] == 401, sent
    assert json.loads(sent[-1]["body"])["error"]["code"] == "gamma_auth_failed"
    assert fixture.lookups == []
    assert fixture.derivations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["invalid_signature", "replay"])
@pytest.mark.parametrize("http_response", [False, True])
async def test_websocket_invalid_signature_and_replay_denials_are_explicit(attack, http_response):
    fixture = SignedGatewayFixture()
    app = native_response_application(
        fixture,
        [
            {"type": "websocket.accept"},
            {"type": "websocket.send", "text": "connected"},
            {"type": "websocket.close", "code": 1000},
        ],
    )
    headers = signed_headers_for(fixture, b"", method="GET", path="/ws")
    if attack == "invalid_signature":
        headers = [(name, b"00" if name == b"x-bittensor-signature" else value) for name, value in headers]
    else:
        accepted = await asgi_websocket_handshake(app, headers, http_response=http_response)
        assert accepted[0] == {"type": "websocket.accept"}

    denied = await asgi_websocket_handshake(app, headers, http_response=http_response)

    if http_response:
        assert denied[0]["status"] == 401, denied
        assert json.loads(denied[-1]["body"])["error"]["code"] == "gamma_auth_failed"
    else:
        assert denied == [{"type": "websocket.close", "code": 1008, "reason": "gamma_auth_failed"}]
    assert len(fixture.derivations) == (1 if attack == "replay" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raises", "empty"])
async def test_key_derivation_failure_is_a_safe_503(failure):
    fixture = SignedGatewayFixture()
    if failure == "raises":

        async def derive(hotkey):
            raise RuntimeError("secret backend host must not be exposed")

        fixture.derive = derive
    else:

        async def derive(hotkey):
            return ""

        fixture.derive = derive
    messages = [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b"forwarded"},
    ]
    payload = b'{"model":"synthetic-test-model"}'
    sent, _ = await asgi_http_request(
        native_response_application(fixture, messages),
        method="POST",
        path="/embeddings",
        headers=signed_headers_for(fixture, payload),
        chunks=(payload,),
    )

    assert sent[0]["status"] == 503, sent
    assert json.loads(sent[-1]["body"]) == {"error": {"code": "gamma_auth_unavailable"}}
    assert b"secret backend" not in sent[-1]["body"]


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
        disconnected = await request.is_disconnected()
        observed["messages"] = messages
        observed["disconnected"] = disconnected
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"complete"})

    expected_messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    sent, _ = await asgi_http_request(
        middleware_with_header_provider(fixture, app, lambda: NATIVE_CREDENTIAL_HEADERS),
        method="POST",
        path="/embeddings",
        headers=signed_headers_for(fixture, payload),
        chunks=chunks,
    )

    assert sent[0]["status"] == 200, sent
    assert observed == {"messages": expected_messages, "disconnected": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temp_budget_increase", 1.0),
        ("budget_reset_at", "2030-01-01T00:00:00Z"),
        ("expires", "2030-01-01T00:00:00Z"),
        ("deleted_at", "2030-01-01T00:00:00Z"),
        ("status", "revoked"),
    ],
)
async def test_degraded_account_state_fails_closed_before_derivation(field, value):
    fixture = SignedGatewayFixture()
    fixture.record["info"][field] = value
    payload = b'{"model":"synthetic-test-model","input":"degraded-account"}'
    transport = httpx.ASGITransport(app=native_application(fixture))
    async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
        response = await client.post(
            "/embeddings",
            content=payload,
            headers=fixture.headers("POST", "/embeddings", payload),
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "gamma_auth_unavailable"
    assert fixture.derivations == []
