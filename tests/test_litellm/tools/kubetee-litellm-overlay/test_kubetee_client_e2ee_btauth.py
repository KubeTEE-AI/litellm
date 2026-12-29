# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""An encrypted request signed with btauth/1: the real ``GammaHotkeyMiddleware`` around the encryption layer.

btauth/1 turns LiteLLM's own refusal of a key or of its budget (401, 402) into
``402 {"error":"insufficient_balance"}``, which is what tells a caller to pay
and retry. Outside the encryption layer that answer is ciphertext, so for an
encrypted request the mapping runs inside the layer, on the plaintext. Every
call here is made twice, plain and encrypted, through the middlewares in the
order the gateway has them, and the two must be answered alike.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import bittensor as bt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client_e2ee_support as s  # noqa: E402

sys.path.insert(0, str(s.OVERLAY))

import kubetee_gamma_hotkey_auth as hotkey_auth  # noqa: E402
from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware  # noqa: E402

gateway = s.gateway
kubetee_error_text = s.kubetee_error_text
NOW = 1_766_620_800.0
DERIVED_KEY = "sk-synthetic-mapped-key"
NATIVE_CREDENTIAL_HEADERS = frozenset({"authorization", "api-key", "x-api-key", "x-litellm-api-key"})
# Looked for on the wire with its space: a random key id may hold the digits.
MESSAGES = [{"role": "user", "content": "the secret plan is 4711"}]

# LiteLLM's own refusals, as the proxy words them, and one that only looks alike.
BUDGET = {
    "error": {
        "message": "Budget has been exceeded! Team=5Hk Current cost: 0.144, Max budget: 0.138",
        "type": "budget_exceeded",
        "param": None,
        "code": "402",
    }
}
UNKNOWN_KEY = {
    "error": {
        "message": "Authentication Error, Invalid proxy server token passed. key=sk-...hash db.internal",
        "type": "auth_error",
        "param": None,
        "code": "401",
    }
}
PROVIDER_401 = {"error": {"message": "the provider refused its own key", "type": "invalid_request_error", "code": "401"}}
NATIVE = {"never-paid": (401, UNKNOWN_KEY), "over-budget": (402, BUDGET), "provider-401": (401, PROVIDER_401)}


class Signer:
    """A btauth/1 caller and the receiving gateway's verification, both from bittensor's own HTTP signatures."""

    receiver = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-receiver").ss58_address
    caller = bt.sp_core.Keypair.create_from_uri("//Gamma-only-test-sender")

    def __init__(self) -> None:
        self.nonces = bt.http_auth.InMemoryNonceStore()
        self.now_ns = 2_000_000_000_000
        self.verified: list[bytes] = []

    def headers(self, body: bytes, path: str = s.PATH) -> dict[str, str]:
        self.now_ns += 1
        return dict(
            bt.http_auth.sign(
                self.caller, method="POST", path=path, body=body, receiver_ss58=self.receiver, nonce_ns=self.now_ns
            )
        )

    async def verify(self, method, target, headers, body):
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
        self.verified.append(body)
        return caller.hotkey_ss58

    def options(self) -> dict[str, Any]:
        def unused():
            raise AssertionError("not used by a chat request")

        return {
            "verify_identity": self.verify,
            "key_for_hotkey": lambda hotkey: DERIVED_KEY if hotkey == self.caller.ss58_address else "sk-other",
            "receiver_hotkey": self.receiver,
            "netuid": 90,
            "reconciler_url": "https://reconciler.test",
            "reconciler_client": unused,
            "public_base_url": "https://llm.gateway.test",
            "native_credential_headers": lambda: NATIVE_CREDENTIAL_HEADERS,
            "openapi_source": unused,
        }


class Stack:
    """The gateway's order: error text outermost, then the real btauth/1, then the encryption layer, then the proxy."""

    def __init__(self) -> None:
        self.signer = Signer()
        self.key = gateway.PodKey.from_private(s.X25519PrivateKey.generate())
        self.seen: list[dict[str, Any]] = []
        kubetee_error_text.accept_layer_answers()
        self.layer = gateway.ClientE2EEMiddleware(
            self._native, key=lambda: self.key, wrap_inner=kubetee_error_text.ErrorTextMiddleware, clock=lambda: NOW
        )
        self.btauth = GammaHotkeyMiddleware(app=self.layer, **self.signer.options())
        self.app = kubetee_error_text.ErrorTextMiddleware(self.btauth)

    async def _native(self, scope, receive, send) -> None:
        """LiteLLM's part: it knows the derived key, and answers by the model the chat names."""
        headers = {bytes(k).decode(): bytes(v).decode() for k, v in scope["headers"]}
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        self.seen.append({"headers": headers, "body": body, "scope": scope})
        model = json.loads(body)["model"]
        if headers.get("authorization") != f"Bearer {DERIVED_KEY}":
            status, document = 401, UNKNOWN_KEY
        elif model in NATIVE:
            status, document = NATIVE[model]
        else:
            status, document = 200, {"id": "chatcmpl-1", "model": model, "choices": [{"message": {"content": "hello"}}]}
        encoded = json.dumps(document, separators=(",", ":")).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(encoded)).encode()),
                    (b"x-litellm-call-id", b"trace-123"),
                    (b"x-litellm-key-spend", b"0.144"),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        # In pieces, as an application may send it.
        await send({"type": "http.response.body", "body": encoded[:17], "more_body": True})
        await send({"type": "http.response.body", "body": encoded[17:], "more_body": False})

    def seal(self, payload: Any, path: str = s.PATH) -> tuple[bytes, bytes]:
        return s.seal_request(
            json.dumps(payload).encode(), {self.key.kid: self.key.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(NOW)), path=path
        )

    def plain(self, payload: Any, *, signed: bool = True, path: str = s.PATH, **headers: str) -> s.RawResponse:
        body = json.dumps(payload).encode()
        signature = self.signer.headers(body, path) if signed else {"authorization": "Bearer sk-not-a-key"}
        sent = {**signature, "content-type": "application/json", **headers}
        return asyncio.run(s.call_asgi(self.app, path=path, headers=sent, body=body))

    def encrypted(
        self, payload: Any, *, signed: bool = True, path: str = s.PATH, **headers: str
    ) -> tuple[s.RawResponse, dict[str, Any], bytes]:
        document, content_key = self.seal(payload, path)
        signature = self.signer.headers(document, path) if signed else {"authorization": "Bearer sk-not-a-key"}
        sent = {**signature, "content-type": s.CONTENT_TYPE, **headers}
        raw = asyncio.run(s.call_asgi(self.app, path=path, headers=sent, body=document))
        assert raw.header("x-kubetee-e2ee") == s.VERSION, raw
        for readable in (b"insufficient_balance", b"Budget", b"auth_error", b"db.internal", b" 4711", b"hello"):
            assert readable not in raw.body, readable
        if (raw.header("content-type") or "").startswith("text/event-stream"):
            meta, body, _ = s.open_stream_response(raw.body, content_key)
        else:
            meta, body, _ = s.open_json_response(raw.body, content_key)
        return raw, meta, body


def chat(model: str, **more: Any) -> dict[str, Any]:
    return {"model": model, "messages": MESSAGES, **more}


def test_the_layer_reads_the_scope_key_btauth_writes():
    assert gateway.BTAUTH_MAPPER == hotkey_auth.NATIVE_RESPONSE_SCOPE_KEY


@pytest.mark.parametrize("model", ["never-paid", "over-budget"])
@pytest.mark.parametrize("stream", [False, True])
def test_a_refused_key_or_budget_is_402_insufficient_balance_for_an_encrypted_btauth_request(model, stream):
    """A hotkey that never paid, or spent its balance: the same 402 as for a plain request, so pay-then-retry works."""
    stack = Stack()
    plain = stack.plain(chat(model, stream=stream))
    raw, meta, body = stack.encrypted(chat(model, stream=stream))

    assert plain.status == 402 and json.loads(plain.body)["error"] == "insufficient_balance"
    # The status an application in the middle relays is 402, and so is the status inside the encrypted part.
    assert raw.status == 402 and meta["status"] == 402
    assert meta["content_type"] == plain.header("content-type") == "application/json"
    assert json.loads(body) == json.loads(plain.body)
    # Nothing of LiteLLM's refusal is left, in the clear part or in the encrypted one.
    for hidden in (b"Budget", b"auth_error", b"db.internal", b"Max budget", b"budget_exceeded"):
        assert hidden not in body
    names = {name.decode().lower() for name, _ in raw.headers} | set(meta["headers"])
    assert "x-litellm-key-spend" not in names and "www-authenticate" not in names
    assert raw.header("x-litellm-call-id") == plain.header("x-litellm-call-id") == "trace-123"
    # btauth/1 verified the bytes on the wire, and the proxy got the chat with the derived key.
    assert len(stack.signer.verified) == 2 and json.loads(stack.signer.verified[1])["v"] == s.VERSION
    assert [json.loads(call["body"]) for call in stack.seen] == [chat(model, stream=stream)] * 2
    assert {call["headers"]["authorization"] for call in stack.seen} == {f"Bearer {DERIVED_KEY}"}
    assert all(not name.startswith("x-bittensor") for call in stack.seen for name in call["headers"])


@pytest.mark.parametrize("path", s.PATHS[1:])
def test_a_signed_request_on_each_other_route_is_answered_or_refused_as_a_plain_one(path):
    stack = Stack()
    for model, status in (("m1", 200), ("never-paid", 402), ("over-budget", 402)):
        plain = stack.plain(chat(model, store=False), path=path)
        raw, meta, body = stack.encrypted(chat(model, store=False), path=path)
        assert plain.status == raw.status == meta["status"] == status
        assert json.loads(body) == json.loads(plain.body)
        assert (json.loads(body).get("error") == "insufficient_balance") is (status == 402)
    assert {call["scope"]["path"] for call in stack.seen} == {path} and len(stack.seen) == 6


def test_a_401_that_is_not_litellms_own_refusal_stays_as_it_is():
    stack = Stack()
    plain = stack.plain(chat("provider-401"))
    raw, meta, body = stack.encrypted(chat("provider-401"))
    assert plain.status == raw.status == meta["status"] == 401
    plain_error, error = json.loads(plain.body)["error"], json.loads(body)["error"]
    assert error["message"] == plain_error["message"] and b"insufficient_balance" not in body
    assert error["type"] == plain_error["type"] == "invalid_request_error"


def test_an_answered_encrypted_btauth_request_is_the_plain_answer():
    stack = Stack()
    plain = stack.plain(chat("m1"))
    raw, meta, body = stack.encrypted(chat("m1"))
    assert plain.status == raw.status == meta["status"] == 200 and body == plain.body
    assert raw.header("x-litellm-key-spend") == "0.144"  # a billing header the application in the middle reads


@pytest.mark.parametrize("model", ["never-paid", "over-budget"])
def test_the_mapping_is_for_btauth_callers_only(model):
    """A request with an API key was not authenticated by btauth/1: LiteLLM's refusal reaches it as LiteLLM made it."""
    stack = Stack()
    plain = stack.plain(chat(model), signed=False)
    raw, meta, body = stack.encrypted(chat(model), signed=False)
    assert plain.status == raw.status == meta["status"] == 401
    assert json.loads(plain.body)["error"]["type"] == json.loads(body)["error"]["type"] == "auth_error"
    assert b"insufficient_balance" not in body and b"insufficient_balance" not in plain.body
    assert gateway.BTAUTH_MAPPER not in stack.seen[1]["scope"]


def test_a_signature_that_does_not_verify_is_refused_by_btauth_in_clear_before_the_layer():
    stack = Stack()
    document, _ = stack.seal(chat("m1"))
    signed = stack.signer.headers(document)
    other, _ = stack.seal(chat("m1"))  # the same chat sealed again: other bytes than the signed ones
    raw = asyncio.run(s.call_asgi(stack.app, headers={**signed, "content-type": s.CONTENT_TYPE}, body=other))
    assert raw.status == 401 and raw.header("x-kubetee-e2ee") is None and raw.header("x-kubetee-e2ee-error") is None
    assert stack.seen == []


def test_what_is_on_the_scope_under_the_key_is_used_only_when_it_can_be_called():
    """The key is written by btauth/1 in this process; a request cannot set a scope member."""
    stack = Stack()

    async def marked(scope, receive, send):
        await stack.layer({**scope, gateway.BTAUTH_MAPPER: "not a function"}, receive, send)

    document, content_key = stack.seal(chat("over-budget"))
    raw = asyncio.run(
        s.call_asgi(marked, headers={"authorization": f"Bearer {DERIVED_KEY}", "content-type": s.CONTENT_TYPE}, body=document)
    )
    meta, body, _ = s.open_json_response(raw.body, content_key)
    assert meta["status"] == 402 and json.loads(body)["error"]["type"] == "budget_exceeded"


def test_a_plain_btauth_request_passes_the_layer_with_the_same_objects():
    """Not encrypted: the layer hands on what btauth/1 gave it, and btauth/1 maps the refusal as before."""
    stack = Stack()
    passed: list[tuple[Any, Any, Any]] = []
    inner = stack.layer.app

    async def recording(scope, receive, send):
        passed.append((scope, receive, send))
        await inner(scope, receive, send)

    stack.layer.app = recording
    plain = stack.plain(chat("over-budget"))
    assert plain.status == 402 and json.loads(plain.body)["error"] == "insufficient_balance"
    scope, _, send = passed[0]
    assert scope[gateway.BTAUTH_MAPPER] is hotkey_auth._native_response_send and callable(send)


def test_the_real_btauth_class_has_the_name_the_start_check_looks_for():
    """``assert_installed`` finds btauth/1 on the application by this class name."""
    assert GammaHotkeyMiddleware.__name__ == "GammaHotkeyMiddleware"
