# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-to-gateway encryption (``kubetee_client_e2ee``, ``kubetee-e2ee/1``).

The clients here are written apart from the module (``client_e2ee_support``, and
``client_e2ee_webcrypto.mjs`` on WebCrypto under Node): they seal what the
gateway opens and open what it seals. Pods are the real middleware, each with
its own key, behind the real error text middleware.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
import os
import random
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client_e2ee_support as s  # noqa: E402
import kubetee_request_size as request_size  # noqa: E402

gateway = s.gateway
OVERLAY = s.OVERLAY
NOW = 1_766_620_800.0
# What must not be readable anywhere is looked for with its space: a random key id or ciphertext may hold the digits.
MESSAGES = [{"role": "user", "content": "the secret plan is 4711"}]
CHAT = {"model": "m1", "messages": MESSAGES}
MIB = 1024 * 1024
# The largest document the general size layer passes without asking for a key and for memory.
FREE = request_size.FREE_MB * request_size.MB
# The size of the documents that measure the work: enough to see a long step, small enough for every build.
LARGE = 16 * MIB


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> float:
        return self.now


class World:
    """Three pods behind a load balancer, one hardware root, one clock."""

    def __init__(self, names: tuple[str, ...] = ("pod-a", "pod-b", "pod-c")) -> None:
        self.clock = Clock()
        self.root = s.TestRoot()
        self.pods = s.new_pods(self.root, self.clock, names)
        self.lb = s.LoadBalancer(self.pods)

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.lb), base_url="http://gateway.test")

    def client(self, http: httpx.AsyncClient) -> s.E2EEClient:
        return s.E2EEClient(http, self.root.public, clock=self.clock)

    def keys(self, *indexes: int) -> dict[str, bytes]:
        return {self.pods[i].key.kid: self.pods[i].key.spki[len(s.SPKI_PREFIX) :] for i in indexes}

    def seal(self, payload: Any = CHAT, *indexes: int, ts: float | None = None) -> tuple[bytes, bytes]:
        return s.seal_request(json.dumps(payload).encode(), self.keys(*indexes), ts=str(int(ts or self.clock.now)))

    def replace(self, index: int) -> s.Pod:
        """A pod is replaced: a new instance with a new key takes its place."""
        self.pods[index] = s.Pod(f"{self.pods[index].name}-new", self.root, self.clock)
        return self.pods[index]


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def _mountinfo(directory: Path, *mounts: tuple[str, str]) -> str:
    """A ``/proc/self/mountinfo`` with these ``(mount point, file system)`` lines, in this order."""
    path = directory / f"mountinfo-{os.urandom(4).hex()}"
    lines = [
        f"{20 + index} 1 0:{20 + index} / {point.replace(' ', chr(92) + '040')} rw,relatime shared:{index} - {kind} {kind} rw"
        for index, (point, kind) in enumerate(mounts)
    ]
    path.write_text("".join(line + "\n" for line in lines))
    return str(path)


@pytest.fixture(autouse=True)
def files_are_in_memory(monkeypatch, tmp_path_factory):
    """A key file made in a test is on a memory file system, as the TLS directory of the pod is."""
    monkeypatch.setattr(gateway, "MOUNTINFO", _mountinfo(tmp_path_factory.mktemp("mounts"), ("/", "tmpfs")))


def refusal_code(response: s.RawResponse) -> str:
    assert response.header("x-kubetee-e2ee") is None
    error = response.json()["error"]
    assert response.header("x-kubetee-e2ee-error") == error["code"]
    # The fixed text of the code, untouched by the error text middleware around the pod.
    assert (response.status, error["message"]) == gateway.REFUSALS[error["code"]]
    assert error["type"] == "kubetee_e2ee_error"
    return error["code"]


# --- the setting ------------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("off", False), ("on", True)])
def test_the_setting_is_on_only_when_it_says_on(value, expected):
    assert gateway.enabled({} if value is None else {gateway.MODE_ENV: value}) is expected


@pytest.mark.parametrize("value", ["", "1", "true", "ON", "enforce", " on"])
def test_any_other_value_of_the_setting_is_an_error(value):
    with pytest.raises(RuntimeError, match="must be on or off"):
        gateway.enabled({gateway.MODE_ENV: value})


@pytest.mark.parametrize("value", [None, "off"])
def test_off_installs_nothing_and_lists_no_key(monkeypatch, value):
    monkeypatch.delenv(gateway.MODE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(gateway.MODE_ENV, value)
    app = FastAPI()
    before = list(sys.meta_path)
    assert gateway.install(app) is False
    gateway.install_on_import("a.module.that.is.never.imported")
    assert sys.meta_path == before
    assert app.user_middleware == []
    assert gateway.assert_installed(app) == "client E2EE off"
    assert gateway.keyset_entry(s.DOMAIN) is None
    assert gateway.main() == 0


def test_off_refuses_an_application_that_carries_the_middleware(monkeypatch):
    from starlette.middleware import Middleware

    monkeypatch.delenv(gateway.MODE_ENV, raising=False)
    app = FastAPI()
    app.user_middleware.append(Middleware(gateway.ClientE2EEMiddleware))
    with pytest.raises(RuntimeError, match="although KUBETEE_CLIENT_E2EE is not on"):
        gateway.assert_installed(app)


# --- requests that do not opt in are untouched ----------------------------------------------------


def test_a_request_without_the_content_type_gets_the_same_objects():
    """Not a copy: the very ``scope``, ``receive`` and ``send`` reach the application."""
    got: list[tuple[Any, Any, Any]] = []

    async def application(scope, receive, send):
        got.append((scope, receive, send))

    middleware = gateway.ClientE2EEMiddleware(application, key=lambda: pytest.fail("no key is read"))

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        return None

    scopes = [
        {"type": "http", "method": "POST", "path": s.PATH, "headers": [(b"content-type", b"application/json")]},
        {"type": "http", "method": "POST", "path": s.PATH, "headers": []},
        {"type": "http", "method": "POST", "path": s.PATH, "headers": [(b"content-type", b"application/kubetee-e2ee")]},
        *({"type": "http", "method": "POST", "path": path, "headers": [(b"content-type", b"application/json")]} for path in s.PATHS[1:]),
        {"type": "http", "method": "GET", "path": "/v1/models", "headers": [(b"accept", s.CONTENT_TYPE.encode())]},
        {"type": "websocket", "path": "/v1/realtime", "headers": [(b"content-type", s.CONTENT_TYPE.encode())]},
        {"type": "lifespan"},
    ]
    for scope in scopes:
        run(middleware(scope, receive, send))
    assert len(got) == len(scopes)
    for scope, (seen_scope, seen_receive, seen_send) in zip(scopes, got, strict=True):
        assert seen_scope is scope and seen_receive is receive and seen_send is send


PLAIN_REQUESTS = {
    "an answer": ({"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}"}, CHAT),
    "an answer with a proof": (
        {"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}", "x-kubetee-proof": "1"},
        CHAT,
    ),
    "a stream": ({"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}"}, {**CHAT, "stream": True}),
    "an error": ({"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}"}, {**CHAT, "model": "boom"}),
    "a wrong key": ({"content-type": "application/json", "authorization": "Bearer nope"}, CHAT),
    "a body that is not a chat": ({"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}"}, ["x"]),
}


@pytest.mark.parametrize("name", sorted(PLAIN_REQUESTS))
def test_a_plain_request_is_answered_byte_for_byte_the_same_with_the_feature_on_and_off(name):
    headers, payload = PLAIN_REQUESTS[name]
    clock, root = Clock(), s.TestRoot()
    answers = []
    for e2ee in (False, True):
        pod = s.Pod("pod-a", root, clock, e2ee=e2ee)
        answers.append(run(s.call_asgi(pod.app, headers=headers, body=json.dumps(payload).encode())))
        assert len(pod.seen) == 1
    off, on = answers
    assert (off.status, off.headers, off.chunks) == (on.status, on.headers, on.chunks)


def test_with_the_feature_off_an_encrypted_request_just_reaches_the_application():
    """Off means not installed: the document is one more body the application cannot read as a chat."""
    world = World()
    pod = s.Pod("pod-off", world.root, world.clock, e2ee=False)
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))
    assert response.status == 400 and response.header("x-kubetee-e2ee") is None
    assert pod.seen[0]["body"] == document


# --- round trips ------------------------------------------------------------------------------------


def test_a_chat_goes_out_encrypted_and_comes_back_encrypted():
    world = World()

    async def scenario():
        async with world.http() as http:
            return await world.client(http).chat(CHAT, headers={"x-kubetee-proof": "1", "accept-encoding": "gzip"})

    result = run(scenario())
    opened = result.opened
    assert opened.status == opened.http_status == 200
    assert json.loads(opened.body)["choices"][0]["message"]["content"] == "echo: the secret plan is 4711"
    assert opened.content_type == "application/json"
    # What the application behind the middleware got: a plain chat request.
    served = next(pod for pod in world.pods if pod.key.kid == opened.kid)
    seen = served.seen[-1]
    assert json.loads(seen["body"]) == CHAT
    assert seen["headers"]["content-type"] == "application/json"
    assert seen["headers"]["content-length"] == str(len(seen["body"]))
    assert seen["headers"]["authorization"] == f"Bearer {s.API_KEY}"
    assert seen["headers"]["x-kubetee-proof"] == "1"
    assert "accept-encoding" not in seen["headers"]
    assert not any(name.startswith("x-kubetee-e2ee") for name in seen["headers"])
    # The proof digests are hashes of the plaintext: they travel inside, and say what a plain call's would.
    # So does every header that is not on the short list of routing and billing headers.
    assert opened.sealed_headers == {
        "x-kubetee-proof-mode": "request-bound",
        "x-kubetee-proof-digest": s.kubetee_proof.request_digest(MESSAGES, "m1"),
        "x-kubetee-pod": served.name,
        "x-litellm-semantic-filter-tools": "tool-from-the-request",
        "x-some-later-header": "derived from the content",
        # Which model group and which row answered: also in clear, and here where nobody in the middle can change it.
        "x-litellm-model-group": "m1",
        "x-litellm-model-id": "row-1",
    }
    clear = opened.clear_headers
    copies = {name.decode() for name in gateway.SEALED_COPIES}
    assert set(opened.sealed_headers) & set(clear) == copies == {"x-litellm-model-group", "x-litellm-model-id"}
    assert all(clear[name] == opened.sealed_headers[name] for name in copies)
    assert clear["content-type"] == s.CONTENT_TYPE
    assert clear["x-kubetee-e2ee"] == s.VERSION and clear["x-kubetee-e2ee-key-id"] == opened.kid
    # Routing and billing stay readable for the application in the middle; the backend's address is dropped.
    assert set(clear) == {
        "content-type",
        "content-length",
        "x-kubetee-e2ee",
        "x-kubetee-e2ee-key-id",
        "x-litellm-call-id",
        "x-litellm-model-group",
        "x-litellm-model-id",
        "x-litellm-response-cost",
        "x-ratelimit-remaining-requests",
    }
    assert clear["x-litellm-model-group"] == "m1" and clear["x-litellm-response-cost"] == "0.000123"


def test_a_stream_comes_back_as_encrypted_events_and_decrypts_to_the_same_stream():
    world = World()
    payload = {**CHAT, "stream": True}

    async def scenario():
        async with world.http() as http:
            return await world.client(http).chat(payload)

    opened = run(scenario()).opened
    assert opened.content_type == "text/event-stream; charset=utf-8"
    assert opened.clear_headers["content-type"] == "text/event-stream; charset=utf-8"
    assert opened.body == b"".join(s.chat_stream_chunks("m1", "echo: the secret plan is 4711".split(" ")))


@pytest.mark.parametrize("name", ["an answer", "a stream", "an error", "a wrong key", "a body that is not a chat"])
def test_the_decrypted_answer_is_the_plain_answer(name):
    """Same status, same body, same proof and routing headers as the plain call: error text is cleaned first."""
    headers, payload = PLAIN_REQUESTS[name]
    world = World(("pod-a",))
    pod = world.pods[0]
    plain = run(s.call_asgi(pod.app, headers=headers, body=json.dumps(payload).encode()))
    document, content_key = world.seal(payload, 0)
    raw = run(s.call_asgi(pod.app, headers={**headers, "content-type": s.CONTENT_TYPE}, body=document))
    assert raw.status == plain.status
    if (plain.header("content-type") or "").startswith("text/event-stream"):
        meta, body, _ = s.open_stream_response(raw.body, content_key)
    else:
        meta, body, _ = s.open_json_response(raw.body, content_key)
    assert meta["status"] == plain.status and body == plain.body
    assert meta["content_type"] == plain.header("content-type")
    for name_ in ("x-litellm-call-id", "x-litellm-model-group", "x-litellm-response-cost"):
        assert raw.header(name_) == plain.header(name_)
    assert raw.header("x-litellm-model-api-base") is None
    if name == "an error":
        assert b"BadRequestError" not in body and b"backend said no" in body
    # Everything else the plain answer carries in headers is inside the encrypted part, with the same values.
    for sealed_name, value in meta["headers"].items():
        assert plain.header(sealed_name) == value
        assert (raw.header(sealed_name) is None) is (sealed_name.encode() not in gateway.SEALED_COPIES)


def _error_answer(size: int) -> bytes:
    # The members of an encrypted answer, and one an error cleaner rewrites.
    error = {"message": "litellm.BadRequestError: OpenAIException - backend said no", "code": "400"}
    return json.dumps({"v": s.VERSION, "kid": "ab" * 32, "salt": "c2FsdA", "meta": "bWV0YQ", "data": "A" * size, "error": error}).encode()


def _answering(body: bytes, content_type: str, *, own: bool):
    """The error text middleware around an application that answers 400 with ``body``, as its own answer or not."""
    seen: list[dict[str, Any]] = []

    async def app(scope, receive, send):
        seen.append(scope)
        if own:
            gateway._own_answer(scope)
        await send({"type": "http.response.start", "status": 400, "headers": [(b"content-type", content_type.encode())]})
        await send({"type": "http.response.body", "body": body[: len(body) // 2], "more_body": True})
        await send({"type": "http.response.body", "body": body[len(body) // 2 :], "more_body": False})

    return s.kubetee_error_text.ErrorTextMiddleware(app), seen


@pytest.mark.parametrize("size", [100, s.kubetee_error_text.BUFFER_MAX + 1, 3 * s.kubetee_error_text.BUFFER_MAX])
@pytest.mark.parametrize("content_type", [s.CONTENT_TYPE, "application/json", "text/event-stream"])
def test_the_outer_error_text_middleware_passes_an_answer_the_layer_marked_as_its_own(monkeypatch, size, content_type):
    """It buffers error bodies up to 1 MiB and replaces larger ones; an answer of the encryption layer passes as it is."""
    monkeypatch.setattr(s.kubetee_error_text, "_layer_answers", True)
    body = _error_answer(size)
    app, seen = _answering(body, content_type, own=True)
    passed = run(s.call_asgi(app, headers={}, body=b"{}"))
    assert passed.status == 400 and passed.chunks == [body[: len(body) // 2], body[len(body) // 2 :]]
    assert passed.header("content-type") == content_type and passed.header("x-litellm-call-id") is None
    assert isinstance(seen[0][s.kubetee_error_text.LAYER_ANSWER], s.kubetee_error_text.LayerAnswer)


@pytest.mark.parametrize("size", [100, s.kubetee_error_text.BUFFER_MAX + 1])
@pytest.mark.parametrize("accepting", [True, False], ids=["feature on", "feature off"])
def test_a_response_cannot_say_for_itself_that_it_is_the_layers(monkeypatch, size, accepting):
    """The content type of an encrypted answer earns nothing: only the layer's mark on the request does."""
    monkeypatch.setattr(s.kubetee_error_text, "_layer_answers", accepting)
    body = _error_answer(size)
    app, seen = _answering(body, s.CONTENT_TYPE, own=False)
    cleaned = run(s.call_asgi(app, headers={}, body=b"{}"))
    # An error body like any other: it gets the request id, and one over the buffer is replaced.
    assert cleaned.status == 400 and cleaned.body != body and b"request_id" in cleaned.body
    assert cleaned.header("x-litellm-call-id")
    if size > s.kubetee_error_text.BUFFER_MAX:
        assert len(cleaned.body) < 1000
    assert (s.kubetee_error_text.LAYER_ANSWER in seen[0]) is accepting


def test_with_the_feature_off_nothing_is_put_on_the_scope_and_a_mark_is_ignored(monkeypatch):
    monkeypatch.setattr(s.kubetee_error_text, "_layer_answers", False)
    body = _error_answer(s.kubetee_error_text.BUFFER_MAX + 1)
    scopes: list[dict[str, Any]] = []

    async def app(scope, receive, send):
        scopes.append(scope)
        forged = s.kubetee_error_text.LayerAnswer()
        forged.own = True
        scope[s.kubetee_error_text.LAYER_ANSWER] = forged  # an application that marks the scope itself
        await send({"type": "http.response.start", "status": 400, "headers": [(b"content-type", s.CONTENT_TYPE.encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    scope_before: dict[str, Any] = {}

    async def outside(scope, receive, send):
        scope_before.update(scope)
        await s.kubetee_error_text.ErrorTextMiddleware(app)(scope, receive, send)

    cleaned = run(s.call_asgi(outside, headers={}, body=b"{}"))
    assert cleaned.body != body and len(cleaned.body) < 1000
    assert s.kubetee_error_text.LAYER_ANSWER not in scope_before
    # Routes whose text this middleware does not rewrite never get the mark, feature on or off.
    monkeypatch.setattr(s.kubetee_error_text, "_layer_answers", True)
    other, seen = _answering(body, s.CONTENT_TYPE, own=True)
    passed = run(s.call_asgi(other, path="/health", headers={}, body=b""))
    assert passed.body == body and s.kubetee_error_text.LAYER_ANSWER not in seen[0]


def test_installing_the_layer_is_what_lets_it_mark_its_answers(monkeypatch):
    monkeypatch.setattr(s.kubetee_error_text, "_layer_answers", False)
    monkeypatch.delenv(gateway.MODE_ENV, raising=False)
    assert gateway.install(FastAPI()) is False and s.kubetee_error_text._layer_answers is False
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    assert gateway.install(FastAPI()) is True and s.kubetee_error_text._layer_answers is True


@pytest.mark.parametrize("stream", [False, True])
def test_an_encrypted_answer_passes_the_outer_error_text_middleware_untouched(stream):
    """What the layer sends is what leaves: the outer run neither buffers it nor reads an event stream line by line."""
    world = World(("pod-a",))
    pod = world.pods[0]
    document, _ = world.seal({**CHAT, "stream": stream}, 0)
    inside = run(s.call_asgi(pod.middleware, headers=s.e2ee_headers(), body=document))
    document, _ = world.seal({**CHAT, "stream": stream}, 0)
    outside = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))
    assert [len(chunk) for chunk in outside.chunks] == [len(chunk) for chunk in inside.chunks]
    assert sorted(name for name, _ in outside.headers) == sorted(name for name, _ in inside.headers)


def test_a_miss_keeps_an_attestation_larger_than_the_error_buffer():
    """The refusal with this instance's attestation is the layer's own answer: the 1 MiB error buffer does not apply."""
    world = World(("pod-a", "pod-b"))
    pod = world.pods[1]
    large = {"nonce": "ab" * 32, "evidence": {"quote": "q" * (3 * s.kubetee_error_text.BUFFER_MAX)}, "error": {"message": "kept"}}

    async def attest(nonce: str):
        return large

    pod.middleware.attest = attest
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(pod.app, headers=s.e2ee_headers("ab" * 32), body=document))
    assert response.status == 409 and refusal_code(response) == gateway.CODE_KEY_UNKNOWN
    assert response.json()["attestation"] == large
    assert response.header("content-length") == str(len(response.body)) and len(response.body) > 3 * s.kubetee_error_text.BUFFER_MAX
    assert pod.seen == []


def test_what_leaves_the_gateway_holds_no_plaintext_and_is_padded():
    world = World(("pod-a",))
    pod = world.pods[0]
    for payload in (CHAT, {**CHAT, "stream": True}, {**CHAT, "model": "boom"}):
        document, content_key = world.seal(payload, 0)
        raw = run(s.call_asgi(pod.app, headers=s.e2ee_headers(**{"x-kubetee-proof": "1"}), body=document))
        wire = raw.body + b"".join(k + v for k, v in raw.headers)
        for secret in (b" 4711", b"secret plan", b"echo: ", b"request-bound", content_key, content_key.hex().encode()):
            assert secret not in wire and secret not in document
        if payload.get("stream"):
            events = [json.loads(block[6:]) for block in raw.body.split(b"\n\n") if block]
            records = [s.unb64u(events[0]["meta"])] + [s.unb64u(event["d"]) for event in events[1:]]
            assert [event["t"] for event in events] == ["start", *["data"] * (len(events) - 2), "end"]
            # One token per event: without padding each event's length would show its token's length.
            assert len({len(record) for record in records[1:-1]}) == 1
        else:
            body = raw.json()
            assert set(body) == {"v", "kid", "salt", "meta", "data"}
            records = [s.unb64u(body["meta"]), s.unb64u(body["data"])]
        assert all((len(record) - 16) % gateway.PAD_BLOCK == 0 for record in records)


def test_each_response_has_its_own_salt_and_keys():
    world = World(("pod-a",))
    salts = set()
    for _ in range(3):
        document, _ = world.seal(CHAT, 0)
        salts.add(run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document)).json()["salt"])
    assert len(salts) == 3


# --- three pods ---------------------------------------------------------------------------------------


def test_the_pod_that_gets_the_request_is_not_the_one_that_gave_the_key():
    world = World()

    async def scenario():
        async with world.http() as http:
            client = world.client(http)
            world.lb.script.extend([0, 1, 2, 2])  # key from a; request to b (miss), to c (miss), to c
            first = await client.chat(CHAT)
            world.lb.script.extend([0, 1, 2])
            later = [await client.chat(CHAT) for _ in range(3)]
            return client, first, later

    client, first, later = run(scenario())
    kids = [pod.key.kid for pod in world.pods]
    assert first.attempts == 3 and first.learned == kids and first.opened.kid == kids[2]
    assert [result.attempts for result in later] == [1, 1, 1]
    assert [result.opened.kid for result in later] == kids
    assert set(client.keys) == set(kids)
    # A miss mints one attestation on the pod that missed, bound to the nonce of that request; nothing else does.
    assert [len(pod.mints) for pod in world.pods] == [1, 1, 1]
    # The pods that missed never ran the request.
    assert [len([seen for seen in pod.seen if seen["path"] == s.PATH]) for pod in world.pods] == [1, 1, 2]


def test_one_pod_is_replaced():
    world = World()

    async def scenario():
        async with world.http() as http:
            client = world.client(http)
            world.lb.script.extend([0, 1, 2, 0])
            await client.chat(CHAT)
            old = world.pods[1].key.kid
            new = world.replace(1)
            world.lb.script.extend([1, 1, 0, 2, 1])
            results = [await client.chat(CHAT) for _ in range(4)]
            return client, old, new, results

    client, old, new, results = run(scenario())
    assert [result.attempts for result in results] == [2, 1, 1, 1]
    assert results[0].learned == [new.key.kid] and results[0].opened.kid == new.key.kid
    assert old in client.keys and new.key.kid in client.keys  # the dead key is still named; no pod holds it
    assert len(new.mints) == 1


def test_all_pods_are_replaced():
    world = World()

    async def scenario():
        async with world.http() as http:
            client = world.client(http)
            world.lb.script.extend([0, 1, 2, 0])
            await client.chat(CHAT)
            old = set(client.keys)
            for index in range(3):
                world.replace(index)
            results = [await client.chat({**CHAT, "stream": index % 2 == 1}) for index in range(6)]
            return client, old, results

    client, old, results = run(scenario())
    new = {pod.key.kid for pod in world.pods}
    assert not old & new
    assert sum(result.attempts - 1 for result in results) == 3  # one miss per new pod, then none
    assert [result.attempts for result in results[3:]] == [1, 1, 1]
    assert new <= set(client.keys)
    assert all(result.opened.status == 200 for result in results)


def test_a_client_keeps_a_bounded_list_of_keys_through_many_replacements():
    world = World()

    async def scenario():
        async with world.http() as http:
            client = world.client(http)
            for _ in range(5):
                for index in range(3):
                    world.replace(index)
                for _ in range(4):
                    assert (await client.chat(CHAT)).opened.status == 200
            return client

    client = run(scenario())
    assert len(client.keys) <= client.max_keys <= gateway.MAX_RECIPIENTS
    assert {pod.key.kid for pod in world.pods} <= set(client.keys)


def test_a_client_stops_after_a_fixed_number_of_new_keys_for_one_request():
    """A middle that shows one genuine key-unknown answer after another cannot make the client loop."""
    world = World(("pod-a",))
    posts: list[str] = []

    async def hostile_middle(scope, receive, send):
        if scope["method"] == "POST":
            # Every request lands on an instance the client has never seen: a true envelope, a new key.
            fresh = world.replace(0)
            posts.append(fresh.key.kid)
            await fresh.app(scope, receive, send)
        else:
            await world.pods[0].app(scope, receive, send)

    async def scenario():
        transport = httpx.ASGITransport(app=hostile_middle)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as http:
            client = s.E2EEClient(http, world.root.public, clock=world.clock, max_keys=4)
            with pytest.raises(s.ClientRefusal, match="no pod accepted the request"):
                await client.chat(CHAT, attempts=6)
            return client

    client = run(scenario())
    assert len(posts) == 6  # the request was sent six times and no more
    assert len(client.keys) <= client.max_keys
    # Nothing ran: every instance answered before it decrypted anything.
    assert all(pod.seen == [] for pod in world.pods)


def test_a_miss_without_a_nonce_says_how_to_get_the_attestation_and_mints_nothing():
    world = World()
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(), body=document))
    assert response.status == 409 and refusal_code(response) == gateway.CODE_KEY_UNKNOWN
    assert "attestation" not in response.json() and "X-KubeTEE-E2EE-Nonce" in response.json()["attestation_error"]
    for bad in ("zz" * 32, "ab" * 31, "ab" * 33):
        response = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(bad), body=document))
        assert "attestation" not in response.json()
    assert world.pods[1].mints == [] and world.pods[1].seen == []


def test_a_miss_whose_attestation_cannot_be_made_still_answers_the_refusal():
    world = World()

    async def broken(nonce: str):
        raise RuntimeError("the attestation agent is down: secret detail")

    world.pods[1].middleware.attest = broken
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(s.random_nonce()), body=document))
    assert response.status == 409 and response.json()["attestation_error"] == "attestation unavailable"
    assert b"secret detail" not in response.body


def test_the_attestation_in_a_miss_is_bound_to_the_nonce_of_that_request():
    world = World()
    document, _ = world.seal(CHAT, 0)
    nonce = s.random_nonce()
    response = run(s.call_asgi(world.pods[2].app, headers=s.e2ee_headers(nonce.upper()), body=document))
    envelope = response.json()["attestation"]
    assert world.pods[2].mints == [nonce]
    kid, public = s.verify_envelope(envelope, nonce, world.root.public)
    assert kid == world.pods[2].key.kid and public == world.pods[2].key.spki[len(s.SPKI_PREFIX) :]
    assert response.header("cache-control") == "no-store"


# --- what must fail --------------------------------------------------------------------------------------


def test_a_request_sealed_to_a_key_no_pod_holds_is_never_decrypted():
    world = World()
    stranger = X25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    document, _ = s.seal_request(json.dumps(CHAT).encode(), {s.kid_of(stranger): stranger}, ts=str(int(NOW)))
    for pod in world.pods:
        response = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))
        assert response.status == 409 and refusal_code(response) == gateway.CODE_KEY_UNKNOWN
        assert pod.seen == []


def test_a_request_that_names_a_pod_key_but_is_wrapped_to_another_is_refused():
    world = World()
    stranger = X25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    document, _ = s.seal_request(json.dumps(CHAT).encode(), {world.pods[0].key.kid: stranger}, ts=str(int(NOW)))
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_DECRYPT
    assert world.pods[0].seen == []


def _flip(text: str, index: int = 10) -> str:
    raw = bytearray(s.unb64u(text))
    raw[index] ^= 0x01
    return s.b64u(bytes(raw))


def _altered(document: bytes, change) -> bytes:
    parsed = json.loads(document)
    change(parsed)
    return json.dumps(parsed, separators=(",", ":")).encode()


ALTERATIONS = {
    "a bit of the ciphertext": lambda d: d.__setitem__("ct", _flip(d["ct"])),
    "the last bit of the tag": lambda d: d.__setitem__("ct", _flip(d["ct"], -1)),
    "a bit of the wrapped key": lambda d: d["recipients"][0].__setitem__("wk", _flip(d["recipients"][0]["wk"], 40)),
    "a bit of the sender key": lambda d: d["recipients"][0].__setitem__("wk", _flip(d["recipients"][0]["wk"], 3)),
    "the time": lambda d: d.__setitem__("ts", str(int(d["ts"]) + 1)),
    "the ciphertext cut short": lambda d: d.__setitem__("ct", s.b64u(s.unb64u(d["ct"])[:-1])),
}


@pytest.mark.parametrize("name", sorted(ALTERATIONS))
def test_an_altered_request_is_refused_and_never_reaches_the_application(name):
    world = World(("pod-a",))
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=_altered(document, ALTERATIONS[name])))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_DECRYPT
    assert world.pods[0].seen == []
    assert b" 4711" not in response.body


def test_a_request_for_another_path_or_method_does_not_decrypt():
    """The method and path are bound into the ciphertext."""
    world = World(("pod-a",))
    key = world.pods[0].key
    for method, path in (("PUT", s.PATH), ("POST", "/v1/completions")):
        document, _ = s.seal_request(json.dumps(CHAT).encode(), world.keys(0), ts=str(int(NOW)), method=method, path=path)
        with pytest.raises(gateway.E2EEError, match=gateway.CODE_DECRYPT):
            gateway.open_request(document, key, method="POST", path=s.PATH, now=NOW)


def test_a_replayed_request_is_refused_by_the_process_that_saw_it():
    world = World()
    document, content_key = world.seal(CHAT, 0, 1)
    first = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    again = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    assert first.status == 200 and s.open_json_response(first.body, content_key)[0]["status"] == 200
    assert again.status == 400 and refusal_code(again) == gateway.CODE_REPLAY
    assert len(world.pods[0].seen) == 1
    # The stated limit: another process has its own record, so the replay runs there once, and only once.
    other = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(), body=document))
    assert other.status == 200 and other.json()["salt"] != first.json()["salt"]
    assert refusal_code(run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(), body=document))) == gateway.CODE_REPLAY
    # Past the window the same document is refused as stale, wherever it lands.
    world.clock.now += gateway.MAX_SKEW_S + 1
    late = run(s.call_asgi(world.pods[2].app, headers=s.e2ee_headers(), body=document))
    assert refusal_code(late) == gateway.CODE_STALE


def test_a_replay_whose_window_ends_while_it_is_opened_is_refused(monkeypatch):
    """Opening takes time, and the record keeps a request only until its window has passed. A replay that
    is still fresh when its opening begins and past the window when it ends must not find the record of
    the first run gone and run again: the clock is read once, after the opening, for both decisions."""
    world = World(("pod-a",))
    pod = world.pods[0]
    document, content_key = world.seal(CHAT, 0)
    first = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))
    assert s.open_json_response(first.body, content_key)[0]["status"] == 200
    real_open = gateway.open_request

    def slow_open(*args, **kwargs):
        opened = real_open(*args, **kwargs)  # fresh by the clock at the start of the opening
        world.clock.now += 2  # the opening took two seconds
        return opened

    monkeypatch.setattr(gateway, "open_request", slow_open)
    world.clock.now = NOW + gateway.MAX_SKEW_S  # the last second in which the document is fresh
    late = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))
    assert late.status == 400 and refusal_code(late) == gateway.CODE_STALE and "salt" not in late.json()
    # The same replay with its opening ending inside the window is a replay, as before.
    world.clock.now = NOW + gateway.MAX_SKEW_S - 2
    assert refusal_code(run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document))) == gateway.CODE_REPLAY
    # A first request whose window ends while it is opened is refused too, and leaves nothing in the record.
    fresh, _ = world.seal(CHAT, 0, ts=NOW)
    world.clock.now = NOW + gateway.MAX_SKEW_S
    assert refusal_code(run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=fresh))) == gateway.CODE_STALE
    assert len(pod.seen) == 1


def _behind_the_request_size(pod: s.Pod, total: int) -> Any:
    """The pod with what counts a request outside its encryption, as on the gateway: bytes of memory in all."""

    async def key(_scope):
        return "a key"

    return request_size.RequestSizeMiddleware(
        request_size.RequestContentMiddleware(pod.app),
        budget=request_size.MemoryBudget(total, wait_s=0.0),
        signed_memory=request_size.SignedMemory(0),
        limits=request_size.Limits(free=100, request=10**6, signed=100, step=100),
        keys=key,
        signed=lambda _scope: False,
        rates=request_size.Rates(byte=2, plain_byte=1, body=request_size.Parts(100, 100, 100)),
    )


def _call_behind(app: Any, document: bytes) -> s.RawResponse:
    headers = {**s.e2ee_headers(), "content-length": str(len(document))}
    return run(s.call_asgi(app, headers=headers, body=document))


def test_what_an_encrypted_request_holds_is_counted_when_it_is_opened():
    world = World(("pod-a",))
    pod = world.pods[0]
    messages = [{"role": "user", "content": "the secret plan is 4711"}] * 40
    document, content_key = world.seal({**CHAT, "messages": messages}, 0)
    app = _behind_the_request_size(pod, 10_000)
    refused = _call_behind(app, document)
    assert refused.status == 413 and refusal_code(refused) == gateway.CODE_TOO_LARGE
    assert pod.seen == [] and app.budget.held == 0
    # It was refused before it was recorded: the same document is answered where there is room for it.
    answered = _call_behind(_behind_the_request_size(pod, 40_000), document)
    assert s.open_json_response(answered.body, content_key)[0]["status"] == 200
    assert len(pod.seen) == 1


def test_an_opened_request_without_room_may_be_sent_again():
    world = World(("pod-a",))
    pod = world.pods[0]
    document, content_key = world.seal({**CHAT, "messages": MESSAGES * 40}, 0)
    app = _behind_the_request_size(pod, 40_000)
    other = app.budget.share("another key")
    assert run(app.budget.grow(other, 30_000))
    refused = _call_behind(app, document)
    assert refusal_code(refused) == gateway.CODE_BUSY and refused.header("retry-after") == "1"
    app.budget.release(other)
    answered = _call_behind(app, document)
    assert s.open_json_response(answered.body, content_key)[0]["status"] == 200
    assert len(pod.seen) == 1 and app.budget.held == 0


def test_the_document_type_is_the_one_the_request_size_knows():
    assert gateway.CONTENT_TYPE == request_size._ENCRYPTED_TYPE


def test_a_document_is_accepted_once_whatever_its_outcome():
    """Also after a 401: a 401 can come from the model provider, after the request was sent on."""
    world = World(("pod-a",))
    document, content_key = world.seal(CHAT, 0)
    denied = run(s.call_asgi(world.pods[0].app, headers={**s.e2ee_headers(), "authorization": "Bearer nope"}, body=document))
    assert denied.status == 401 and s.open_json_response(denied.body, content_key)[0]["status"] == 401
    again = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    assert refusal_code(again) == gateway.CODE_REPLAY and len(world.pods[0].seen) == 1
    # The client sends a new document, with a new content key.
    fresh, fresh_key = world.seal(CHAT, 0)
    accepted = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=fresh))
    assert s.open_json_response(accepted.body, fresh_key)[0]["status"] == 200


@pytest.mark.parametrize("query", ["model=another-model", "api-version=2024-01-01", "x"])
def test_an_encrypted_request_with_a_query_string_is_refused(query):
    """On this route the query can name the model: the application in the middle could change what is asked."""
    world = World(("pod-a",))
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document, query=query))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_MALFORMED
    assert world.pods[0].seen == [] and len(world.pods[0].middleware.seen) == 0
    # A plain request keeps its query string, as today.
    plain = run(
        s.call_asgi(
            world.pods[0].app,
            headers={"content-type": "application/json", "authorization": f"Bearer {s.API_KEY}"},
            body=json.dumps(CHAT).encode(),
            query=query,
        )
    )
    assert plain.status == 200 and len(world.pods[0].seen) == 1


@pytest.mark.parametrize("offset", [-gateway.MAX_SKEW_S - 1, gateway.MAX_SKEW_S + 1])
def test_a_request_outside_the_time_window_is_refused_with_the_server_time(offset):
    world = World(("pod-a",))
    document, _ = world.seal(CHAT, 0, ts=NOW + offset)
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_STALE
    assert response.json()["server_time"] == str(int(NOW))
    assert world.pods[0].seen == []


@pytest.mark.parametrize("offset", [-gateway.MAX_SKEW_S, 0, gateway.MAX_SKEW_S])
def test_a_request_inside_the_time_window_is_accepted(offset):
    world = World(("pod-a",))
    document, _ = world.seal(CHAT, 0, ts=NOW + offset)
    assert run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document)).status == 200


def _document(**changes: Any) -> bytes:
    base = {"v": s.VERSION, "ts": str(int(NOW)), "recipients": [{"kid": "ab" * 32, "wk": s.b64u(bytes(80))}], "ct": s.b64u(bytes(64))}
    base.update(changes)
    return json.dumps({key: value for key, value in base.items() if value is not ...}).encode()


MALFORMED = {
    "not JSON": b"\x00\x01 not json",
    "an array": b"[]",
    "no version": _document(v=...),
    "an extra member": _document(extra="x"),
    "no ciphertext": _document(ct=...),
    "a number as time": _document(ts=int(NOW)),
    "a signed time": _document(ts="-5"),
    "a time with a leading zero": _document(ts="0123"),
    "no recipient": _document(recipients=[]),
    "seventeen recipients": _document(recipients=[{"kid": f"{i:064x}", "wk": s.b64u(bytes(80))} for i in range(17)]),
    "a recipient with an extra member": _document(recipients=[{"kid": "ab" * 32, "wk": s.b64u(bytes(80)), "x": "y"}]),
    "an upper-case key id": _document(recipients=[{"kid": "AB" * 32, "wk": s.b64u(bytes(80))}]),
    "a short key id": _document(recipients=[{"kid": "ab" * 31, "wk": s.b64u(bytes(80))}]),
    "the same key id twice": _document(recipients=[{"kid": "ab" * 32, "wk": s.b64u(bytes(80))}] * 2),
    "a wrapped key of the wrong length": _document(recipients=[{"kid": "ab" * 32, "wk": s.b64u(bytes(79))}]),
    "padded base64": _document(ct=s.b64u(bytes(64)) + "=="),
    "standard base64": _document(ct="+/+/" * 16),
    "a ciphertext shorter than a tag": _document(ct=s.b64u(bytes(16))),
    "a ciphertext that is not text": _document(ct=7),
    "a padding sign inside the ciphertext": _document(ct="AAAA=AAA" * 8),
    "a line break in the ciphertext": _document(ct=s.b64u(bytes(48)) + "\n" + s.b64u(bytes(48))),
    "a space in the ciphertext": _document(ct=s.b64u(bytes(48)) + " " + s.b64u(bytes(48))),
    "a character outside ASCII in the ciphertext": _document(ct=s.b64u(bytes(48)) + "\u00e9" + s.b64u(bytes(48))),
    "a full stop in the ciphertext": _document(ct=s.b64u(bytes(48)) + "." + s.b64u(bytes(48))),
    "a ciphertext one character too long for base64": _document(ct="A" * 65),
    "an empty ciphertext": _document(ct=""),
}


@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_a_document_that_is_not_the_format_is_refused(name):
    world = World(("pod-a",))
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=MALFORMED[name]))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_MALFORMED
    assert world.pods[0].seen == []


def test_another_version_is_named_as_such():
    world = World(("pod-a",))
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=_document(v="kubetee-e2ee/2")))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_VERSION


def _raw(document: bytes, old: bytes, new: bytes) -> bytes:
    assert document.count(old) == 1, old
    return document.replace(old, new)


# Documents a JSON parser reads as the format, and that are not the format as it is written: the gateway
# reads a document without the parser where it can, so the format says how a document is written.
NOT_AS_WRITTEN = {
    "an escaped slash in the version": _raw(_document(), b"kubetee-e2ee/1", b"kubetee-e2ee\\/1"),
    "an escape in a member name": _raw(_document(), b'"ts"', b'"t\\u0073"'),
    "an escape in the ciphertext": _raw(_document(ct="B" + s.b64u(bytes(64))[1:]), b'"ct": "B', b'"ct": "\\u0042'),
    "the time twice": _raw(_document(), b'"ts": ', b'"ts": "1", "ts": '),
    "the same ciphertext twice": _raw(_document(), b'"ct": ', b'"ct": "' + s.b64u(bytes(64)).encode() + b'", "ct": '),
    "a key id twice in one recipient": _raw(_document(), b'"kid": ', b'"kid": "' + b"ab" * 32 + b'", "kid": '),
    "UTF-16": _document().decode().encode("utf-16"),
    "UTF-16 without a byte order mark": _document().decode().encode("utf-16-le"),
    "a byte order mark": b"\xef\xbb\xbf" + _document(),
    "a member name outside ASCII": _raw(_document(), b'"ct"', '"ct", "\u00e9": "x", "c"'.encode()).replace(b'"c":', b'"ct":'),
    "white space past the limit": _document() + b" " * (gateway.MAX_OUTSIDE + 1),
    "a quote too many": _document() + b'"',
    "more strings than the largest document has": _document(
        recipients=[{"kid": f"{i:064x}", "wk": s.b64u(bytes(80))} for i in range(16)], more="x"
    ),
}


@pytest.mark.parametrize("name", sorted(NOT_AS_WRITTEN))
def test_a_document_that_is_not_written_as_the_format_says_is_refused(name):
    world = World(("pod-a",))
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=NOT_AS_WRITTEN[name]))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_MALFORMED
    assert world.pods[0].seen == []


def _rewritten(document: bytes, **how: Any) -> bytes:
    return json.dumps(json.loads(document), **how).encode()


def _reordered(document: bytes) -> bytes:
    parsed = json.loads(document)
    return json.dumps({name: parsed[name] for name in ("ct", "recipients", "ts", "v")}, separators=(",", ":")).encode()


WRITINGS = {
    "as the client wrote it": lambda d: d,
    "with spaces after the separators": lambda d: _rewritten(d),
    "indented": lambda d: _rewritten(d, indent=2),
    "indented with tabs, a line break at the end": lambda d: _rewritten(d, indent="\t") + b"\r\n",
    "with its members sorted": lambda d: _rewritten(d, sort_keys=True, separators=(",", ":")),
    "with the ciphertext first": _reordered,
    "with white space around it": lambda d: b" \n\t" + d + b"\n\n",
}


@pytest.mark.parametrize("name", sorted(WRITINGS))
@pytest.mark.parametrize("size", [0, 300_000])
def test_white_space_and_the_order_of_the_members_do_not_matter(name, size):
    world = World()
    chat = _large_chat(size) if size else CHAT
    sealed, content_key = world.seal(chat, 0, 1, 2)
    document = WRITINGS[name](sealed)
    assert json.loads(document) == json.loads(sealed)
    response = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(), body=document))
    assert s.open_json_response(response.body, content_key)[0]["status"] == 200
    assert json.loads(world.pods[1].seen[0]["body"]) == chat


@pytest.mark.parametrize("length", range(58, 72))
def test_a_ciphertext_shorter_than_a_wrapped_key_is_read_like_any_other(length):
    """A client may pad to any block. With a block of one byte a short chat request has a ciphertext of about
    the size of a wrapped key (107 characters), below it and above it: the longest string of a document is cut
    out as its ciphertext only when it is longer than a wrapped key can be."""
    world = World(("pod-a",))
    plaintext = json.dumps({"model": "m1", "messages": [{"role": "user", "content": ""}]}, separators=(",", ":")).encode()
    plaintext = plaintext.replace(b'""', b'"' + b"x" * (length - len(plaintext)) + b'"')
    assert len(plaintext) == length
    document, content_key = s.seal_request(plaintext, world.keys(0), ts=str(int(NOW)), block=1)
    text = json.loads(document)["ct"]
    assert len(text) == -(-(length + 17) * 4 // 3) and 100 <= len(text) <= 118
    opened = gateway.open_request(document, world.pods[0].key, method="POST", path=s.PATH, now=NOW)
    assert opened.plaintext == plaintext and opened.content_key == content_key
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=_rewritten(document, indent=1)))
    assert s.open_json_response(response.body, content_key)[0]["status"] == 200


@pytest.mark.parametrize("size", [None, 0, 5000])
def test_a_document_without_its_ciphertext_is_at_most_sixteen_kibibytes(size):
    """Sixteen recipients without white space are about 3 KiB. The limit is on everything but the characters of
    the ciphertext, whatever the size of the ciphertext: also one that is shorter than a wrapped key."""
    assert gateway.MAX_OUTSIDE == 16 * 1024
    world = World(("pod-a",))
    key = world.pods[0].key
    if size is None:
        document, _ = s.seal_request(b"{}", world.keys(0), ts=str(int(NOW)), block=1)
        assert len(json.loads(document)["ct"]) == 26
    else:
        document, _ = world.seal(_large_chat(size) if size else CHAT, 0)
    outside = len(document) - len(json.loads(document)["ct"])
    at = document + b" " * (gateway.MAX_OUTSIDE - outside)
    assert gateway.open_request(at, key, method="POST", path=s.PATH, now=NOW).plaintext
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_MALFORMED):
        gateway.open_request(at + b" ", key, method="POST", path=s.PATH, now=NOW)
    # The largest document the format allows without white space is far below the limit.
    strangers = {f"{i:064x}": os.urandom(32) for i in range(15)}
    largest, _ = s.seal_request(b"{}", {**strangers, **world.keys(0)}, ts=str(int(NOW)))
    assert len(largest) - len(json.loads(largest)["ct"]) < 3200
    assert largest.count(b'"') == gateway._MAX_QUOTES == 142
    assert gateway.open_request(largest, key, method="POST", path=s.PATH, now=NOW).plaintext == b"{}"


def _as_the_format_is_stated(body: bytes) -> tuple[str, list[tuple[str, bytes]], bytes]:
    """The request document as ``CLIENT-E2EE.md`` states it, read with the JSON parser alone and the standard
    base64 decoder. Slow on a hostile document, which is why the gateway does not read it this way."""

    def members(pairs):
        if len(dict(pairs)) != len(pairs):
            raise gateway.E2EEError(gateway.CODE_MALFORMED)
        return dict(pairs)

    def text_of(value: Any, pattern: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise gateway.E2EEError(gateway.CODE_MALFORMED)
        return value

    def decoded(text: str) -> bytes:
        if len(text) % 4 == 1:
            raise gateway.E2EEError(gateway.CODE_MALFORMED)
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))

    try:
        if b"\\" in body:
            raise ValueError("an escape")
        document = json.loads(body.decode("ascii"), object_pairs_hook=members)
    except (ValueError, RecursionError):
        raise gateway.E2EEError(gateway.CODE_MALFORMED) from None
    if not isinstance(document, dict) or not isinstance(document.get("v"), str):
        raise gateway.E2EEError(gateway.CODE_MALFORMED)
    if document["v"] != "kubetee-e2ee/1":
        raise gateway.E2EEError(gateway.CODE_VERSION)
    if set(document) != {"v", "ts", "recipients", "ct"}:
        raise gateway.E2EEError(gateway.CODE_MALFORMED)
    ts = text_of(document["ts"], r"[1-9][0-9]{0,11}")
    entries = document["recipients"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= 16:
        raise gateway.E2EEError(gateway.CODE_MALFORMED)
    recipients = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"kid", "wk"}:
            raise gateway.E2EEError(gateway.CODE_MALFORMED)
        recipients.append((text_of(entry["kid"], r"[0-9a-f]{64}"), decoded(text_of(entry["wk"], r"[A-Za-z0-9_-]{107}"))))
    if len({kid for kid, _ in recipients}) != len(recipients):
        raise gateway.E2EEError(gateway.CODE_MALFORMED)
    text = text_of(document["ct"], r"[A-Za-z0-9_-]{23,}")
    if len(body) - len(text) > 16 * 1024:
        raise gateway.E2EEError(gateway.CODE_MALFORMED)
    return ts, recipients, decoded(text)


def _read_both_ways(body: bytes) -> tuple[Any, Any]:
    outcomes = []
    for read in (gateway.parse_envelope, _as_the_format_is_stated):
        try:
            outcomes.append(read(body))
        except gateway.E2EEError as refusal:
            outcomes.append(refusal.code)
    return outcomes[0], outcomes[1]


def _same_reading(body: bytes) -> bool:
    """The gateway and the plain reading agree on ``body``; True when it is a document."""
    mine, stated = _read_both_ways(body)
    if isinstance(stated, tuple):
        assert mine == stated, body[:300]
        return True
    # Not a document for either. One that says another version and has a second fault is named after either
    # fault: the gateway finds an escape or a string too many before it reads the version, and reads the
    # version before it reads the ciphertext.
    assert isinstance(mine, str), body[:300]
    assert mine == stated or {mine, stated} == {gateway.CODE_MALFORMED, gateway.CODE_VERSION}, (mine, stated, body[:300])
    return False


_MUTATION_BYTES = b'"\\{}[],: \n\t\x00\x7f\xc3\xa9=+/-_.Ae0179'


def _mutated(document: bytes, rng: random.Random) -> bytes:
    data = bytearray(document)
    for _ in range(rng.choice((1, 1, 1, 2, 3))):
        at = rng.randrange(len(data) + 1)
        kind = rng.randrange(7)
        if kind == 0 and at < len(data):
            data[at] = rng.choice(_MUTATION_BYTES)
        elif kind == 1 and at < len(data):
            del data[at]
        elif kind == 2:
            data.insert(at, rng.choice(_MUTATION_BYTES))
        elif kind == 3:
            other = rng.randrange(len(data) + 1)
            data[at:at] = data[min(at, other) : max(at, other)][:400]
        elif kind == 4:
            del data[at : at + rng.randrange(1, 200)]
        elif kind == 5:
            other = rng.randrange(len(data))
            if at < len(data):
                data[at], data[other] = data[other], data[at]
        else:
            data[at:at] = rng.choice((b'"ct":"', b'","', b'":"', b'"}', b'{"', b'"' + b"A" * 150 + b'"', b" " * 17_000, b'"v":"kubetee-e2ee/2",'))
    return bytes(data)


@pytest.mark.parametrize("seed", range(8))
def test_the_gateway_reads_a_document_as_the_stated_format_does(seed):
    """The gateway cuts the ciphertext out of a document and gives the rest to the JSON parser. On valid documents
    of every shape, and on thousands of damaged ones, that reading is the reading of the format as it is stated:
    the same members and the same ciphertext, or a refusal from both."""
    rng = random.Random(seed)
    world = World(("pod-a",))
    documents = 0
    for _ in range(40):
        strangers = {f"{rng.getrandbits(256):064x}": os.urandom(32) for _ in range(rng.choice((0, 0, 1, 3, 15)))}
        plaintext = b"x" * rng.choice((0, 1, 30, 46, 47, 61, 62, 63, 64, 65, 200, 255, 256, 3000, 40_000))
        sealed, _ = s.seal_request(plaintext, {**strangers, **world.keys(0)}, ts=str(int(NOW)), block=rng.choice((1, 16, 256)))
        document = rng.choice(list(WRITINGS.values()))(sealed)
        assert _same_reading(document)
        assert gateway.open_request(document, world.pods[0].key, method="POST", path=s.PATH, now=NOW).plaintext == plaintext
        for _ in range(60):
            documents += _same_reading(_mutated(document, rng))
    # Most damage breaks a document; some of it (white space, a changed character of base64url) leaves one.
    assert 0 < documents < 40 * 60


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", s.PATH),
        # The names without /v1, and routes below or beside the ones that take encrypted requests.
        *(("POST", path.removeprefix("/v1")) for path in s.PATHS),
        *(("POST", path + "/") for path in s.PATHS),
        ("POST", "/openai/v1/responses"),
        ("POST", "/v1/responses/compact"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/images/edits"),
        ("POST", "/v1/videos"),
        ("POST", "/v1/completions"),
        ("POST", "/mcp"),
        ("POST", "/key/generate"),
    ],
)
def test_an_encrypted_request_on_another_route_is_refused(method, path):
    world = World(("pod-a",))
    document, _ = s.seal_request(json.dumps(CHAT).encode(), world.keys(0), ts=str(int(NOW)), method=method, path=path)
    response = run(s.call_asgi(world.pods[0].app, method=method, path=path, headers=s.e2ee_headers(), body=document))
    assert response.status == 415 and refusal_code(response) == gateway.CODE_ROUTE
    assert world.pods[0].seen == []


@pytest.mark.parametrize("encoding", ["gzip", "br", "zstd", "deflate", "x-unknown", "gzip, identity"])
def test_a_document_that_reaches_the_layer_with_a_content_encoding_is_refused(encoding):
    """On the gateway the proxy's decompression middleware sits outside this layer: it undoes an encoding it
    supports and removes the header, and refuses the others (``test_kubetee_client_e2ee_proxy.py`` shows both).
    A ``Content-Encoding`` that still reaches this layer was undone by nobody."""
    world = World(("pod-a",))
    document, _ = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(**{"content-encoding": encoding}), body=document))
    assert refusal_code(response) == gateway.CODE_MALFORMED and world.pods[0].seen == []


@pytest.mark.parametrize("encoding", ["identity", "IDENTITY", " identity "])
def test_the_identity_encoding_is_no_encoding(encoding):
    world = World(("pod-a",))
    document, content_key = world.seal(CHAT, 0)
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(**{"content-encoding": encoding}), body=document))
    assert s.open_json_response(response.body, content_key)[0]["status"] == 200


def test_a_document_over_the_size_limit_is_refused_before_and_while_it_is_read():
    key = gateway.PodKey.from_private(X25519PrivateKey.generate())
    reached: list[int] = []

    async def application(scope, receive, send):
        reached.append(1)

    middleware = gateway.ClientE2EEMiddleware(application, key=lambda: key, clock=Clock(), max_envelope=1000)
    declared = run(s.call_asgi(middleware, headers=s.e2ee_headers(**{"content-length": "1001"}), body=b"{}"))
    streamed = run(s.call_asgi(middleware, headers=s.e2ee_headers(), body_chunks=[b"x" * 600, b"x" * 600]))
    for response in (declared, streamed):
        assert response.status == 413 and refusal_code(response) == gateway.CODE_TOO_LARGE
    assert reached == []


def test_the_size_limit_is_that_of_any_request_and_is_checked_before_anything_is_read():
    """An encrypted request may be as large as a plain one. The general size layer, outside this one, asks for a key
    and for memory before more than 1 MB is read; without a key its limits are smaller."""
    assert gateway.MAX_ENVELOPE == request_size.MAX_REQUEST_MB * request_size.MB == 512 * MIB
    world = World(("pod-a",))
    read: list[int] = []

    async def receive():
        read.append(1)
        return {"type": "http.request", "body": b"", "more_body": False}

    async def call(length: int) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "method": "POST", "path": s.PATH, "raw_path": s.PATH.encode(), "query_string": b"", "root_path": "",
            "headers": [(b"content-type", s.CONTENT_TYPE.encode()), (b"content-length", str(length).encode())],
        }
        await world.pods[0].middleware(scope, receive, send)
        return sent

    over = run(call(gateway.MAX_ENVELOPE + 1))
    assert over[0]["status"] == 413 and read == []
    assert dict(over[0]["headers"])[b"x-kubetee-e2ee-error"] == gateway.CODE_TOO_LARGE.encode()
    at = run(call(gateway.MAX_ENVELOPE))
    assert at[0]["status"] == 400 and read == [1]  # read, and then not a document


def _large_chat(size: int) -> dict[str, Any]:
    return {"model": "m1", "messages": [{"role": "user", "content": "large " + "x" * size}, {"role": "user", "content": "plan 4711"}]}


def test_a_large_document_is_opened_in_a_worker_thread_and_a_small_one_in_place(monkeypatch):
    world = World(("pod-a",))
    pod = world.pods[0]
    threads: list[int] = []
    real = gateway.open_request

    def recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", recording)
    small, small_key = world.seal(CHAT, 0)
    large, large_key = world.seal(_large_chat(2 * 1024 * 1024), 0)
    assert len(small) < gateway.OFF_LOOP_FROM < len(large)

    async def scenario():
        first = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body=small)
        pieces = [large[i : i + 65_536] for i in range(0, len(large), 65_536)]
        second = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body_chunks=pieces)
        return threading.get_ident(), first, second

    loop_thread, first, second = run(scenario())
    assert threads[0] == loop_thread and threads[1] != loop_thread
    assert s.open_json_response(first.body, small_key)[0]["status"] == 200
    meta, body, _ = s.open_json_response(second.body, large_key)
    assert meta["status"] == 200 and json.loads(pod.seen[1]["body"]) == _large_chat(2 * 1024 * 1024)
    assert json.loads(body)["choices"][0]["message"]["content"].endswith("plan 4711")


@pytest.mark.parametrize(("size", "off_loop"), [(gateway.OFF_LOOP_FROM - 1, False), (gateway.OFF_LOOP_FROM, True)])
def test_the_worker_thread_starts_at_the_stated_size(monkeypatch, size, off_loop):
    world = World(("pod-a",))
    pod = world.pods[0]
    threads: list[int] = []
    real = gateway.open_request

    def recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", recording)
    document, _ = world.seal(CHAT, 0)

    async def scenario():
        opened = await pod.middleware._open([document], size, pod.key, "POST", s.PATH)
        return threading.get_ident(), opened

    loop_thread, opened = run(scenario())
    assert (threads[0] != loop_thread) is off_loop and json.loads(opened.plaintext) == CHAT


async def _until(condition, seconds: float = 30.0) -> None:
    """Wait for ``condition``; a test that waits for something that never comes fails, it does not hang."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "what the test waits for did not happen"
        await asyncio.sleep(0.001)


def test_large_documents_are_opened_one_at_a_time(monkeypatch):
    """One thread: a second would only take the interpreter lock from the first and from the event loop."""
    world = World(("pod-a",))
    pod = world.pods[0]
    lock = threading.Lock()
    running = 0
    most = 0

    def slow(*args, **kwargs):
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.02)
        with lock:
            running -= 1
        return opened

    opened = object()
    monkeypatch.setattr(gateway, "open_request", slow)
    sizes = [gateway.OFF_LOOP_FROM, FREE, FREE + 1, 64 * MIB] * 3

    async def scenario():
        return await asyncio.gather(*[pod.middleware._open([b"x"], size, pod.key, "POST", s.PATH) for size in sizes])

    assert run(scenario()) == [opened] * len(sizes)
    assert most == gateway.OFF_LOOP_OPENERS == 1
    assert pod.middleware._unreserved == 0 and not pod.middleware._openers.locked()


def test_documents_nobody_reserved_memory_for_are_bounded_by_their_bytes(monkeypatch):
    """A document of up to 1 MB was read without a key check, and no memory is reserved for it. Together those in the
    worker thread and those that wait for it are 16 MiB at most: the next one is answered ``503 kubetee_e2ee_busy``
    and holds nothing. It was not opened, so it is not in the replay record, and the same document is accepted when
    there is room."""
    world = World(("pod-a",))
    pod = world.pods[0]
    release = threading.Event()
    real = gateway.open_request

    def gated(*args, **kwargs):
        release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", gated)
    assert gateway.UNRESERVED_TOTAL == 16 * MIB
    extra, extra_key = world.seal(_large_chat(750_000), 0)
    held = 16
    sealed = [world.seal(_large_chat(750_000), 0) for _ in range(held)]
    in_line = sum(len(document) for document, _ in sealed)
    assert all(gateway.OFF_LOOP_FROM < len(document) <= FREE for document, _ in [*sealed, (extra, extra_key)])
    assert in_line <= gateway.UNRESERVED_TOTAL < in_line + len(extra)
    read: list[int] = []

    async def declared_large() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        async def receive():
            read.append(1)
            return {"type": "http.request", "body": extra, "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "method": "POST", "path": s.PATH, "raw_path": s.PATH.encode(), "query_string": b"", "root_path": "",
            "headers": [(b"content-type", s.CONTENT_TYPE.encode()), (b"content-length", str(len(extra)).encode())],
        }
        await pod.middleware(scope, receive, send)
        return sent

    async def scenario():
        waiting = [asyncio.ensure_future(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document)) for document, _ in sealed]
        await _until(lambda: pod.middleware._unreserved == in_line)
        # Its length is not declared: it is read, and refused when it is whole.
        refused = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body_chunks=[extra[:1000], extra[1000:]])
        # Its length is declared: it is refused before any of it is read.
        unread = await declared_large()
        # A small document is opened in place and waits for nobody.
        small, small_key = world.seal(CHAT, 0)
        monkeypatch.setattr(gateway, "open_request", real)
        quick = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body=small)
        monkeypatch.setattr(gateway, "open_request", gated)
        during = pod.middleware._unreserved
        release.set()
        answers = await asyncio.wait_for(asyncio.gather(*waiting), 60)
        again = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body=extra)
        return refused, unread, (quick, small_key), during, answers, again

    try:
        refused, unread, (quick, small_key), during, answers, again = run(scenario())
    finally:
        release.set()
    assert refused.status == 503 and refusal_code(refused) == gateway.CODE_BUSY
    assert refused.header("retry-after") == "1" and refused.header("cache-control") == "no-store"
    assert unread[0]["status"] == 503 and read == []
    assert dict(unread[0]["headers"])[b"x-kubetee-e2ee-error"] == gateway.CODE_BUSY.encode()
    assert s.open_json_response(quick.body, small_key)[0]["status"] == 200
    assert during == in_line  # the refused ones were never counted
    for answer, (_, content_key) in zip(answers, sealed, strict=True):
        assert s.open_json_response(answer.body, content_key)[0]["status"] == 200
    assert s.open_json_response(again.body, extra_key)[0]["status"] == 200
    assert pod.middleware._unreserved == 0 and len(pod.seen) == held + 2


def test_a_document_with_reserved_memory_is_never_refused_for_the_line(monkeypatch):
    """Over 1 MB a request holds its memory in the budget of the general size layer before it is read, and that is
    what bounds how many wait here. Callers without a key can fill the line of the small ones: that never refuses a
    document of a caller who has one, and those never take room from the small ones."""
    world = World(("pod-a",))
    pod = world.pods[0]
    release = threading.Event()
    opened = object()

    def gated(*args, **kwargs):
        release.wait(30)
        return opened

    monkeypatch.setattr(gateway, "open_request", gated)

    async def body():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    def declared(size: int):
        return pod.middleware._read([(b"content-length", str(size).encode())], body)

    async def scenario():
        opening = lambda size: asyncio.ensure_future(pod.middleware._open([b"x"], size, pod.key, "POST", s.PATH))  # noqa: E731
        large = [opening(size) for size in (FREE + 1, 100 * MIB, gateway.MAX_ENVELOPE)]
        await asyncio.sleep(0.01)
        beside_large = pod.middleware._unreserved
        small = [opening(FREE) for _ in range(gateway.UNRESERVED_TOTAL // FREE)]
        await _until(lambda: pod.middleware._unreserved == gateway.UNRESERVED_TOTAL)
        for refused in (opening(gateway.OFF_LOOP_FROM), declared(gateway.OFF_LOOP_FROM), opening(FREE), declared(FREE)):
            with pytest.raises(gateway.E2EEError, match=gateway.CODE_BUSY):
                await refused
        read = [await declared(size) for size in (gateway.OFF_LOOP_FROM - 1, FREE + 1, gateway.MAX_ENVELOPE)]
        large.append(opening(FREE + 1))
        await asyncio.sleep(0.01)
        waiting = [task.done() for task in large]
        release.set()
        return beside_large, read, waiting, await asyncio.wait_for(asyncio.gather(*large, *small), 60)

    try:
        beside_large, read, waiting, results = run(scenario())
    finally:
        release.set()
    assert beside_large == 0 and read == [([b"{}"], 2)] * 3
    assert waiting == [False] * 4 and results == [opened] * 20
    assert pod.middleware._unreserved == 0 and not pod.middleware._openers.locked()


def test_a_cancelled_request_ends_when_the_worker_thread_has_let_go_of_its_document(monkeypatch):
    """A thread cannot be stopped. The memory reserved for a request is given back when the request ends, so one that
    is cancelled while its document is in the thread ends when the thread is done; one that is cancelled while it
    waits ends at once. The refusal the thread then raises for nobody is not reported as an exception that was
    never read."""
    world = World(("pod-a",))
    pod = world.pods[0]
    started, release = threading.Event(), threading.Event()

    def gated(*args, **kwargs):
        started.set()
        release.wait(30)
        raise gateway.E2EEError(gateway.CODE_DECRYPT)

    monkeypatch.setattr(gateway, "open_request", gated)
    size = gateway.OFF_LOOP_FROM

    async def scenario():
        unread: list[dict[str, Any]] = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: unread.append(context))
        opening = lambda: asyncio.ensure_future(pod.middleware._open([b"x"], size, pod.key, "POST", s.PATH))  # noqa: E731
        in_thread, in_line = opening(), opening()
        await _until(lambda: started.is_set() and pod.middleware._unreserved == 2 * size)
        in_line.cancel()
        with pytest.raises(asyncio.CancelledError):
            await in_line
        after_waiting = pod.middleware._unreserved
        in_thread.cancel()
        ended, _ = await asyncio.wait({in_thread}, timeout=0.1)
        during = bool(ended), pod.middleware._unreserved, pod.middleware._openers.locked()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(in_thread, 30)
        after_thread = pod.middleware._unreserved, pod.middleware._openers.locked()
        del in_thread, in_line
        gc.collect()
        await asyncio.sleep(0.01)
        return after_waiting, during, after_thread, unread

    try:
        after_waiting, during, after_thread, unread = run(scenario())
    finally:
        release.set()
    assert after_waiting == size and during == (False, size, True)
    assert after_thread == (0, False) and unread == []


def test_a_request_cancelled_twice_ends_and_its_document_stays_counted(monkeypatch):
    """Who cancels again does not wait for the thread. The document is counted, and the thread taken, until it is done."""
    world = World(("pod-a",))
    pod = world.pods[0]
    started, release = threading.Event(), threading.Event()

    def gated(*args, **kwargs):
        started.set()
        release.wait(30)
        return object()

    monkeypatch.setattr(gateway, "open_request", gated)
    size = gateway.OFF_LOOP_FROM

    async def scenario():
        task = asyncio.ensure_future(pod.middleware._open([b"x"], size, pod.key, "POST", s.PATH))
        await _until(started.is_set)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0.01)
        ended = task.cancelled(), pod.middleware._unreserved, pod.middleware._openers.locked()
        release.set()
        await _until(lambda: not pod.middleware._openers.locked())
        return ended, pod.middleware._unreserved

    try:
        ended, after = run(scenario())
    finally:
        release.set()
    assert ended == (True, size, True) and after == 0


# --- behind the general size layer, which asks for a key and for memory before it reads more than 1 MB -------------


KEY = {"authorization": f"Bearer {s.API_KEY}"}


def _behind_the_size_layer(pod: s.Pod, *, total: int = 64 * MIB, signed_total: int = 8 * MIB) -> request_size.RequestSizeMiddleware:
    """The real size layer around a pod, in its order on the gateway. One key is usable; ``x-signed`` stands for the
    complete headers of a signature. A body reserves one byte for each of its own."""
    nothing = request_size.Parts(0, 0, 0)

    async def keys(scope: Any) -> Any:
        presented = dict(scope["headers"]).get(b"authorization")
        return "good" if presented == KEY["authorization"].encode() else request_size.unauthorized("No usable key.")

    return request_size.RequestSizeMiddleware(
        request_size.RequestContentMiddleware(pod.app),
        budget=request_size.MemoryBudget(total),
        signed_memory=request_size.SignedMemory(signed_total),
        limits=request_size.Limits(signed=4 * MIB),
        rates=request_size.Rates(byte=1, plain_byte=1, body=nothing, arguments=nothing, text=nothing),
        keys=keys,
        signed=lambda scope: b"x-signed" in dict(scope["headers"]),
    )


async def _sent_through(app: Any, document: bytes, headers: dict[str, str], *, declared: bool) -> tuple[int, bytes, int]:
    """The status, the body and how much of ``document`` was asked for, in pieces of 64 KiB."""
    at = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal at
        chunk = document[at : at + 65_536]
        at += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": at < len(document)}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    length = {"content-length": str(len(document))} if declared else {}
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "https",
        "path": s.PATH, "raw_path": s.PATH.encode(), "query_string": b"", "root_path": "",
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in {"content-type": s.CONTENT_TYPE, **headers, **length}.items()],
    }  # fmt: skip
    await app(scope, receive, send)
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:]), at


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "counted"])
@pytest.mark.parametrize("name", ["no key", "a wrong key", "signed, over its own limit"])
def test_a_large_document_without_a_usable_key_is_refused_before_it_is_read_or_opened(monkeypatch, name, declared):
    world = World(("pod-a",))
    pod = world.pods[0]
    app = _behind_the_size_layer(pod)
    document, _ = world.seal(_large_chat(4 * MIB), 0)
    headers = {"no key": {}, "a wrong key": {"authorization": "Bearer sk-unit-other"}, "signed, over its own limit": {"x-signed": "1"}}[name]
    touched: list[str] = []
    monkeypatch.setattr(gateway, "open_request", lambda *args, **kwargs: touched.append("opened"))
    status, body, read = run(_sent_through(app, document, headers, declared=declared))
    signed = name.startswith("signed")
    assert status == (413 if signed else 401) and touched == [] and pod.seen == []
    assert json.loads(body)["error"]["code"] == ("request_too_large" if signed else "401")
    # What is not declared is counted: up to the limit, and the piece that passes it.
    assert read == 0 if declared else read <= (4 * MIB if signed else FREE) + 65_536
    assert app.budget.held == app.signed_memory.held == 0


def test_a_document_of_up_to_one_megabyte_needs_no_key_to_be_opened():
    """As before: it is opened, and the application answers for the key."""
    world = World(("pod-a",))
    app = _behind_the_size_layer(world.pods[0])
    document, content_key = world.seal(_large_chat(750_000), 0)
    status, body, read = run(_sent_through(app, document, {}, declared=True))
    assert gateway.OFF_LOOP_FROM < len(document) <= FREE and read == len(document)
    assert status == 401 and s.open_json_response(body, content_key)[0]["status"] == 401


def test_a_large_document_holds_its_reservation_while_it_waits_is_opened_and_is_answered(monkeypatch):
    """The memory of a document over 1 MB is that of the budget, and one reservation covers all of its life: the pieces
    that arrive, the wait for the thread, the opening, and the application's work on what was in it, which decides how
    much stays reserved. A second one that does not fit beside it is not read until the first has been answered."""
    world = World(("pod-a",))
    pod = world.pods[0]
    documents = [world.seal(_large_chat(3 * MIB), 0) for _ in range(2)]
    size, content = len(documents[0][0]), len(json.dumps(_large_chat(3 * MIB)).encode())
    app = _behind_the_size_layer(pod, total=size + content - 1)
    steps: list[tuple[str, int]] = []
    real, chat = gateway.open_request, pod.middleware.inner

    def recording(*args, **kwargs):
        steps.append(("opening", app.budget.held))
        return real(*args, **kwargs)

    async def answering(scope, receive, send):
        steps.append(("answering", app.budget.held))
        await asyncio.sleep(0.02)
        await chat(scope, receive, send)
        steps.append(("answered", app.budget.held))

    monkeypatch.setattr(gateway, "open_request", recording)
    pod.middleware.inner = answering

    async def scenario():
        return await asyncio.gather(*[_sent_through(app, document, KEY, declared=True) for document, _ in documents])

    answers = run(scenario())
    assert [status for status, _, _ in answers] == [200, 200] and app.budget.held == 0
    assert steps == [("opening", size), ("answering", content), ("answered", content)] * 2


@pytest.mark.parametrize("by", ["a task", "a cancel scope"])
def test_a_cancelled_request_keeps_its_reservation_until_the_thread_is_done(monkeypatch, by):
    """A middleware of Starlette's own kind cancels through a scope of anyio, which cancels again and again until
    the task has ended."""
    world = World(("pod-a",))
    pod = world.pods[0]
    app = _behind_the_size_layer(pod)
    document, _ = world.seal(_large_chat(MIB), 0)
    started, release = threading.Event(), threading.Event()
    real = gateway.open_request

    def gated(*args, **kwargs):
        started.set()
        release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", gated)

    async def scenario():
        scope = anyio.CancelScope()

        async def request():
            with scope:
                await _sent_through(app, document, KEY, declared=True)
            raise asyncio.CancelledError

        task = asyncio.ensure_future(request())
        await _until(started.is_set)
        (task if by == "a task" else scope).cancel()
        await asyncio.wait({task}, timeout=0.1)
        during = app.budget.held
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 30)
        return during

    try:
        during = run(scenario())
    finally:
        release.set()
    assert during == len(document) and app.budget.held == 0 and pod.seen == []


async def _in_pieces(app: Any, document: bytes, nonce: str | None = None, piece: int = 65_536) -> tuple[int, str | None]:
    """Send ``document`` as a server hands a body over: in pieces, each made when it is asked for.

    Every request then holds its own copy of the body, as on the gateway, and the test holds only
    ``document``. The status of the answer and the refusal code beside it.
    """
    at = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal at
        chunk = document[at : at + piece]
        at += piece
        return {"type": "http.request", "body": chunk, "more_body": at < len(document)}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "https",
        "path": s.PATH, "raw_path": s.PATH.encode(), "query_string": b"", "root_path": "",
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in s.e2ee_headers(nonce).items()],
    }  # fmt: skip
    await app(scope, receive, send)
    code = dict(sent[0]["headers"]).get(b"x-kubetee-e2ee-error")
    return sent[0]["status"], code.decode() if code is not None else None


class _Traced:
    """What is allocated and still held inside the block, with the garbage collector off.

    With the collector off, an object that is held only by a cycle stays: the count is what a
    gateway holds between two runs of its collector, which run when small objects are made, not
    when megabytes are held.
    """

    def __enter__(self) -> _Traced:
        gc.collect()
        gc.disable()
        tracemalloc.start()
        self.before = tracemalloc.get_traced_memory()[0]
        return self

    def held(self) -> int:
        return tracemalloc.get_traced_memory()[0] - self.before

    def __exit__(self, *exc: object) -> None:
        tracemalloc.stop()
        gc.enable()


def _stranger() -> bytes:
    return X25519PrivateKey.generate().public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _refused_large(world: World, name: str) -> tuple[bytes, int, str]:
    """A document of about a mebibyte that pod 0 refuses: the document, the status and the code."""
    pod = world.pods[0]
    chat = json.dumps(_large_chat(750_000)).encode()
    valid, _ = world.seal(_large_chat(750_000), 0)
    if name == "outside the time window":
        return world.seal(_large_chat(750_000), 0, ts=NOW - 5000)[0], 400, gateway.CODE_STALE
    if name == "a key the pod does not hold":
        stranger = _stranger()
        return s.seal_request(chat, {s.kid_of(stranger): stranger}, ts=str(int(NOW)))[0], 409, gateway.CODE_KEY_UNKNOWN
    if name == "wrapped to another key":
        return s.seal_request(chat, {pod.key.kid: _stranger()}, ts=str(int(NOW)))[0], 400, gateway.CODE_DECRYPT
    if name == "an altered ciphertext":
        middle = len(valid) // 2
        return valid[:middle] + (b"B" if valid[middle : middle + 1] != b"B" else b"C") + valid[middle + 1 :], 400, gateway.CODE_DECRYPT
    if name == "a backslash":
        return valid[:-2] + b'\\"}', 400, gateway.CODE_MALFORMED
    if name == "not the format":
        return b'{"v":[' + b"{}," * 350_000 + b"{}]}", 400, gateway.CODE_MALFORMED
    assert name == "sent before"
    return valid, 400, gateway.CODE_REPLAY


REFUSED_LARGE = [
    "outside the time window", "a key the pod does not hold", "wrapped to another key", "an altered ciphertext",
    "a backslash", "not the format", "sent before",
]  # fmt: skip


@pytest.mark.parametrize("name", REFUSED_LARGE)
def test_refused_large_documents_are_not_held_after_their_refusal(name):
    """Anyone can send documents the gateway refuses, as many as they like: none may stay in memory
    once it is refused. Forty of a mebibyte each, five at a time, with the garbage collector off:
    what is held afterwards is less than one document. A refusal that travels as an exception
    keeps the document through its traceback, until the collector runs."""
    world = World(("pod-a",))
    pod = world.pods[0]
    document, status, code = _refused_large(world, name)
    assert gateway.OFF_LOOP_FROM < 900_000 < len(document)

    async def scenario():
        if code == gateway.CODE_REPLAY:
            assert (await _in_pieces(pod.app, document))[0] == 200
        answers: set[tuple[int, str | None]] = set()
        most = 0
        with _Traced() as traced:
            for _ in range(8):
                answers.update(await asyncio.gather(*[_in_pieces(pod.app, document) for _ in range(5)]))
                # The answer can be out before the worker thread has let go of the document it opened.
                # A document held by a cycle never goes: the collector is off.
                for _ in range(100):
                    if traced.held() < len(document):
                        break
                    await asyncio.sleep(0.01)
                most = max(most, traced.held())
            await asyncio.sleep(0.01)
            held = traced.held()
        return answers, held, most

    answers, held, most = run(scenario())
    assert answers == {(status, code)}
    assert held < len(document) and most < len(document), (held, most)
    assert pod.middleware._unreserved == 0 and not pod.middleware._openers.locked()


@pytest.mark.parametrize("size", [100_000, 750_000], ids=["opened in place", "opened in the thread"])
def test_a_document_is_not_held_while_its_refusal_waits_for_the_attestation(size):
    """The answer to a key the instance does not hold carries its attestation, which takes as long as
    it takes. The document is gone before the wait begins: nine requests that wait hold less than one."""
    world = World(("pod-a",))
    pod = world.pods[0]
    stranger = _stranger()
    document, _ = s.seal_request(json.dumps(_large_chat(size)).encode(), {s.kid_of(stranger): stranger}, ts=str(int(NOW)))
    assert (len(document) >= gateway.OFF_LOOP_FROM) is (size == 750_000)
    real = pod.attest
    many = 9

    async def scenario():
        go = asyncio.Event()
        waiting = 0

        async def slow(nonce: str, *, e2ee: bool):
            nonlocal waiting
            waiting += 1
            await go.wait()
            return await real(nonce, e2ee=e2ee)

        pod.attest = slow
        try:
            with _Traced() as traced:
                requests = [asyncio.ensure_future(_in_pieces(pod.app, document, s.random_nonce())) for _ in range(many)]
                await _until(lambda: waiting == many)
                held = traced.held()
        finally:
            go.set()
        return held, await asyncio.wait_for(asyncio.gather(*requests), 60)

    held, answers = run(scenario())
    assert set(answers) == {(409, gateway.CODE_KEY_UNKNOWN)} and len(pod.mints) == many
    assert held < len(document), held


class _Stop(BaseException):
    """Something that is not an error of the program: the process is told to stop."""


@pytest.mark.parametrize("how", ["the executor refuses", "no thread can be started", "the process is stopping"])
def test_a_large_document_that_no_thread_takes_gives_its_place_back(monkeypatch, caplog, how):
    """At a limit of threads or of memory the executor cannot start a thread, and says so by raising.
    Nothing is attached yet at that point that would give back the place the document was counted in
    and the one thread it took: left like that, every later large document would wait for a thread
    nobody frees, until the gateway restarts. The document is answered ``503 kubetee_e2ee_busy`` and can be
    sent again; if the executor kept the call, it runs it later with nothing in it."""
    caplog.set_level(logging.DEBUG)
    world = World(("pod-a",))
    pod = world.pods[0]
    sealed = [world.seal(_large_chat(300_000), 0) for _ in range(10)]
    (failed, failed_key), rest = sealed[0], sealed[1:]
    failures = ["once"]
    given: list[int] = []
    real_open = gateway.open_request

    def recording(body, *args, **kwargs):
        given.append(sum(len(chunk) for chunk in body))
        return real_open(body, *args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", recording)

    async def scenario():
        loop = asyncio.get_running_loop()
        if how == "no thread can be started":
            loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
            real_start = threading.Thread.start

            def start(thread):
                if failures:
                    failures.pop()
                    raise RuntimeError("can't start new thread")
                return real_start(thread)

            monkeypatch.setattr(threading.Thread, "start", start)
        else:
            real_run = loop.run_in_executor

            def run_in_executor(executor, function, *args):
                if failures:
                    failures.pop()
                    raise _Stop if how == "the process is stopping" else RuntimeError("cannot schedule new futures after shutdown")
                return real_run(executor, function, *args)

            monkeypatch.setattr(loop, "run_in_executor", run_in_executor)
        if how == "the process is stopping":
            with pytest.raises(_Stop):
                await s.call_asgi(pod.app, headers=s.e2ee_headers(), body=failed)
            first = None
        else:
            first = await s.call_asgi(pod.app, headers=s.e2ee_headers(), body=failed)
        after = pod.middleware._unreserved, pod.middleware._openers.locked()
        answers = await asyncio.wait_for(
            asyncio.gather(*[s.call_asgi(pod.app, headers=s.e2ee_headers(), body=document) for document, _ in rest]), 60
        )
        again = await asyncio.wait_for(s.call_asgi(pod.app, headers=s.e2ee_headers(), body=failed), 60)
        return first, after, answers, again

    first, after, answers, again = run(scenario())
    assert failures == [] and after == (0, False)
    if first is not None:
        assert first.status == 503 and refusal_code(first) == gateway.CODE_BUSY and first.header("retry-after") == "1"
        assert "kubetee_client_e2ee no thread for a large document: RuntimeError" in caplog.text
    for answer, (_, content_key) in zip(answers, rest, strict=True):
        assert s.open_json_response(answer.body, content_key)[0]["status"] == 200
    # It was never opened, so it is not in the replay record.
    assert s.open_json_response(again.body, failed_key)[0]["status"] == 200
    assert pod.middleware._unreserved == 0 and not pod.middleware._openers.locked() and len(pod.seen) == len(sealed)
    # The call the executor kept ran for nobody, with an empty list: it held no document while it waited.
    assert sorted(given) == sorted([0] * (how == "no thread can be started") + [len(document) for document, _ in sealed])


def _handed_over(body: bytes, sizes: list[int]):
    """A ``receive`` that hands ``body`` over in messages of ``sizes`` (the last size is repeated)."""
    at = 0
    count = 0

    async def receive() -> dict[str, Any]:
        nonlocal at, count
        size = sizes[min(count, len(sizes) - 1)]
        count += 1
        chunk = body[at : at + size]
        at += size
        return {"type": "http.request", "body": chunk, "more_body": at < len(body)}

    return receive


_MIXED_SIZES = [0, 1, 2, 50, 4000, gateway.READ_PIECE - 1, gateway.READ_PIECE, gateway.READ_PIECE + 1, 3 * gateway.READ_PIECE]


@pytest.mark.parametrize(
    "piece", [1, 7, 1000, gateway.READ_PIECE - 1, gateway.READ_PIECE, gateway.READ_PIECE + 1, 3 * gateway.READ_PIECE, "mixed", "empty"]
)
def test_a_body_is_held_in_few_pieces_however_small_the_pieces_it_arrives_in(piece):
    """A server hands a body over as it arrives, and the sender decides how: a byte at a time is a
    message of one byte each (measured with the server of the image). Held as they come, the bytes of
    16 MiB of a body are sixteen million objects and more than a gibibyte, joined in one long step. They
    are put together as they are read: of two pieces that follow each other, one is ``READ_PIECE`` or more."""
    rng = random.Random(str(piece))
    body = b"" if piece == "empty" else rng.randbytes(5 * gateway.READ_PIECE + 12_345)
    sizes = [rng.choice(_MIXED_SIZES) for _ in range(400)] + [4000] if piece == "mixed" else [piece if isinstance(piece, int) else 1]
    world = World(("pod-a",))
    chunks, size = run(world.pods[0].middleware._read([], _handed_over(body, sizes)))
    assert b"".join(chunks) == body and size == len(body)
    assert all(type(chunk) is bytes and chunk for chunk in chunks)
    assert all(len(one) >= gateway.READ_PIECE or len(next_one) >= gateway.READ_PIECE for one, next_one in zip(chunks, chunks[1:]))
    assert len(chunks) <= 2 * (len(body) // gateway.READ_PIECE) + 1


def test_the_size_limit_holds_for_a_body_that_arrives_a_byte_at_a_time():
    world = World(("pod-a",))
    middleware = gateway.ClientE2EEMiddleware(world.pods[0]._chat, key=lambda: world.pods[0].key, max_envelope=100_000)
    exact = run(middleware._read([], _handed_over(b"x" * 100_000, [1])))
    assert exact[1] == 100_000 and len(exact[0]) == 2
    with pytest.raises(gateway.E2EEError) as refused:
        run(middleware._read([], _handed_over(b"x" * 100_001, [1])))
    assert refused.value.code == gateway.CODE_TOO_LARGE


def test_a_document_sent_a_byte_at_a_time_is_opened_like_any_other(monkeypatch):
    world = World(("pod-a",))
    pod = world.pods[0]
    pieces: list[int] = []
    real = gateway.open_request

    def recording(body, *args, **kwargs):
        pieces.append(len(body))
        return real(body, *args, **kwargs)

    monkeypatch.setattr(gateway, "open_request", recording)
    document, content_key = world.seal(_large_chat(300_000), 0)
    assert len(document) >= gateway.OFF_LOOP_FROM
    answer = run(s.call_asgi(pod.app, headers=s.e2ee_headers(), body_chunks=[document[i : i + 1] for i in range(len(document))]))
    assert s.open_json_response(answer.body, content_key)[0]["status"] == 200
    assert json.loads(pod.seen[0]["body"]) == _large_chat(300_000)
    assert pieces == [len(document) // gateway.READ_PIECE + 1]


# Large documents that are not the format. Each made the JSON parser, given the whole
# document, build millions of objects or read megabytes; each is refused before the parser sees it.
def _filled(head: bytes, unit: bytes, tail: bytes) -> bytes:
    body = head + unit * ((LARGE - len(head) - len(tail)) // len(unit)) + tail
    assert LARGE - len(unit) < len(body) <= LARGE
    return body


def _valid_frame(text: bytes, **changes: str) -> bytes:
    """A document with ``text`` as its ciphertext, written last; ``changes`` replace or add members before it."""
    members = {"v": '"kubetee-e2ee/1"', "ts": '"1766620800"', "recipients": '[{"kid":"' + "ab" * 32 + '","wk":"' + "A" * 107 + '"}]'}
    members.update(changes)
    return ("{" + ",".join(f'"{name}":{value}' for name, value in members.items()) + ',"ct":"').encode() + text + b'"}'


HOSTILE = {
    "empty objects": lambda: _filled(b'{"v":[', b"{},", b"{}]}"),
    "empty strings": lambda: _filled(b'{"v":[', b'"",', b'""]}'),
    "empty arrays": lambda: _filled(b'{"v":[', b"[],", b"[]]}"),
    "numbers": lambda: _filled(b'{"v":[', b"1,", b"1]}"),
    "nested arrays": lambda: _filled(b"", b"[", b""),
    "digits": lambda: _filled(b'{"v":', b"7", b"}"),
    "escapes": lambda: _filled(b'{"v":"', b"\\u0041", b'"}'),
    "white space": lambda: _filled(b'{"v":"kubetee-e2ee/1"', b" ", b"}"),
    "four long strings": lambda: b'{"v":[' + b",".join([b'"' + b"A" * (LARGE // 4 - 16) + b'"'] * 4) + b"]}",
    "a long string beside the ciphertext": lambda: _valid_frame(b"A" * 8_000_000, recipients='"' + "A" * 8_000_000 + '"'),
    "a long ciphertext twice": lambda: _valid_frame(b"A" * 8_000_000, ct='"' + "A" * 8_000_000 + '"'),
    "a long ciphertext that is not base64url": lambda: _valid_frame(b"A" * 8_000_000 + b"\n" + b"A" * 8_000_000),
    "a long ciphertext with a backslash": lambda: _valid_frame(b"A" * 16_000_000 + b"\\u0041"),
    "a long ciphertext and a quote too many": lambda: _valid_frame(b"A" * 16_000_000) + b'"',
    "a long version": lambda: _valid_frame(b"A" * 64, v='"' + "A" * 16_000_000 + '"'),
}


def _large_document(world: World) -> tuple[bytes, bytes, dict[str, Any]]:
    chat = _large_chat(12_570_000)
    document, content_key = world.seal(chat, 0)
    assert LARGE - 65_536 < len(document) <= LARGE
    return document, content_key, chat


_VALID_OPENING: list[float] = []


def _time_to_open_a_valid_large_document() -> float:
    """Measured once: what the gateway spends on a document it accepts, the yardstick for one it refuses."""
    if not _VALID_OPENING:
        world = World(("pod-a",))
        timings = []
        for _ in range(2):
            document = _large_document(world)[0]
            started = time.perf_counter()
            gateway.open_request(document, world.pods[0].key, method="POST", path=s.PATH, now=NOW)
            timings.append(time.perf_counter() - started)
        _VALID_OPENING.append(min(timings))
    return _VALID_OPENING[0]


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_a_large_hostile_document_never_reaches_the_json_parser_whole(monkeypatch, name):
    """What bounds the work on a document that anyone can send: the JSON parser is given 16 KiB at most, and
    refusing the document costs less than opening a valid one of its size (it cost five times as much)."""
    world = World(("pod-a",))
    parsed: list[int] = []
    decoded: list[int] = []
    real_loads, real_decode = json.loads, gateway.binascii.a2b_base64

    def loads(text, *args, **kwargs):
        parsed.append(len(text))
        return real_loads(text, *args, **kwargs)

    def a2b(data, *args, **kwargs):
        decoded.append(len(data))
        return real_decode(data, *args, **kwargs)

    document = HOSTILE[name]()
    monkeypatch.setattr(gateway.json, "loads", loads)
    monkeypatch.setattr(gateway.binascii, "a2b_base64", a2b)
    with pytest.raises(gateway.E2EEError) as refusal:
        gateway.parse_envelope(document)
    monkeypatch.undo()
    # A long string where the version belongs is another version, as it was; everything else is no document.
    assert refusal.value.code == (gateway.CODE_VERSION if name == "a long version" else gateway.CODE_MALFORMED)
    assert max(parsed, default=0) <= gateway.MAX_OUTSIDE
    assert max(decoded, default=0) <= gateway.DECODE_PIECE
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        with pytest.raises(gateway.E2EEError):
            gateway.parse_envelope(document)
        timings.append(time.perf_counter() - started)
    assert min(timings) < _time_to_open_a_valid_large_document(), name
    # And through the layer, where a document of this size goes to the worker thread.
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    assert response.status == 400 and refusal_code(response) == refusal.value.code
    assert world.pods[0].seen == [] and not world.pods[0].middleware._openers.locked()


def test_a_large_document_is_opened_in_small_steps(monkeypatch):
    """16 MiB, real: the parser is given the document without its ciphertext, and the ciphertext is decoded
    a piece at a time. No single call into C holds megabytes, so none holds the interpreter lock for long."""
    world = World(("pod-a",))
    document, content_key, chat = _large_document(world)
    parsed: list[int] = []
    decoded: list[int] = []
    real_loads, real_decode = json.loads, gateway.binascii.a2b_base64

    def loads(text, *args, **kwargs):
        parsed.append(len(text))
        return real_loads(text, *args, **kwargs)

    def a2b(data, *args, **kwargs):
        decoded.append(len(data))
        return real_decode(data, *args, **kwargs)

    monkeypatch.setattr(gateway.json, "loads", loads)
    monkeypatch.setattr(gateway.binascii, "a2b_base64", a2b)
    opened = gateway.open_request(document, world.pods[0].key, method="POST", path=s.PATH, now=NOW)
    monkeypatch.undo()
    assert opened.content_key == content_key and json.loads(opened.plaintext) == chat
    assert parsed == [len(document) - len(json.loads(document)["ct"])] and parsed[0] < 400
    ciphertext = [size for size in decoded if size > 200]  # the wrapped key is decoded too
    assert max(ciphertext) == gateway.DECODE_PIECE and len(ciphertext) == -(-len(json.loads(document)["ct"]) // gateway.DECODE_PIECE)


@pytest.mark.parametrize("piece", [1, 2, 7, 64, 1 << 20])
def test_a_search_in_pieces_finds_what_a_search_in_one_call_finds(monkeypatch, piece):
    """A document is searched one piece at a time, so that no search holds the interpreter lock for long.
    The piece does not change what is found, wherever its edges fall."""
    assert gateway.SEARCH_PIECE == 1024 * 1024
    monkeypatch.setattr(gateway, "SEARCH_PIECE", piece)
    chance = random.Random(piece)
    for _ in range(300):
        body = bytes(chance.choice(b'ab"') for _ in range(chance.randrange(0, 40)))
        start = chance.randrange(0, len(body) + 1)
        end = chance.randrange(start, len(body) + 1)
        for sign in (b'"', b"a", b"+"):
            assert gateway._find(body, sign, start, end) == body.find(sign, start, end), (body, sign, start, end)


def _longest_stall(work: Callable[[], Awaitable[Any]]) -> tuple[float, Any, float]:
    """Run ``work`` on an event loop of its own: the longest time the loop could not run meanwhile, what
    ``work`` returned, and how long it took. A ticker on the loop sleeps 1 ms at a time and notes how late it
    wakes."""

    async def scenario() -> tuple[float, Any, float]:
        worst = 0.0

        async def ticker() -> None:
            nonlocal worst
            last = time.perf_counter()
            while True:
                await asyncio.sleep(0.001)
                now = time.perf_counter()
                worst = max(worst, now - last - 0.001)
                last = now

        ticking = asyncio.ensure_future(ticker())
        await asyncio.sleep(0.02)
        worst = 0.0
        began = time.perf_counter()
        result = await work()
        took = time.perf_counter() - began
        ticking.cancel()
        return worst, result, took

    return run(scenario())


def _as_received(documents: list[bytes]) -> list[tuple[list[bytes], int]]:
    """Each document in the pieces a server delivers a body in, and its size; ``documents`` is emptied.

    This copies every document once, with memory that is new to the process: tens of milliseconds for
    four documents on a slow machine. It is the test's work, so it is done before anything is measured.
    """
    received = [([document[at : at + 65_536] for at in range(0, len(document), 65_536)], len(document)) for document in documents]
    documents.clear()
    return received


async def _open_at_once(pod: s.Pod, received: list[tuple[list[bytes], int]]) -> list[Any]:
    """The documents through the layer at the same time."""
    return await asyncio.gather(
        *[pod.middleware._open(body, size, pod.key, "POST", s.PATH) for body, size in received],
        return_exceptions=True,
    )


async def _behind_a_busy_thread(seconds: float) -> None:
    """The comparison: for this long, a thread that only makes calls of microseconds. Behind it the event
    loop waits for the interpreter lock alone (the switch interval of the interpreter, 5 ms, and what the
    platform and the load of the machine add). No work in a thread can hold the loop for less."""
    stop = threading.Event()

    def busy() -> None:
        while not stop.is_set():
            sum(range(200))

    thread = threading.Thread(target=busy)
    thread.start()
    try:
        await asyncio.sleep(seconds)
    finally:
        stop.set()
        thread.join()


@pytest.mark.parametrize(
    ("kind", "count"), [("valid", 1), ("valid", 4), ("empty objects", 1), ("empty objects", 4), ("four long strings", 4)]
)
def test_opening_large_documents_holds_the_event_loop_no_longer_than_a_busy_thread_does(kind, count):
    """Measured, with real documents of 16 MiB through the real layer and its worker thread.

    The thread shares the interpreter lock with the event loop, so a call into C that takes 30 ms holds the
    loop for 30 ms from the thread too. What the layer promises is that no step is long: the loop then waits
    for the lock about as long as it waits behind any busy thread. That comparison is measured each time,
    right after the opening, in the same way and for as long. A machine that is busy with something else
    can only make a measurement longer, never shorter, so the shortest of several counts, for the opening
    and for the comparison alike. Before the steps were made small, one valid document held the loop three
    to four times as long as the comparison, four at once more than that, and a document of empty objects
    twenty times and more.

    The limit is twice the comparison, so that the build does not fail on a busy machine. A single step of
    up to that length passes here; the tests that count what the parser and the decoder are given do not
    let one pass.
    """
    measured: list[tuple[float, float]] = []
    for attempt in range(7):
        # A new pod for every measurement: each runs on an event loop of its own, as a process has one.
        world = World(("pod-a",))
        pod = world.pods[0]
        if kind == "valid":
            documents = [_large_document(world)[0] for _ in range(count)]
        else:
            documents = [bytes(HOSTILE[kind]()) for _ in range(count)]
        received = _as_received(documents)
        stall, results, took = _longest_stall(lambda: _open_at_once(pod, received))  # noqa: B023
        if kind == "valid":
            assert all(isinstance(result, gateway.OpenedRequest) for result in results), results
        else:
            assert all(isinstance(result, gateway.E2EEError) and result.code == gateway.CODE_MALFORMED for result in results)
        assert not pod.middleware._openers.locked()
        behind, _, _ = _longest_stall(lambda: _behind_a_busy_thread(max(took, 0.1)))  # noqa: B023
        measured.append((stall, behind))
        if attempt >= 2:
            shortest, comparison = (min(column) for column in zip(*measured, strict=True))
            if shortest < 2 * comparison + 0.003:
                return
    pytest.fail(f"(longest stall, behind a busy thread) in seconds, each time: {measured}")


def test_a_refusal_found_in_the_worker_thread_is_answered_like_any_other():
    world = World(("pod-a", "pod-b"))
    large, _ = world.seal(_large_chat(300_000), 0)
    assert len(large) >= gateway.OFF_LOOP_FROM
    flipped = _altered(large, ALTERATIONS["the last bit of the tag"])
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=flipped))
    assert response.status == 400 and refusal_code(response) == gateway.CODE_DECRYPT
    miss = run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(), body=large))
    assert miss.status == 409 and refusal_code(miss) == gateway.CODE_KEY_UNKNOWN
    assert world.pods[0].seen == [] and world.pods[1].seen == []


def test_the_pieces_of_a_document_are_let_go_while_it_is_opened():
    """``open_request`` takes the pieces as they arrived and empties the list, so the document is not held twice."""
    world = World(("pod-a",))
    key = world.pods[0].key
    document, _ = world.seal(_large_chat(100_000), 0)
    pieces = [document[i : i + 10_000] for i in range(0, len(document), 10_000)]
    opened = gateway.open_request(pieces, key, method="POST", path=s.PATH, now=NOW)
    assert pieces == [] and json.loads(opened.plaintext) == _large_chat(100_000)
    whole = gateway.open_request(document, key, method="POST", path=s.PATH, now=NOW)
    assert whole.plaintext == opened.plaintext and whole.request_id == opened.request_id


def test_the_time_and_the_key_are_checked_before_the_ciphertext_is_decoded(monkeypatch):
    """A stale document, or one for a key this pod does not hold, costs a parse and no decode of megabytes."""
    world = World(("pod-a", "pod-b"))
    decoded: list[int] = []
    real = gateway._decode_ciphertext

    def recording(text: str) -> bytes:
        decoded.append(len(text))
        return real(text)

    monkeypatch.setattr(gateway, "_decode_ciphertext", recording)
    document, _ = world.seal(CHAT, 0)
    key = world.pods[0].key
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_STALE):
        gateway.open_request(document, key, method="POST", path=s.PATH, now=NOW + gateway.MAX_SKEW_S + 1)
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_KEY_UNKNOWN):
        gateway.open_request(document, world.pods[1].key, method="POST", path=s.PATH, now=NOW)
    wrong_wrap = _altered(document, ALTERATIONS["a bit of the wrapped key"])
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_DECRYPT):
        gateway.open_request(wrong_wrap, key, method="POST", path=s.PATH, now=NOW)
    assert decoded == []
    gateway.open_request(document, key, method="POST", path=s.PATH, now=NOW)
    assert len(decoded) == 1


_PIECE_BYTES = gateway.DECODE_PIECE // 4 * 3


@pytest.mark.parametrize(
    "size",
    [17, 18, 19, 20, 255, 256, 257, 4096, 70_001, _PIECE_BYTES - 1, _PIECE_BYTES, _PIECE_BYTES + 1, _PIECE_BYTES + 2,
     2 * _PIECE_BYTES, 3 * _PIECE_BYTES + 70_001],
)
def test_the_ciphertext_decoder_agrees_with_the_plain_one(size):
    """Also where the text is one piece exactly, one piece and one, two or three characters, and several pieces."""
    assert gateway.DECODE_PIECE % 4 == 0
    data = os.urandom(size)
    text = s.b64u(data).encode()
    assert gateway._decode_ciphertext(text) == data == gateway.b64url_decode(text.decode())
    assert gateway._decode_ciphertext(memoryview(b"xx" + text + b"xx")[2:-2]) == data


@pytest.mark.parametrize(
    "text",
    ["AAA\nAAAA", "AAAA AAAA", "AAAA.AAA", "AAA\u00e9AAAA", "AAAA\x00AAA", "AAAAA", "AAA=", "AA==", "AAAA=AAA", "AA+A", "AA/A", "AAAA\\AAA"],
)
@pytest.mark.parametrize("pieces_before", [0, 1])
def test_the_ciphertext_decoder_refuses_what_is_not_base64url(text, pieces_before):
    """In the first piece and in a later one, and also the signs of the standard alphabet and of padding, which
    ``_parse_document`` refuses before: the decoder does not rely on it."""
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_MALFORMED):
        gateway._decode_ciphertext(b"A" * (pieces_before * gateway.DECODE_PIECE) + text.encode())


def test_an_opened_request_does_not_show_its_content_or_its_keys():
    world = World(("pod-a",))
    document, content_key = world.seal(CHAT, 0)
    opened = gateway.open_request(document, world.pods[0].key, method="POST", path=s.PATH, now=NOW)
    for shown in (repr(opened), str(opened), f"{opened}", f"{opened!r}", "%s" % (opened,)):
        assert shown == f"OpenedRequest(expires={opened.expires})"
        for secret in (" 4711", "secret", content_key.hex(), repr(content_key), opened.request_id.hex(), repr(opened.request_id)):
            assert secret not in shown
    assert opened.plaintext == json.dumps(CHAT).encode() and opened.content_key == content_key


def test_a_document_sent_in_pieces_is_read_whole():
    world = World(("pod-a",))
    document, content_key = world.seal(CHAT, 0)
    pieces = [document[i : i + 97] for i in range(0, len(document), 97)]
    response = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body_chunks=pieces))
    assert s.open_json_response(response.body, content_key)[0]["status"] == 200


def test_the_refusal_of_a_route_names_the_routes_that_take_encrypted_requests():
    assert gateway.ROUTES == {("POST", path) for path in s.PATHS}
    text = gateway.REFUSALS[gateway.CODE_ROUTE][1]
    assert re.findall(r"/v1/[a-z/]+", text) == list(s.PATHS)
    document = (OVERLAY / "CLIENT-E2EE.md").read_text()
    assert all(f"`POST {path}`" in document for path in s.PATHS)


@pytest.mark.parametrize(
    ("path", "body", "recipe", "without_recipe"),
    [
        ("/v1/chat/completions", {"messages": []}, "chat", None),
        ("/v1/responses", {"input": "a"}, None, ("input", "model")),
        ("/v1/messages", {"messages": []}, "chat", None),
        ("/v1/embeddings", {"input": "a"}, None, ("input", "model")),
        ("/v1/decisions", {"input": "a", "questions": []}, "decisions", None),
        ("/v1/systemone", {"state": "a", "questions": {}}, "systemone", None),
        ("/v1/images/generations", {"prompt": "a"}, None, None),
    ],
    ids=s.PATHS,
)
def test_the_signed_proof_covers_the_routes_the_document_says(path, body, recipe, without_recipe):
    """CLIENT-E2EE.md, "What a client can check on each route". A proof recipe that is added or removed has to
    change that table too."""
    import kubetee_proof

    request = {"model": "m1", **body, "proxy_server_request": {"url": f"https://gateway.test{path}"}}
    assert kubetee_proof.proof_route(request) == recipe
    if recipe is None:
        named = kubetee_proof.evidence_request_recipe(path)
        assert (named and named[0]) == without_recipe


# --- a response the provider would keep ----------------------------------------------------------------


NOT_KEPT = {"model": "m1", "input": "plan 4711", "store": False}


def _responses(world: World, body: bytes) -> tuple[s.RawResponse, dict[str, Any], bytes]:
    document, content_key = s.seal_request(body, world.keys(0), ts=str(int(NOW)), path="/v1/responses")
    raw = run(s.call_asgi(world.pods[0].app, path="/v1/responses", headers=s.e2ee_headers(), body=document))
    return raw, *s.open_json_response(raw.body, content_key)[:2]


@pytest.mark.parametrize(
    "body",
    [
        b'{"model":"m1","input":"plan 4711"}',
        b'{"model":"m1","store":false,"store":true}',
        b'{"model":"m1","store":false,"st\\u006fre":true}',
        b'{"model":"m1","store":false,"background":true}',
        b'{"model":"m1","store":false,"extra_body":{"background":true}}',
        b'{"model":"m1","store":false,"extra_body":"store"}',
        b'{"model":"m1","store":false,"kwargs":{}}',
        b'{"model":"m1","store":false,"additional_drop_params":["store"]}',
        b'{"model":"m1","store":false',
        b'[{"model":"m1","store":false}]',
        b"",
        b"\xff\xfe\xfd",
        b'{"store":false,"input":' + b"[" * 200_000,
    ],
    ids=["no store", "store twice", "store twice, once escaped", "in the background", "extra body", "extra body that is no object", "kwargs",
         "dropped parameters", "cut", "a list", "empty", "not text", "nested without end"],
)
def test_a_responses_request_that_does_not_plainly_say_store_false_is_refused(body, caplog):
    caplog.set_level("INFO", logger="LiteLLM Proxy")
    world = World(("pod-a",))
    raw, meta, answer = _responses(world, body)
    assert raw.status == meta["status"] == 400 and meta["content_type"] == "application/json"
    assert raw.header("x-kubetee-e2ee") == s.VERSION and raw.header("x-kubetee-e2ee-error") is None
    # The error form of the route, with fixed text, and only the client can read it.
    assert json.loads(answer) == {"error": gateway.STORE_ERROR} and b"store" not in raw.body
    assert world.pods[0].seen == [] and gateway.CODE_STORE in caplog.text and " 4711" not in caplog.text


def test_a_responses_request_that_is_not_kept_reaches_the_application_as_it_was_written():
    world = World(("pod-a",))
    body = b'{"model": "m1",  "input": "plan 4711", "store" : false, "background": false}'
    _, meta, _ = _responses(world, body)
    assert meta["status"] == 200 and [seen["body"] for seen in world.pods[0].seen] == [body]


def test_a_refused_responses_request_is_remembered_like_any_other():
    world = World(("pod-a",))
    document, _ = s.seal_request(b'{"model":"m1"}', world.keys(0), ts=str(int(NOW)), path="/v1/responses")
    first, again = (
        run(s.call_asgi(world.pods[0].app, path="/v1/responses", headers=s.e2ee_headers(), body=document)) for _ in range(2)
    )
    assert first.header("x-kubetee-e2ee") == s.VERSION and refusal_code(again) == gateway.CODE_REPLAY


@pytest.mark.parametrize("path", [path for path in s.PATHS if path != "/v1/responses"])
def test_the_rule_is_for_responses_only(path):
    world = World(("pod-a",))
    document, content_key = s.seal_request(json.dumps(CHAT).encode(), world.keys(0), ts=str(int(NOW)), path=path)
    raw = run(s.call_asgi(world.pods[0].app, path=path, headers=s.e2ee_headers(), body=document))
    assert s.open_json_response(raw.body, content_key)[0]["status"] == 200 and world.pods[0].seen[0]["path"] == path


# --- large answers ---------------------------------------------------------------------------------------


def _answered(body: bytes, content_type: str) -> tuple[s.RawResponse, bytes, int]:
    """An answer of these bytes through the layer, its content key, and how often another task ran meanwhile."""
    key = gateway.PodKey.from_private(X25519PrivateKey.generate())

    async def application(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", content_type.encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def scenario():
        turns = 0

        async def another_request():
            nonlocal turns
            while True:
                turns += 1
                await asyncio.sleep(0)

        document, content_key = s.seal_request(b"{}", {key.kid: key.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(NOW)))
        other = asyncio.ensure_future(another_request())
        layer = gateway.ClientE2EEMiddleware(application, key=lambda: key, clock=Clock())
        raw = await s.call_asgi(layer, headers=s.e2ee_headers(), body=document)
        other.cancel()
        return raw, content_key, turns

    return run(scenario())


@pytest.mark.parametrize("extra", [0, 1, 2, 3, 255, 256])
def test_a_large_answer_is_encoded_in_pieces_and_is_the_same_document(extra):
    """Megabytes of images or embeddings, encoded in one step, would hold every other request of the process up."""
    body = os.urandom(4 * gateway.ENCODE_PIECE + extra)
    raw, content_key, turns = _answered(body, "application/json")
    assert len(raw.chunks) == 5 and max(map(len, raw.chunks)) < 1.5 * gateway.ENCODE_PIECE
    assert turns >= len(raw.chunks) - 1
    assert raw.header("content-length") == str(len(raw.body))
    # Byte for byte what a JSON writer makes of the document, in one piece.
    assert raw.body == json.dumps(raw.json(), separators=(",", ":")).encode()
    assert list(raw.json()) == ["v", "kid", "salt", "meta", "data"]
    assert s.open_json_response(raw.body, content_key)[1] == body


def test_a_small_answer_leaves_in_one_piece():
    raw, content_key, _ = _answered(b'{"a":1}', "application/json")
    assert len(raw.chunks) == 1 and s.open_json_response(raw.body, content_key)[1] == b'{"a":1}'


def test_a_large_event_of_a_stream_leaves_as_several_records():
    """An image inside an event: a record boundary is not an event boundary, so the stream reads the same."""
    body = b"event: image_generation.completed\ndata: " + b"A" * (2 * gateway.ENCODE_PIECE) + b"\n\n"
    raw, content_key, turns = _answered(body, "text/event-stream")
    events = [json.loads(block[6:])["t"] for block in raw.body.split(b"\n\n") if block]
    assert events == ["start", "data", "data", "data", "end"] and turns >= 2
    assert s.open_stream_response(raw.body, content_key)[1] == body


def test_every_refusal_is_fixed_text():
    for code, (status, text) in gateway.REFUSALS.items():
        assert code.startswith("kubetee_e2ee_") and "{" not in text and "%" not in text
        # The client's fault, except the one that says this instance is busy.
        assert 400 <= status < 500 or (code, status) == (gateway.CODE_BUSY, 503)


# --- a key that is not in the attested keyset ----------------------------------------------------------


def _envelope(world: World, index: int, nonce: str) -> dict[str, Any]:
    return run(world.pods[index].attest(nonce, e2ee=True))


def test_the_client_accepts_the_key_of_a_true_envelope():
    world = World()
    nonce = s.random_nonce()
    kid, _ = s.verify_envelope(_envelope(world, 0, nonce), nonce, world.root.public)
    assert kid == world.pods[0].key.kid


def _swap_key(envelope: dict[str, Any]) -> None:
    attacker = gateway.PodKey.from_private(X25519PrivateKey.generate())
    envelope["keyset"]["e2ee_keys"] = [attacker.keyset_entry(s.DOMAIN)]


def _swap_key_and_digest(envelope: dict[str, Any]) -> None:
    _swap_key(envelope)
    digest = "sha256:" + __import__("hashlib").sha256(s.jcs(envelope["keyset"]).encode()).hexdigest()
    envelope["bindings"]["keyset_digest"] = digest
    statement = json.loads(envelope["bindings"]["report_data_statement"])
    statement["keyset_digest"] = digest
    statement["context"] = statement["context"].rsplit("/", 1)[0] + "/" + digest
    envelope["bindings"]["report_data_statement"] = json.dumps(statement)


def _swap_key_keep_key_id(envelope: dict[str, Any]) -> None:
    attacker = gateway.PodKey.from_private(X25519PrivateKey.generate())
    envelope["keyset"]["e2ee_keys"][0]["pkix_pubkey_b64url"] = s.b64u(attacker.spki)


FORGERIES = {
    "the key swapped in the keyset": (_swap_key, "keyset is not the one the report commits"),
    "the key swapped and the digest recomputed": (_swap_key_and_digest, "report data is not the binding"),
    "the key swapped under the same key id": (_swap_key_keep_key_id, "keyset is not the one the report commits"),
    "the key removed": (lambda e: e["keyset"].__setitem__("e2ee_keys", []), "keyset is not the one the report commits"),
    "the evidence removed": (lambda e: e.pop("evidence"), "not complete"),
}


@pytest.mark.parametrize("name", sorted(FORGERIES))
def test_the_client_refuses_a_key_that_the_report_does_not_commit(name):
    world = World()
    nonce = s.random_nonce()
    envelope = _envelope(world, 0, nonce)
    change, reason = FORGERIES[name]
    change(envelope)
    with pytest.raises(s.ClientRefusal, match=reason):
        s.verify_envelope(envelope, nonce, world.root.public)


def test_the_client_refuses_an_envelope_made_for_another_nonce():
    world = World()
    with pytest.raises(s.ClientRefusal, match="not bound to this client's nonce"):
        s.verify_envelope(_envelope(world, 0, s.random_nonce()), s.random_nonce(), world.root.public)


def test_the_client_refuses_an_envelope_signed_by_another_root():
    """An application in the middle that makes its own key and its own 'attestation' gets nowhere."""
    world, attacker = World(), World()
    nonce = s.random_nonce()
    with pytest.raises(s.ClientRefusal, match="not signed by the hardware root"):
        s.verify_envelope(_envelope(attacker, 0, nonce), nonce, world.root.public)


def test_the_client_refuses_a_key_listed_for_another_gateway_name():
    """A true envelope of another deployment the same hardware root signs is not this gateway's key."""
    world = World()
    nonce = s.random_nonce()
    with pytest.raises(s.ClientRefusal, match="another gateway name"):
        s.verify_envelope(_envelope(world, 0, nonce), nonce, world.root.public, "other-gateway.example")


def test_the_key_id_beside_the_records_is_only_a_hint():
    """The header and the outer ``kid`` can be changed on the path; the client uses the one in the meta record."""
    world = World()
    document, content_key = world.seal(CHAT, 0)
    raw = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    forged = _altered(raw.body, lambda d: d.__setitem__("kid", "ff" * 32))
    meta, _, kid = s.open_json_response(forged, content_key)
    assert kid == meta["kid"] == world.pods[0].key.kid

    async def scenario():
        async with world.http() as http:
            client = world.client(http)
            world.lb.script.extend([0, 0])
            return await client.chat(CHAT)

    assert run(scenario()).opened.kid == world.pods[0].key.kid


def test_the_client_refuses_an_envelope_without_the_key():
    world = World()
    nonce = s.random_nonce()
    with pytest.raises(s.ClientRefusal, match="lists no client E2EE key"):
        s.verify_envelope(run(world.pods[0].attest(nonce, e2ee=False)), nonce, world.root.public)


def test_an_application_in_the_middle_cannot_make_the_client_encrypt_to_its_key():
    """It answers the miss itself, with an envelope for its own key: the client stops, and has sent it nothing readable."""
    world, attacker = World(), World()
    sent: list[bytes] = []

    async def middle(scope, receive, send):
        if scope["path"] == s.PATH:
            body = (await receive())["body"]
            sent.append(body)
            headers = {bytes(k).decode(): bytes(v).decode() for k, v in scope["headers"]}
            envelope = await attacker.pods[0].attest(headers["x-kubetee-e2ee-nonce"], e2ee=True)
            answer = json.dumps({"error": {"code": gateway.CODE_KEY_UNKNOWN}, "attestation": envelope}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 409,
                    "headers": [(b"content-type", b"application/json"), (b"x-kubetee-e2ee-error", gateway.CODE_KEY_UNKNOWN.encode())],
                }
            )
            await send({"type": "http.response.body", "body": answer})
            return
        await world.lb(scope, receive, send)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=middle), base_url="http://app.test") as http:
            client = world.client(http)
            with pytest.raises(s.ClientRefusal, match="not signed by the hardware root"):
                await client.chat(CHAT)
            return client

    client = run(scenario())
    assert attacker.pods[0].key.kid not in client.keys
    assert len(sent) == 1
    assert {entry["kid"] for entry in json.loads(sent[0])["recipients"]} <= {pod.key.kid for pod in world.pods}


# --- an answer that was altered on the way back ------------------------------------------------------------


def _stream_events(world: World) -> tuple[list[bytes], bytes]:
    document, content_key = world.seal({**CHAT, "stream": True}, 0)
    raw = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    return [block + b"\n\n" for block in raw.body.split(b"\n\n") if block], content_key


def test_the_client_refuses_a_stream_that_was_cut_reordered_or_repeated():
    world = World(("pod-a",))
    events, content_key = _stream_events(world)
    assert len(events) >= 6
    s.open_stream_response(b"".join(events), content_key)
    for name, altered in {
        "cut before the end": events[:-1],
        "cut to the start": events[:1],
        "an event dropped": events[:2] + events[3:],
        "two events swapped": events[:2] + [events[3], events[2]] + events[4:],
        "an event repeated": events[:3] + [events[2]] + events[3:],
        "the end marked on a middle event": events[:2] + [events[2].replace(b'"t":"data"', b'"t":"end"')],
        "an event after the end": events + [events[2]],
        "no start": events[1:],
    }.items():
        with pytest.raises(s.ClientRefusal):
            s.open_stream_response(b"".join(altered), content_key)
            pytest.fail(name)


def test_the_client_refuses_an_answer_under_another_content_key_or_with_a_flipped_bit():
    world = World(("pod-a",))
    document, content_key = world.seal(CHAT, 0)
    other_document, other_key = world.seal(CHAT, 0)
    raw = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document))
    other = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=other_document))
    with pytest.raises(s.ClientRefusal):
        s.open_json_response(raw.body, other_key)  # the answer to one request does not open with another's key
    for member in ("meta", "data", "salt"):
        with pytest.raises(s.ClientRefusal):
            s.open_json_response(_altered(raw.body, lambda d, m=member: d.__setitem__(m, _flip(d[m]))), content_key)
    # The headers of one answer cannot be put on the body of another.
    with pytest.raises(s.ClientRefusal):
        s.open_json_response(_altered(raw.body, lambda d: d.__setitem__("meta", other.json()["meta"])), content_key)


def test_an_application_that_dies_in_the_middle_of_a_stream_leaves_a_stream_the_client_refuses():
    world = World(("pod-a",))
    world.pods[0].cut_stream_after = 2
    document, content_key = world.seal({**CHAT, "stream": True}, 0)
    raw = run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(), body=document, crash_ok=True))
    assert raw.status == 200 and b'"t":"end"' not in raw.body
    with pytest.raises(s.ClientRefusal, match="was cut"):
        s.open_stream_response(raw.body, content_key)


def test_nothing_but_a_start_and_body_chunks_leaves_an_encrypted_request():
    key = gateway.PodKey.from_private(X25519PrivateKey.generate())

    async def application(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.pathsend", "path": "/etc/hostname"})

    middleware = gateway.ClientE2EEMiddleware(application, key=lambda: key, clock=Clock())
    document, _ = s.seal_request(b"{}", {key.kid: key.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(NOW)))
    with pytest.raises(RuntimeError, match="a start and body chunks only"):
        run(s.call_asgi(middleware, headers=s.e2ee_headers(), body=document))


# --- logs -----------------------------------------------------------------------------------------------


def test_logs_hold_no_plaintext_no_key_and_no_nonce(caplog):
    world = World()
    caplog.set_level(logging.DEBUG)
    nonce = s.random_nonce()
    document, content_key = world.seal({**CHAT, "model": "boom"}, 0)
    run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(nonce), body=document))
    run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(nonce), body=document))  # a replay
    run(s.call_asgi(world.pods[1].app, headers=s.e2ee_headers(nonce), body=document))  # a miss
    run(s.call_asgi(world.pods[0].app, headers=s.e2ee_headers(nonce), body=_altered(document, ALTERATIONS["the time"])))
    text = "\n".join(record.getMessage() for record in caplog.records)
    refusals = [record.getMessage() for record in caplog.records if "kubetee_client_e2ee" in record.getMessage()]
    assert refusals == [
        f"kubetee_client_e2ee refused code={code}"
        for code in (gateway.CODE_REPLAY, gateway.CODE_KEY_UNKNOWN, gateway.CODE_DECRYPT)
    ]
    private = world.pods[0].key.private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    for secret in (" 4711", "secret plan", content_key.hex(), s.b64u(content_key), nonce, private.hex(), s.b64u(private)):
        assert secret not in text


# --- small parts ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1, 254, 255, 256, 257, 511, 512, 1000])
def test_padding_fills_to_the_block_and_comes_off_again(size):
    content = os.urandom(size)
    padded = gateway.pad(content)
    assert len(padded) % gateway.PAD_BLOCK == 0 and 0 < len(padded) - size <= gateway.PAD_BLOCK
    assert gateway.unpad(padded) == content == s.unpad(padded)
    assert gateway.unpad(s.pad(content, 64)) == content  # a client may pad to another block


@pytest.mark.parametrize(
    "padded", [b"", b"\x00" * 16, b"abc", b"abc\x81\x00", b"abc\x80\x00\x01", b"abc\x80\x00\x00x", b"\x80\x01", b"abc\x80 "]
)
def test_a_plaintext_without_the_padding_mark_is_refused(padded):
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_DECRYPT):
        gateway.unpad(padded)


def test_content_that_ends_in_zero_bytes_survives_padding():
    content = b"abc\x00\x00\x80\x00"
    assert gateway.unpad(gateway.pad(content)) == content


@pytest.mark.parametrize("content", [b"", b"\x80", b"\x80\x80", b"\x00", b"\x80\x00\x80", b"a\x80", b"\x00\x80\x00\x00"])
def test_padding_comes_off_at_the_last_mark_only(content):
    assert gateway.unpad(content + b"\x80") == content
    assert gateway.unpad(content + b"\x80" + bytes(300)) == content == s.unpad(content + b"\x80" + bytes(300))


@pytest.mark.parametrize("piece", [1, 2, 7, 1 << 20])
def test_the_padding_is_found_whatever_the_size_of_the_pieces_it_is_looked_for_in(monkeypatch, piece):
    monkeypatch.setattr(gateway, "SEARCH_PIECE", piece)
    chance = random.Random(piece)
    for _ in range(500):
        padded = bytes(chance.choice(b"\x00\x00\x00\x80a") for _ in range(chance.randrange(0, 30)))
        mark = padded.rstrip(b"\x00")
        if mark.endswith(b"\x80"):
            assert gateway.unpad(padded) == mark[:-1], padded
        else:
            with pytest.raises(gateway.E2EEError, match=gateway.CODE_DECRYPT):
                gateway.unpad(padded)


def test_a_long_padding_is_read_in_small_steps():
    """A client chooses how much it pads. One search over megabytes of zero bytes would hold the interpreter lock, and
    with it the event loop, for all of them: 1 MiB at a time, except for the one copy of the content."""

    class Watched(bytes):
        steps: list[int] = []

        def __getitem__(self, at):
            piece = bytes.__getitem__(self, at)
            self.steps.append(len(piece) if isinstance(piece, bytes) else 1)
            return piece

        def _whole(self, *args):
            raise AssertionError("searched in one step")

        find = rfind = index = rindex = count = strip = rstrip = _whole

    content = b"x" * (3 * MIB)
    assert gateway.unpad(Watched(content + b"\x80" + bytes(5 * MIB))) == content
    assert Watched.steps.pop() == len(content) and max(Watched.steps) <= gateway.SEARCH_PIECE
    Watched.steps.clear()
    with pytest.raises(gateway.E2EEError, match=gateway.CODE_DECRYPT):
        gateway.unpad(Watched(bytes(5 * MIB)))
    assert max(Watched.steps) <= gateway.SEARCH_PIECE


def test_a_record_is_sealed_once_per_number_and_never_after_the_final_one():
    sealer = gateway.ResponseSealer(bytes(32), bytes(32))
    records = [sealer.record(b"same"), sealer.record(b"same"), sealer.record(b"same", final=True)]
    assert len(set(records)) == 3  # same content, three nonces
    with pytest.raises(RuntimeError, match="final record"):
        sealer.record(b"more")
    nonces = {gateway.record_nonce(bytes(12), seq) for seq in range(1000)}
    assert len(nonces) == 1000


def test_seen_requests_expire_with_their_window_and_stay_bounded():
    seen = gateway.SeenRequests(capacity=3)
    assert seen.add(b"a", 100, now=10) and not seen.add(b"a", 100, now=50)
    assert seen.add(b"a", 300, now=100)  # its window passed: the id is free again
    assert seen.add(b"b", 100, now=100) and seen.add(b"c", 400, now=100)  # b is already stale at 100
    assert seen.add(b"d", 400, now=120) and len(seen) == 3  # the stale one made room
    assert not seen.add(b"a", 300, now=120) and not seen.add(b"c", 400, now=120)
    assert seen.add(b"e", 400, now=120) and len(seen) == 3  # full of live ids: the oldest went


def test_a_full_record_is_read_through_at_most_once_a_second():
    """Anyone can seal a document: a flood must not make every request read the whole record."""

    class Counting(dict):
        reads = 0

        def items(self):
            type(self).reads += 1
            return super().items()

    seen = gateway.SeenRequests(capacity=50)
    assert isinstance(seen._seen, dict)
    for index in range(50):
        assert seen.add(index.to_bytes(4, "big"), 1000, now=10.0)
    before = len(seen)
    for index in range(50, 5050):
        assert seen.add(index.to_bytes(4, "big"), 1000, now=10.0 + (index - 50) / 5000)  # one second of flood
    assert len(seen) == before == 50
    assert not seen.add((5049).to_bytes(4, "big"), 1000, now=11.0)  # the newest are still there
    assert seen._purged_at <= 11.0 and seen.add(b"late", 1000, now=11.5)


def test_the_key_file_is_private_new_on_every_start_and_read_strictly(tmp_path):
    path = tmp_path / "client-e2ee.key"
    first = gateway.generate_key_file(str(path))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and path.stat().st_size == 32
    assert gateway.read_key_file(str(path)).kid == first.kid
    second = gateway.generate_key_file(str(path))
    assert second.kid != first.kid and gateway.read_key_file(str(path)).kid == second.kid

    path.chmod(0o640)
    with pytest.raises(RuntimeError, match="mode 0600"):
        gateway.read_key_file(str(path))
    path.chmod(0o600)
    path.write_bytes(b"x" * 31)
    with pytest.raises(RuntimeError, match="exactly 32 bytes"):
        gateway.read_key_file(str(path))
    path.write_bytes(b"x" * 33)
    with pytest.raises(RuntimeError, match="exactly 32 bytes"):
        gateway.read_key_file(str(path))

    target = tmp_path / "elsewhere"
    target.write_bytes(os.urandom(32))
    target.chmod(0o600)
    link = tmp_path / "link.key"
    link.symlink_to(target)
    with pytest.raises(OSError):
        gateway.read_key_file(str(link))
    gateway.generate_key_file(str(link))  # a link in the way is replaced, never followed
    assert not link.is_symlink() and target.read_bytes() != link.read_bytes()


MOUNTS = {
    "the root alone": ([("/", "ext4")], "ext4"),
    "a memory volume on the directory": ([("/", "overlay"), ("{dir}", "tmpfs")], "tmpfs"),
    "a memory volume above the directory": ([("/", "overlay"), ("{parent}", "tmpfs")], "tmpfs"),
    "a disk mounted below a memory volume": ([("/", "overlay"), ("{parent}", "tmpfs"), ("{dir}", "ext4")], "ext4"),
    "a disk mounted over a memory volume": ([("/", "overlay"), ("{dir}", "tmpfs"), ("{dir}", "ext4")], "ext4"),
    "a memory volume mounted over a disk": ([("/", "overlay"), ("{dir}", "ext4"), ("{dir}", "tmpfs")], "tmpfs"),
    "a memory volume beside the directory": ([("/", "overlay"), ("{dir}-other", "tmpfs")], "overlay"),
    "a memory volume on a name that only starts alike": ([("/", "xfs"), ("{parent}/tl", "tmpfs")], "xfs"),
    "ramfs": ([("/", "overlay"), ("{dir}", "ramfs")], "ramfs"),
    "a shared directory of the host": ([("/", "overlay"), ("{dir}", "virtiofs")], "virtiofs"),
    "no mount that holds it": ([("/somewhere/else", "tmpfs")], None),
}


@pytest.mark.parametrize("name", sorted(MOUNTS))
def test_the_key_file_must_be_on_a_memory_file_system(tmp_path, name):
    mounts, kind = MOUNTS[name]
    directory = tmp_path / "tls dir"  # a space: mountinfo writes it as an octal escape
    directory.mkdir()
    real = os.path.realpath(directory)
    listed = [(point.format(dir=real, parent=os.path.dirname(real)), system) for point, system in mounts]
    mountinfo = _mountinfo(tmp_path, *listed)
    path = str(directory / "client-e2ee.key")
    assert gateway.file_system_of(path, mountinfo) == kind
    if kind in ("tmpfs", "ramfs"):
        gateway.require_memory_backed(path, mountinfo)
    else:
        with pytest.raises(RuntimeError, match="must be on a memory file system"):
            gateway.require_memory_backed(path, mountinfo)


def test_a_key_file_whose_file_system_cannot_be_told_is_refused(tmp_path):
    path = str(tmp_path / "client-e2ee.key")
    for mountinfo in (str(tmp_path / "missing"), _mountinfo(tmp_path), str(tmp_path)):
        assert gateway.file_system_of(path, mountinfo) is None
        with pytest.raises(RuntimeError, match="could not be determined"):
            gateway.require_memory_backed(path, mountinfo)
    garbage = tmp_path / "garbage"
    garbage.write_text("not a mount line\n1 2 3\n20 1 0:20 / / rw - \n")
    assert gateway.file_system_of(path, str(garbage)) is None


def test_the_file_system_is_that_of_the_directory_a_link_leads_to(tmp_path):
    disk = tmp_path / "disk"
    disk.mkdir()
    (tmp_path / "tls").symlink_to(disk)
    mountinfo = _mountinfo(tmp_path, ("/", "overlay"), (os.path.realpath(tmp_path) + "/tls", "tmpfs"), (os.path.realpath(disk), "ext4"))
    assert gateway.file_system_of(str(tmp_path / "tls" / "client-e2ee.key"), mountinfo) == "ext4"


def test_no_key_is_made_or_read_on_a_disk(monkeypatch, tmp_path, capsys):
    path = tmp_path / "client-e2ee.key"
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(path))
    monkeypatch.setattr(gateway, "_POD_KEY", None)
    monkeypatch.setattr(gateway, "MOUNTINFO", _mountinfo(tmp_path, ("/", "ext4")))
    with pytest.raises(RuntimeError, match=r"must be on a memory file system \(tmpfs\); its directory is on ext4"):
        gateway.main()
    assert not path.exists() and capsys.readouterr().out == ""
    # A key that is already there (put by anything else) is not used either.
    gateway.generate_key_file(str(path))
    with pytest.raises(RuntimeError, match="must be on a memory file system"):
        gateway.pod_key()
    # With the feature off the path is never looked at.
    monkeypatch.setenv(gateway.MODE_ENV, "off")
    assert gateway.main() == 0


def test_the_key_file_sits_beside_the_tls_key_unless_told_otherwise():
    assert gateway.key_file({}) == "/etc/tls/client-e2ee.key"
    assert gateway.key_file({"KUBETEE_TLS_DIR": "/run/tls"}) == "/run/tls/client-e2ee.key"
    assert gateway.key_file({"KUBETEE_TLS_DIR": "/run/tls", gateway.KEY_FILE_ENV: "/run/k/e2ee"}) == "/run/k/e2ee"


def test_the_keyset_entry_is_strings_with_the_two_fields_every_entry_has():
    key = gateway.PodKey.from_private(X25519PrivateKey.generate())
    entry = key.keyset_entry(s.DOMAIN)
    assert all(isinstance(name, str) and isinstance(value, str) for name, value in entry.items())
    assert entry["domain"] == s.DOMAIN and entry["spki_sha256"] == key.kid == s.kid_of(key.spki[12:])
    assert entry["purpose"] == s.VERSION and entry["suite"] == s.SUITE and entry["key_type"] == "x25519"
    assert key.spki[:12] == s.SPKI_PREFIX and s.unb64u(entry["pkix_pubkey_b64url"]) == key.spki
    keyset = s.kubetee_binding.keyset_with_e2ee({"e2ee_keys": (), "subject": "x"}, entry)
    assert keyset["e2ee_keys"] == (entry,) and s.kubetee_binding.keyset_digest(keyset).startswith("sha256:")
    for broken in ({**entry, "domain": ""}, {k: v for k, v in entry.items() if k != "spki_sha256"}):
        with pytest.raises(ValueError):
            s.kubetee_binding.keyset_with_e2ee({}, broken)
    with pytest.raises(TypeError):
        s.kubetee_binding.keyset_with_e2ee({}, {**entry, "bits": 255})


def test_main_makes_the_key_only_when_the_feature_is_on(monkeypatch, tmp_path, capsys):
    path = tmp_path / "client-e2ee.key"
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(path))
    monkeypatch.delenv(gateway.MODE_ENV, raising=False)
    assert gateway.main() == 0 and not path.exists()
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    assert gateway.main() == 0
    key = gateway.read_key_file(str(path))
    out = capsys.readouterr().out
    assert out == f"kubetee: client E2EE key made in the guest, key id {key.kid}\n"
    private = key.private.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    assert private.hex() not in out
    monkeypatch.setenv(gateway.MODE_ENV, "yes")
    with pytest.raises(RuntimeError, match="must be on or off"):
        gateway.main()


def test_the_start_self_test_passes():
    gateway.self_test()


# --- the independent client against the standard ---------------------------------------------------------------


def test_the_test_client_hpke_reproduces_rfc_9180_a_1_1():
    """RFC 9180 appendix A.1.1 (X25519, HKDF-SHA256, AES-128-GCM), base mode, first encryption."""
    sealed = s.hpke_seal(
        bytes.fromhex("3948cfe0ad1ddb695d780e59077195da6c56506b027329794ab02bca80815c4d"),
        bytes.fromhex("4f6465206f6e2061204772656369616e2055726e"),
        bytes.fromhex("4265617574792069732074727574682c20747275746820626561757479"),
        ephemeral=bytes.fromhex("52c4a758a802cd8b936eceea314432798d5baf2d7e9235dc084ab1b9cfa2f736"),
        aad=bytes.fromhex("436f756e742d30"),
        aead_id=s.AEAD_AES_128_GCM,
    )
    assert sealed[:32].hex() == "37fda3567bdbd628e88668c3c8d7e97d1d1253b6d4ea6d44c150f741f1bf4431"
    assert sealed[32:].hex() == (
        "f938558b5d72f1a23810b4be2ab4f84331acc02fc97babc53a52ae8218a355a96d8770ac83d07bea87e13c512a"
    )


def test_the_gateway_and_the_test_client_wrap_keys_the_same_way():
    """Each side opens the other's: the gateway uses the library's HPKE, the client its own."""
    key = gateway.PodKey.from_private(X25519PrivateKey.generate())
    public = key.spki[len(s.SPKI_PREFIX) :]
    document, content_key = s.seal_request(b'{"a":1}', {key.kid: public}, ts=str(int(NOW)))
    assert gateway.open_request(document, key, method="POST", path=s.PATH, now=NOW).content_key == content_key
    theirs = gateway.seal_request(
        b'{"a":1}', {key.kid: key.private.public_key()}, method="POST", path=s.PATH, ts=str(int(NOW)), content_key=content_key
    )
    mine = json.loads(document)
    assert json.loads(theirs)["ct"] == mine["ct"]  # same content key, same time: the same body ciphertext
    assert gateway.open_request(theirs, key, method="POST", path=s.PATH, now=NOW).plaintext == b'{"a":1}'


# --- the published vector ----------------------------------------------------------------------------------------


def _vector() -> dict[str, Any]:
    return json.loads((s.FIXTURES / "vector.json").read_text())


def test_the_vector_file_is_what_the_code_makes():
    assert run(s.build_vector()) == _vector()


def test_the_gateway_opens_the_vector_request_and_makes_the_vector_answers():
    vector = _vector()
    key = gateway.PodKey.from_raw(bytes.fromhex(vector["pod_private_key"]))
    assert key.kid == vector["kid"] and s.b64u(key.spki[12:]) == vector["pod_public_key"]
    opened = gateway.open_request(vector["request_document"].encode(), key, method="POST", path=s.PATH, now=float(vector["ts"]))
    assert opened.plaintext.decode() == vector["request_plaintext"]
    assert opened.content_key.hex() == vector["content_key"] and opened.request_id.hex() == vector["request_id"]
    meta, body, kid = s.open_json_response(json.dumps(vector["response_document"]).encode(), opened.content_key)
    assert (meta["status"], meta["headers"], body.decode(), kid) == (
        vector["response_status"],
        vector["response_headers"],
        vector["response_body"],
        vector["kid"],
    )
    _, stream, _ = s.open_stream_response(vector["response_stream"].encode(), bytes.fromhex(vector["stream_content_key"]))
    assert stream.decode() == vector["stream_body"]


def test_the_wire_format_document_quotes_the_vector():
    text = (OVERLAY / "CLIENT-E2EE.md").read_text()
    vector = _vector()
    for name in ("pod_private_key", "pod_public_key", "kid", "ephemeral_private_key", "content_key", "wrapped_key",
                 "request_key", "request_iv", "request_id", "salt", "response_key", "response_iv", "request_document"):
        assert vector[name] in text, name
    assert json.dumps(vector["response_document"], separators=(",", ":")) in text


# --- WebCrypto, under Node -----------------------------------------------------------------------------------------


REQUIRE_NODE = "KUBETEE_REQUIRE_NODE"


def _without_node(reason: str) -> None:
    """A workstation without Node skips these tests. CI sets ``KUBETEE_REQUIRE_NODE=1`` and fails instead:
    the WebCrypto client is half of what the wire format promises, and a skip is not a pass."""
    if os.environ.get(REQUIRE_NODE) == "1":
        pytest.fail(f"{reason}, and {REQUIRE_NODE}=1 says the WebCrypto tests must run")
    pytest.skip(reason)


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        _without_node("node is not installed")
    major = int(subprocess.run([node, "--version"], capture_output=True, text=True, check=True).stdout.lstrip("v").split(".")[0])
    if major < 20:
        _without_node("the WebCrypto client needs Node 20 or later")
    return node


@pytest.mark.parametrize(("required", "outcome"), [("1", "Failed"), (None, "Skipped"), ("0", "Skipped")])
def test_without_node_the_webcrypto_tests_fail_where_they_are_required_and_skip_elsewhere(monkeypatch, required, outcome):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv(REQUIRE_NODE, raising=False)
    if required is not None:
        monkeypatch.setenv(REQUIRE_NODE, required)
    with pytest.raises(BaseException) as raised:  # noqa: PT011  # pytest's outcomes derive from BaseException
        _node()
    assert type(raised.value).__name__ == outcome


def test_ci_requires_the_webcrypto_tests():
    """The script CI runs sets the variable for this file, so a base image without Node 20 fails the build.

    In a checkout the script is read. In the container that the script starts only ``tools`` and ``tests``
    are mounted, so there the variable itself is the evidence: the script is the only thing that runs it.
    """
    script = Path(__file__).resolve().parents[4] / ".github" / "scripts" / "kubetee-overlay-tests.sh"
    if script.is_file():
        text = script.read_text()
        block = text[text.index("        test_kubetee_client_e2ee.py)") :]
        assert f"{REQUIRE_NODE}=1" in block[: block.index(";;")]
    else:
        assert os.environ.get(REQUIRE_NODE) == "1", f"the test script must set {REQUIRE_NODE}=1 for this file"


def _run_node(document: dict[str, Any]) -> dict[str, Any]:
    result = subprocess.run(
        [_node(), str(s.WEBCRYPTO_CLIENT)], input=json.dumps(document), capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-3000:]
    output = json.loads(result.stdout)
    assert "failed" not in output, output
    return output


def test_the_webcrypto_client_reproduces_the_vector_byte_for_byte():
    vector = _vector()
    output = _run_node({"mode": "vectors", "vector": vector})
    assert output == {
        "kid": vector["kid"],
        "request_document": vector["request_document"],
        "response_status": vector["response_status"],
        "response_headers": vector["response_headers"],
        "response_body": vector["response_body"],
        "stream_body": vector["stream_body"],
    }


class _Server:
    """The load balancer on a real socket, for a client that speaks HTTP."""

    def __init__(self, app: Any) -> None:
        import uvicorn

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self._sock = sock
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", http="h11"))
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [sock]}, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.time() + 30
        while not self._server.started:
            assert time.time() < deadline, "the test server did not start"
            time.sleep(0.02)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=30)
        self._sock.close()


def _real_time_world() -> World:
    world = World()
    world.clock = time.time  # the Node client reads the real clock
    for pod in world.pods:
        pod.clock = time.time
        pod.middleware.clock = time.time
    return world


def test_the_webcrypto_client_does_full_round_trips_through_three_pods():
    _node()
    world = _real_time_world()
    world.lb.script.extend([0, 1, 2, 2, 0, 1, 2])  # key from a; b misses, c misses, c answers; then a, b, c
    requests = [
        {"payload": CHAT, "headers": {"x-kubetee-proof": "1"}},
        {"payload": {**CHAT, "stream": True}},
        {"payload": {**CHAT, "model": "boom"}},
        {"payload": {**CHAT, "stream": True, "messages": [{"role": "user", "content": "one two three four five six"}]}},
    ]
    with _Server(world.lb) as base:
        output = _run_node(
            {
                "mode": "chat",
                "base": base,
                "root": s.b64u(world.root.public_raw),
                "apiKey": s.API_KEY,
                "domain": s.DOMAIN,
                "requests": requests,
            }
        )
    answer, stream, error, long_stream = output["results"]
    kids = [pod.key.kid for pod in world.pods]
    assert answer["attempts"] == 3 and answer["learned"] == kids and answer["kid"] == kids[2]
    assert json.loads(answer["body"])["choices"][0]["message"]["content"] == "echo: the secret plan is 4711"
    assert answer["sealedHeaders"]["x-kubetee-proof-digest"] == s.kubetee_proof.request_digest(MESSAGES, "m1")
    assert answer["clearProofHeaders"] == [] and answer["modelGroup"] == "m1"
    # The model group that answered is also inside the encrypted part, where the client reads it.
    assert answer["sealedHeaders"]["x-litellm-model-group"] == "m1"
    assert stream["attempts"] == 1 and stream["contentType"].startswith("text/event-stream")
    assert stream["body"] == b"".join(s.chat_stream_chunks("m1", "echo: the secret plan is 4711".split(" "))).decode()
    assert stream["pieces"] >= 7  # decrypted piece by piece as the events arrive, not once at the end
    assert (error["status"], error["httpStatus"]) == (400, 400) and "backend said no" in error["body"]
    assert "BadRequestError" not in error["body"]
    assert long_stream["body"].endswith("data: [DONE]\n\n") and long_stream["attempts"] == 1
    assert sorted(output["keys"]) == sorted(kids)
    # The gateway application saw plaintext chats; the pods that missed saw nothing.
    chats = [json.loads(seen["body"]) for pod in world.pods for seen in pod.seen if seen["path"] == s.PATH]
    assert len(chats) == 4 and all(chat["messages"] for chat in chats)


def test_the_webcrypto_client_does_a_round_trip_on_every_route():
    _node()
    world = _real_time_world()
    asked = {**CHAT, "store": False}
    requests = [{"path": path, "payload": {**asked, "stream": stream}} for path in s.PATHS for stream in (False, True)]
    with _Server(world.lb) as base:
        output = _run_node(
            {
                "mode": "chat",
                "base": base,
                "root": s.b64u(world.root.public_raw),
                "apiKey": s.API_KEY,
                "domain": s.DOMAIN,
                "requests": requests,
            }
        )
    for request, result in zip(requests, output["results"], strict=True):
        assert result.get("status") == 200 and "4711" in result["body"], (request["path"], result)
        assert result["contentType"].startswith("text/event-stream" if request["payload"]["stream"] else "application/json")
    # The gateway behind the layer got each request on its own route.
    seen = [call["path"] for pod in world.pods for call in pod.seen if call["path"] != "/v1/attestation"]
    assert sorted(seen) == sorted(request["path"] for request in requests)


def test_the_webcrypto_client_learns_the_keys_of_replaced_pods():
    _node()
    world = _real_time_world()
    for pod in world.pods:
        pod.clock = time.time
    with _Server(world.lb) as base:
        document = {"mode": "chat", "base": base, "root": s.b64u(world.root.public_raw), "apiKey": s.API_KEY, "domain": s.DOMAIN}
        # One Node process is one client: the pods are replaced between its requests by the first answer's side effect.
        original = world.pods[0]._chat

        async def replace_all_after_first(scope, receive, send):
            await original(scope, receive, send)
            if scope["path"] == s.PATH and not world.lb.pods[0].name.endswith("-new"):
                for index in range(3):
                    replaced = world.replace(index)
                    replaced.clock = time.time
                    replaced.middleware.clock = time.time

        world.pods[0]._chat = replace_all_after_first
        world.pods[0].middleware.inner = s.kubetee_error_text.ErrorTextMiddleware(replace_all_after_first)
        world.lb.script.extend([0, 0])  # the key from pod a, the first chat to pod a
        output = _run_node({**document, "requests": [{"payload": CHAT}] * 5})
    results = output["results"]
    assert all(result["status"] == 200 for result in results)
    assert results[0]["attempts"] == 1
    assert sum(result["attempts"] - 1 for result in results[1:]) == 3  # one miss per new pod
    assert {pod.key.kid for pod in world.pods} <= set(output["keys"])


def test_the_webcrypto_client_refuses_a_gateway_that_another_root_signed():
    _node()
    world, other = _real_time_world(), World()
    with _Server(world.lb) as base:
        output = _run_node(
            {
                "mode": "chat",
                "base": base,
                "root": s.b64u(other.root.public_raw),
                "apiKey": s.API_KEY,
                "domain": s.DOMAIN,
                "requests": [{"payload": CHAT}],
            }
        )
    assert output["results"] == [{"refused": "the report is not signed by the hardware root"}]
    assert output["keys"] == [] and all(pod.seen[0]["path"] == "/v1/attestation" for pod in world.pods if pod.seen)


def test_the_webcrypto_client_refuses_a_key_listed_for_another_gateway_name():
    _node()
    world = _real_time_world()
    with _Server(world.lb) as base:
        output = _run_node(
            {
                "mode": "chat",
                "base": base,
                "root": s.b64u(world.root.public_raw),
                "apiKey": s.API_KEY,
                "domain": "other-gateway.example",
                "requests": [{"payload": CHAT}],
            }
        )
    assert output["results"] == [{"refused": "the E2EE key is listed for another gateway name"}] and output["keys"] == []


# --- on the application ----------------------------------------------------------------------------------------------


class GammaHotkeyMiddleware:
    """Stands where btauth/1 stands: it reads the bytes on the wire, then passes them on unchanged."""

    wire: list[bytes] = []

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        message = await receive()
        type(self).wire.append(message.get("body", b""))
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return message
            return await receive()

        await self.app(scope, replay, send)


def _application(seen: list[bytes]) -> FastAPI:
    app = FastAPI()

    @app.post(s.PATH)
    async def chat(request: Request):
        body = await request.body()
        seen.append(body)
        if json.loads(body).get("model") == "boom":
            return JSONResponse({"error": {"message": "litellm.BadRequestError: OpenAIException - no", "code": "400"}}, 400)
        return JSONResponse({"ok": True}, headers={"x-kubetee-proof-mode": "request-bound"})

    return app


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """The feature on, a pod key made as the entrypoint makes it, the middlewares installed as on the gateway."""
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(tmp_path / "client-e2ee.key"))
    monkeypatch.setattr(gateway, "_POD_KEY", None)
    assert gateway.main() == 0

    async def attest(nonce: str):
        # The size of a real envelope, and members an error cleaner might take for an error.
        return {"nonce": nonce, "evidence": {"quote": "q" * 150_000}, "error": "none", "detail": {"message": "kept"}}

    monkeypatch.setattr(gateway, "_attest", attest)
    seen: list[bytes] = []
    app = _application(seen)
    s.kubetee_error_text.install(app)
    request_size.install(app)
    assert gateway.install(app) is True
    app.add_middleware(GammaHotkeyMiddleware)  # btauth/1 is added with add_middleware, after the others
    GammaHotkeyMiddleware.wire = []
    return app, seen


def test_installed_it_sits_inside_btauth_and_the_error_text_middleware_and_the_start_check_says_so(installed):
    app, _ = installed
    assert gateway.install(app) is True  # twice is once
    line = gateway.assert_installed(app)
    assert line == f"client E2EE on, key {gateway.pod_key().kid}"
    app.build_middleware_stack()
    names = [middleware.cls.__name__ for middleware in app.user_middleware]
    assert names == ["ErrorTextMiddleware", "RequestSizeMiddleware", "GammaHotkeyMiddleware", "ClientE2EEMiddleware"]


def test_installed_a_request_is_verified_on_its_wire_bytes_then_decrypted_and_answered_encrypted(installed):
    app, seen = installed
    key = gateway.pod_key()
    public = {key.kid: key.spki[len(s.SPKI_PREFIX) :]}

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test") as http:
            document, content_key = s.seal_request(json.dumps(CHAT).encode(), public, ts=str(int(time.time())))
            ok = await http.post(s.PATH, content=document, headers=s.e2ee_headers())
            bad_document, bad_key = s.seal_request(json.dumps({**CHAT, "model": "boom"}).encode(), public, ts=str(int(time.time())))
            bad = await http.post(s.PATH, content=bad_document, headers=s.e2ee_headers())
            plain = await http.post(s.PATH, json=CHAT)
            stranger = gateway.PodKey.from_private(X25519PrivateKey.generate())
            miss_document, _ = s.seal_request(b"{}", {stranger.kid: stranger.spki[12:]}, ts=str(int(time.time())))
            miss = await http.post(s.PATH, content=miss_document, headers=s.e2ee_headers("ab" * 32))
            return document, s.open_http_response(ok, content_key), s.open_http_response(bad, bad_key), plain, miss

    document, ok, bad, plain, miss = run(scenario())
    assert GammaHotkeyMiddleware.wire[0] == document  # btauth/1 saw the encrypted bytes
    assert json.loads(seen[0]) == CHAT  # the route saw the chat
    assert ok.status == 200 and json.loads(ok.body) == {"ok": True}
    assert ok.sealed_headers == {"x-kubetee-proof-mode": "request-bound"}
    assert ok.kid == key.kid
    assert "x-kubetee-proof-mode" not in ok.clear_headers
    assert bad.http_status == 400 and b"BadRequestError" not in bad.body and b"no" in bad.body
    assert plain.status_code == 200 and plain.json() == {"ok": True} and plain.headers["x-kubetee-proof-mode"] == "request-bound"
    # The refusal passes the outer error text middleware with its code and its attestation intact.
    assert miss.status_code == 409 and miss.json()["error"]["code"] == gateway.CODE_KEY_UNKNOWN
    assert miss.json()["attestation"] == {
        "nonce": "ab" * 32,
        "evidence": {"quote": "q" * 150_000},
        "error": "none",
        "detail": {"message": "kept"},
    }
    assert miss.json()["error"]["message"] == gateway.REFUSALS[gateway.CODE_KEY_UNKNOWN][1]
    assert miss.headers["x-kubetee-e2ee-error"] == gateway.CODE_KEY_UNKNOWN


def test_the_start_check_fails_without_the_key_out_of_order_or_twice(installed, monkeypatch, tmp_path):
    from starlette.middleware import Middleware

    app, _ = installed
    gateway.assert_installed(app)
    order = list(app.user_middleware)
    by_name = {middleware.cls.__name__: middleware for middleware in order}
    btauth, errors, size, e2ee = (
        by_name[name] for name in ("GammaHotkeyMiddleware", "ErrorTextMiddleware", "RequestSizeMiddleware", "ClientE2EEMiddleware")
    )

    for outermost_first, reason in (
        ([e2ee, errors, size, btauth], "inside the error text middleware"),
        ([size, btauth, e2ee, errors], "inside the error text middleware"),
        ([errors, size, e2ee, btauth], "inside btauth/1"),
        ([size, e2ee, btauth, errors], "inside the error text middleware"),
        # Without the general size layer outside it, anyone could have 512 MB opened.
        ([errors, btauth, e2ee, size], "inside the request size middleware"),
        ([errors, btauth, e2ee], "inside the request size middleware"),
    ):
        app.user_middleware[:] = outermost_first
        with pytest.raises(RuntimeError, match=reason):
            gateway.assert_installed(app)
    for accepted in ([btauth, errors, size, e2ee], [errors, size, btauth, e2ee]):
        app.user_middleware[:] = accepted
        gateway.assert_installed(app)
    app.user_middleware[:] = [*order, Middleware(gateway.ClientE2EEMiddleware)]
    with pytest.raises(RuntimeError, match="not installed"):
        gateway.assert_installed(app)
    app.user_middleware[:] = order
    gateway.assert_installed(app)

    monkeypatch.setattr(gateway, "_POD_KEY", None)
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(tmp_path / "missing.key"))
    with pytest.raises(OSError):
        gateway.assert_installed(app)

    # The key the fixture made, on what is now a disk: the start stops.
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(tmp_path / "client-e2ee.key"))
    monkeypatch.setattr(gateway, "MOUNTINFO", _mountinfo(tmp_path, ("/", "ext4")))
    with pytest.raises(RuntimeError, match="must be on a memory file system"):
        gateway.assert_installed(app)

    bare = FastAPI()
    with pytest.raises(RuntimeError, match="not installed"):
        gateway.assert_installed(bare)


def test_it_cannot_be_installed_on_an_application_that_has_started(monkeypatch):
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    app = FastAPI()
    app.middleware_stack = app.build_middleware_stack()
    with pytest.raises(RuntimeError, match="after the application has started"):
        gateway.install(app)


def test_install_on_import_installs_right_after_the_module_is_imported(monkeypatch, tmp_path):
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    package = tmp_path / "e2ee_probe_proxy.py"
    package.write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = list(sys.meta_path)
    try:
        gateway.install_on_import("e2ee_probe_proxy")
        gateway.install_on_import("e2ee_probe_proxy")
        assert len(sys.meta_path) == len(before) + 1
        import e2ee_probe_proxy

        assert sys.meta_path == before
        assert [m.cls for m in e2ee_probe_proxy.app.user_middleware] == [gateway.ClientE2EEMiddleware]
        gateway.install_on_import("e2ee_probe_proxy")  # already imported: installed at once, and only once
        assert len(e2ee_probe_proxy.app.user_middleware) == 1
    finally:
        sys.meta_path[:] = before
        sys.modules.pop("e2ee_probe_proxy", None)


# --- the attestation the gateway serves ---------------------------------------------------------------------------------


@pytest.fixture
def attestation(monkeypatch, tmp_path):
    """The real ``get_attestation_payload`` with the hardware call replaced, and a pod key in place."""
    import kubetee_attestation as ka
    import kubetee_ear

    async def evidence(runtime_data: str) -> dict[str, str]:
        return {"fake": "raw"}

    monkeypatch.setattr(ka, "TEE_TYPE", "tdx")
    monkeypatch.setattr(ka, "_pod_name", lambda: "pod-test")
    monkeypatch.setattr(ka, "_aa_get_evidence", evidence)
    monkeypatch.setattr(ka, "_hardware_evidence", lambda raw, report_data: {"quote": "QUOTE"})
    monkeypatch.setattr(ka, "_read_tls_cert_pem", lambda: ka.kubetee_ephemeral.boot_key(ka._TLS_DOMAIN).cert_pem)
    monkeypatch.setattr(kubetee_ear, "load_initdata_text", lambda: None)
    monkeypatch.setattr(kubetee_ear, "load_cached_ear", lambda: None)
    monkeypatch.setenv(gateway.KEY_FILE_ENV, str(tmp_path / "client-e2ee.key"))
    monkeypatch.setattr(gateway, "_POD_KEY", None)
    monkeypatch.delenv(gateway.MODE_ENV, raising=False)
    return ka


def test_the_default_attestation_is_the_same_with_the_feature_off_on_and_asked_while_off(attestation, monkeypatch):
    ka = attestation
    nonce = "ab" * 32

    def envelope(**arguments: bool) -> dict[str, Any]:
        payload = json.loads(json.dumps(run(ka.get_attestation_payload(nonce, **arguments))))
        # The one member that differs between two calls: an ECDSA signature over the same report data.
        assert payload["key_possession"].pop("signature_b64")
        return payload

    off = envelope()
    asked_while_off = envelope(e2ee=True)
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    gateway.main()
    on = envelope()
    assert off == asked_while_off == on
    assert off["keyset"]["e2ee_keys"] == [] and off["evidence"]["quote_report_data"]


def test_asked_for_the_attestation_lists_the_pod_key_under_the_keyset_digest(attestation, monkeypatch):
    ka = attestation
    monkeypatch.setenv(gateway.MODE_ENV, "on")
    gateway.main()
    nonce = "cd" * 32
    plain = run(ka.get_attestation_payload(nonce))
    asked = run(ka.get_attestation_payload(nonce, e2ee=True))
    key = gateway.pod_key()
    assert asked["keyset"]["e2ee_keys"] == (key.keyset_entry(ka._TLS_DOMAIN),)
    assert {name: value for name, value in asked["keyset"].items() if name != "e2ee_keys"} == {
        name: value for name, value in plain["keyset"].items() if name != "e2ee_keys"
    }
    digest = s.kubetee_binding.keyset_digest(asked["keyset"])
    assert asked["bindings"]["keyset_digest"] == digest != plain["bindings"]["keyset_digest"]
    statement = json.loads(asked["bindings"]["report_data_statement"])
    assert statement["keyset_digest"] == digest and statement["context"].endswith("/" + digest) and statement["nonce"] == nonce
    assert asked["evidence"]["quote_report_data"] != plain["evidence"]["quote_report_data"]
    # The client's own check, apart from the signature of the hardware that this test does not have.
    envelope = json.loads(json.dumps(asked))
    root = s.TestRoot()
    import base64

    envelope["evidence"]["test_root_signature"] = base64.b64encode(
        root.sign(base64.b64decode(envelope["evidence"]["quote_report_data"]))
    ).decode()
    kid, public = s.verify_envelope(envelope, nonce, root.public, ka._TLS_DOMAIN)
    assert kid == key.kid and public == key.spki[12:]
    with pytest.raises(s.ClientRefusal, match="another gateway name"):
        s.verify_envelope(envelope, nonce, root.public, "other-" + ka._TLS_DOMAIN)


def test_the_attestation_route_reads_e2ee_from_the_query_without_declaring_it(attestation, monkeypatch):
    ka = attestation
    import litellm.proxy.proxy_server as proxy_server

    calls: list[tuple[str, bool]] = []

    async def payload(nonce: str, *, e2ee: bool = False):
        calls.append((nonce, e2ee))
        return {"nonce": nonce, "e2ee": e2ee}

    monkeypatch.setattr(ka, "get_attestation_payload", payload)
    ka._mount_attestation_route()
    route = next(route for route in proxy_server.app.routes if getattr(route, "path", None) == "/v1/attestation")
    assert [parameter.name for parameter in route.dependant.query_params] == ["nonce"]

    probe = FastAPI()
    probe.add_api_route("/v1/attestation", route.endpoint, methods=["GET"])

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=probe), base_url="http://gateway.test") as http:
            nonce = "ef" * 32
            return [
                (await http.get("/v1/attestation", params=params)).json()
                for params in ({"nonce": nonce}, {"nonce": nonce, "e2ee": "1"}, {"nonce": nonce, "e2ee": "0"}, {"nonce": nonce, "e2ee": "true"})
            ]

    assert [answer["e2ee"] for answer in run(scenario())] == [False, True, False, False]
