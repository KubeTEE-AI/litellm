# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""An oversized request is refused with a 413 before its body is read or parsed (kubetee_request_size).

The first part drives the middleware with ASGI messages; ``MB`` is set to one
byte there, so a "50 MB" body is 50 bytes. The second part runs the real proxy
app with every overlay hook, under uvicorn on a loopback port.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from starlette.middleware import Middleware

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text  # noqa: E402
import kubetee_request_size as rs  # noqa: E402

CHAT = "/v1/chat/completions"
MULTIPART = (b"content-type", b"multipart/form-data; boundary=x")
JSON = (b"content-type", b"application/json")


@pytest.fixture
def bytes_for_mb(monkeypatch):
    monkeypatch.setattr(rs, "MB", 1)


def _scope(path=CHAT, headers=(), method="POST", **extra):
    return {"type": "http", "method": method, "path": path, "headers": list(headers), "query_string": b"", **extra}


def _length(value):
    return (b"content-length", value if isinstance(value, bytes) else str(value).encode())


def _body(*chunks):
    return [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]


class Reader:
    """An application that reads its whole body, then answers 200 with what it read."""

    def __init__(self):
        self.calls = 0
        self.received = []
        self.scope = None

    async def __call__(self, scope, receive, send):
        self.calls += 1
        self.scope = scope
        while True:
            message = await receive()
            self.received.append(message)
            if message["type"] != "http.request" or not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    @property
    def body(self):
        return b"".join(message.get("body", b"") for message in self.received)


def _run(app, scope, messages=()):
    """The messages sent, and the messages the server still held when the call ended."""
    left = list(messages)
    sent = []

    async def receive():
        if not left:
            raise AssertionError("the request was read past its end")
        return left.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(rs.RequestSizeMiddleware(app)(scope, receive, send))
    return sent, left


def _answer(sent):
    starts = [message for message in sent if message["type"] == "http.response.start"]
    assert len(starts) == 1, sent
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return starts[0]["status"], dict(starts[0]["headers"]), body


# --- the limits ----------------------------------------------------------------------


def test_the_limits():
    assert rs.MB == 1024 * 1024
    assert rs.MAX_REQUEST_MB == 50
    assert dict(rs.UPLOAD_MAX_MB) == {
        ("POST", "/v1/videos"): 64,
        ("POST", "/videos"): 64,
    }
    assert all(limit > rs.MAX_REQUEST_MB for limit in rs.UPLOAD_MAX_MB.values())


@pytest.mark.parametrize(
    ("method", "path", "headers", "limit"),
    [
        ("POST", CHAT, [JSON], 50),
        ("POST", "/v1/videos", [MULTIPART], 64),
        ("POST", "/videos", [(b"content-type", b"Multipart/Form-Data ; boundary=x")], 64),
        ("POST", "/v1/files", [MULTIPART], 50),
        ("POST", "/v1/images/edits", [MULTIPART], 50),
        ("POST", "/v1/audio/transcriptions", [MULTIPART], 50),
        # Only for a form, whose files are kept as they were sent: any other body is parsed whole.
        ("POST", "/v1/videos", [JSON], 50),
        ("POST", "/v1/videos", [], 50),
        ("POST", "/v1/videos", [(b"content-type", b"application/x-www-form-urlencoded")], 50),
        ("POST", "/v1/videos", [(b"content-type", b"application/json; multipart/form-data")], 50),
        ("POST", "/v1/videos", [MULTIPART, JSON], 50),
        ("POST", "/v1/videos", [JSON, MULTIPART], 50),
        ("PUT", "/v1/videos", [MULTIPART], 50),
        ("POST", "/v1/videos/", [MULTIPART], 50),
        ("POST", "/v1/videos/characters", [MULTIPART], 50),
        ("POST", "/openai/v1/videos", [MULTIPART], 50),
        ("GET", "/anything", [], 50),
    ],
)
def test_the_limit_of_a_request(method, path, headers, limit):
    assert rs.limit_mb(_scope(path, headers, method)) == limit


def test_the_limit_of_a_route_under_a_root_path():
    assert rs.limit_mb(_scope("/api/v1/videos", [MULTIPART], root_path="/api")) == 64


# --- a declared length ------------------------------------------------------------------


def test_a_declared_length_over_the_limit_is_refused_without_reading_the_body():
    app = Reader()
    messages = _body(b"never read")
    sent, left = _run(app, _scope(headers=[JSON, _length(50 * 1024 * 1024 + 1)]), messages)
    status, headers, body = _answer(sent)
    assert status == 413
    assert app.calls == 0
    assert left == messages
    assert headers[b"content-type"] == b"application/json"
    assert headers[b"content-length"] == str(len(body)).encode()


@pytest.mark.parametrize(
    ("headers", "refused"),
    [
        ([_length(50)], False),
        ([_length(51)], True),
        ([_length(b" 51 ")], True),
        ([_length(b"00000000000000000000000000051")], True),
        ([_length(b"00000000000000000000000000050")], False),
        ([_length(b"9" * 6000)], True),
        ([(b"Content-Length", b"51")], True),
        # Repeated, in one line or several: the largest one decides.
        ([_length(3), _length(3)], False),
        ([_length(3), _length(51)], True),
        ([_length(51), _length(3)], True),
        ([_length(b"3, 51")], True),
        ([_length(b"51,x")], True),
        # Not a length: the body is counted instead.
        ([], False),
        ([_length(b"")], False),
        ([_length(b"-51")], False),
        ([_length(b"+51")], False),
        ([_length(b"5_1")], False),
        ([_length(b"51.0")], False),
        ([_length(b"0x33")], False),
        ([_length("\u0665\u0661".encode())], False),
        ([_length(b"\xb2")], False),
        ([_length(b"many")], False),
    ],
)
def test_the_forms_of_a_declared_length(bytes_for_mb, headers, refused):
    app = Reader()
    sent, _ = _run(app, _scope(headers=headers), _body(b"abc"))
    assert _answer(sent)[0] == (413 if refused else 200)
    assert app.calls == (0 if refused else 1)


# --- a counted body ----------------------------------------------------------------------


@pytest.mark.parametrize("headers", [[], [_length(3)], [_length(b"-1")], [_length(b"x")], [_length(1), _length(2)]])
def test_a_body_is_counted_whatever_length_it_declares(bytes_for_mb, headers):
    app = Reader()
    messages = _body(b"a" * 30, b"b" * 20, b"c", b"d" * 40, b"e")
    sent, left = _run(app, _scope(headers=headers), messages)
    assert _answer(sent)[0] == 413
    assert app.body == b"a" * 30 + b"b" * 20  # what is over the limit never reaches the application
    assert left == messages[3:]  # and nothing after it is read


def test_a_body_of_exactly_the_limit_passes(bytes_for_mb):
    app = Reader()
    sent, _ = _run(app, _scope(), _body(b"a" * 30, b"", b"b" * 20, b""))
    assert _answer(sent)[0] == 200
    assert app.body == b"a" * 30 + b"b" * 20


def test_one_piece_larger_than_the_limit_never_reaches_the_application(bytes_for_mb):
    app = Reader()
    sent, _ = _run(app, _scope(), _body(b"a" * 51))
    assert _answer(sent)[0] == 413
    assert app.received == []


def test_an_upload_is_counted_against_its_own_limit(bytes_for_mb):
    app = Reader()
    assert _answer(_run(app, _scope("/v1/videos", [MULTIPART]), _body(b"a" * 64))[0])[0] == 200
    sent, _ = _run(Reader(), _scope("/v1/videos", [MULTIPART]), _body(b"a" * 64, b"b"))
    status, _, body = _answer(sent)
    assert status == 413 and "64 MB" in json.loads(body)["error"]["message"]


@pytest.mark.parametrize("answers", [400, 500])
def test_an_application_that_answers_the_refused_read_itself_is_replaced(bytes_for_mb, answers):
    """The form and JSON readers turn a failed read into their own answer; the client gets the 413."""
    seen = []

    async def app(scope, receive, send):
        for _ in range(3):
            try:
                await receive()
            except Exception as error:  # noqa: BLE001 - the case under test
                seen.append(error)
        await send({"type": "http.response.start", "status": answers, "headers": []})
        await send({"type": "http.response.body", "body": b"bad request", "more_body": False})

    messages = _body(b"a" * 51, b"b", b"c")
    sent, left = _run(app, _scope(), messages)
    status, _, body = _answer(sent)
    assert status == 413 and b"bad request" not in body
    assert left == messages[1:]  # reading again reads nothing more
    assert len(seen) == 3 and all(isinstance(error, HTTPException) and error.status_code == 413 for error in seen)


def test_an_answer_that_has_begun_is_not_followed_by_a_second_one(bytes_for_mb):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    sent = []

    async def main():
        async def receive():
            return _body(b"a" * 51)[0]

        async def send(message):
            sent.append(message)

        await rs.RequestSizeMiddleware(app)(_scope(), receive, send)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(main())  # the server ends the connection
    assert refused.value.status_code == 413
    assert [message["type"] for message in sent] == ["http.response.start"]


# --- the answer ----------------------------------------------------------------------------


def _refused(path, headers=(), **extra):
    sent, _ = _run(Reader(), _scope(path, [*headers, _length(10**12)], **extra))
    status, _, body = _answer(sent)
    assert status == 413
    return json.loads(body)


@pytest.mark.parametrize("path", [CHAT, "/v1/responses", "/v1/embeddings", "/key/generate", "/nothing/here"])
def test_the_answer_has_the_openai_shape(path):
    assert _refused(path) == {
        "error": {
            "message": "Request body is too large. The limit for this request is 50 MB.",
            "type": "invalid_request_error",
            "param": None,
            "code": "request_too_large",
        }
    }


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens", "/anthropic/v1/messages"])
def test_the_answer_has_the_anthropic_shape_on_its_routes(path):
    assert _refused(path) == {
        "type": "error",
        "error": {
            "type": "request_too_large",
            "message": "Request body is too large. The limit for this request is 50 MB.",
        },
    }


@pytest.mark.parametrize("path", [CHAT, "/v1/messages", "/v1/files", "/mcp", "/key/generate"])
def test_the_error_text_middleware_keeps_the_answer(path):
    """It sits outside: the message, type and code pass as they are, with the request id it adds on client routes."""
    sent = []

    async def send(message):
        sent.append(message)

    app = kubetee_error_text.ErrorTextMiddleware(rs.RequestSizeMiddleware(Reader()))
    asyncio.run(app(_scope(path, [_length(10**12)]), None, send))
    status, headers, body = _answer(sent)
    error = json.loads(body)["error"]
    request_id = error.pop("request_id", None)
    assert status == 413
    assert error == _refused(path)["error"]
    assert request_id == (headers[b"x-litellm-call-id"].decode() if path != "/key/generate" else None)


@pytest.mark.parametrize("path", [CHAT, "/v1/messages"])
def test_nothing_of_the_request_is_logged_or_answered(bytes_for_mb, caplog, path):
    caplog.set_level(logging.DEBUG)
    marker = b"private-text-of-the-request"
    sent, _ = _run(Reader(), _scope(path, [(b"x-secret", marker)]), _body(marker, marker))
    assert _answer(sent)[0] == 413
    assert marker.decode() not in repr(sent)
    assert marker.decode() not in caplog.text


# --- everything else is untouched -------------------------------------------------------------


def test_a_normal_request_is_passed_as_it_is(bytes_for_mb):
    scope = _scope(headers=[JSON, _length(6)])
    messages = [*_body(b"abc", b"def"), {"type": "http.disconnect"}]
    given = list(messages)
    answers = [
        {"type": "http.response.start", "status": 200, "headers": [(b"a", b"b")]},
        {"type": "http.response.body", "body": b"one", "more_body": True},
        {"type": "http.response.body", "body": b"two", "more_body": False},
    ]
    seen = []

    async def app(got_scope, receive, send):
        assert got_scope is scope
        for _ in range(3):
            seen.append(await receive())
        for answer in answers:
            await send(answer)

    sent, _ = _run(app, scope, messages)
    assert all(a is b for a, b in zip(seen, given, strict=True))
    assert all(a is b for a, b in zip(sent, answers, strict=True))


@pytest.mark.parametrize("kind", ["websocket", "lifespan"])
def test_other_connections_are_passed_with_the_servers_own_callables(kind):
    calls = []

    async def app(*args):
        calls.append(args)

    scope = {"type": kind, "path": "/v1/responses", "headers": [_length(10**12)]}
    receive, send = object(), object()
    asyncio.run(rs.RequestSizeMiddleware(app)(scope, receive, send))
    assert len(calls) == 1
    assert calls[0][0] is scope and calls[0][1] is receive and calls[0][2] is send


@pytest.mark.parametrize("error", [ValueError("x"), HTTPException(413, "not ours"), asyncio.CancelledError()])
def test_an_error_of_the_application_passes_as_it_is(error):
    async def app(scope, receive, send):
        raise error

    with pytest.raises(type(error)) as raised:
        _run(app, _scope())
    if not isinstance(error, asyncio.CancelledError):
        assert raised.value is error


# --- the place in the stack ---------------------------------------------------------------------


class RequestBodyDecompressionMiddleware:
    """LiteLLM's, as far as the start check reads it."""

    def __init__(self, app, max_decompressed_body_size_mb=50.0):
        self.app = app
        self.max_decompressed_body_size_mb = max_decompressed_body_size_mb


class Other:
    def __init__(self, app):
        self.app = app


def _app(**decompression):
    app = FastAPI()
    app.add_middleware(RequestBodyDecompressionMiddleware, **decompression)
    app.add_middleware(Other)
    return app


def _order(app):
    return [type(layer).__name__ for layer in rs.built_layers(app)]


_INSTALLS = {
    "size": rs.install,
    "text": kubetee_error_text.install,
    "front": lambda app: app.add_middleware(Other),
    "back": lambda app: app.user_middleware.append(Middleware(Other)),
}


@pytest.mark.parametrize(
    "order",
    [
        ("size", "text", "front", "back"),
        ("text", "size", "front", "back"),
        ("front", "text", "back", "size"),
        ("text", "front", "size", "back"),
        ("size", "front", "text", "front"),
    ],
)
def test_it_sits_right_inside_the_error_text_middleware_in_any_order_of_installation(order):
    """btauth/1 is added in front, client encryption at the back; the order is settled when the stack is built."""
    app = _app()
    for name in order:
        _INSTALLS[name](app)
    assert _order(app)[:3] == ["ServerErrorMiddleware", "ErrorTextMiddleware", "RequestSizeMiddleware"]
    assert _order(app).count("RequestSizeMiddleware") == 1
    rs.assert_installed(app)
    kubetee_error_text.assert_installed(app)


def test_install_is_idempotent_and_refused_after_the_start():
    app = _app()
    rs.install(app)
    rs.install(app)
    rs.assert_installed(app)
    assert _order(app).count("RequestSizeMiddleware") == 1
    started = _app()
    started.middleware_stack = object()
    with pytest.raises(RuntimeError, match="after the application has started"):
        rs.install(started)


def test_the_start_check_refuses_an_application_without_it():
    with pytest.raises(RuntimeError, match="not installed"):
        rs.assert_installed(_app())


def test_the_start_check_refuses_a_layer_outside_it():
    app = _app()
    rs.install(app)
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: Other(build())
    with pytest.raises(RuntimeError, match="Other"):
        rs.assert_installed(app)


def test_the_start_check_refuses_a_stack_in_which_it_is_further_in():
    app = _app()
    app.user_middleware.append(Middleware(rs.RequestSizeMiddleware))
    with pytest.raises(RuntimeError, match="Other"):
        rs.assert_installed(app)


def test_the_start_check_refuses_two_of_them():
    app = _app()
    rs.install(app)
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: rs.RequestSizeMiddleware(build())
    with pytest.raises(RuntimeError, match="not installed"):
        rs.assert_installed(app)


@pytest.mark.parametrize("limit", [50.5, 200.0, None])
def test_the_start_check_refuses_a_larger_decompressed_body(limit):
    """LiteLLM bounds an unpacked body; a body must not become larger than the limit by being sent compressed."""
    app = _app(max_decompressed_body_size_mb=limit)
    rs.install(app)
    with pytest.raises(RuntimeError, match="MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB"):
        rs.assert_installed(app)


def test_the_start_check_refuses_an_application_without_litellms_decompression():
    app = FastAPI()
    rs.install(app)
    with pytest.raises(RuntimeError, match="MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB"):
        rs.assert_installed(app)


# --- the real proxy under uvicorn --------------------------------------------------------------------

_PROBE = textwrap.dedent(
    r"""
    import gzip, json, os, socket, threading, time
    import litellm.proxy.proxy_server as proxy_server
    import uvicorn
    import kubetee_client_e2ee, kubetee_error_text, kubetee_gamma_hotkey_bindings, kubetee_request_size

    app = proxy_server.app
    kubetee_request_size.assert_installed(app)
    kubetee_error_text.assert_installed(app)
    kubetee_gamma_hotkey_bindings.assert_installed(app)
    report = {"layers": [type(layer).__name__ for layer in kubetee_request_size.built_layers(app)]}

    MASTER = "sk-unit-request-size"
    proxy_server.master_key = MASTER
    proxy_server.general_settings["master_key"] = MASTER

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]

    def exchange(path, headers, pieces=(), wait_first=False, method="POST"):
        "One raw HTTP/1.1 request: the status and body of the answer, and how many body bytes were sent."
        with socket.create_connection(("127.0.0.1", port), timeout=60) as sock:
            head = f"{method} {path} HTTP/1.1\r\nhost: gateway\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers)
            sock.sendall(head.encode() + b"\r\n")
            sent = 0
            if not wait_first:
                try:
                    for piece in pieces:
                        sock.sendall(piece)
                        sent += len(piece)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            reader = sock.makefile("rb")
            line = reader.readline().decode().strip()
            answer = {}
            while (raw := reader.readline().decode().strip()):
                name, _, value = raw.partition(":")
                answer[name.lower()] = value.strip()
            body = reader.read(int(answer.get("content-length", 0)))
            return {"status": line.split(" ", 1)[1][:3], "body": json.loads(body or b"null"), "sent": sent,
                    "request_id": answer.get("x-litellm-call-id")}

    MB = 1024 * 1024
    JSON = ("content-type", "application/json")
    KEY = ("authorization", "Bearer " + MASTER)
    HUGE = ("content-length", str(60 * MB))

    def chunked(total, first=b""):
        "``first``, then ``total`` bytes, in chunked transfer coding."
        for piece in (first, *(b" " * MB for _ in range(total // MB))):
            if piece:
                yield b"%x\r\n" % len(piece) + piece + b"\r\n"
        yield b"0\r\n\r\n"

    # Refused on the declared length, before a byte of the body is sent, with or without a key.
    report["declared"] = exchange("/v1/chat/completions", [JSON, HUGE], wait_first=True)
    report["declared_key"] = exchange("/v1/chat/completions", [JSON, HUGE, KEY], wait_first=True)
    report["messages"] = exchange("/v1/messages", [JSON, HUGE], wait_first=True)
    report["admin"] = exchange("/key/generate", [JSON, HUGE], wait_first=True)
    report["unknown_route"] = exchange("/no/such/route", [JSON, HUGE], wait_first=True)
    report["expect"] = exchange("/v1/chat/completions", [JSON, HUGE, ("expect", "100-continue")], wait_first=True)
    report["hotkey"] = exchange("/v1/chat/completions", [JSON, HUGE, ("x-bittensor-hotkey", "x")], wait_first=True)
    report["encrypted"] = exchange(
        "/v1/chat/completions", [("content-type", "application/kubetee-e2ee+json"), HUGE], wait_first=True)
    report["encrypted_17"] = exchange(
        "/v1/chat/completions", [("content-type", "application/kubetee-e2ee+json"), ("content-length", str(17 * MB))],
        wait_first=True)
    # A sender that does not wait for the answer still gets it.
    report["sent_whole"] = exchange("/v1/chat/completions", [JSON, HUGE], (b" " * MB for _ in range(60)))
    # Counted as it arrives.
    CHUNKED = ("transfer-encoding", "chunked")
    report["chunked"] = exchange("/v1/chat/completions", [JSON, CHUNKED], chunked(60 * MB))
    # Headers of the right form: btauth/1 reads the whole body before it checks the signature.
    import kubetee_gamma_hotkey_auth as auth
    values = {name.decode(): "1" for name in auth._BT_REQUIRED_HEADERS}
    values["x-bittensor-version"] = str(auth.bt.http_auth.VERSION)
    values["x-bittensor-nonce"] = "1"
    values["x-bittensor-signature"] = "0x00"
    values["x-bittensor-receiver"] = "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE"
    HOTKEY = list(values.items())
    report["hotkey_small"] = exchange("/v1/chat/completions", [JSON, ("content-length", "2"), *HOTKEY], [b"{}"])
    report["chunked_hotkey"] = exchange("/v1/chat/completions", [JSON, CHUNKED, *HOTKEY], chunked(60 * MB))
    FORM = ("content-type", "multipart/form-data; boundary=xyz")
    part = b'--xyz\r\ncontent-disposition: form-data; name="file"; filename="a.jsonl"\r\n\r\n'
    end = b"\r\n--xyz--\r\n"
    report["chunked_form"] = exchange("/v1/images/edits", [FORM, CHUNKED], chunked(60 * MB, part))
    # The larger limit of an upload: above the general limit the request goes on to LiteLLM.
    size = 60 * MB
    report["upload"] = exchange(
        "/v1/videos", [FORM, ("content-length", str(len(part) + size + len(end)))],
        [part, *(b"a" * MB for _ in range(60)), end])
    report["upload_json"] = exchange("/v1/videos", [JSON, HUGE], wait_first=True)
    report["upload_over"] = exchange("/v1/videos", [FORM, ("content-length", str(65 * MB))], wait_first=True)
    report["file"] = exchange("/v1/files", [FORM, HUGE], wait_first=True)
    # LiteLLM's own, smaller limit of a route.
    report["skill_upload"] = exchange(
        "/skill-hub/skills/upload", [FORM, ("content-length", str(12 * MB))], wait_first=True)
    # Sent compressed: small on the wire, larger than the limit unpacked. Under 200 times smaller,
    # so that it is the size that decides and not LiteLLM's limit on the ratio.
    packed = gzip.compress(os.urandom(400 * 1024) + b" " * (51 * MB))
    report["packed_bytes"] = len(packed)
    report["compressed"] = exchange(
        "/v1/chat/completions", [JSON, ("content-encoding", "gzip"), ("content-length", str(len(packed)))], [packed])
    twice = gzip.compress(packed)
    report["compressed_twice"] = exchange(
        "/v1/chat/completions",
        [JSON, KEY, ("content-encoding", "gzip, gzip"), ("content-length", str(len(twice)))], [twice])
    # Requests within the limit are answered by LiteLLM.
    small = json.dumps({"model": "m", "messages": []}).encode()
    report["small"] = exchange("/v1/chat/completions", [JSON, ("content-length", str(len(small)))], [small])
    report["models"] = exchange("/v1/models", [KEY], method="GET")

    # The connection stays usable for the next request after a body that was sent and refused.
    import httpx
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
        first = client.post("/v1/chat/completions", content=b" " * (51 * MB), headers={"content-type": "application/json"})
        second = client.get("/v1/models", headers={"authorization": "Bearer " + MASTER})
        report["client"] = [first.status_code, first.json(), second.status_code]

    server.should_exit = True
    print("REQSIZE " + json.dumps(report))
    """
)

_FACTORY_MODULE = textwrap.dedent(
    """
    import httpx

    async def _verify(method, target, headers, body):
        raise RuntimeError("not used")

    def build():
        return {
            "verify_identity": _verify,
            "key_for_hotkey": lambda hotkey: "sk-unused",
            "receiver_hotkey": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE",
            "netuid": 90,
            "reconciler_url": "https://reconciler.gamma.svc:8443",
            "reconciler_client": lambda: httpx.AsyncClient(),
            "public_base_url": "https://gateway.example",
        }
    """
)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    folder = tmp_path_factory.mktemp("request-size")
    (folder / "request_size_factory.py").write_text(_FACTORY_MODULE)
    env = {name: value for name, value in os.environ.items() if not name.startswith("KUBETEE_")}
    env["PYTHONPATH"] = os.pathsep.join([str(folder), str(OVERLAY), env.get("PYTHONPATH", "")])
    env["KUBETEE_GAMMA_AUTH_FACTORY"] = "request_size_factory:build"
    env["KUBETEE_CLIENT_E2EE"] = "on"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=folder, env=env, capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("REQSIZE "))
    return {**json.loads(line.removeprefix("REQSIZE ")), "output": result.stdout + result.stderr}


def _is_ours(answer, limit=50):
    assert answer["status"] == "413", answer
    assert answer["body"]["error"]["message"] == (
        f"Request body is too large. The limit for this request is {limit} MB."
    ), answer
    return True


def test_real_proxy_order(report):
    layers = report["layers"]
    assert layers[:3] == ["ServerErrorMiddleware", "ErrorTextMiddleware", "RequestSizeMiddleware"]
    inside = layers[3:]
    for name in (
        "GammaHotkeyMiddleware",
        "RequestSizeLimitMiddleware",
        "RequestBodyDecompressionMiddleware",
        "SkillDownloadGate",
        "ClientE2EEMiddleware",
    ):
        assert name in inside, layers


@pytest.mark.parametrize(
    "case",
    [
        "declared",
        "declared_key",
        "messages",
        "admin",
        "unknown_route",
        "expect",
        "hotkey",
        "encrypted",
        "upload_json",
        "file",
    ],
)
def test_real_proxy_refuses_a_declared_length_before_the_body_is_sent(report, case):
    assert _is_ours(report[case])
    assert report[case]["sent"] == 0


def test_real_proxy_error_shapes(report):
    chat, messages = report["declared"], report["messages"]
    assert chat["body"]["error"]["code"] == "request_too_large"
    assert chat["body"]["error"]["type"] == "invalid_request_error"
    assert chat["body"]["error"]["request_id"] == chat["request_id"]
    assert messages["body"]["type"] == "error"
    assert messages["body"]["error"]["type"] == "request_too_large"


@pytest.mark.parametrize("case", ["sent_whole", "chunked", "chunked_hotkey", "chunked_form"])
def test_real_proxy_refuses_a_body_that_was_sent(report, case):
    assert _is_ours(report[case])


def test_real_proxy_hotkey_request_of_that_form_is_read(report):
    """The case above is one whose body btauth/1 reads: a small one gets as far as the (failing) signature check."""
    assert report["hotkey_small"]["status"] == "503", report["hotkey_small"]


def test_real_proxy_uploads(report):
    # Over the general limit and within the upload's own: LiteLLM reads it and asks for a key.
    assert report["upload"]["status"] == "401", report["upload"]
    assert _is_ours(report["upload_over"], limit=64)


def test_real_proxy_keeps_the_smaller_limits(report):
    assert report["skill_upload"]["status"] == "413"
    assert "11 MB" in json.dumps(report["skill_upload"]["body"])
    assert report["encrypted_17"]["status"] == "413"
    assert report["encrypted_17"]["body"]["error"]["code"] == "kubetee_e2ee_too_large"


def test_real_proxy_compressed_bodies(report):
    """LiteLLM's own limit on an unpacked body, at its default, is this module's general limit."""
    assert report["packed_bytes"] < 1024 * 1024
    assert report["compressed"]["status"] == "413"
    assert "50 MB when decoded" in report["compressed"]["body"]["error"]["message"]
    # Two encodings are not unpacked at all: the body is read as it is and is not JSON.
    assert report["compressed_twice"]["status"] == "400", report["compressed_twice"]


def test_real_proxy_answers_normal_requests(report):
    assert report["small"]["status"] == "401", report["small"]
    assert report["models"]["status"] == "200", report["models"]


def test_real_proxy_client_gets_the_answer_and_keeps_its_connection(report):
    status, body, following = report["client"]
    assert status == 413 and body["error"]["code"] == "request_too_large"
    assert following == 200


def test_real_proxy_logs_no_failure_for_a_refused_request(report):
    assert "Exception in ASGI application" not in report["output"]
