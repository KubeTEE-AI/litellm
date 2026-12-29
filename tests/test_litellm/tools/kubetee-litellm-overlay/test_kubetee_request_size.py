# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A large request body needs a usable key, and room for it, before it is read (kubetee_request_size).

The first part drives the middleware with ASGI messages and small limits. The
second asks LiteLLM's own key lookup about every kind of key. The last one runs
the real proxy app with every overlay hook, under uvicorn on a loopback port.
"""

from __future__ import annotations

import asyncio
import gc
import gzip
import json
import logging
import os
import random
import subprocess
import sys
import textwrap
import weakref
from datetime import datetime, timedelta, timezone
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
JSON = (b"content-type", b"application/json")
GZIP = (b"content-encoding", b"gzip")
SIGNED = (b"x-signed", b"1")
MB = 1024 * 1024
GB = 1024 * MB

# Bytes, so that a body over a limit is a few bytes long.
SMALL = rs.Limits(free=10, request=1000, signed=100, step=20)
# A byte of memory for a byte of a body, whatever it holds.
NOTHING = rs.Parts(0, 0, 0)
FLAT = rs.Rates(1, 1, packed_byte=0, body=NOTHING, arguments=NOTHING, text=NOTHING, file=NOTHING)

MISSING = "Authentication Error, No api key passed in."


def _scope(path=CHAT, headers=(), method="POST", **extra):
    return {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": path,
        "headers": list(headers),
        "query_string": b"",
        **extra,
    }


def _length(value):
    return (b"content-length", value if isinstance(value, bytes) else str(value).encode())


def _key(name):
    return (b"x-key", name.encode())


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

    async def __call__(self, scope, receive, send):
        self.calls += 1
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


class Holding(Reader):
    """The same, but it answers when it is told to: until then the request goes on."""

    def __init__(self):
        super().__init__()
        self.reading = asyncio.Event()
        self.finish = asyncio.Event()

    async def __call__(self, scope, receive, send):
        async def answer(message):
            self.reading.set()
            await self.finish.wait()
            await send(message)

        await super().__call__(scope, receive, answer)


class Keys:
    """The key check: a request has the key its ``x-key`` header names, or none."""

    def __init__(self, refusal=None):
        self.refusal = refusal or rs.unauthorized(MISSING, reason="no_key")
        self.calls = 0

    async def __call__(self, scope):
        self.calls += 1
        await asyncio.sleep(0)
        return next((value.decode() for name, value in scope["headers"] if name == b"x-key"), self.refusal)


def _signed(scope):
    return SIGNED in scope["headers"]


def _guard(app, *, total=100_000, wait_s=0.0, signed_total=200, limits=SMALL, keys=None, times=rs.TIMES, rates=FLAT):
    return rs.RequestSizeMiddleware(
        app,
        keys=keys or Keys(),
        signed=_signed,
        budget=rs.MemoryBudget(total, wait_s=wait_s),
        signed_memory=rs.SignedMemory(signed_total),
        limits=limits,
        times=times,
        rates=rates,
    )


async def _call(guard, scope, messages=()):
    """The messages sent, and the messages the server still held when the call ended. None never arrives."""
    left = list(messages)
    sent = []

    async def receive():
        if left and left[0] is None:
            await asyncio.Event().wait()
        if not left:
            raise AssertionError("the request was read past its end")
        return left.pop(0)

    async def send(message):
        sent.append(message)

    await guard(scope, receive, send)
    return sent, left


def _run(app, scope, messages=(), **options):
    guard = _guard(app, **options)
    result = asyncio.run(_call(guard, scope, messages))
    assert guard.budget.held == guard.signed_memory.held == 0, "a request that has ended still holds memory"
    return result


def _answer(sent):
    starts = [message for message in sent if message["type"] == "http.response.start"]
    assert len(starts) == 1, sent
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return starts[0]["status"], dict(starts[0]["headers"]), body


def _status(sent):
    return _answer(sent)[0]


def _error(sent):
    return json.loads(_answer(sent)[2])["error"]


async def _settle():
    for _ in range(20):
        await asyncio.sleep(0)


# --- the limits ----------------------------------------------------------------------


def test_the_limits():
    assert rs.MB == MB
    assert rs.MAX_REQUEST_MB == 512
    assert rs.LIMITS == rs.Limits(free=1 * MB, request=512 * MB, signed=64 * MB, step=4 * MB)
    assert (rs.SIGNED_TOTAL_MB, rs.WAIT_S) == (256, 20.0)
    assert rs.TIMES == rs.Times(body=60.0, signed=12.0, signed_step=5.0)


def test_a_signed_body_has_the_time_its_signature_is_valid():
    """The signature is verified after the body was read: a body that takes longer is refused then."""
    http_auth = pytest.importorskip("bittensor").http_auth
    assert rs.TIMES.signed == http_auth.DEFAULT_MAX_AGE + http_auth.DEFAULT_ALLOWED_SKEW


# --- proof before the body ------------------------------------------------------------


def test_a_large_declared_body_without_a_key_is_refused_before_it_is_read():
    app, messages = Reader(), _body(b"never read")
    sent, left = _run(app, _scope(headers=[JSON, _length(100 * MB)]), messages, limits=rs.LIMITS, total=GB)
    status, headers, body = _answer(sent)
    assert (status, app.calls, left) == (401, 0, messages)
    assert headers[b"content-type"] == b"application/json"
    assert headers[b"content-length"] == str(len(body)).encode()
    assert headers[b"connection"] == b"close"
    assert json.loads(body) == {"error": {"message": MISSING, "type": "auth_error", "param": None, "code": "401"}}


def test_a_chunked_body_without_a_key_is_read_no_further_than_the_free_size():
    app, messages = Reader(), _body(b"a" * 6, b"b" * 4, b"c", b"d" * 40, b"e")
    sent, left = _run(app, _scope(), messages)
    assert _status(sent) == 401 and _error(sent)["message"] == MISSING
    assert app.body == b"a" * 6 + b"b" * 4  # the piece that passes the size never reaches the application
    assert left == messages[3:]  # and nothing after it is read
    assert _answer(sent)[1][b"connection"] == b"close"


@pytest.mark.parametrize(
    "headers",
    [[], [_length(3)], [_length(b"")], [_length(b"-1")], [_length(b"+99")], [_length(b"9_9")], [_length(b"99.0")]]
    + [[_length(b"0x63")], [_length("\u0669\u0669".encode())], [_length(b"\xb2")], [_length(b"many")]],
)
def test_a_body_is_counted_when_it_declares_no_usable_length(headers):
    assert _status(_run(Reader(), _scope(headers=headers), _body(b"a" * 5))[0]) == 200
    assert _status(_run(Reader(), _scope(headers=headers), _body(b"a" * 10, b"b"))[0]) == 401


@pytest.mark.parametrize(
    ("headers", "asks_for_a_key"),
    [
        ([_length(10)], False),
        ([_length(11)], True),
        ([_length(b" 11 ")], True),
        ([_length(b"00000000000000000000000000011")], True),
        ([_length(b"00000000000000000000000000010")], False),
        ([(b"Content-Length", b"11")], True),
        # Repeated, in one line or several: the largest one decides.
        ([_length(3), _length(3)], False),
        ([_length(3), _length(11)], True),
        ([_length(11), _length(3)], True),
        ([_length(b"3, 11")], True),
        ([_length(b"11,x")], True),
    ],
)
def test_the_forms_of_a_declared_length(headers, asks_for_a_key):
    app, keys = Reader(), Keys()
    sent, _ = _run(app, _scope(headers=headers), _body(b"abc"), keys=keys)
    assert (_status(sent), keys.calls, app.calls) == ((401, 1, 0) if asks_for_a_key else (200, 0, 1))


@pytest.mark.parametrize("value", [b"9" * 6000, b"1001"])
def test_a_length_that_no_key_allows_is_refused_without_a_key_check(value):
    app, keys = Reader(), Keys()
    sent, _ = _run(app, _scope(headers=[_length(value), _key("a")]), keys=keys)
    assert (_status(sent), keys.calls, app.calls) == (413, 0, 0)


@pytest.mark.parametrize(
    "value", [b"gzip", b"GZIP", b"zstd", b"br", b"x-unknown", b"identity, gzip", b"gzip,", b"\xa0gzip"]
)
def test_a_small_compressed_body_needs_a_key(value):
    encoding = (b"content-encoding", value)
    app, messages = Reader(), _body(b"abc")
    sent, left = _run(app, _scope(headers=[_length(3), encoding]), messages)
    assert (_status(sent), app.calls, left) == (401, 0, messages)
    assert _status(_run(Reader(), _scope(headers=[_length(3), encoding, _key("a")]), messages)[0]) == 200


@pytest.mark.parametrize("value", [b"identity", b"Identity", b"", b" identity , identity "])
def test_a_body_that_is_not_compressed_needs_no_key(value):
    keys = Keys()
    sent, _ = _run(Reader(), _scope(headers=[_length(3), (b"content-encoding", value)]), _body(b"abc"), keys=keys)
    assert (_status(sent), keys.calls) == (200, 0)


def test_every_line_of_the_encoding_counts():
    headers = [_length(3), (b"content-encoding", b"identity"), (b"Content-Encoding", b"gzip")]
    assert _status(_run(Reader(), _scope(headers=headers), _body(b"abc"))[0]) == 401


def test_a_small_request_is_passed_as_it_is_and_asks_for_no_key():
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

    keys = Keys()
    sent, _ = _run(app, scope, messages, keys=keys, total=0)
    assert all(a is b for a, b in zip(seen, given, strict=True))
    assert all(a is b for a, b in zip(sent, answers, strict=True))
    assert keys.calls == 0


@pytest.mark.parametrize("kind", ["websocket", "lifespan"])
def test_other_connections_are_passed_with_the_servers_own_callables(kind):
    calls = []

    async def app(*args):
        calls.append(args)

    scope = {"type": kind, "path": "/v1/responses", "headers": [_length(10**12), GZIP]}
    receive, send = object(), object()
    asyncio.run(_guard(app)(scope, receive, send))
    assert len(calls) == 1
    assert calls[0][0] is scope and calls[0][1] is receive and calls[0][2] is send


# --- with a key ------------------------------------------------------------------------


@pytest.mark.parametrize("path", [CHAT, "/v1/videos", "/v1/files", "/v1/messages", "/mcp", "/nothing/here"])
def test_a_key_opens_the_whole_limit_on_every_route(path):
    """512 MB, declared: nothing of that size is allocated here."""
    allowed, refused = _scope(path, [_key("a"), _length(512 * MB)]), _scope(path, [_key("a"), _length(512 * MB + 1)])
    assert _status(_run(Reader(), allowed, _body(b"x"), limits=rs.LIMITS, total=512 * MB)[0]) == 200
    sent, _ = _run(Reader(), refused, _body(b"x"), limits=rs.LIMITS, total=512 * MB)
    assert _status(sent) == 413 and "512 MB" in _error(sent)["message"]


def test_a_counted_body_may_be_exactly_the_limit():
    pieces = [b"a" * 400, b"", b"b" * 400, b"c" * 200]
    app = Reader()
    assert _status(_run(app, _scope(headers=[_key("a")]), _body(*pieces, b""))[0]) == 200
    assert app.body == b"".join(pieces)
    app, messages = Reader(), _body(*pieces, b"d", b"e")
    sent, left = _run(app, _scope(headers=[_key("a")]), messages)
    assert _status(sent) == 413
    assert app.body == b"".join(pieces) and left == messages[5:]


def test_one_key_check_serves_the_whole_request():
    keys = Keys()
    sent, _ = _run(Reader(), _scope(headers=[_key("a")]), _body(*[b"a" * 9] * 20), keys=keys)
    assert (_status(sent), keys.calls) == (200, 1)


def test_the_key_store_is_down():
    down, app, messages = Keys(rs.KEY_CHECK_UNAVAILABLE), Reader(), _body(b"never read")
    sent, left = _run(app, _scope(headers=[_length(11)]), messages, keys=down)
    status, headers, _ = _answer(sent)
    assert (status, app.calls, left) == (503, 0, messages)
    assert int(headers[b"retry-after"]) > 0
    assert _error(sent)["code"] == "key_check_unavailable"
    assert _status(_run(Reader(), _scope(headers=[_length(10)]), _body(b"abc"), keys=down)[0]) == 200


# --- signed requests --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "size", "status"),
    [
        ([SIGNED], 100, 200),
        ([SIGNED], 101, 413),
        ([SIGNED, _key("a")], 101, 200),  # a usable key is the better proof
        ([], 100, 401),
    ],
)
def test_the_size_of_a_signed_request(headers, size, status):
    app = Reader()
    assert _status(_run(app, _scope(headers=[*headers, _length(size)]), _body(b"x"))[0]) == status
    assert app.calls == (1 if status == 200 else 0)
    pieces = _body(*[b"a" * 10] * (size // 10), b"b" * (size % 10))
    assert _status(_run(Reader(), _scope(headers=headers), pieces)[0]) == status


def test_the_limit_of_a_signed_request_is_named():
    sent, _ = _run(Reader(), _scope(headers=[SIGNED, _length(65 * MB)]), limits=rs.LIMITS, signed_total=256 * MB)
    assert _status(sent) == 413 and "64 MB" in _error(sent)["message"]


def test_a_signature_does_not_help_when_the_key_store_is_down():
    sent, _ = _run(Reader(), _scope(headers=[SIGNED, _length(50)]), keys=Keys(rs.KEY_CHECK_UNAVAILABLE))
    assert _status(sent) == 503


class Upload:
    """A request whose body arrives piece by piece, when the test sends it."""

    def __init__(self, guard, headers):
        self.pieces = asyncio.Queue()
        self.sent = []
        self.task = asyncio.create_task(guard(_scope(headers=headers), self.pieces.get, self._send))

    async def _send(self, message):
        self.sent.append(message)

    async def piece(self, body, more=True):
        self.pieces.put_nowait({"type": "http.request", "body": body, "more_body": more})
        await _settle()

    async def status(self):
        await asyncio.wait_for(self.task, 5)
        return _status(self.sent)


async def test_signed_callers_never_hold_more_than_their_part_nor_delay_a_key():
    """Whatever address they give: it is not used."""
    # What is counted is memory: on a busy machine the collections alone can take longer than a signed body may.
    times = rs.Times(signed=600.0, signed_step=600.0)
    guard = _guard(Reader(), total=100, signed_total=200, wait_s=30, times=times)
    uploads = [
        Upload(guard, [SIGNED, _length(100), (b"x-forwarded-for", f"192.0.2.{number}".encode())])
        for number in range(30)
    ]
    for _ in range(3):
        for upload in uploads:
            await upload.piece(b"a" * 9)
            assert guard.signed_memory.held <= 200 and guard.budget.held == 0
    assert guard.signed_memory.held > 180
    keyed = Upload(guard, [_length(100), _key("a")])
    await _settle()
    assert guard.budget.held == 100  # the whole budget, and at once
    await keyed.piece(bytes(100), more=False)
    assert await keyed.status() == 200
    small = Upload(guard, [_length(10)])
    await small.piece(bytes(10), more=False)
    assert await small.status() == 200
    for upload in uploads:
        upload.task.cancel()
    await asyncio.gather(*(upload.task for upload in uploads), return_exceptions=True)
    assert guard.signed_memory.held == 0


async def test_signed_headers_alone_hold_nothing():
    guard = _guard(Reader(), signed_total=100)
    waiting = [Upload(guard, [SIGNED, _length(100)]) for _ in range(50)]
    await _settle()
    assert guard.signed_memory.held == 0
    upload = Upload(guard, [SIGNED, _length(100)])
    await upload.piece(bytes(100), more=False)
    assert await upload.status() == 200
    for other in waiting:
        other.task.cancel()
    await asyncio.gather(*(other.task for other in waiting), return_exceptions=True)


async def test_a_signed_request_holds_what_has_arrived():
    """The declared length is only what an unproven caller says."""
    app = Holding()
    guard = _guard(app)
    upload = Upload(guard, [SIGNED, _length(100)])
    held = [guard.signed_memory.held]
    for body in (b"a" * 15, b"", b"b" * 30):
        await upload.piece(body)
        held.append(guard.signed_memory.held)
    await upload.piece(b"c", more=False)
    assert (*held, guard.signed_memory.held) == (0, 15, 15, 45, 46)
    app.finish.set()
    assert await upload.status() == 200
    assert guard.signed_memory.held == 0


async def test_what_a_signed_request_gives_back_is_counted_once():
    memory = rs.SignedMemory(100)
    first, second = memory.share("a"), memory.share("a")
    assert await memory.grow(first, 60) and await memory.grow(second, 40)
    assert not await memory.grow(second, 41)
    memory.shrink(first, 50)
    assert (memory.held, first.size) == (90, 50)
    memory.release(first)
    memory.release(first)
    assert memory.held == second.size == 40


@pytest.mark.parametrize("declared", [_length(41), (b"content-length", b"unknown")])
async def test_all_signed_requests_together_have_a_total(declared):
    app = Holding()
    guard = _guard(app, signed_total=140, wait_s=30)
    first = Upload(guard, [SIGNED, _length(100)])
    await first.piece(bytes(100), more=False)
    messages = _body(bytes(41))
    sent, left = await asyncio.wait_for(_call(guard, _scope(headers=[SIGNED, declared]), messages), 5)
    status, headers, _ = _answer(sent)
    assert status == 503 and int(headers[b"retry-after"]) > 0  # at once, not after a wait
    assert _error(sent)["code"] == "gateway_busy" and "API key" in _error(sent)["message"]
    assert left == (messages if declared == _length(41) else [])  # one that cannot fit is not read at all
    second = Upload(guard, [SIGNED, _length(40)])
    await second.piece(bytes(40), more=False)
    app.finish.set()
    assert (await first.status(), await second.status()) == (200, 200)


# --- the time for a body -----------------------------------------------------------------

BRIEF = rs.Times(body=0.05, signed=0.05, signed_step=0.05)


@pytest.mark.parametrize("headers", [[_length(50), _key("a")], [_length(50), SIGNED], [_key("a")]])
async def test_a_body_that_does_not_arrive_in_time_is_given_up(headers):
    guard = _guard(Reader(), times=BRIEF)
    upload = Upload(guard, headers)
    await upload.piece(b"a" * 11)
    assert guard.budget.held + guard.signed_memory.held > 0
    assert await upload.status() == 408
    assert _error(upload.sent)["code"] == "request_timeout"
    assert _answer(upload.sent)[1][b"connection"] == b"close"
    assert guard.budget.held == guard.signed_memory.held == 0


async def test_what_goes_on_after_its_request_does_not_keep_the_body():
    """A tool call that was sent runs to its end after its caller has left, in a task with the request's context. The
    memory of the body has been given back by then, so the body must be gone too."""

    class Parsed:
        """Stands for what LiteLLM keeps of a parsed body in the scope."""

    finish = asyncio.Event()
    left = {}

    async def app(scope, receive, send):
        await Reader()(scope, receive, send)
        scope["parsed_body"] = Parsed()
        left["body"] = weakref.ref(scope["parsed_body"])
        left["task"] = asyncio.create_task(finish.wait())

    guard = _guard(app)
    sent, _ = await _call(guard, _scope(headers=[_length(60), _key("a")]), _body(bytes(60)))
    assert _status(sent) == 200 and guard.budget.held == 0
    gc.collect()
    assert not left["task"].done() and left["body"]() is None
    finish.set()
    await left["task"]


@pytest.mark.parametrize("caller", [_key("a"), SIGNED])
async def test_the_memory_of_a_body_stays_reserved_while_a_call_works_with_it(caller):
    """LiteLLM keeps the body of a model request in the tool calls it runs, and one that was sent goes on when the
    caller leaves. What it holds is not handed out again before it ends."""
    first, second = asyncio.Event(), asyncio.Event()
    tasks = []

    async def app(scope, receive, send):
        for finish in (first, second):
            tasks.append(asyncio.create_task(finish.wait()))
            rs.hold_until(tasks[-1])
        await Reader()(scope, receive, send)

    guard = _guard(app)
    sent, _ = await _call(guard, _scope(headers=[_length(60), caller]), _body(bytes(60)))
    assert _status(sent) == 200
    for finish, task in zip((first, second), tasks, strict=True):
        assert guard.budget.held + guard.signed_memory.held >= 60
        finish.set()
        await task
        await _settle()
    assert guard.budget.held == guard.signed_memory.held == 0


async def test_a_call_that_ends_before_its_request_changes_nothing():
    async def app(scope, receive, send):
        await Reader()(scope, receive, send)
        done = asyncio.create_task(asyncio.sleep(0))
        rs.hold_until(done)
        await done
        rs.hold_until(done)
        await _settle()
        assert guard.budget.held == 60

    guard = _guard(app)
    await _call(guard, _scope(headers=[_length(60), _key("a")]), _body(bytes(60)))
    assert guard.budget.held == 0


async def test_a_key_check_that_outlives_its_request_reserves_nothing():
    checked = asyncio.Event()
    reads = []

    async def keys(scope):
        await checked.wait()
        return "a"

    async def app(scope, receive, send):
        reads.append(asyncio.create_task(receive()))
        await _settle()

    guard = _guard(app, keys=keys)
    await _call(guard, _scope(), _body(bytes(60)))
    assert not reads[0].done()
    checked.set()
    await asyncio.wait(reads)
    assert guard.budget.held == 0 and not +guard.budget.holders


@pytest.mark.parametrize("call_ends", ["there is none", "before there is room", "after there is room"])
async def test_a_read_that_waits_longer_than_its_request_lasts_keeps_nothing(call_ends):
    finish = asyncio.Event()
    reads, calls = [], []

    async def app(scope, receive, send):
        if call_ends != "there is none":
            calls.append(asyncio.create_task(finish.wait()))
            rs.hold_until(calls[0])
        reads.append(asyncio.create_task(receive()))
        await _settle()

    guard = _guard(app, wait_s=5.0)
    other = guard.budget.share("b")
    assert await guard.budget.grow(other, guard.budget.total)
    await _call(guard, _scope(headers=[_key("a")]), _body(bytes(60)))
    assert not reads[0].done()
    if call_ends == "before there is room":
        finish.set()
        await _settle()
    guard.budget.release(other)
    await asyncio.wait(reads)
    if call_ends == "after there is room":
        assert guard.budget.held == 60
        finish.set()
        await _settle()
    assert guard.budget.held == 0 and not +guard.budget.holders


async def test_a_call_outside_of_a_large_request_holds_nothing():
    task = asyncio.create_task(asyncio.sleep(0))
    rs.hold_until(task)
    await task


async def _dripping(headers, times, *, piece, every, pieces=1000):
    """The status for a body that arrives in small pieces at a steady pace."""
    guard = _guard(Reader(), times=times)
    upload = Upload(guard, headers)
    for number in range(pieces):
        await upload.piece(b"a" * piece, more=number < pieces - 1)
        if upload.task.done():
            break
        await asyncio.sleep(every)
    status = await upload.status()
    assert guard.budget.held == guard.signed_memory.held == 0
    return status


async def test_the_time_for_a_body_is_not_renewed_by_every_piece():
    times = rs.Times(body=0.1, signed=60, signed_step=60)
    assert await _dripping([_length(900), _key("a")], times, piece=1, every=0.02) == 408


async def test_every_step_of_a_signed_body_has_a_time_of_its_own():
    """20 bytes are a step here. A body of a caller with a key has the time for the whole body only."""
    times = rs.Times(body=60, signed=60, signed_step=0.15)
    assert await _dripping([_length(100), SIGNED], times, piece=1, every=0.02) == 408
    assert await _dripping([_length(100), SIGNED], times, piece=10, every=0.03, pieces=10) == 200
    assert await _dripping([_length(100), _key("a")], times, piece=1, every=0.01, pieces=30) == 200


async def test_a_signed_body_has_a_shorter_time_in_all():
    times = rs.Times(body=60, signed=0.1, signed_step=60)
    assert await _dripping([_length(100), SIGNED], times, piece=1, every=0.02) == 408


async def test_only_the_wait_for_the_client_counts():
    """Not the wait for room, not the application's work between two reads, and nothing after the end of the body."""

    async def app(scope, receive, send):
        await receive()
        await asyncio.sleep(0.1)
        await receive()
        assert (await receive())["type"] == "http.disconnect"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    guard = _guard(app, total=100, wait_s=30, times=BRIEF)
    blocker = guard.budget.share("other")
    assert await guard.budget.grow(blocker, 100)
    messages = [*_body(b"a" * 11, b"b"), {"type": "http.disconnect"}]
    sent = []

    async def receive():
        if len(messages) == 1:
            await asyncio.sleep(0.1)  # listening for the client to go away
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(guard(_scope(headers=[_length(12), _key("a")]), receive, send))
    await asyncio.sleep(0.1)
    guard.budget.release(blocker)
    await asyncio.wait_for(task, 5)
    assert _status(sent) == 200


async def test_a_small_request_has_no_deadline_here():
    async def slow():
        await asyncio.sleep(0.05)
        return _body(b"abc")[0]

    sent = []

    async def send(message):
        sent.append(message)

    await _guard(Reader(), times=rs.Times(0.01, 0.01, 0.01))(_scope(headers=[_length(3)]), slow, send)
    assert _status(sent) == 200


class GammaHotkeyMiddleware:
    """btauth/1, as far as this module reads it."""

    receiver_hotkey = "5receiver"

    def __init__(self, app=None, shape=True):
        self.app = app
        self.shape = shape

    def _valid_bt_header_shape(self, headers):
        return self.shape


@pytest.mark.parametrize(
    ("layer", "receiver", "signed"),
    [
        (GammaHotkeyMiddleware(), b"5receiver", True),
        (GammaHotkeyMiddleware(), b"5another", False),
        (GammaHotkeyMiddleware(), None, False),
        (GammaHotkeyMiddleware(shape=False), b"5receiver", False),
        (None, b"5receiver", False),  # nothing on this application verifies a signature
    ],
)
def test_what_counts_as_signed(layer, receiver, signed):
    """The layer that verifies the signature says what a complete set of headers is; the receiver must be ours."""
    headers = [] if receiver is None else [(b"x-bittensor-receiver", receiver)]
    app = Other(Other(layer))
    assert rs.signed_by(app)(_scope(headers=headers)) is signed


# --- what a body holds -------------------------------------------------------------------

# A cost in which every kind of part has digits of its own.
DIGITS = rs.Rates(
    byte=0,
    plain_byte=0,
    body=rs.Parts(object=1, array=10**3, item=10**6),
    arguments=rs.Parts(10**9, 10**9, 10**9),
    text=rs.Parts(10**12, 10**12, 10**12),
    file=rs.Parts(10**9, 10**9, 10**9),
)


def _parts(content):
    """(objects, arrays, commas, marks in the arguments of a tool call, marks in another text that is JSON)"""
    return tuple(content.cost // 10**power % 1000 for power in (0, 3, 6, 9, 12))


def _counted(kind, *blocks, rates=DIGITS):
    content = kind(rates)
    for block in blocks:
        content.add(block)
    return content


@pytest.mark.parametrize(
    ("body", "parts"),
    [
        (b"", (0, 0, 0, 0, 0)),
        (b'{"a":[1,2,{}],"b":[]}', (2, 2, 3, 0, 0)),
        (b'{"a":"b, c: [d] {e}"}', (1, 0, 0, 0, 0)),  # inside a string they are text
        (rb'{"a":"say \"[,\" now","b":[]}', (1, 1, 1, 0, 0)),
        (rb'{"a":"c:\\","b":[1,2]}', (1, 1, 2, 0, 0)),  # the string ends after an escaped backslash
        (rb'{"a":"\\\",[","b":[]}', (1, 1, 1, 0, 0)),
        ('{"a":"\u00e9\u2014\U0001f600,","b":[]}'.encode(), (1, 1, 1, 0, 0)),
    ],
)
def test_the_parts_of_a_json_body_are_counted_outside_its_strings(body, parts):
    assert _parts(_counted(rs.JsonContent, body)) == parts


@pytest.mark.parametrize(
    ("body", "parts"),
    [
        (rb'{"arguments":"{\"a\":[1,2]}"}', (1, 0, 0, 3, 0)),
        (rb'{"arguments" : "{\"a\":\"[1,2] {\\\" ,\"}"}', (1, 0, 0, 1, 0)),  # a file in a tool call is a text
        (rb'{"arguments":"{\u0022a\u0022:\u005B1\u002c2]}"}', (1, 0, 0, 3, 0)),
        (rb'{"arguments":"{\"a\\u0022:[\":[[1]]}"}', (1, 0, 0, 3, 0)),
        (rb'{"content" : " \n\t[1,2]"}', (1, 0, 0, 0, 2)),
        (rb'{"content":"\u0020\u005b1,2]"}', (1, 0, 0, 0, 2)),
        (rb'["[1,2]","{}"]', (0, 1, 1, 0, 3)),
        (rb'{"content":"see [1,2]"}', (1, 0, 0, 0, 0)),
        (rb'{"content":"caf\u00e9 [1,2]"}', (1, 0, 0, 0, 0)),
        # Under any other name it may become a part of the request, and counts as one.
        (rb'{"metadata":"{\"a\":[1,2]}"}', (2, 1, 1, 0, 0)),
        (rb'{"met\u0061data":"[[1,2]]"}', (1, 2, 1, 0, 0)),
        (rb'{"content":"a","metadata":"\u005b\u005b]]"}', (1, 2, 1, 0, 0)),
        (rb'{"metadata":"a text, not JSON: [1]"}', (1, 0, 0, 0, 0)),
        (b'{"metadata":"' + b" " * 5000 + b'[1,2]"}', (1, 1, 1, 0, 0)),
    ],
)
def test_a_string_that_holds_json_counts(body, parts):
    assert _parts(_counted(rs.JsonContent, body)) == parts


def test_a_file_of_json_in_a_message_costs_no_more_than_any_other_text():
    row = '{\\"id\\": 12, \\"name\\": \\"%s\\", \\"tags\\": [\\"a\\", \\"b\\"], \\"score\\": 0.5}, '
    for name in ("some name", "caf\u00e9 \u2014 \U0001f600"):
        body = f'{{"messages":[{{"role":"user","content":"[{row % name * 2000}0]"}}]}}'.encode()
        assert _counted(rs.JsonContent, body, rates=rs.RATES).cost <= len(body) * rs.RATES.byte + 10_000


@pytest.mark.parametrize(
    "body",
    [
        rb'{"a\\":"say \"[,\" \\\\","content" : "[1,2,\"x\\\"y\"]", "b":{"metadata":"  {\"a\":[1,{}]}"},"c":["[1]","x[1]"]}',
        '{"content":"\u00e9[1,\U0001f600]","text":" {\u2014,}","metadata":"\\n[\u00e9,1]"}'.encode(),
    ],
)
def test_the_count_does_not_depend_on_how_the_body_is_cut(body):
    whole = _parts(_counted(rs.JsonContent, body))
    assert _parts(_counted(rs.JsonContent, *(body[at : at + 1] for at in range(len(body))))) == whole
    for cut in range(1, len(body)):
        assert _parts(_counted(rs.JsonContent, body[:cut], body[cut:])) == whole, body[:cut]


_NAMES = ("content", "arguments", "metadata", "x", 'quo"te', "back\\", "x[1,{")
_TEXTS = ("", "a", "x, y: [1] {2}", 'say "[1,2]"', "c:\\", '\\"', "\u00e9\u2014\U0001f600,", "\n\t,", "not [", "\\u005b")


def _random_json(rng, depth, tally, texts=True):
    """A random value, whose parts are added to ``tally``: (objects, arrays, commas)."""
    kind = rng.choice(("object", "array", "text", "text", "number") if depth else ("text", "number"))
    if kind == "number":
        return rng.choice((0, -1.5, None, True))
    if kind == "text":
        return rng.choice(_TEXTS)
    size = rng.randrange(4)
    if kind == "array":
        tally["body"][1] += 1
        tally["body"][2] += max(0, size - 1)
        return [_random_json(rng, depth - 1, tally, texts) for _ in range(size)]
    names = rng.sample(_NAMES, size)
    tally["body"][0] += 1
    tally["body"][2] += max(0, size - 1)
    return {name: _random_member(rng, depth, tally, name, texts) for name in names}


def _random_member(rng, depth, tally, name, texts):
    if not texts or rng.random() < 0.6:
        return _random_json(rng, depth - 1, tally, texts)
    own = {"body": [0, 0, 0]}
    held = {"y": _random_json(rng, 2, own, False)} if rng.random() < 0.5 else [_random_json(rng, 2, own, False)]
    own["body"][0 if isinstance(held, dict) else 1] += 1
    kind = {"content": "text", "arguments": "arguments"}.get(name, "body")
    for index, number in enumerate(own["body"]):
        tally[kind][index] += number
    return rng.choice(("", " ", "\n\t \r\n")) + json.dumps(held, ensure_ascii=rng.random() < 0.5)


def test_the_count_is_that_of_the_parsed_body():
    """Random bodies with JSON in their strings, written and cut in different ways."""
    rng = random.Random(4)
    for _ in range(400):
        tally = {"body": [1, 0, 1], "arguments": [0, 0, 0], "text": [0, 0, 0]}
        value = {"a": _random_json(rng, 4, tally), "b": _random_json(rng, 4, tally)}
        spaces = rng.choice(((",", ":"), (", ", " : "), (" ,\n", ":\t")))
        body = json.dumps(value, ensure_ascii=rng.random() < 0.5, separators=spaces).encode()
        cuts = sorted(rng.randrange(len(body) + 1) for _ in range(rng.randrange(6)))
        blocks = [body[start:end] for start, end in zip([0, *cuts], [*cuts, len(body)], strict=True)]
        assert _parts(_counted(rs.JsonContent, *blocks)) == (
            *tally["body"], sum(tally["arguments"]), sum(tally["text"])
        ), blocks  # fmt: skip


def test_a_body_in_utf_16_or_32_has_its_marks_counted_wherever_they_are():
    """LiteLLM reads these too. A quote cannot be told from half of another character there."""
    body = '{"a":"\u0122,\\"[","b":[1,2]}'
    for name in ("utf-16-le", "utf-16-be", "utf-16", "utf-32", "utf-32-be"):
        encoded = body.encode(name)
        for cut in range(0, len(encoded), 5):
            counted = _parts(_counted(rs.JsonContent, encoded[:cut], encoded[cut:]))
            assert all(least <= found <= 2 * least for least, found in zip((1, 2, 3), counted, strict=False)), counted


def test_json_before_a_zero_byte_counts():
    """A JSON reader stops at the zero byte, and has made objects of what is in front of it."""
    assert _parts(_counted(rs.JsonContent, b'[{},{},{"a":"' + b"\0" * 9)) == (3, 1, 2, 0, 0)


def test_a_file_that_is_no_json_costs_what_a_text_costs():
    file = random.Random(5).randbytes(4 * MB)
    counted = _counted(rs.JsonContent, *(file[at : at + 65536] for at in range(0, len(file), 65536)), rates=rs.RATES)
    assert counted.cost < len(file) * (rs.RATES.byte + 1)


@pytest.mark.parametrize(
    ("text", "plain"),
    [("hello", True), ("line\\nline \\\\u", True), ("\u00e9", False), ("\u2014", False), ("\\u2014", False)],
)
def test_only_a_text_of_plain_ascii_has_the_lower_rate(text, plain):
    """One other character, and Python keeps the whole text in two or four bytes for each."""
    body = f'{{"a":"{text}"}}'.encode()
    rates = rs.Rates(byte=22, plain_byte=10, body=rs.Parts(0, 0, 0))
    assert _counted(rs.JsonContent, body, rates=rates).cost == len(body) * (10 if plain else 22)


@pytest.mark.parametrize("name", [b"metadata", b"content", b"arguments"])
@pytest.mark.parametrize("gap", [0, 1, 60, 64, 65, 500])
@pytest.mark.parametrize("before_colon", [True, False])
def test_a_name_out_of_sight_is_not_taken_for_a_text(name, gap, before_colon):
    """White space may stand between a name, its colon and its string. Without the name the string may be ``metadata``."""
    space = b" " * gap
    body = b'{"x":1,"' + name + b'"' + (space + b":" if before_colon else b":" + space) + b'"[1,2]"}'
    body_marks = (1, 0, 1)
    for size in (len(body), 7, 1):
        counted = _parts(_counted(rs.JsonContent, *(body[at : at + size] for at in range(0, len(body), size))))
        as_body = counted == (1, 1, 2, 0, 0)
        as_named = counted == (*body_marks, *{b"arguments": (2, 0), b"content": (0, 2)}.get(name, (None, None)))
        assert as_body or (as_named and gap <= 64), (size, counted)
        if gap <= 1:
            assert as_named or name == b"metadata", (size, counted)


def test_a_string_in_a_list_is_a_text_when_the_list_is_in_sight():
    assert _parts(_counted(rs.JsonContent, b'{"x":["a", "[1,2]"]}')) == (1, 1, 1, 0, 2)
    assert _parts(_counted(rs.JsonContent, b'{"x":["a",' + b" " * 100 + b'"[1,2]"]}')) == (1, 2, 2, 0, 0)


FORM = "multipart/form-data; boundary=edge"


def _form(*parts, boundary=b"edge"):
    """``parts`` are (what the header says after ``form-data``, the content)."""
    return b"".join(
        b"--" + boundary + b"\r\nContent-Disposition: form-data" + about + b"\r\n\r\n" + content + b"\r\n"
        for about, content in parts
    ) + b"--" + boundary + b"--\r\n"  # fmt: skip


def _multipart(*blocks, content_type=FORM, rates=None):
    return _counted(lambda chosen: rs.MultipartContent(content_type, chosen), *blocks, rates=rates or DIGITS)


@pytest.mark.parametrize(
    ("about", "content", "parts"),
    [
        (b'; name="metadata"', b'{"a":[1,2]}', (1, 1, 1, 0, 0)),
        (b'; name="pages"', b"[1,2,3]", (0, 1, 2, 0, 0)),  # some routes read every field as JSON
        (b'; name="metadata"', b'{"a":"[1,2]"}', (1, 1, 1, 0, 0)),
        (b'; name="prompt"', b"a cat", (0, 0, 0, 0, 0)),
        (b'; name="file"; filename="a.jsonl"', b'{"a":[1,2]}\n{}', (0, 0, 0, 4, 0)),  # read record by record
        (b'; name="request"; filename="a.json"', b'{"a":[1,2]}', (1, 1, 1, 0, 0)),  # the body of its route
        (b'; name=request; filename="a.json"', b'{"a":[1,2]}', (1, 1, 1, 0, 0)),
        (b'; filename="a.json"; NAME="request"', b'{"a":[1,2]}', (1, 1, 1, 0, 0)),
        (b'; name="file"; name="request"; filename="a.json"', b'{"a":[1,2]}', (1, 1, 1, 0, 0)),  # the last one counts
        (b'; name="note"; x="; filename=a"', b"[1,2]", (0, 1, 1, 0, 0)),  # no file: the word is in another value
    ],
)
def test_the_json_in_a_form_with_files_is_counted_by_what_reads_it(about, content, parts):
    body = _form((b'; name="model"', b"m"), (about, content), (b'; name="image"; filename="a.png"', b"\x89PNG"))
    for size in (len(body), 11, 1):
        assert _parts(_multipart(*(body[at : at + size] for at in range(0, len(body), size)))) == parts, size


def test_a_header_of_a_part_that_is_sent_twice_counts_as_the_form_reader_takes_it():
    twice = b'; name="file"; filename="a"\r\ncontent-disposition: form-data; name="metadata"'
    assert _parts(_multipart(_form((twice, b"[1,2]")))) == (0, 1, 1, 0, 0)


@pytest.mark.parametrize("charset", ["utf-7", "utf-16-le", "cp037", "hex"])
def test_text_in_a_charset_that_hides_a_brace_costs_the_most_for_every_byte(charset):
    """A form says how its text fields are written, and in some charsets a brace is another byte than ``{``."""
    form = _form((b'; name="metadata"', b"+AFs-1+ACw-2+AF0-"), (b'; name="image"; filename="a.png"', b"pixels"))
    assert _parts(_multipart(form, content_type=f"{FORM}; charset={charset}"))[0] == 17


@pytest.mark.parametrize("charset", ["utf-8", "UTF8", "us-ascii", "latin-1", "iso-8859-1", "no-such-charset"])
def test_text_in_a_common_or_unknown_charset_is_counted_as_it_stands(charset):
    """Starlette reads one it does not know as Latin-1."""
    form = _form((b'; name="metadata"', b"[1,2]"))
    assert _parts(_multipart(form, content_type=f"{FORM}; charset={charset}")) == (0, 1, 1, 0, 0)


def test_the_name_of_the_json_part_is_read_in_the_charset_of_the_form():
    name = "request".encode("utf-16-le")
    form = _form((b'; name="' + name + b'"; filename="a"', b"[1,2]"))
    assert _parts(_multipart(form, content_type=f"{FORM}; charset=utf-16-le")) == (0, 1, 1, 0, 0)


async def _read_as_a_form(body, content_type):
    from starlette.datastructures import Headers
    from starlette.formparsers import MultiPartParser

    async def stream():
        for at in range(0, len(body), 13):
            yield body[at : at + 13]

    return (await MultiPartParser(Headers({"content-type": content_type}), stream()).parse()).multi_items()


def test_a_form_is_taken_apart_as_starlette_does_it():
    """Random parts, and random cuts. What Starlette gives the route as text is what counts as a body."""
    chance = random.Random(11)
    abouts = [b'; name="a"', b'; name="request"; filename="r"', b'; name="f"; filename="x.json"', b"; name=b;filename=",
              b'; name="c"; file="x"', b'; name="d\\"; filename=\\""', b'; name="e"; filename*=utf-8\'\'x', b';name="g" ; filename ="x"']  # fmt: skip
    contents = [b"", b"[1,2]", b'{"a":[{},{}]}', b"\r\n--edg", b"[\r\n,\r\n--edge]", b'["--edge",[]]', b"\r\r\r[]"]
    for _ in range(300):
        form = _form(*((chance.choice(abouts), chance.choice(contents)) for _ in range(chance.randrange(1, 5))))
        cuts = sorted(chance.randrange(len(form)) for _ in range(chance.randrange(6)))
        blocks = [form[start:end] for start, end in zip([0, *cuts], [*cuts, len(form)], strict=True)]
        body, file = [0, 0, 0], 0
        for name, value in asyncio.run(_read_as_a_form(form, FORM)):
            content = value.encode() if isinstance(value, str) else value.file.read()
            marks = _parts(_counted(rs.JsonContent, content))
            if isinstance(value, str) or name == "request":
                body = [total + part for total, part in zip(body, marks[:3], strict=True)]
            else:
                file += sum(marks[:3])
        assert _parts(_multipart(*blocks)) == (*body, file, 0), form


def test_a_form_that_cannot_be_read_counts_as_a_json_body():
    """Starlette stops at the same byte, with the same parser, and the route gets no form. A reader that does not look
    at the type may still read the body as JSON."""
    good = _form((b'; name="metadata"', b"[1,2]"))
    assert _parts(_multipart(b"no form [,,,", b"[,"))[:3] == (0, 2, 4)
    assert _parts(_multipart(good + b"--edge", b"[[["))[:3] == (0, 1, 1)  # after its end nothing is read
    assert _parts(_multipart(good, content_type="multipart/form-data"))[:3] == (0, 1, 1)
    long_boundary = "multipart/form-data; boundary=" + "e" * 257  # one more than the parser takes
    assert _parts(_multipart(good, content_type=long_boundary))[:3] == (0, 1, 1)
    for body, content_type in ((b"no form [,,,", FORM), (good, "multipart/form-data"), (good, long_boundary)):
        with pytest.raises(Exception, match="(?i)boundary"):
            asyncio.run(_read_as_a_form(body, content_type))


@pytest.mark.parametrize(
    "first",
    [
        '{"a":"\u0122"}\n'.encode("utf-16-be"),  # one record in UTF-16, the next in UTF-8
        '{"a":"\u0122"}\n'.encode("utf-16-le"),
        b"\0\n",
        b'"\n',  # a quote that nothing closes
        b'{"a":"b\n',
        b'"\r',
        b'"\r\n',
        b'\\"\n"\n',
        b"",
    ],
)
def test_a_record_of_a_file_counts_whatever_the_ones_before_it_were(first):
    """A batch file is read line by line, each line in its own encoding and from the outside of a string."""
    dense = b"[" * 50 + b"{" * 50 + b"," * 50
    form = _form((b'; name="file"; filename="a.jsonl"', first + dense + b"\n" + dense))
    for size in (len(form), 64, 7, 1):
        counted = _parts(_multipart(*(form[at : at + size] for at in range(0, len(form), size))))
        assert 300 <= counted[3] <= 700 and counted[:3] == (0, 0, 0), (size, counted)


def test_the_records_of_a_file_count_what_a_reader_makes_of_them():
    """Each line in an encoding of its own, in random pieces, against the values of the parsed lines."""
    chance = random.Random(11)

    def value(depth):
        kind = chance.randrange(8 if depth else 4)
        if kind < 4:
            return ["x", "[ a, {b", 1, "\u0122"][kind]
        if kind == 4:
            return json.dumps(value(depth - 1), ensure_ascii=bool(chance.randrange(2)))
        if kind == 5:
            return {f"k{n}": value(depth - 1) for n in range(chance.randrange(4))}
        return [value(depth - 1) for _ in range(chance.randrange(4))]

    def marks(data, in_a_string=False):
        """The objects, arrays and further entries of a value, and of what its strings hold."""
        if isinstance(data, str) and not in_a_string and data[:1] in ("{", "["):
            try:
                return marks(json.loads(data), True)
            except ValueError:
                return 0
        if not isinstance(data, dict | list):
            return 0
        parts = list(data.values()) if isinstance(data, dict) else data
        return 1 + max(len(parts) - 1, 0) + sum(marks(part, in_a_string) for part in parts)

    for _ in range(300):
        rows = [{"arguments": value(4), "b": value(3)} for _ in range(chance.randrange(1, 6))]
        file = b"\n".join(
            json.dumps(row, ensure_ascii=bool(chance.randrange(2))).encode(chance.choice(["utf-8", "utf-8", "utf-16-be"]))
            for row in rows
        )
        form = _form((b'; name="file"; filename="a.jsonl"', file))
        size = chance.choice([1, 2, 5, 64, len(form)])
        counted = _parts(_multipart(*(form[at : at + size] for at in range(0, len(form), size))))
        assert counted[3] >= min(sum(map(marks, rows)), 999) or counted[4], (size, file)


def test_text_in_the_records_of_a_file_is_not_counted():
    record = b'{"a":"b, c: [d] {e} \\" [","b":[1,2]}\n'
    form = _form((b'; name="file"; filename="a.jsonl"', record * 20))
    for size in (len(form), 64, 7, 1):
        assert _parts(_multipart(*(form[at : at + size] for at in range(0, len(form), size))))[3] == 4 * 20, size


@pytest.mark.parametrize(
    ("record", "marks"),
    [
        (b'{"arguments":"[1,[2,3]]"}\n', 1 + 4),
        (b'{"arguments":"{\\"a\\":[1,2]}"}\n', 1 + 3),
        (b'{"content":" [1,2]","b":["{}","x, [y]"]}\n', 1 + 2 + 3 + 1),
        (rb'{"a":"\u005b\u007B\u002c"}' + b"\n", 1 + 3),
    ],
)
def test_a_string_that_holds_json_counts_in_the_records_of_a_file(record, marks):
    """LiteLLM turns a batch into the format of some providers, and reads the arguments of a tool call for it."""
    form = _form((b'; name="file"; filename="a.jsonl"', record * 9))
    for size in (len(form), 64, 7, 1):
        assert _parts(_multipart(*(form[at : at + size] for at in range(0, len(form), size))))[3] == marks * 9, size


@pytest.mark.parametrize("first", [b'"\n', b"\0\n"])
def test_an_escaped_mark_counts_in_a_file_whose_strings_are_not_known(first):
    form = _form((b'; name="file"; filename="a.jsonl"', first + rb'"\u007b\u007B\u005b\u002c"' * 20))
    for size in (len(form), 64, 7, 1):
        marks = _parts(_multipart(*(form[at : at + size] for at in range(0, len(form), size))))[3]
        assert 80 <= marks <= 160, size  # the block that shows it may count twice


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-be"])
def test_an_escaped_mark_counts_in_a_body_of_wide_characters(encoding):
    body = (r'{"metadata":"' + r"\u007b\u007B\u005b\u002c" * 20 + '"}').encode(encoding)
    for size in (len(body), 64, 7, 1):
        counted = _parts(_counted(rs.JsonContent, *(body[at : at + size] for at in range(0, len(body), size))))
        assert counted[0] in (41, 42) and counted[1:3] == (20, 20), size


def _batch(question):
    line = json.dumps({"custom_id": "a1", "method": "POST", "url": CHAT, "body": {"model": "m", "messages": [
        {"role": "system", "content": "You answer in one short sentence, and you say so when you do not know."},
        {"role": "user", "content": question}]}})  # fmt: skip
    return (line + "\n").encode() * (3 * MB // len(line))


def test_a_file_of_short_records_costs_more_than_its_size():
    """For some providers LiteLLM holds the records of a whole file at a time, read and converted."""
    form = _form((b'; name="file"; filename="x"', _batch("Why?")))
    assert 25 * len(form) < _multipart(form, rates=rs.RATES).cost < 40 * len(form)


def test_an_ordinary_file_in_a_form_costs_what_its_size_does():
    chance = random.Random(3)
    question = "What is the capital of the country with the longest coast line, and why there? " * 3
    for file in (chance.randbytes(3 * MB), _batch(question), b"a,b,1,2\n" * (MB // 3)):
        form = _form((b'; name="purpose"', b"batch"), (b'; name="file"; filename="x"', file))
        counted = _multipart(*(form[at : at + 65536] for at in range(0, len(form), 65536)), rates=rs.RATES)
        assert counted.cost == counted.cost_at(len(form)) == len(form) * rs.RATES.byte


def test_the_json_part_has_the_name_litellm_gives_it():
    from litellm.proxy.decisions_endpoints.endpoints import FORM_JSON_PART

    assert rs._JSON_PART == FORM_JSON_PART


def test_json_under_a_form_label_that_starlette_does_not_take_is_counted():
    body = b"[" * 100
    headers = [(b"content-type", b"Multipart/Form-Data; boundary=edge"), _length(len(body)), _key("a")]
    app = Reader()
    sent, _ = asyncio.run(_call(_counting(app, total=900), _scope(headers=headers), _body(body)))
    assert _status(sent) == 413 and app.body == b""


@pytest.mark.parametrize("about", [b'; name="pages"', b'; name="request"; filename="r.json"'])
def test_a_form_with_more_json_than_there_is_memory_for_is_refused(about):
    form = _form((about, b"[" * 100))
    headers = [(b"content-type", FORM.encode()), _length(len(form)), _key("a")]
    app = Reader()
    sent, _ = asyncio.run(_call(_counting(app, total=900), _scope(headers=headers), _body(form)))
    assert _status(sent) == 413 and app.body == b""
    sent, _ = asyncio.run(_call(_counting(app, total=3000), _scope(headers=headers), _body(form)))
    assert _status(sent) == 200 and app.body == form


def test_a_form_counts_the_marks_of_the_json_in_its_fields():
    body = b"model=m&metadata=%5B%5b1,2%2c3%5D%5D&a=%7B%7d&b=[:"
    assert _parts(_counted(rs.FormContent, body)) == (6, 0, 0, 0, 0)
    assert _counted(rs.FormContent, body, rates=rs.RATES).cost > len(body) * rs.RATES.byte


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 64])
def test_the_marks_of_an_encoded_form_count_in_whatever_pieces_they_arrive(size):
    body = b"metadata=" + b"%7b%5B%2c{%7B[,a%%7" * 50
    pieces = [body[at : at + size] for at in range(0, len(body), size)]
    assert _parts(_counted(rs.FormContent, *pieces)) == (7 * 50, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("content_type", "kind"),
    [
        (b"application/json", rs.JsonContent),
        (b"text/plain", rs.JsonContent),  # LiteLLM reads every other type as JSON
        (None, rs.JsonContent),
        (b"application/x-www-form-urlencoded", rs.FormContent),
        (b"multipart/form-data; boundary=x", rs.MultipartContent),
        (b"application/x-protobuf", rs.JsonContent),  # LiteLLM reads JSON under this type too
        (b"Multipart/Form-Data", rs.MultipartContent),
        (b"multipart/mixed", rs.JsonContent),
        # Starlette makes no form of these, and LiteLLM then reads JSON.
        (b"Multipart/Form-Data; boundary=x", rs.JsonContent),
        (b"application/X-www-form-urlencoded; charset=utf-8", rs.JsonContent),
    ],
)
def test_what_a_body_is_read_as(content_type, kind):
    headers = [] if content_type is None else [(b"content-type", content_type)]
    assert type(rs.content_of(_scope(headers=headers))) is kind


# --- the memory budget -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limit", "workers", "expected"),
    [
        (64 * GB, 1, 58 * GB),
        (32 * GB, 1, 26 * GB),
        (32 * GB, 2, 13 * GB),
        (32 * GB, 3, 8874 * MB),
        (6 * GB, 1, 0),
        (GB, 1, 0),
        (None, 1, 22 * GB),
        (None, 4, 5632 * MB),
    ],
)
def test_the_size_of_the_budget(limit, workers, expected):
    """In whole MB, and never more than the memory allows."""
    assert rs.budget_bytes(limit, workers) == expected


@pytest.mark.parametrize(
    ("budget", "keyed", "signed", "limits"),
    [
        (58 * GB, 53760, 5632, (512, 64)),
        (26 * GB, 20992, 5632, (512, 64)),
        (15 * GB, 11264, 4096, (512, 64)),  # the signed requests have what one request with a key leaves
        (12873 * MB, 11264, 1609, (512, 64)),  # the smallest that has room for the whole limit
        (12872 * MB, 11263, 1609, (511, 64)),
        (6 * GB, 5376, 768, (244, 34)),
        (0, 22, 22, (1, 1)),  # as much as passes without asking
    ],
)
def test_the_budget_is_shared_out_within_its_size(budget, keyed, signed, limits):
    memory = rs.shared_out(budget)
    assert (memory.keyed, memory.signed) == (keyed * MB, signed * MB)
    assert memory.limits == rs.Limits(request=limits[0] * MB, signed=limits[1] * MB)
    assert memory.keyed + memory.signed <= max(budget, 44 * MB)


@pytest.mark.parametrize(("value", "expected"), [(None, 1), ("1", 1), ("4", 4), ("0", 1), ("-3", 1), ("many", 1)])
def test_the_number_of_workers(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("NUM_WORKERS", raising=False)
    else:
        monkeypatch.setenv("NUM_WORKERS", value)
    assert rs.worker_count() == expected


@pytest.mark.parametrize(
    ("own", "files", "expected"),
    [
        ("0::/\n", {"": "1073741824\n"}, GB),
        ("0::/pod/box\n", {"pod/box": "2147483648\n", "pod": "max\n"}, 2 * GB),
        ("0::/pod/box\n", {"pod/box": "max\n", "pod": "1073741824\n"}, GB),
        ("0::/pod/box\n", {"pod/box": "3221225472\n", "pod": "1073741824\n"}, GB),
        ("0::/elsewhere\n", {"": "1073741824\n"}, GB),
        ("0::/../..\n", {"": "1073741824\n"}, GB),
        ("0::/\n", {"": "max\n"}, None),
        ("0::/\n", {"": "soon\n"}, None),
        ("0::/\n", {}, None),
        ("4:memory:/pod\n", {"pod": "1073741824\n"}, None),
        (None, {"": "1073741824\n"}, GB),
    ],
)
def test_the_memory_limit_of_the_container(tmp_path, own, files, expected):
    root, cgroup = tmp_path / "cgroup", tmp_path / "own"
    if own is not None:
        cgroup.write_text(own)
    for folder, text in files.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "memory.max").write_text(text)
    assert rs.memory_limit(root, cgroup) == expected


class Crowd:
    """Requests with a declared length on one middleware, each going on until it is told to end."""

    def __init__(self, **options):
        self.guard = _guard(self._app, **options)
        self.running = []
        self.finish = {}
        self.tasks = {}

    async def _app(self, scope, receive, send):
        name = scope["name"]
        self.running.append(name)
        await receive()
        await self.finish[name].wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def start(self, name, size, key=None):
        self.finish[name] = asyncio.Event()
        scope = _scope(headers=[_length(size), _key(key or name)], name=name)
        self.tasks[name] = asyncio.create_task(_call(self.guard, scope, _body(bytes(size))))
        await _settle()

    async def end(self, name):
        self.finish[name].set()
        status = _status((await asyncio.wait_for(self.tasks[name], 5))[0])
        await _settle()
        return status


async def test_a_request_waits_for_room_and_is_then_answered():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a", 50)
    await crowd.start("b", 50)
    await crowd.start("c", 40)
    assert crowd.running == ["a", "b"] and crowd.guard.budget.held == 100
    assert await crowd.end("a") == 200
    assert crowd.running == ["a", "b", "c"] and crowd.guard.budget.held == 90
    assert [await crowd.end(name) for name in "bc"] == [200, 200]
    assert crowd.guard.budget.held == 0


async def test_a_request_that_waited_too_long_gets_a_503_and_its_body_is_not_read():
    crowd = Crowd(total=100, wait_s=0.05)
    await crowd.start("a", 50)
    await crowd.start("b", 50)
    messages = _body(b"never read")
    began = asyncio.get_running_loop().time()
    sent, left = await _call(crowd.guard, _scope(headers=[_length(11), _key("c")]), messages)
    waited = asyncio.get_running_loop().time() - began
    status, headers, _ = _answer(sent)
    assert status == 503 and 0.04 < waited < 5
    assert int(headers[b"retry-after"]) > 0 and headers[b"connection"] == b"close"
    assert _error(sent)["code"] == "gateway_busy"
    assert left == messages and crowd.guard.budget.held == 100
    assert [await crowd.end(name) for name in "ab"] == [200, 200]


async def test_requests_are_served_in_the_order_they_came_in():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("first", 50)
    await crowd.start("second", 25)
    await crowd.start("big", 50)
    for name in ("small-1", "small-2"):
        await crowd.start(name, 11)
    # The small ones would fit now, and would keep the big one out for as long as others like them come.
    assert crowd.running == ["first", "second"] and crowd.guard.budget.held == 75
    await crowd.end("second")
    assert crowd.running == ["first", "second", "big"]
    await crowd.end("first")
    assert crowd.running == ["first", "second", "big", "small-1", "small-2"]


async def test_the_ones_behind_go_on_when_the_first_in_the_line_gives_up():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("first", 50)
    await crowd.start("second", 30)
    await crowd.start("big", 50)
    await crowd.start("small", 11)
    assert crowd.running == ["first", "second"]
    crowd.tasks["big"].cancel()
    await asyncio.gather(crowd.tasks["big"], return_exceptions=True)
    await _settle()
    assert crowd.running == ["first", "second", "small"]  # at once, not when another request ends


async def test_one_key_holds_at_most_half_and_the_others_pass_it():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a1", 30, key="a")
    await crowd.start("a2", 20, key="a")
    await crowd.start("a3", 11, key="a")  # over the half of this key
    await crowd.start("b1", 30, key="b")
    assert crowd.running == ["a1", "a2", "b1"]
    await crowd.end("a2")
    assert crowd.running == ["a1", "a2", "b1", "a3"]


async def test_a_key_does_not_overtake_itself():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a1", 30, key="a")
    await crowd.start("a2", 25, key="a")  # over the half of this key
    await crowd.start("a3", 11, key="a")  # would fit, and came later
    assert crowd.running == ["a1"]
    await crowd.end("a1")
    assert crowd.running == ["a1", "a2", "a3"]


async def test_a_request_over_the_half_waits_even_when_there_is_room_for_it():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("small", 20)
    await crowd.start("large", 60)
    assert crowd.running == ["small"]  # 80 of 100, but more than one key may hold beside others
    await crowd.end("small")
    assert crowd.running == ["small", "large"]


async def test_a_key_with_a_large_request_does_not_hold_up_the_others():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a1", 60, key="a")
    await crowd.start("a2", 60, key="a")
    await crowd.start("b", 30)
    assert crowd.running == ["a1", "b"]  # only the first request of key a keeps the second one out


async def test_a_key_gets_its_next_large_turn_after_the_keys_that_wait():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a1", 60, key="a")
    await crowd.start("a2", 60, key="a")
    await crowd.start("a3", 11, key="a")
    await crowd.start("b", 60)
    await crowd.start("c", 50)
    assert crowd.running == ["a1"]
    await crowd.end("a1")
    assert crowd.running == ["a1", "b"]
    await crowd.start("d", 45)
    await crowd.end("b")
    assert crowd.running == ["a1", "b", "c"]
    await crowd.end("c")
    assert crowd.running == ["a1", "b", "c", "a2"]  # and before those that came after its first turn
    await crowd.end("a2")
    assert crowd.running == ["a1", "b", "c", "a2", "d", "a3"]


async def test_a_key_keeps_its_place_after_a_request_within_its_half():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("x", 50)
    await crowd.start("a1", 45, key="a")
    await crowd.start("a2", 50, key="a")
    await crowd.start("b", 50)
    assert crowd.running == ["x", "a1"]
    await crowd.end("a1")
    assert crowd.running == ["x", "a1", "a2"]


async def test_a_body_that_holds_memory_keeps_its_place_when_a_large_one_of_its_key_gives_up():
    """The others may be waiting for the memory it holds."""
    budget = rs.MemoryBudget(100, wait_s=30)
    x, y, growing, large, b = (budget.share(name) for name in ("x", "y", "a", "a", "b"))
    for share, size in ((x, 50), (y, 30), (growing, 20)):
        assert await budget.grow(share, size)
    waiting = [asyncio.create_task(budget.grow(share, size)) for share, size in ((growing, 40), (large, 60), (b, 30))]
    await _settle()
    waiting[1].cancel()
    await _settle()
    budget.release(y)
    await _settle()
    assert (growing.size, b.size) == (40, 0)
    budget.release(x)
    assert await waiting[0] and await waiting[2]


async def test_a_large_request_that_gives_up_lets_the_other_keys_go_first():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("b", 30)
    await crowd.start("a1", 60, key="a")
    await crowd.start("a2", 60, key="a")
    await crowd.start("c", 11)
    assert crowd.running == ["b"]
    crowd.tasks["a1"].cancel()
    await asyncio.gather(crowd.tasks["a1"], return_exceptions=True)
    await _settle()
    assert crowd.running == ["b", "c"]


async def test_a_request_over_the_half_runs_when_nothing_else_does():
    crowd = Crowd(total=100, wait_s=30)
    await crowd.start("a", 100)
    assert crowd.running == ["a"]
    await crowd.end("a")
    await crowd.start("small", 11)
    await crowd.start("whole", 100)
    await crowd.start("later", 11)
    assert crowd.running == ["a", "small"]  # it is next in the line, and nobody passes it
    await crowd.end("small")
    assert crowd.running == ["a", "small", "whole"]
    await crowd.end("whole")
    assert crowd.running == ["a", "small", "whole", "later"]


async def test_a_single_request_of_the_whole_limit_is_always_possible():
    """In the smallest budget that has room for it, also for a key that has just had one."""
    crowd = Crowd(total=512 * MB, wait_s=30, limits=rs.LIMITS)
    crowd.guard.budget.release(crowd.guard.budget.share("a"))
    scope = _scope(headers=[_key("a"), _length(rs.LIMITS.request)])
    crowd.guard.app = Reader()
    for _ in range(2):
        assert _status((await _call(crowd.guard, scope, _body(b"x")))[0]) == 200


@pytest.mark.parametrize("ending", ["exception", "disconnect", "cancel", "cancel while waiting"])
async def test_the_room_is_given_back_however_a_request_ends(ending):
    async def app(scope, receive, send):
        message = await receive()
        if ending == "exception":
            raise ValueError("x")
        if message["type"] == "http.request":
            await asyncio.sleep(60)

    guard = _guard(app, total=100, wait_s=30)
    messages = [{"type": "http.disconnect"}] if ending == "disconnect" else _body(b"x")
    if ending == "cancel while waiting":
        blocker = guard.budget.share("other")
        assert await guard.budget.grow(blocker, 100)
    task = asyncio.create_task(_call(guard, _scope(headers=[_length(60), _key("a")]), messages))
    await _settle()
    if ending.startswith("cancel"):
        task.cancel()
    result = (await asyncio.gather(task, return_exceptions=True))[0]
    assert isinstance(result, ValueError if ending == "exception" else (tuple, asyncio.CancelledError))
    if ending == "cancel while waiting":
        guard.budget.release(blocker)
    assert guard.budget.held == 0
    again = guard.budget.share("another")
    assert await guard.budget.grow(again, 100)  # and nobody is left in the line


async def test_a_streaming_answer_holds_its_room_until_it_ends():
    release = asyncio.Event()

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"one", "more_body": True})
        await release.wait()
        await send({"type": "http.response.body", "body": b"two", "more_body": False})

    guard = _guard(app)
    task = asyncio.create_task(_call(guard, _scope(headers=[_length(60), _key("a")]), _body(bytes(60))))
    await _settle()
    assert guard.budget.held == 60
    release.set()
    assert _answer((await task)[0])[2] == b"onetwo"
    assert guard.budget.held == 0


async def test_an_undeclared_body_grows_in_steps_and_ends_at_its_size():
    held = []

    async def app(scope, receive, send):
        for _ in range(5):
            await receive()
            held.append(guard.budget.held)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    guard = _guard(app)
    await _call(guard, _scope(headers=[_key("a")]), _body(b"a" * 10, b"b" * 5, b"c" * 5, b"d" * 5, b"e" * 6))
    assert held == [0, 20, 20, 40, 31]
    assert guard.budget.held == 0


async def test_a_growing_body_goes_before_the_requests_that_came_after_it():
    crowd = Crowd(total=200, wait_s=30)
    await crowd.start("a", 100)
    left = _body(b"b" * 15, b"b" * 15, b"b" * 15, b"b")
    sent = []
    gate = asyncio.Event()

    async def receive():
        if len(left) == 2:
            await gate.wait()
        return left.pop(0)

    async def send(message):
        sent.append(message)

    crowd.guard.app = Reader()
    growing = asyncio.create_task(crowd.guard(_scope(headers=[_key("b")]), receive, send))
    await _settle()
    assert crowd.guard.budget.held == 100 + 40
    crowd.guard.app = crowd._app
    await crowd.start("later", 70)
    assert crowd.running == ["a"]
    gate.set()
    await asyncio.wait_for(growing, 5)
    await _settle()
    assert _status(sent) == 200
    assert crowd.running == ["a", "later"]


async def test_a_growing_body_that_finds_no_room_gets_the_503():
    crowd = Crowd(total=100, wait_s=0.02)
    await crowd.start("a", 50)
    await crowd.start("b", 45)
    guard = crowd.guard
    guard.app = Reader()
    messages = _body(b"c" * 11, b"c")
    sent, left = await _call(guard, _scope(headers=[_key("c")]), messages)
    assert _status(sent) == 503 and left == messages[1:]
    assert guard.budget.held == 95


async def test_a_request_waits_no_longer_in_steps_than_at_once():
    budget = rs.MemoryBudget(100, wait_s=0.1)
    blocker, share = budget.share("a"), budget.share("b")
    assert await budget.grow(blocker, 50) and await budget.grow(share, 50)
    began = asyncio.get_running_loop().time()
    for _ in range(5):
        assert not await budget.grow(share, 60)
    assert asyncio.get_running_loop().time() - began < 0.3


async def test_a_body_that_holds_memory_need_not_be_alone_to_grow_over_the_half():
    """The others may be waiting to grow themselves: nobody would go on before the time is up."""
    budget = rs.MemoryBudget(100, wait_s=5)
    first, second = budget.share("a"), budget.share("b")
    assert await budget.grow(first, 20) and await budget.grow(second, 20)
    async with asyncio.timeout(1):
        assert await budget.grow(first, 70)
        waiting = asyncio.create_task(budget.grow(second, 60))
        await _settle()
        assert not waiting.done()
        budget.release(first)
        assert await waiting


def test_a_key_that_holds_nothing_leaves_nothing_behind():
    guard = _guard(Reader())
    for number in range(50):
        asyncio.run(_call(guard, _scope(headers=[_length(60), _key(f"k{number}")]), _body(b"x")))
    assert not guard.budget.holders


# --- compressed bodies -------------------------------------------------------------------


def _held_by_a_compressed_body(*pieces, headers=(GZIP,), key=("a",), limits=None, declared=True):
    """What is reserved each time the application has been given a piece."""
    held = []

    async def app(scope, receive, send):
        for _ in pieces:
            await receive()
            held.append(guard.budget.held + guard.signed_memory.held)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    guard = _guard(app, limits=limits or rs.LIMITS, total=GB, signed_total=256 * MB)
    length = [_length(sum(map(len, pieces)))] if declared else []
    scope = _scope(headers=[*headers, *length, *map(_key, key)])
    sent, _ = asyncio.run(_call(guard, scope, _body(*pieces)))
    assert _status(sent) == 200 and guard.budget.held == 0
    return held


@pytest.mark.parametrize("size", [100, 20 * MB, 400 * MB])
def test_a_compressed_body_reserves_what_it_unpacks_to_before_it_can_be_unpacked(size):
    """The size at the end of a gzip body is a limit LiteLLM holds it to."""
    packed = b"\x1f\x8b" + bytes(4 * MB) + size.to_bytes(4, "little")
    first, last = _held_by_a_compressed_body(packed[: 3 * MB], packed[3 * MB :])
    assert (first, last) == (len(packed), max(len(packed), size))


@pytest.mark.parametrize(
    ("packed", "expected"),
    [
        (b"\x1f\x8b" + bytes(98) + b"\xff" * 4, 200 * 104),  # it may say 4 GB: LiteLLM unpacks to 200 times at most
        (b"\x1f\x8b" + bytes(4 * MB) + b"\xff" * 4, 512 * MB),
        (b"\x1f\x8b" + bytes(8), 200 * 10),  # too short to say it
        (b"\x1f\x8b" + bytes(98) + bytes(4), 104),  # it says less than it is on the wire
    ],
)
def test_a_compressed_body_reserves_no_more_than_litellm_unpacks(packed, expected):
    assert _held_by_a_compressed_body(packed) == [expected]


@pytest.mark.parametrize("value", [b"gzip", b"X-GZIP", b" gzip ", b"\xa0gzip"])
def test_every_name_litellm_reads_as_gzip_reserves_the_same(value):
    packed = b"\x1f\x8b" + bytes(98) + (5000).to_bytes(4, "little")
    assert _held_by_a_compressed_body(packed, headers=[(b"content-encoding", value)]) == [5000]


def test_a_zstd_body_reserves_the_size_its_frame_declares():
    zstd = pytest.importorskip("backports.zstd")
    encoding = [(b"content-encoding", b"zstd")]
    packed = zstd.compress(b"a" * 100_000)
    assert _held_by_a_compressed_body(packed, headers=encoding) == [max(len(packed), min(100_000, 200 * len(packed)))]
    streamed = zstd.ZstdCompressor()
    unsaid = streamed.compress(os.urandom(5000)) + streamed.flush()
    assert _held_by_a_compressed_body(unsaid, headers=encoding) == [200 * len(unsaid)]


@pytest.mark.parametrize("value", [b"br", b"gzip, gzip", b"x-unknown"])
def test_a_body_litellm_does_not_unpack_reserves_its_own_size(value):
    assert _held_by_a_compressed_body(b"\x1f\x8b" + bytes(200), headers=[(b"content-encoding", value)]) == [202]


def test_a_compressed_body_without_a_length_is_reserved_the_same():
    packed = b"\x1f\x8b" + bytes(6 * MB) + (20 * MB).to_bytes(4, "little")
    pieces = packed[: 2 * MB], packed[2 * MB : 5 * MB], packed[5 * MB :], b""
    assert _held_by_a_compressed_body(*pieces, declared=False) == [4 * MB, 8 * MB, 8 * MB, 20 * MB]


def test_a_signed_compressed_body_reserves_within_its_own_limit():
    packed = b"\x1f\x8b" + bytes(4 * MB) + (400 * MB).to_bytes(4, "little")
    assert _held_by_a_compressed_body(packed, headers=[GZIP, SIGNED], key=()) == [64 * MB]


# --- what a body holds decides what is reserved ----------------------------------------------

# Two bytes of memory for a byte of text, one when all of it is plain; ten for an object, an array and a comma.
RATES = rs.Rates(2, 1, packed_byte=4, body=rs.Parts(10, 10, 10), arguments=rs.Parts(1, 1, 1), text=NOTHING, file=rs.Parts(1, 1, 1))
TOO_MANY = "holds more separate values"


class Watching(Reader):
    """An application that notes what is reserved after each piece it was given, and at its end."""

    def __init__(self):
        super().__init__()
        self.guard = None
        self.held = []

    async def __call__(self, scope, receive, send):
        async def watched():
            message = await receive()
            self.held.append(self.guard.budget.held + self.guard.signed_memory.held)
            return message

        await super().__call__(scope, watched, send)


def _counting(app, *, unpacks=False, **options):
    """The two layers of this module as they are placed, with LiteLLM's decompression between them or without."""
    from litellm.proxy.middleware.request_body_decompression_middleware import RequestBodyDecompressionMiddleware

    counting = rs.RequestContentMiddleware(app)
    guard = _guard(RequestBodyDecompressionMiddleware(counting) if unpacks else counting, **{"rates": RATES, **options})
    if isinstance(app, Watching):
        app.guard = guard
    return guard


def _send(app, *chunks, headers=(_key("a"),), declared=True, **options):
    guard = _counting(app, **options)
    length = [_length(sum(map(len, chunks)))] if declared else []
    sent, left = asyncio.run(_call(guard, _scope(headers=[JSON, *length, *headers]), _body(*chunks)))
    assert guard.budget.held == guard.signed_memory.held == 0
    return sent, left


def test_a_text_holds_no_more_than_its_size_and_less_when_it_is_plain():
    plain, other = Watching(), Watching()
    assert _status(_send(plain, b'"' + b"a" * 40, b"b" * 58 + b'"')[0]) == 200
    assert _status(_send(other, b'"' + b"a" * 40, "\u00e9".encode() * 29 + b'"')[0]) == 200
    assert (plain.held, other.held) == ([200, 100], [200, 200])


@pytest.mark.parametrize("cut", [1, 7, 30, 1000])
def test_a_body_with_many_values_holds_what_they_take(cut):
    body = b"[" + b",".join([b'{"a":1}'] * 9) + b"]" + b" " * 20
    app = Watching()
    assert _status(_send(app, *(body[at : at + cut] for at in range(0, len(body), cut)))[0]) == 200
    assert app.body == body
    assert app.held[-1] == len(body) + 10 * (1 + 9 + 8)
    assert app.held == sorted(app.held[:-1]) + app.held[-1:]


def test_the_last_piece_is_passed_on_when_all_of_the_body_was_counted():
    """What was counted so far is reserved with what the rest may be: any text."""
    app = Watching()
    _send(app, b"[[[", b"[[[" + b" " * 94)
    assert app.held[0] == 200
    assert app.held[1] == 100 + 60


def test_a_body_without_a_length_is_counted_from_its_first_byte():
    app = Watching()
    _send(app, b"[[[[", b"[" * 26, b" " * 10, declared=False)
    assert app.held == [0, 2 * 40, 40 + 30 * 10]


@pytest.mark.parametrize("declared", [True, False])
def test_a_body_that_takes_more_than_there_is_room_for_is_refused_as_busy(declared):
    async def run():
        guard = _counting(app := Reader(), total=700, wait_s=0.0)
        other = guard.budget.share("other")
        assert await guard.budget.grow(other, 400)
        length = [_length(52)] if declared else []
        messages = _body(b"[" * 26, b" " * 26)
        sent, _ = await _call(guard, _scope(headers=[JSON, _key("a"), *length]), messages)
        assert guard.budget.held == 400
        return app, sent

    app, sent = asyncio.run(run())
    status, headers, _ = _answer(sent)
    assert (status, _error(sent)["code"], headers[b"retry-after"]) == (503, "gateway_busy", b"5")
    assert app.body == b"[" * 26  # the piece that ends the body does not reach the application


async def test_a_body_that_takes_more_waits_for_room():
    guard = _counting(app := Reader(), total=700, wait_s=30)
    other = guard.budget.share("other")
    assert await guard.budget.grow(other, 400)
    scope = _scope(headers=[JSON, _key("a"), _length(52)])
    waiting = asyncio.create_task(_call(guard, scope, _body(b"[" * 26 + b" " * 26)))
    await asyncio.sleep(0.05)
    assert app.received == [] and not waiting.done()
    guard.budget.release(other)
    sent, _ = await asyncio.wait_for(waiting, 5)
    assert _status(sent) == 200


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(rs, "_BLOCK_BYTES", 8)


def test_a_body_that_never_fits_is_refused_at_once_with_the_reason(small_blocks):
    app, messages = Reader(), _body(b"[" * 40, b"[" * 40, b" " * 20)
    guard = _counting(app, total=700, wait_s=30)
    sent, left = asyncio.run(_call(guard, _scope(headers=[JSON, _key("a"), _length(100)]), messages))
    assert (_status(sent), _error(sent)["code"], _error(sent)["type"]) == (
        413, "request_too_large", "invalid_request_error"
    )  # fmt: skip
    assert TOO_MANY in _error(sent)["message"]
    assert left == messages[2:]
    assert rs.refusal_counts()[("too_many_values", "to_64_mb")] >= 1


@pytest.mark.parametrize(("limit", "status"), [(10, 413), (60, 413), (150, 200)])
def test_one_request_takes_half_at_most_or_what_a_text_of_the_whole_limit_takes(limit, status):
    body, limits = b"[" * 25, rs.Limits(free=5, request=max(limit, 30), signed=100, step=20)
    guard = _counting(Reader(), total=500, limits=limits)  # the body takes 25 + 250
    sent, _ = asyncio.run(_call(guard, _scope(headers=[JSON, _key("a"), _length(25)]), _body(body)))
    assert _status(sent) == status


@pytest.mark.parametrize(("total", "status", "code"), [(160, 200, None), (150, 503, "gateway_busy"), (120, 413, None)])
def test_a_signed_body_is_counted_in_its_own_part(total, status, code):
    async def run():
        guard = _counting(Reader(), signed_total=total)
        other = guard.signed_memory.share("other")
        assert await guard.signed_memory.grow(other, 10)
        sent, _ = await _call(guard, _scope(headers=[JSON, SIGNED]), _body(b"[" * 12, b" " * 12))
        assert guard.signed_memory.held == 10
        return sent

    sent = asyncio.run(run())
    assert _status(sent) == status
    if code:
        assert _error(sent)["code"] == code


@pytest.mark.parametrize("small", [True, False])
def test_a_compressed_body_is_counted_when_it_is_unpacked(small):
    body = json.dumps([[number] for number in range(50 if small else 40_000)], separators=(",", ":")).encode()
    app, limits = Watching(), rs.Limits(free=10, request=MB, signed=100, step=20)
    options = {"unpacks": True, "limits": limits, "total": 10**9, "headers": (_key("a"), GZIP)}
    packed = gzip.compress(body)
    assert _status(_send(app, packed, **options)[0]) == 200
    assert app.body == body
    assert app.held[-1] == len(body) + 10 * (body.count(b"[") + body.count(b",")) + 4 * len(packed)  # kept beside it
    refused, _ = _send(Reader(), packed, **{**options, "total": len(body) * 2})
    assert (_status(refused), TOO_MANY in _error(refused)["message"]) == (413, True)


def test_a_form_with_a_file_holds_its_size():
    app = Watching()
    form = _form((b'; name="image"; filename="a.png"', b"pixels, and more" * 9))
    headers = [(b"content-type", FORM.encode()), _key("a"), _length(len(form))]
    asyncio.run(_call(_counting(app), _scope(headers=headers), _body(form)))
    assert app.held == [2 * len(form)]


def test_a_small_body_is_passed_as_it_is_and_not_counted(monkeypatch):
    monkeypatch.setattr(rs.JsonContent, "add", lambda *_: pytest.fail("counted"))
    app, messages = Reader(), _body(b"[[", b"[[[]")
    given = list(messages)
    asyncio.run(_call(_counting(app, total=0), _scope(headers=[JSON]), messages))
    assert all(a is b for a, b in zip(app.received, given, strict=True))


def test_other_connections_pass_the_counting_layer():
    calls = []

    async def app(*args):
        calls.append(args)

    receive, send = object(), object()
    for scope in ({"type": "websocket"}, _scope()):
        asyncio.run(rs.RequestContentMiddleware(app)(scope, receive, send))
        assert calls.pop() == (scope, receive, send)


async def test_the_event_loop_goes_on_while_a_large_piece_is_counted():
    body = b"[" + b"1," * (4 * MB) + b"1]"
    limits = rs.Limits(free=10, request=64 * MB, signed=100, step=20)
    guard = _counting(Reader(), total=10**12, limits=limits)
    turns = 0

    async def others():
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    beside = asyncio.create_task(others())
    assert _status((await _call(guard, _scope(headers=[JSON, _key("a"), _length(len(body))]), _body(body)))[0]) == 200
    beside.cancel()
    assert turns >= len(body) // (128 * 1024)


@pytest.mark.parametrize("answers", [True, False])
def test_reading_on_after_a_refused_count_is_refused_too(small_blocks, answers):
    async def app(scope, receive, send):
        for _ in range(3):
            with pytest.raises(HTTPException) as refused:
                await receive()
            assert refused.value.status_code == 413
        if answers:
            await send({"type": "http.response.start", "status": 400, "headers": []})
            await send({"type": "http.response.body", "body": b"mine", "more_body": False})
        else:
            raise refused.value

    guard = _counting(app, total=300)
    sent, _ = asyncio.run(_call(guard, _scope(headers=[JSON, _key("a"), _length(50)]), _body(b"[" * 50, b"", b"")))
    assert (_status(sent), TOO_MANY in _error(sent)["message"]) == (413, True)


# --- a layer that makes another body of the one it was sent -----------------------------------


def _replacing(body, told):
    """Client encryption, as far as this module sees it: what it opened is counted before anything reads it."""

    async def app(scope, receive, send):
        await Reader()(scope, receive, _unsent)
        told.append((await rs.room_for(body), app.guard.budget.held))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def _unsent(_message):
        return None

    return app


def _replaced(body, *, total, sent=b"a" * 60, other=0):
    told = []

    async def run():
        app = _replacing(body, told)
        app.guard = guard = _counting(app, total=total)
        assert await guard.budget.grow(guard.budget.share("other"), other)
        encrypted = (b"content-type", b"application/kubetee-e2ee+json")
        answer, _ = await _call(guard, _scope(headers=[encrypted, _key("a"), _length(len(sent))]), _body(sent))
        assert _status(answer) == 200  # the answer is that layer's
        assert guard.budget.held == other

    asyncio.run(run())
    return told[0]


def test_a_body_that_was_opened_is_counted_in_place_of_the_encrypted_one():
    assert _replaced(b"a" * 40, total=1000) == (None, 40)
    assert _replaced(b"[" * 40, total=1000) == (None, 440)
    refusal, _ = _replaced(b"[" * 40, total=600, other=300)
    assert (refusal.status, refusal.code) == (503, "gateway_busy")
    refusal, _ = _replaced(b"[" * 40, total=400)
    assert (refusal.status, refusal.code, TOO_MANY in refusal.message) == (413, "request_too_large", True)


def test_an_encrypted_body_holds_what_any_text_may_take_until_it_is_opened():
    """It is plain itself, and says nothing about the text in it."""
    app = Watching()
    encrypted = (b"content-type", b"application/kubetee-e2ee+json")
    guard = _counting(app)
    asyncio.run(_call(guard, _scope(headers=[encrypted, _key("a"), _length(50)]), _body(b"a" * 50)))
    assert app.held == [100]


async def test_without_a_reservation_there_is_nothing_to_count():
    assert await rs.room_for(b"[" * 100) is None  # a request that did not pass this module
    told = []
    app = _replacing(b"[" * 100, told)
    app.guard = _counting(app, total=0)
    await _call(app.guard, _scope(headers=[JSON]), _body(b"small"))
    assert told == [(None, 0)]


async def test_work_that_outlives_its_request_holds_nothing_of_it():
    """A task keeps the context it was started in, and with it what this module knows of the request."""
    gone, told, left = asyncio.Event(), [], []

    async def later():
        await gone.wait()
        told.append((await rs.room_for(b"[" * 100), guard.budget.held))

    async def app(scope, receive, send):
        await Reader()(scope, receive, send)
        left.append(asyncio.create_task(later()))

    guard = _counting(app)
    await _call(guard, _scope(headers=[JSON, _key("a"), _length(50)]), _body(b"[" * 50))
    gone.set()
    await asyncio.wait_for(left[0], 5)
    assert told == [(None, 0)]


# --- what an ended request leaves behind ------------------------------------------------------


@pytest.mark.parametrize("kind", ["keyed", "signed"])
async def test_what_ended_requests_leave_is_collected_before_its_room_is_given_out(kind):
    """The strings of a request may be in reference cycles, which only a collection ends."""
    collected = []
    collect = lambda: collected.append(memory.held)  # noqa: E731
    memory = rs.MemoryBudget(100, wait_s=0, collect=collect) if kind == "keyed" else rs.SignedMemory(100, collect)
    for _ in range(2):
        share = memory.share("a")
        assert await memory.grow(share, 40)
        memory.release(share)
    assert not collected  # 80 bytes may still be taken, and 20 are free
    assert await memory.grow(first := memory.share("a"), 20)
    assert not collected
    assert await memory.grow(memory.share("b"), 10)
    assert collected == [30]  # what this request was given counts
    memory.release(first)
    assert await memory.grow(memory.share("c"), 50)
    assert collected == [30]


async def test_a_body_that_shrinks_when_it_has_arrived_leaves_nothing():
    budget = rs.MemoryBudget(100, wait_s=0, collect=lambda: pytest.fail("collected"))
    for _ in range(10):
        share = budget.share("a")
        assert await budget.grow(share, 50)
        budget.shrink(share, 1)
        budget.release(share)


# --- what the application makes of a refused read -------------------------------------------


@pytest.mark.parametrize("answers", [400, 500])
def test_an_application_that_answers_the_refused_read_itself_is_replaced(answers):
    """The form and JSON readers turn a failed read into their own answer; the client gets the real one."""
    seen = []

    async def app(scope, receive, send):
        for _ in range(3):
            try:
                await receive()
            except Exception as error:  # noqa: BLE001 - the case under test
                seen.append(error)
        await send({"type": "http.response.start", "status": answers, "headers": []})
        await send({"type": "http.response.body", "body": b"bad request", "more_body": False})

    messages = _body(b"a" * 11, b"b", b"c")
    sent, left = _run(app, _scope(), messages)
    status, _, body = _answer(sent)
    assert status == 401 and b"bad request" not in body
    assert left == messages[1:]  # reading again reads nothing more
    # LiteLLM's body readers let only this one through: any other becomes a complaint about the body.
    assert len(seen) == 3 and all(isinstance(error, HTTPException) and error.status_code == 413 for error in seen)


class Server:
    """The receiving end of a request. A server may end the connection only when nothing refers to it any more."""

    async def __call__(self):
        return _body(b"a" * 11, b"b")[0]


async def test_an_error_that_is_kept_does_not_keep_the_connection():
    kept = []

    async def app(scope, receive, send):
        try:
            await receive()
        except HTTPException as error:
            kept.append(error)  # its traceback refers to the frames it passed

    async def send(message):
        kept.append(message)

    server = Server()
    seen = weakref.ref(server)
    call = _guard(app)(_scope(), server, send)
    del server
    await call
    del call
    assert isinstance(kept[0], HTTPException) and kept[1]["status"] == 401
    assert seen() is None


async def test_reading_after_the_end_of_a_request_finds_the_client_gone():
    later = []

    async def app(scope, receive, send):
        later.extend((receive, send))
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    sent, _ = await _call(_guard(app), _scope(headers=[_length(11), _key("a")]), _body(bytes(11)))
    before = len(sent)
    assert await later[0]() == {"type": "http.disconnect"}
    await later[1]({"type": "http.response.body", "body": b"late", "more_body": False})
    assert len(sent) == before


def test_an_answer_that_has_begun_is_not_followed_by_a_second_one():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    sent = []

    async def main():
        async def receive():
            return _body(b"a" * 11)[0]

        async def send(message):
            sent.append(message)

        await _guard(app)(_scope(), receive, send)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(main())  # the server ends the connection
    assert refused.value.status_code == 413
    assert [message["type"] for message in sent] == ["http.response.start"]


def test_an_application_that_ends_the_answer_it_began_is_left_alone():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        with pytest.raises(HTTPException):
            await receive()
        await send({"type": "http.response.body", "body": b"partial", "more_body": False})

    sent, _ = _run(app, _scope(), _body(b"a" * 11))
    assert (_status(sent), _answer(sent)[2]) == (200, b"partial")


@pytest.mark.parametrize("error", [ValueError("x"), HTTPException(413, "not ours"), asyncio.CancelledError()])
def test_an_error_of_the_application_passes_as_it_is(error):
    async def app(scope, receive, send):
        raise error

    with pytest.raises(type(error)) as raised:
        _run(app, _scope())
    if not isinstance(error, asyncio.CancelledError):
        assert raised.value is error


# --- the answers ----------------------------------------------------------------------------


_REFUSED = {
    "no key": {"headers": [_length(11)]},
    "too large": {"headers": [_length(1001)]},
    "store down": {"headers": [_length(11)], "keys": Keys(rs.KEY_CHECK_UNAVAILABLE)},
    "busy": {"headers": [_length(11), SIGNED], "signed_total": 10},
    "too slow": {"headers": [_length(11), _key("a")], "times": rs.Times(0.0, 0.0, 0.0)},
}


def _refused(case, path=CHAT, **extra):
    options = dict(_REFUSED[case])
    sent, _ = _run(Reader(), _scope(path, options.pop("headers"), **extra), [None], **options)
    return _answer(sent)


@pytest.mark.parametrize(
    ("case", "status", "openai", "code", "anthropic"),
    [
        ("no key", 401, "auth_error", "401", "authentication_error"),
        ("too large", 413, "invalid_request_error", "request_too_large", "request_too_large"),
        ("store down", 503, "overloaded_error", "key_check_unavailable", "overloaded_error"),
        ("busy", 503, "overloaded_error", "gateway_busy", "overloaded_error"),
        ("too slow", 408, "invalid_request_error", "request_timeout", "timeout_error"),
    ],
)
def test_the_answer_has_the_error_shape_of_the_route(case, status, openai, code, anthropic):
    for path in (CHAT, "/v1/responses", "/key/generate", "/nothing/here"):
        got, headers, body = _refused(case, path)
        error = json.loads(body)["error"]
        assert (got, error["type"], error["code"], error["param"]) == (status, openai, code, None)
        assert (b"retry-after" in headers) is (status == 503)
    for path in ("/v1/messages", "/v1/messages/count_tokens", "/anthropic/v1/messages"):
        got, _, body = _refused(case, path)
        content = json.loads(body)
        assert got == status and content["type"] == "error"
        assert content["error"] == {"type": anthropic, "message": error["message"]}


@pytest.mark.parametrize(("version", "closes"), [("1.1", True), ("1.0", True), ("2", False)])
def test_the_connection_is_closed_only_where_the_header_exists(version, closes):
    assert (b"connection" in _refused("no key", http_version=version)[1]) is closes


def test_the_connection_stays_when_the_whole_body_was_read():
    sent, left = _run(Reader(), _scope(), _body(b"a" * 11))
    assert _status(sent) == 401 and not left
    assert b"connection" not in _answer(sent)[1]


@pytest.mark.parametrize("case", list(_REFUSED))
@pytest.mark.parametrize("path", [CHAT, "/v1/messages", "/v1/files", "/mcp", "/key/generate"])
def test_the_error_text_middleware_keeps_the_answer(case, path):
    """It sits outside: the message, type and code pass as they are, with the request id it adds on client routes."""
    options = dict(_REFUSED[case])
    scope = _scope(path, options.pop("headers"))
    guard = _guard(Reader(), **options)
    outside = kubetee_error_text.ErrorTextMiddleware(guard)
    sent, _ = asyncio.run(_call(outside, scope, [None]))
    status, headers, body = _answer(sent)
    expected = _refused(case, path)
    error = json.loads(body)["error"]
    request_id = error.pop("request_id", None)
    assert status == expected[0] and error == json.loads(expected[2])["error"]
    assert request_id == (headers[b"x-litellm-call-id"].decode() if path != "/key/generate" else None)
    assert headers[b"connection"] == b"close"
    assert headers.get(b"retry-after") == expected[1].get(b"retry-after")


@pytest.mark.parametrize("path", [CHAT, "/v1/messages"])
def test_nothing_of_the_request_is_logged_or_answered(caplog, path):
    caplog.set_level(logging.DEBUG)
    marker = b"private-text-of-the-request"
    sent, _ = _run(Reader(), _scope(path, [(b"x-secret", marker), _key("private-key")]), _body(marker, bytes(1000)))
    assert _status(sent) == 413
    for secret in (marker.decode(), "private-key"):
        assert secret not in repr(sent) and secret not in caplog.text


def test_refusals_are_counted_and_logged_now_and_then(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(rs, "_logged_at", {})
    before = rs.refusal_counts().get(("no_key", "to_64_mb"), 0)
    for _ in range(3):
        _run(Reader(), _scope(headers=[_length(2 * MB)]), limits=rs.LIMITS)
    _run(Reader(), _scope(headers=[_length(3), GZIP]))
    assert rs.refusal_counts()[("no_key", "to_64_mb")] == before + 3
    lines = [record.getMessage() for record in caplog.records if "request size" in record.getMessage()]
    assert len(lines) == 2
    assert "reason=no_key size=to_64_mb" in lines[0] and "reason=no_key size=compressed" in lines[1]


@pytest.mark.parametrize(
    ("size", "encoded", "expected"),
    [
        (2 * MB, False, "to_64_mb"),
        (64 * MB, False, "to_64_mb"),
        (65 * MB, False, "to_512_mb"),
        (513 * MB, False, "over_512_mb"),
        (3, True, "compressed"),
    ],
)
def test_the_size_classes(size, encoded, expected):
    assert rs.size_class(size, encoded) == expected


# --- the key check: LiteLLM's own lookup -----------------------------------------------------

MASTER = "sk-unit-request-size"
GOOD, UNKNOWN = "sk-unit-good", "sk-unit-unknown"
_PAST = datetime.now(timezone.utc) - timedelta(days=1)
_FUTURE = datetime.now(timezone.utc) + timedelta(days=1)
_KEYS = {
    GOOD: {},
    "sk-unit-blocked": {"blocked": True},
    "sk-unit-blocked-expired": {"blocked": True, "expires": _PAST},
    "sk-unit-expired": {"expires": _PAST},
    "sk-unit-expired-text": {"expires": _PAST.isoformat()},
    "sk-unit-expired-no-zone": {"expires": _PAST.replace(tzinfo=None).isoformat()},
    "sk-unit-not-yet": {"expires": _FUTURE.isoformat()},
    "sk-unit-over-budget": {"max_budget": 0.001, "spend": 0.5},
    "sk-unit-one-model": {"models": ["another"]},
}


class Store:
    """Stands where LiteLLM reads a key from its database."""

    def __init__(self):
        self.calls = 0
        self.down = False

    async def find(self, hashed_token):
        from litellm.proxy.utils import hash_token

        self.calls += 1
        if self.down:
            raise ConnectionError("the database at db.internal does not answer")
        return next(({"token": hashed_token, **f} for k, f in _KEYS.items() if hash_token(k) == hashed_token), None)


@pytest.fixture
def store(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    found = Store()

    async def find_for_auth(self, hashed_token, *, use_writer=False):
        return await found.find(hashed_token)

    monkeypatch.setattr(VerificationTokenRepository, "find_for_auth", find_for_auth)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "master_key", MASTER)
    monkeypatch.setitem(proxy_server.general_settings, "master_key", MASTER)
    return found


def _bearer(key, name=b"authorization", scheme="Bearer "):
    return (name, f"{scheme}{key}".encode())


@pytest.mark.parametrize(
    "header",
    [
        _bearer(GOOD),
        _bearer(GOOD, scheme="bearer "),
        _bearer(GOOD, b"x-litellm-api-key"),
        _bearer(GOOD, b"x-litellm-api-key", ""),
        _bearer(GOOD, b"api-key", ""),
        _bearer(GOOD, b"x-api-key", ""),
        _bearer(GOOD, b"x-goog-api-key", ""),
        _bearer(GOOD, b"ocp-apim-subscription-key", ""),
    ],
    ids=lambda header: header[0].decode(),
)
async def test_a_key_is_found_in_every_header_litellm_takes_it_from(store, header):
    holder = await rs.litellm_key(_scope(headers=[header]))
    assert isinstance(holder, str) and GOOD not in holder
    assert holder == await rs.litellm_key(_scope(headers=[_bearer(GOOD)]))  # one key, one share of the budget
    unknown = await rs.litellm_key(_scope(headers=[(header[0], header[1].replace(GOOD.encode(), UNKNOWN.encode()))]))
    assert isinstance(unknown, rs.Refusal) and unknown.status == 401


async def test_a_key_in_the_query_counts_where_litellm_takes_it(store):
    query = f"key={GOOD}".encode()
    google = await rs.litellm_key(_scope("/v1beta/models/m:generateContent", query_string=query))
    assert isinstance(google, str)
    assert isinstance(await rs.litellm_key(_scope(CHAT, query_string=query)), rs.Refusal)


async def test_a_key_in_the_configured_header(store, monkeypatch):
    from litellm.proxy import proxy_server

    header = _bearer(GOOD, b"x-company-key")
    assert isinstance(await rs.litellm_key(_scope(headers=[header])), rs.Refusal)
    monkeypatch.setitem(proxy_server.general_settings, "litellm_key_header_name", "X-Company-Key")
    assert isinstance(await rs.litellm_key(_scope(headers=[header])), str)


async def test_the_order_of_the_headers_is_litellms(store):
    both = [_bearer(GOOD), _bearer(UNKNOWN, b"x-litellm-api-key")]
    assert isinstance(await rs.litellm_key(_scope(headers=both)), rs.Refusal)
    both = [_bearer(UNKNOWN), _bearer(GOOD, b"x-litellm-api-key")]
    assert isinstance(await rs.litellm_key(_scope(headers=both)), str)


async def test_the_master_key_needs_no_lookup(store):
    store.down = True
    assert await rs.litellm_key(_scope(headers=[_bearer(MASTER)])) == rs.MASTER_KEY_HOLDER
    assert store.calls == 0


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (None, MISSING),
        (_bearer(""), "Authentication Error, Malformed API Key passed in. Ensure Key has `Bearer ` prefix."),
        (
            _bearer(GOOD, scheme=""),
            "Authentication Error, Malformed API Key passed in. Ensure Key has `Bearer ` prefix.",
        ),
        (_bearer("abcdefghijklmnop"), "LiteLLM Virtual Key expected. A key starts with 'sk-'."),
        (_bearer(UNKNOWN), "Authentication Error, Invalid API key provided."),
        (
            _bearer("sk-unit-blocked"),
            "Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin.",
        ),
        (_bearer("sk-unit-blocked-expired"), "Authentication Error, Key is blocked."),
        (_bearer("sk-unit-expired"), "Authentication Error - Expired Key. Key Expiry time "),
        (_bearer("sk-unit-expired-text"), "Authentication Error - Expired Key. Key Expiry time "),
        (_bearer("sk-unit-expired-no-zone"), "Authentication Error - Expired Key. Key Expiry time "),
    ],
)
async def test_a_key_that_is_not_usable(store, header, message):
    refusal = await rs.litellm_key(_scope(headers=[header] if header else []))
    assert refusal.status == 401 and refusal.message.startswith(message)
    if header and header[1].removeprefix(b"Bearer "):
        assert header[1].removeprefix(b"Bearer ").decode() not in repr(refusal)


@pytest.mark.parametrize("key", ["sk-unit-not-yet", "sk-unit-over-budget", "sk-unit-one-model"])
async def test_only_the_key_is_proven(store, key):
    """Its budget and its models are LiteLLM's to check, once it knows what is asked for."""
    assert isinstance(await rs.litellm_key(_scope(headers=[_bearer(key)])), str)


async def test_a_key_that_was_read_once_comes_from_litellms_cache(store):
    for _ in range(3):
        assert isinstance(await rs.litellm_key(_scope(headers=[_bearer(GOOD)])), str)
    assert store.calls == 1
    store.down = True
    assert isinstance(await rs.litellm_key(_scope(headers=[_bearer(GOOD)])), str)


@pytest.mark.parametrize("client", ["down", None])
async def test_a_key_store_that_does_not_answer_is_not_a_wrong_key(store, monkeypatch, caplog, client):
    from litellm.proxy import proxy_server

    caplog.set_level(logging.DEBUG)
    store.down = True
    if client is None:
        monkeypatch.setattr(proxy_server, "prisma_client", None)
    refusal = await rs.litellm_key(_scope(headers=[_bearer(GOOD)]))
    assert refusal == rs.KEY_CHECK_UNAVAILABLE and "db.internal" not in repr(refusal)
    assert GOOD not in caplog.text


@pytest.mark.parametrize("value", [b"\xff\xfe", b"Bearer \xff", b"Basic !!", b"AWS4-HMAC-SHA256 Credential="])
async def test_a_header_that_is_no_key_at_all(store, value):
    assert (await rs.litellm_key(_scope(headers=[(b"authorization", value)]))).status == 401


# --- the place in the stack ---------------------------------------------------------------------


class RequestBodyDecompressionMiddleware:
    """LiteLLM's, as far as this module sets and checks it."""

    def __init__(
        self,
        app,
        get_max_request_size_mb=lambda: None,
        max_decompressed_body_size_mb=50.0,
        max_decoded_bodies_in_flight_mb=200.0,
    ):
        self.app = app
        self.get_max_request_size_mb = get_max_request_size_mb
        self.max_decompressed_body_size_mb = max_decompressed_body_size_mb
        self.max_decoded_bodies_in_flight_mb = max_decoded_bodies_in_flight_mb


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


def _guard_of(app):
    return next(layer for layer in rs.built_layers(app) if isinstance(layer, rs.RequestSizeMiddleware))


def _decompression(app):
    return next(layer for layer in rs.built_layers(app) if type(layer).__name__ == "RequestBodyDecompressionMiddleware")


_UNPACKING = "RequestBodyDecompressionMiddleware"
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


def test_litellms_limits_on_unpacked_bodies_are_set_to_this_modules(monkeypatch):
    monkeypatch.setattr(rs, "memory_limit", lambda: 50 * GB)
    app = _app()
    rs.install(app)
    for _ in range(2):  # the server and the start check each build a stack
        layer = _decompression(app)
        assert layer.max_decompressed_body_size_mb == rs.MAX_REQUEST_MB
        assert layer.max_decoded_bodies_in_flight_mb == 4505  # all that may fit the budget: only this module says "busy"


def test_with_little_memory_the_limit_of_a_request_is_what_the_memory_allows(monkeypatch):
    monkeypatch.setattr(rs, "memory_limit", lambda: 12 * GB)
    app = _app()
    rs.install(app)
    layer = _decompression(app)
    assert (layer.max_decompressed_body_size_mb, layer.max_decoded_bodies_in_flight_mb) == (244, 614)
    guard = _guard_of(app)
    guard.keys = Keys()
    guard.app = Reader()
    for size, status in ((244 * MB, 200), (244 * MB + 1, 413)):
        sent, _ = asyncio.run(_call(guard, _scope(headers=[_key("a"), _length(size)]), _body(b"x")))
        assert _status(sent) == status
    assert "The limit for this request is 244 MB." in _error(sent)["message"]


def test_the_operators_own_limit_on_unpacked_bodies_stays():
    app = _app(get_max_request_size_mb=lambda: 300)
    rs.install(app)
    for _ in range(2):
        layer = _decompression(app)
        assert layer.get_max_request_size_mb() == 300  # the operator's own limit stays


async def test_a_signed_request_may_unpack_to_its_own_limit_only():
    app = _app()
    rs.install(app)
    seen = {}

    async def ask(name, operator, headers):
        async def inner(scope, receive, send):
            seen[name] = rs.UnpackedLimit(lambda: operator)()

        await _call(_guard(inner, limits=rs.LIMITS, total=GB, signed_total=GB), _scope(headers=headers))

    await asyncio.gather(
        ask("signed", None, [SIGNED, GZIP]),
        ask("key", None, [_key("a"), GZIP]),
        ask("operator", 10, [SIGNED, GZIP]),
        ask("operator, larger", 100, [SIGNED, GZIP]),
        ask("not a limit", 0, [SIGNED, GZIP]),
        ask("small", None, []),
    )
    assert seen == {
        "signed": 64, "key": None, "operator": 10, "operator, larger": 64, "not a limit": 64, "small": None
    }  # fmt: skip


def test_the_number_of_workers_is_read_when_the_server_builds_the_stack(monkeypatch):
    """LiteLLM's command line sets it after it has imported the application."""
    monkeypatch.setattr(rs, "memory_limit", lambda: 50 * GB)
    monkeypatch.delenv("NUM_WORKERS", raising=False)
    app = _app()
    rs.install(app)
    monkeypatch.setenv("NUM_WORKERS", "2")
    guard = _guard_of(app)
    assert guard.budget.total + guard.signed_memory.total == 22 * GB


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (
            64 * GB,
            "request bodies: 2443 MB at a time and 512 MB each with a key, 256 MB and 64 MB signed without one "
            "(memory limit of the container: 65536 MB)",
        ),
        (
            32 * GB,
            "request bodies: 954 MB at a time and 512 MB each with a key, 256 MB and 64 MB signed without one "
            "(memory limit of the container: 32768 MB)",
        ),
        (
            None,
            "request bodies: 768 MB at a time and 512 MB each with a key, 256 MB and 64 MB signed without one "
            "(memory limit of the container: not known)",
        ),
        (
            12 * GB,
            "request bodies: 244 MB at a time and 244 MB each with a key, 34 MB and 34 MB signed without one "
            "(memory limit of the container: 12288 MB). The memory does not allow the full 512 MB for one request",
        ),
    ],
)
def test_the_start_check_says_what_requests_may_have(monkeypatch, limit, expected):
    app = _app()
    rs.install(app)
    monkeypatch.setattr(rs, "memory_limit", lambda: limit)
    assert rs.assert_installed(app) == expected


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
    app.user_middleware.append(Middleware(_guard))
    with pytest.raises(RuntimeError, match="Other"):
        rs.assert_installed(app)


def test_the_start_check_refuses_two_of_them():
    app = _app()
    rs.install(app)
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: _guard(build())
    with pytest.raises(RuntimeError, match="not installed"):
        rs.assert_installed(app)


def test_a_body_is_counted_right_inside_litellms_decompression():
    app = _app()
    for name in ("size", "back", "front", "size"):
        _INSTALLS[name](app)
    for _ in range(2):
        order = _order(app)
        assert order[order.index("RequestBodyDecompressionMiddleware") + 1] == "RequestContentMiddleware"
        assert order.count("RequestContentMiddleware") == 1


@pytest.mark.parametrize("change", ["missing", "further in", "twice"])
def test_the_start_check_refuses_an_application_that_does_not_count_its_bodies(change):
    app = _app()
    rs.install(app)
    build = app.build_middleware_stack

    def changed():
        stack = build()
        unpacking = next(layer for layer in rs._layers(stack) if type(layer).__name__ == _UNPACKING)
        counting = unpacking.app
        if change == "missing":
            unpacking.app = counting.app
        elif change == "further in":
            unpacking.app = Other(counting)
        else:
            counting.app = rs.RequestContentMiddleware(counting.app)
        return stack

    app.build_middleware_stack = changed
    with pytest.raises(RuntimeError, match="count"):
        rs.assert_installed(app)


@pytest.mark.parametrize("limit", [50.0, 511.0, 513.0, None])
def test_the_start_check_refuses_another_limit_on_a_decompressed_body(limit):
    """A request has one limit, whether it is sent compressed or not."""
    app = _app()
    rs.install(app)
    build = app.build_middleware_stack

    def changed():
        stack = build()
        layer = stack
        while type(layer).__name__ != "RequestBodyDecompressionMiddleware":
            layer = layer.app
        layer.max_decompressed_body_size_mb = limit
        return stack

    app.build_middleware_stack = changed
    with pytest.raises(RuntimeError, match="512 MB"):
        rs.assert_installed(app)


def test_the_start_check_refuses_an_application_without_litellms_decompression():
    app = FastAPI()
    rs.install(app)
    with pytest.raises(RuntimeError, match="512 MB"):
        rs.assert_installed(app)


# --- the real proxy under uvicorn --------------------------------------------------------------------

_PROBE = textwrap.dedent(
    r"""
    import gzip, json, os, socket, threading, time
    from datetime import datetime, timedelta, timezone
    import litellm.proxy.proxy_server as proxy_server
    import uvicorn
    import kubetee_client_e2ee, kubetee_error_text, kubetee_gamma_hotkey_bindings, kubetee_request_size
    from litellm.proxy.utils import hash_token
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    app = proxy_server.app
    kubetee_request_size.assert_installed(app)
    kubetee_error_text.assert_installed(app)
    kubetee_gamma_hotkey_bindings.assert_installed(app)
    report = {"layers": [type(layer).__name__ for layer in kubetee_request_size.built_layers(app)]}

    MASTER = "sk-unit-request-size"
    proxy_server.master_key = MASTER
    proxy_server.general_settings["master_key"] = MASTER

    class NoDatabase:
        "Stands where the database client stands; every call answers nothing."
        def __getattr__(self, name): return NoDatabase()
        async def __call__(self, *args, **kwargs): return None

    PAST = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    KEYS = {"sk-unit-good": {}, "sk-unit-blocked": {"blocked": True}, "sk-unit-expired": {"expires": PAST}}
    ROWS = {hash_token(key): {"token": hash_token(key), **fields} for key, fields in KEYS.items()}
    lookups = []

    async def find_for_auth(self, hashed_token, *, use_writer=False):
        lookups.append(hashed_token)
        if hashed_token == hash_token("sk-unit-store-down"):
            raise ConnectionError("no answer")
        return ROWS.get(hashed_token)

    VerificationTokenRepository.find_for_auth = find_for_auth
    proxy_server.prisma_client = NoDatabase()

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
                    "request_id": answer.get("x-litellm-call-id"), "connection": answer.get("connection"),
                    "retry_after": answer.get("retry-after")}

    MB = 1024 * 1024
    JSON = ("content-type", "application/json")
    FORM = ("content-type", "multipart/form-data; boundary=xyz")
    CHUNKED = ("transfer-encoding", "chunked")
    CHAT = "/v1/chat/completions"

    def key(value):
        return ("authorization", "Bearer " + value)

    def length(size):
        return ("content-length", str(size))

    def chunked(total, first=b""):
        "``first``, then ``total`` bytes, in chunked transfer coding."
        for piece in (first, *(b" " * MB for _ in range(total // MB))):
            if piece:
                yield b"%x\r\n" % len(piece) + piece + b"\r\n"
        yield b"0\r\n\r\n"

    # Without a key: refused on the headers, before a byte of the body is sent.
    HUGE = length(100 * MB)
    for name, path, headers in (
        ("chat", CHAT, [JSON]), ("messages", "/v1/messages", [JSON]), ("admin", "/key/generate", [JSON]),
        ("unknown_route", "/no/such/route", [JSON]), ("expect", CHAT, [JSON, ("expect", "100-continue")]),
        ("video", "/v1/videos", [FORM]), ("mcp", "/mcp", [JSON]),
        ("half_signed", CHAT, [JSON, ("x-bittensor-hotkey", "x")]),
        ("encrypted", CHAT, [("content-type", "application/kubetee-e2ee+json")]),
    ):
        report[name] = exchange(path, [*headers, HUGE], wait_first=True)
    small_gzip = gzip.compress(b" " * (50 * MB))
    report["packed"] = exchange(CHAT, [JSON, ("content-encoding", "gzip"), length(len(small_gzip))], wait_first=True)
    report["lookups_without_a_key"] = len(lookups)
    # Counted as it arrives, and a sender that does not wait for the answer still gets it.
    report["sent_whole"] = exchange(CHAT, [JSON, length(60 * MB)], (b" " * MB for _ in range(60)))
    report["chunked"] = exchange(CHAT, [JSON, CHUNKED], chunked(60 * MB))
    part = b'--xyz\r\ncontent-disposition: form-data; name="file"; filename="a.jsonl"\r\n\r\n'
    report["chunked_form"] = exchange("/v1/images/edits", [FORM, CHUNKED], chunked(60 * MB, part))

    # The same answer as LiteLLM's own to a small request with the same key.
    small = json.dumps({"model": "m", "max_tokens": 1, "messages": []}).encode()
    KINDS = {"none": [], "empty": [key("")], "unknown": [key("sk-unit-unknown")], "blocked": [key("sk-unit-blocked")],
             "expired": [key("sk-unit-expired")], "no_key_form": [key("abcdefghijklmnop")]}
    report["same"] = {
        f"{kind} {path}": [
            exchange(path, [JSON, *headers, length(len(small))], [small]),
            exchange(path, [JSON, *headers, HUGE], wait_first=True),
        ]
        for kind, headers in KINDS.items() for path in (CHAT, "/v1/messages")
    }
    report["store_down"] = exchange(CHAT, [JSON, key("sk-unit-store-down"), HUGE], wait_first=True)

    # With a key: LiteLLM answers (there is no such model).
    GOOD = key("sk-unit-good")
    # Part of it does not compress, so that its size decides and not LiteLLM's limit on the ratio.
    content = os.urandom(MB).hex().encode() + b"a" * (70 * MB)
    text = b'{"model":"m","max_tokens":1,"messages":[{"role":"user","content":"' + content + b'"}]}'
    report["key"] = exchange(CHAT, [JSON, GOOD, length(len(text))], [text])
    report["master"] = exchange(CHAT, [JSON, key(MASTER), length(len(text))], [text])
    report["key_chunked"] = exchange(
        CHAT, [JSON, GOOD, CHUNKED], [b"%x\r\n" % len(text) + text + b"\r\n0\r\n\r\n"])
    packed = gzip.compress(text)
    report["key_packed"] = exchange(
        CHAT, [JSON, GOOD, ("content-encoding", "gzip"), length(len(packed))], [packed])
    report["over"] = exchange(CHAT, [JSON, GOOD, length(512 * MB + 1)], wait_first=True)
    expanding = gzip.compress(b" " * (600 * MB), 1)
    report["expanding_bytes"] = len(expanding)
    report["expanding"] = exchange(CHAT, [JSON, GOOD, ("content-encoding", "gzip"), length(len(expanding))], [expanding])
    twice = gzip.compress(small_gzip)
    report["packed_twice"] = exchange(
        CHAT, [JSON, GOOD, ("content-encoding", "gzip, gzip"), length(len(twice))], [twice])
    # LiteLLM's own, smaller limit of a route.
    report["skill_upload"] = exchange("/skill-hub/skills/upload", [FORM, GOOD, length(12 * MB)], wait_first=True)

    # A request the client encrypted: the same limits, and it is opened further in.
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    ENCRYPTED = ("content-type", "application/kubetee-e2ee+json")
    pod = kubetee_client_e2ee.PodKey.from_private(X25519PrivateKey.generate())
    kubetee_client_e2ee._POD_KEY = pod
    content_key = os.urandom(32)
    sealed = kubetee_client_e2ee.seal_request(
        text, {pod.kid: pod.private.public_key()}, method="POST", path=CHAT, ts=str(int(time.time())), content_key=content_key)
    answer = exchange(CHAT, [ENCRYPTED, GOOD, length(len(sealed))], [sealed])
    member = lambda name: kubetee_client_e2ee.b64url_decode(answer["body"][name])
    inside = kubetee_client_e2ee.open_record(content_key, member("salt"), 1, True, member("data"))
    report["encrypted_key"] = {"bytes": len(sealed), "status": answer["status"], "inside": inside.decode("utf-8", "replace")}
    report["encrypted_over"] = exchange(CHAT, [ENCRYPTED, GOOD, length(512 * MB + 1)], wait_first=True)
    report["encrypted_chunked"] = exchange(CHAT, [ENCRYPTED, CHUNKED], chunked(60 * MB))

    # Signed with a hotkey and without a key.
    import kubetee_gamma_hotkey_auth as auth

    def signed(signature="0x01", receiver="5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE"):
        values = {name.decode(): "1" for name in auth._BT_REQUIRED_HEADERS}
        values["x-bittensor-version"] = str(auth.bt.http_auth.VERSION)
        values["x-bittensor-signature"] = signature
        values["x-bittensor-receiver"] = receiver
        return list(values.items())

    report["signed_small"] = exchange(CHAT, [JSON, *signed(), length(len(small))], [small])
    medium = b'{"model":"m","messages":[{"role":"user","content":"' + b"a" * (20 * MB) + b'"}]}'
    report["signed"] = exchange(CHAT, [JSON, *signed(), length(len(medium))], [medium])
    report["signed_wrong"] = exchange(CHAT, [JSON, *signed("0x00"), length(len(medium))], [medium])
    report["signed_over"] = exchange(CHAT, [JSON, *signed(), length(65 * MB)], wait_first=True)
    report["signed_chunked"] = exchange(CHAT, [JSON, CHUNKED, *signed()], chunked(70 * MB))
    report["encrypted_signed_over"] = exchange(CHAT, [ENCRYPTED, *signed(), length(65 * MB)], wait_first=True)
    report["signed_elsewhere"] = exchange(CHAT, [JSON, *signed(receiver="5another"), HUGE], wait_first=True)
    report["signed_no_version"] = exchange(CHAT, [JSON, *signed()[1:], HUGE], wait_first=True)
    # About 70 times smaller on the wire: the size decides, not LiteLLM's limit on the ratio.
    large = gzip.compress(os.urandom(MB) + b" " * (70 * MB))
    report["signed_packed"] = exchange(
        CHAT, [JSON, ("content-encoding", "gzip"), *signed(), length(len(large))], [large])

    # Small requests are LiteLLM's to answer, without a lookup by this layer.
    before = len(lookups)
    report["small"] = exchange(CHAT, [JSON, length(len(small))], [small])
    report["small_lookups"] = len(lookups) - before
    report["models"] = exchange("/v1/models", [key(MASTER)], method="GET")

    # What an ordinary client sees: the refusal, and then a working connection.
    import httpx
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
        first = client.post(CHAT, content=b" " * (51 * MB), headers={"content-type": "application/json"})
        second = client.get("/v1/models", headers={"authorization": "Bearer " + MASTER})
        report["client"] = [first.status_code, first.json(), second.status_code]

    report["counts"] = sorted("/".join(pair) for pair in kubetee_request_size.refusal_counts())
    from prometheus_client import generate_latest
    report["metrics"] = [line for line in generate_latest().decode().splitlines() if "kubetee_request_body" in line]
    server.should_exit = True
    print("REQSIZE " + json.dumps(report))
    """
)

_FACTORY_MODULE = textwrap.dedent(
    """
    import httpx

    async def _verify(method, target, headers, body):
        if headers["x-bittensor-signature"] != "0x01":
            raise RuntimeError("not verified")
        return "5Client"

    def build():
        return {
            "verify_identity": _verify,
            "key_for_hotkey": lambda hotkey: "sk-unit-good",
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


def _unknown_model(answer):
    """LiteLLM read the body, checked the key and looked for the model."""
    assert answer["status"] == "400" and "Invalid model name" in json.dumps(answer["body"]), answer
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
    assert layers[layers.index("RequestBodyDecompressionMiddleware") + 1] == "RequestContentMiddleware"
    assert layers.index("GammaHotkeyMiddleware") < layers.index("RequestContentMiddleware")


@pytest.mark.parametrize(
    "case",
    ["chat", "messages", "admin", "unknown_route", "expect", "video", "mcp", "half_signed", "encrypted", "packed"]
    + ["signed_elsewhere", "signed_no_version"],
)
def test_real_proxy_refuses_without_a_key_before_the_body_is_sent(report, case):
    answer = report[case]
    assert (answer["status"], answer["sent"], answer["connection"]) == ("401", 0, "close"), answer
    assert answer["body"]["error"]["message"] == MISSING


def test_real_proxy_reads_no_key_where_none_was_sent(report):
    assert report["lookups_without_a_key"] == 0


@pytest.mark.parametrize("case", ["sent_whole", "chunked", "chunked_form"])
def test_real_proxy_stops_reading_a_body_that_is_sent_without_a_key(report, case):
    assert report[case]["status"] == "401" and report[case]["body"]["error"]["message"] == MISSING
    assert report[case]["sent"] < 30 * MB, report[case]["sent"]  # the rest is what the sockets hold


@pytest.mark.parametrize("path", [CHAT, "/v1/messages"])
@pytest.mark.parametrize("kind", ["none", "empty", "unknown", "blocked", "expired", "no_key_form"])
def test_real_proxy_gives_the_answer_litellm_gives_to_a_small_request(report, kind, path):
    small, large = report["same"][f"{kind} {path}"]
    assert small["status"] == large["status"] == "401" and large["sent"] == 0
    ours, theirs = large["body"]["error"], small["body"]["error"]
    for error in (ours, theirs):
        error.pop("request_id")
        error.pop("litellm_error_type", None)
    if kind == "expired":  # the text ends with the time of the request; LiteLLM names part of the key as param
        ours["message"], theirs["message"] = (e["message"].split(" and current time ")[0] for e in (ours, theirs))
        ours["message"], theirs["message"] = (m["message"].split("Key Expiry time ")[0] for m in (ours, theirs))
        assert ours.pop("param", None) is None and "expired" in ours["message"].lower()
        theirs.pop("param", None)
    if kind == "no_key_form":  # LiteLLM's text shows part of what was sent
        assert "Received=" in theirs.pop("message") and "sk-" in ours.pop("message")
    assert ours == theirs


def test_real_proxy_when_the_key_store_does_not_answer(report):
    answer = report["store_down"]
    assert answer["status"] == "503" and answer["sent"] == 0 and int(answer["retry_after"]) > 0
    assert answer["body"]["error"]["code"] == "key_check_unavailable"


@pytest.mark.parametrize("case", ["key", "master", "key_chunked", "key_packed"])
def test_real_proxy_reads_a_large_body_with_a_key(report, case):
    assert _unknown_model(report[case])


def test_real_proxy_limit_with_a_key(report):
    assert report["over"]["status"] == "413" and report["over"]["sent"] == 0
    assert report["over"]["body"]["error"]["message"] == (
        "Request body is too large. The limit for this request is 512 MB."
    )


def test_real_proxy_compressed_bodies_with_a_key(report):
    assert report["expanding_bytes"] < 4 * MB
    assert report["expanding"]["status"] == "413", report["expanding"]
    # Two encodings are not unpacked at all: the body is read as it is and is not JSON.
    assert report["packed_twice"]["status"] == "400", report["packed_twice"]


def test_real_proxy_signed_requests(report):
    """The signature covers the body, so it can only be checked after the body was read."""
    assert _unknown_model(report["signed_small"])
    assert _unknown_model(report["signed"])
    assert report["signed_wrong"]["status"] == "503"  # read, and then refused by the signature check
    for case in ("signed_over", "signed_chunked"):
        assert report[case]["status"] == "413"
        assert "The limit for this request is 64 MB." in report[case]["body"]["error"]["message"]
    assert report["signed_over"]["sent"] == 0
    assert report["signed_packed"]["status"] == "413"
    assert "64 MB when decoded" in report["signed_packed"]["body"]["error"]["message"]


def test_real_proxy_keeps_the_smaller_limits(report):
    assert report["skill_upload"]["status"] == "413"
    assert "11 MB" in json.dumps(report["skill_upload"]["body"])


def test_real_proxy_encrypted_requests_have_the_limits_of_plain_ones(report):
    """With a key a large document is opened and LiteLLM answers it. Without one it is refused on the headers
    (``encrypted`` above) or as soon as more than 1 MB has arrived, and a signature alone opens up to 64 MB."""
    opened = report["encrypted_key"]
    assert opened["bytes"] > 90 * MB and opened["status"] == "400" and "Invalid model name" in opened["inside"], opened
    assert report["encrypted_over"]["status"] == "413" and report["encrypted_over"]["sent"] == 0
    assert "The limit for this request is 512 MB." in report["encrypted_over"]["body"]["error"]["message"]
    assert report["encrypted_chunked"]["status"] == "401"
    assert report["encrypted_chunked"]["body"]["error"]["message"] == MISSING
    assert report["encrypted_signed_over"]["status"] == "413" and report["encrypted_signed_over"]["sent"] == 0
    assert "The limit for this request is 64 MB." in report["encrypted_signed_over"]["body"]["error"]["message"]


def test_real_proxy_answers_normal_requests(report):
    assert report["small"]["status"] == "401" and report["small_lookups"] == 0
    assert report["models"]["status"] == "200", report["models"]


def test_real_proxy_client_gets_the_answer(report):
    status, body, following = report["client"]
    assert status == 401 and body["error"]["message"] == MISSING
    assert following == 200


def test_real_proxy_counts_its_refusals(report):
    for pair in ("no_key/to_512_mb", "no_key/compressed", "unusable_key/to_512_mb", "too_large/over_512_mb"):
        assert pair in report["counts"]
    assert any('reason="no_key"' in line for line in report["metrics"]), report["metrics"]


def test_real_proxy_logs_no_failure_and_no_key(report):
    assert "Exception in ASGI application" not in report["output"]
    for key in ("sk-unit-good", "sk-unit-unknown", "sk-unit-store-down"):
        assert key not in report["output"]
