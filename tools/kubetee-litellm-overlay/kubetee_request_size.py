# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A large request body is read for a caller with a usable key, up to 512 MB, and when there is memory for it.

The unit is LiteLLM's: 1 MB is 1024 * 1024 bytes. The rules, on every HTTP route:

- **Up to 1 MB** (``FREE_MB``) and not compressed: passed as it is, with no key
  lookup. LiteLLM checks the key, as always.
- **Anything larger, and every body with a ``Content-Encoding``:** the key is
  checked from the headers first. The size is the ``Content-Length``, and the
  count of what arrives when there is no usable one: the piece that passes 1 MB
  waits for the check and does not reach the application without it.
- **With a usable key:** up to 512 MB (``MAX_REQUEST_MB``), the largest request a
  provider documents. A provider with a smaller limit answers for itself.
- **Signed with a hotkey (btauth/1) and without a key:** up to 64 MB
  (``SIGNED_MB``). The signature covers the body, so it is verified after reading.
  Only a complete set of headers that names this gateway as the receiver counts.

The key check is LiteLLM's: its precedence of headers (``get_api_key``), its
cache and its key table (``get_key_object``). It proves that the key exists, is
not blocked and has not expired. Budgets, models and routes stay LiteLLM's to
check further in. Virtual keys and the master key count; a token of another kind
(JWT, an MCP sign-in session) opens requests of up to 1 MB only.

Memory. A request reserves the memory LiteLLM may need for its body from a budget
of the process, before the body is read, and gives it back when the request ends,
a streamed answer included. The budget is the memory limit of the container less
6 GiB, divided by the number of worker processes. What a body reserves
(``Rates``, from measurements):

- **For each byte of its size** 22 bytes, enough for any text. When all of the
  body has arrived and is plain ASCII, as an image in base64 is, 10 bytes.
- **For each object, array and further entry in its JSON** what LiteLLM makes of
  one. They are counted as the body arrives, also in a string that holds JSON
  itself, and the reservation grows when they need more than was reserved. A body
  that needs more than half of the part it is held in, and more than a text of the
  whole limit, is too large whatever its size. In a form the text fields count the
  same way, and what is in a file at a lower rate.

They are counted right inside LiteLLM's decompression, before anything reads the
body as JSON (``RequestContentMiddleware``): in what a compressed body unpacks to,
and once more in what client encryption opens (``room_for``).

When the budget is too small for a request of 512 MB of text, the limit of a
request is what it allows, and the start check says so. What ended requests may
have left in reference cycles is collected before that memory is given out again.
The budget has two parts that never borrow from each other:

- **Requests with a key.** When the part is taken, a request waits up to 20
  seconds without its body being read, in the order of arrival. One key holds at
  most half. A larger request starts when no other one runs, and then the key's
  other requests go behind those of the keys that wait; a key's own requests are
  never the reason for another key to wait. A body without a length reserves in
  steps of 4 MB.
- **Signed requests without a key:** at most 256 MB (``SIGNED_TOTAL_MB``) together,
  first come, first served. btauth/1 signs a hash of the body, and no header
  carries that hash, so nothing is proven before the body was read. Until then a
  request holds only what has arrived, not what it declares; its headers alone
  hold nothing. One that finds no room is refused at once.

The limit of this: somebody without a key can fill that second part, and other
signed requests over 1 MB are then refused. Requests with a key, and all requests
of up to 1 MB, are not affected. The part is not shared out by caller: the hotkey
a request names is not verified yet, and no client address is used, because
behind a TLS pass-through proxy none can be trusted.

A compressed body reserves its own size, and before its last piece is passed on
the size LiteLLM may unpack it to: the smallest of the limit, 200 times what was
received and the size the data declares (LiteLLM holds the data to it).

Time. A body that holds memory has to arrive within 60 seconds (``BODY_READ_S``) of
waiting for the client; the wait for room does not count. A signed one without a
key has 12 seconds (``SIGNED_READ_S``), as long as btauth/1 accepts its signature:
that is checked after the body was read, so one that takes longer is refused in
any case. Every 4 MB of it, and what is left at its end, must arrive within 5
seconds (``SIGNED_STEP_READ_S``).

LiteLLM's limits on an unpacked body are set here when the application is built,
to the same figures (512 MB, and 64 MB for a signed request without a key) and to
the budget of the process. LiteLLM's own smaller limits (11 MB on the Skills Hub
uploads) apply after this one, further in. A request the client encrypted
(``kubetee_client_e2ee``) has the limits of a plain one, on the size of its document.
Opening it takes at most 2.8 of the 22 bytes reserved for each of its size.

Refusals, in the error shape of the route (Anthropic's on ``/v1/messages`` and
``/anthropic/*``, OpenAI's elsewhere), with fixed texts:

- 401: no usable key, in the words LiteLLM uses, without any part of the key.
- 408 ``request_timeout``: the body did not arrive in time.
- 413 ``request_too_large``: over the limit, which the text names.
- 503 with ``Retry-After``: ``gateway_busy``, no memory within the 20 seconds, or
  too much of it asked for by signed requests; ``key_check_unavailable``, the key
  table did not answer.

When the body was not read to its end the answer closes the connection. A read
that is refused raises a 413 ``HTTPException`` in the application, the one error
LiteLLM's body readers let through; whatever the application answers to it is
replaced by the refusal. If its answer had already begun, the exception ends the
request and the server closes the connection. At the end of a request the server's
callables are let go: a server may keep the connection open for as long as an
exception still refers to them.

Refusals are counted (``kubetee_request_body_refusals_total``) and logged, at most
once a minute for each reason and size class. Nothing of a request or a key is.

Order: right inside the client error text middleware, which must be the
outermost one (it reads no body; it adds the request id to the answer), and
outside everything else: btauth/1, LiteLLM's decompression and authentication,
client encryption. The place is set when the stack is built, so a middleware
that is added later does not end up outside.

Always on; the limits are constants of this file, not settings.
``sitecustomize`` installs it once ``litellm.proxy.proxy_server`` is imported,
and ``kubetee-entrypoint.sh`` refuses to start when it is missing or not in its
place.
"""

from __future__ import annotations

import asyncio
import bisect
import codecs
import functools
import gc
import itertools
import json
import logging
import math
import os
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Protocol

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
MB: Final = 1024 * 1024
GB: Final = 1024 * MB
FREE_MB: Final = 1
MAX_REQUEST_MB: Final = 512
SIGNED_MB: Final = 64
SIGNED_TOTAL_MB: Final = 256
STEP_MB: Final = 4
WAIT_S: Final = 20.0
BODY_READ_S: Final = 60.0
SIGNED_READ_S: Final = 12.0
SIGNED_STEP_READ_S: Final = 5.0
RETRY_AFTER_S: Final = 5

# The budget of a process: see the module text. Without a readable limit the container may have any size.
MEMORY_KEPT_BYTES: Final = 6 * GB
UNKNOWN_MEMORY_BUDGET_BYTES: Final = 22 * GB

_STATE_FLAG: Final = "kubetee_request_size_installed"
_ERROR_TEXT_MIDDLEWARE: Final = "ErrorTextMiddleware"
_DECOMPRESSION_MIDDLEWARE: Final = "RequestBodyDecompressionMiddleware"
_SIGNATURE_MIDDLEWARE: Final = "GammaHotkeyMiddleware"
# The layers that may sit outside this one: Starlette's own and the error text one. Neither reads a body.
_OUTSIDE: Final = ("ServerErrorMiddleware", _ERROR_TEXT_MIDDLEWARE)
# A declared length with more digits than this is over any limit; int() refuses very long ones.
_MAX_DIGITS: Final = 18
# Enough of both ends of a compressed body for the size it declares: a zstd header, a gzip trailer.
_SAMPLE_BYTES: Final = 64
# A body is counted in pieces of this size, and the event loop gets its turn between them.
_BLOCK_BYTES: Final = 64 * 1024
# The document of client encryption (kubetee_client_e2ee.CONTENT_TYPE).
_ENCRYPTED_TYPE: Final = "application/kubetee-e2ee+json"
_LOG_EVERY_S: Final = 60.0
_METRIC: Final = "kubetee_request_body_refusals"
_log: Final = logging.getLogger("kubetee.request_size")


@dataclass(frozen=True, slots=True)
class Limits:
    """In bytes: a body that needs no proof, one with a usable key, a signed one without a key, a step of growth."""

    free: int = FREE_MB * MB
    request: int = MAX_REQUEST_MB * MB
    signed: int = SIGNED_MB * MB
    step: int = STEP_MB * MB


LIMITS: Final = Limits()


@dataclass(frozen=True, slots=True)
class Times:
    """Seconds of waiting for the client: a body with a key, a signed one without, and each step of a signed one."""

    body: float = BODY_READ_S
    signed: float = SIGNED_READ_S
    signed_step: float = SIGNED_STEP_READ_S


TIMES: Final = Times()


# --- the refusals -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Refusal:
    status: int
    reason: str
    message: str
    type: str
    code: str
    param: str | None = None


_ANTHROPIC_TYPES: Final[Mapping[int, Any]] = MappingProxyType(
    {401: "authentication_error", 408: "timeout_error", 413: "request_too_large", 503: "overloaded_error"}
)
KEY_CHECK_UNAVAILABLE: Final = Refusal(
    status=503,
    reason="key_check_unavailable",
    message="The API key cannot be checked right now, which a large or compressed request needs. Try again shortly.",
    type="overloaded_error",
    code="key_check_unavailable",
)
_BUSY: Final = Refusal(
    status=503,
    reason="busy",
    message="The gateway is handling too many large requests right now. Try again shortly.",
    type="overloaded_error",
    code="gateway_busy",
)
_SIGNED_BUSY: Final = Refusal(
    status=503,
    reason="signed_busy",
    message="Too many large signed requests without an API key right now. Try again shortly, or send an API key.",
    type="overloaded_error",
    code="gateway_busy",
)
_TOO_SLOW: Final = Refusal(
    status=408,
    reason="too_slow",
    message="The request body did not arrive in time.",
    type="invalid_request_error",
    code="request_timeout",
)


def unauthorized(
    message: str, *, reason: str = "unusable_key", type: str = "auth_error", param: str | None = None
) -> Refusal:
    return Refusal(status=401, reason=reason, message=message, type=type, code="401", param=param)


def _too_large(limit: int) -> Refusal:
    return Refusal(
        status=413,
        reason="too_large",
        message=f"Request body is too large. The limit for this request is {limit // MB} MB.",
        type="invalid_request_error",
        code="request_too_large",
    )


_TOO_MANY_VALUES: Final = Refusal(
    status=413,
    reason="too_many_values",
    message="Request body is too large. It holds more separate values (messages, objects, list entries) than the "
    "gateway has memory for in one request. Send fewer of them in a request.",
    type="invalid_request_error",
    code="request_too_large",
)

# LiteLLM's own texts for a small request with the same key, but for the third, which shows part of the key.
_NO_KEY: Final = unauthorized("Authentication Error, No api key passed in.", reason="no_key")
_MALFORMED_KEY: Final = unauthorized(
    "Authentication Error, Malformed API Key passed in. Ensure Key has `Bearer ` prefix."
)
_NOT_A_KEY: Final = unauthorized("LiteLLM Virtual Key expected. A key starts with 'sk-'.")
_BLOCKED_KEY: Final = unauthorized(
    "Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin."
)

_counts: Final[Counter[tuple[str, str]]] = Counter()
_logged_at: Final[dict[tuple[str, str], float]] = {}


def size_class(size: int, encoded: bool) -> str:
    if encoded:
        return "compressed"
    if size > MAX_REQUEST_MB * MB:
        return "over_512_mb"
    return "to_64_mb" if size <= SIGNED_MB * MB else "to_512_mb"


@functools.lru_cache(maxsize=1)
def _prometheus() -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PrometheusCounter

        found: Final = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{_METRIC}_total")
        return found or PrometheusCounter(
            _METRIC, "Requests refused for their body, by reason and size class.", ["reason", "size"]
        )
    except Exception:  # noqa: BLE001 -- no metrics library in this process: the in-memory counter stays
        return None


def _record(reason: str, size: str) -> None:
    """Count one refusal and log it now and then: a fixed reason and a size class, nothing else."""
    key: Final = (reason, size)
    _counts[key] += 1
    counter: Final = _prometheus()
    if counter is not None:
        try:
            counter.labels(reason=reason, size=size).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure never reaches a request
            pass
    now: Final = time.monotonic()
    if now - _logged_at.get(key, -_LOG_EVERY_S) >= _LOG_EVERY_S:
        _logged_at[key] = now
        _log.warning("kubetee request size: refused reason=%s size=%s count=%d", reason, size, _counts[key])


def refusal_counts() -> Mapping[tuple[str, str], int]:
    """(reason, size class) -> refusals since the process started."""
    return dict(_counts)


# --- who is calling -----------------------------------------------------------------

MASTER_KEY_HOLDER: Final = "master key"
_SIGNED_HOLDER: Final = "signed requests"

# The name a usable key holds its memory under, or the refusal.
KeyCheck = Callable[[Mapping[str, Any]], Awaitable["str | Refusal"]]
SignedCheck = Callable[[Mapping[str, Any]], bool]


async def _presented_key(request: Any) -> str | None:
    """The key of a request as LiteLLM reads it from the headers; None without one."""
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import user_api_key_auth as auth
    from litellm.proxy.auth.auth_utils import get_request_route

    settings: Final = proxy_server.general_settings_view()
    endpoints: Final[Any] = settings.get("pass_through_endpoints")
    route: Final = get_request_route(request)
    found, _ = auth.get_api_key(
        custom_litellm_key_header=await auth.custom_litellm_key_header(request),
        api_key=await auth.api_key_header(request),
        azure_api_key_header=await auth.azure_api_key_header(request),
        anthropic_api_key_header=await auth.anthropic_api_key_header(request),
        google_ai_studio_api_key_header=await auth.google_ai_studio_api_key_header(request),
        azure_apim_header=await auth.azure_apim_header(request),
        pass_through_endpoints=endpoints,
        route=route,
        request=request,
    )
    configured: Final = auth._configured_request_auth_header(request, settings)
    key: Final = found if configured is None else auth.get_api_key_from_custom_header(request, configured)
    return auth.pass_through_key(request, route, endpoints, key or "") or key


def _expiry(expires: datetime | str) -> datetime:
    """As LiteLLM reads it: without a zone it is UTC. One that cannot be read has passed."""
    try:
        at: Final = expires if isinstance(expires, datetime) else datetime.fromisoformat(expires)
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)
    return at if at.utcoffset() is not None else at.replace(tzinfo=timezone.utc)


async def litellm_key(scope: Mapping[str, Any]) -> str | Refusal:
    """LiteLLM's check of the key in the headers, up to the point where it needs the body."""
    from starlette.requests import Request

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException, hash_token
    from litellm.proxy.auth.auth_checks import get_key_object
    from litellm.proxy.auth.user_api_key_auth import _is_master_key

    try:
        key: Final = await _presented_key(Request(dict(scope)))
    except Exception:  # noqa: BLE001 -- a header that LiteLLM's readers cannot decode holds no key
        return _MALFORMED_KEY
    if key is None:
        return _NO_KEY
    if not key:
        return _MALFORMED_KEY
    if _is_master_key(key):
        return MASTER_KEY_HOLDER
    if not key.startswith("sk-"):
        return _NOT_A_KEY
    token: Final = hash_token(key)
    try:
        row: Final = await get_key_object(
            hashed_token=token,
            prisma_client=proxy_server.prisma_client,
            user_api_key_cache=proxy_server.user_api_key_cache,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
        )
    except ProxyException as error:
        if str(error.code) != "401":
            return KEY_CHECK_UNAVAILABLE
        return unauthorized(error.message, type=error.type, param=error.param)
    except Exception:  # noqa: BLE001 -- no answer from the key table says nothing about the key
        return KEY_CHECK_UNAVAILABLE
    if row.blocked is True:
        return _BLOCKED_KEY
    now: Final = datetime.now(timezone.utc)
    if row.expires is not None and _expiry(row.expires) < now:
        return unauthorized(
            f"Authentication Error - Expired Key. Key Expiry time {row.expires} and current time {now}",
            type="expired_key",
        )
    return token


def _layers(app: Any) -> list[Any]:
    layers: Final[list[Any]] = []
    layer = app
    while layer is not None and all(layer is not seen for seen in layers):
        layers.append(layer)
        layer = getattr(layer, "app", None)
    return layers


def signed_by(app: Any) -> SignedCheck:
    """Whether a request has the complete headers of a btauth/1 signature for this gateway: the layer that
    verifies it, further in, says what that is. Without that layer nothing does."""
    layer: Final = next((found for found in _layers(app) if type(found).__name__ == _SIGNATURE_MIDDLEWARE), None)

    def signed(scope: Mapping[str, Any]) -> bool:
        if layer is None:
            return False
        headers: Final = scope.get("headers") or []
        receiver: Final = dict(headers).get(b"x-bittensor-receiver")
        return receiver == layer.receiver_hotkey.encode("ascii") and layer._valid_bt_header_shape(headers)

    return signed


# --- the memory a body takes -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Parts:
    """Bytes of memory for each part of a JSON text: an object, an array, and a comma, which is every further item."""

    object: int
    array: int
    item: int


@dataclass(frozen=True, slots=True)
class Rates:
    """What a body takes, from its arrival until its answer has been logged: upper bounds of what was measured on
    LiteLLM's routes for chat, messages, responses, completions and embeddings."""

    byte: int = 22
    plain_byte: int = 10  # when the whole body is ASCII, without a \u escape
    packed_byte: int = 3  # of a compressed body, which is kept beside what it unpacks to
    body: Parts = Parts(object=3200, array=800, item=1150)
    arguments: Parts = Parts(object=450, array=220, item=100)  # of a tool call: a string that holds JSON
    text: Parts = Parts(object=230, array=120, item=48)  # another string that holds JSON
    file: Parts = Parts(object=1000, array=400, item=80)  # of a file in a form: a batch is read record by record


RATES: Final = Rates()

# The members whose text stays a text: those of the routes, and what the file tools of common agents write. LiteLLM reads
# the text of a tool's result as JSON for some providers, and lets it go. The text of a member that is not named here may
# become a part of the request: ``metadata`` does.
_ARGUMENTS: Final = b"arguments"
_TEXTS: Final = frozenset(
    b"content input instructions output prompt system text thinking "
    b"code file_text new_str new_string old_str old_string".split()
)

# In place of an escaped backslash and an escaped quote. JSON has neither byte.
_BACKSLASH: Final = b"\x01"
_QUOTE: Final = b"\x02"
_ESCAPED_ASCII: Final = re.compile(rb"\\u00([0-7][0-9a-fA-F])")
_CUT_ESCAPE: Final = rb"(?:\\(?:u[0-9a-fA-F]{0,3})?)"
_ENDS_IN_ESCAPE: Final = re.compile(_CUT_ESCAPE + rb"\Z")
_ESCAPE_BYTES: Final = 6
# How a string begins that holds JSON. More white space than this in front counts as JSON without a look at the rest.
_BLANK: Final = rb"(?:[ \t\r\n]|\\[tnr]|\\u00(?:20|09|0[aAdD]))"
_BLANKS: Final = _BLANK + rb"{0,64}+"
_JSON_STRING: Final = re.compile(rb'"' + _BLANKS + rb"(?:[\[{]|\\u00[57][bB]|" + _BLANK + rb")")
_BLANK_STRING: Final = re.compile(rb'"' + _BLANKS + _CUT_ESCAPE + rb"?")
_BLANK_BYTES: Final = (64 + 1) * _ESCAPE_BYTES + 1
# Enough of what stands before a string for the name of its member.
_BEFORE_BYTES: Final = 64


@dataclass(slots=True)
class _Tally:
    objects: int = 0
    arrays: int = 0
    items: int = 0

    def add(self, text: bytes) -> None:
        self.objects += text.count(b"{")
        self.arrays += text.count(b"[")
        self.items += text.count(b",")

    def cost(self, rates: Parts) -> int:
        if not (self.objects or self.arrays):
            return 0  # commas alone are a table or a sentence
        return self.objects * rates.object + self.arrays * rates.array + self.items * rates.item


class _JsonText:
    """Counts the parts of a JSON text, block by block. Of the text it keeps a few hundred bytes at most."""

    def __init__(self, parts: _Tally) -> None:
        self._parts: Final = parts
        self._carry = b""  # the end of the last block, when what it means depends on what follows
        self._inside = False  # it ended in a string

    def add(self, block: bytes) -> tuple[bytes, bool]:
        """Count what stands outside its strings. The text it looked at, in which every quote begins or ends a string,
        and whether that text begins inside one."""
        text = self._carry + block
        if b"\\" in text:
            text = text.replace(rb"\\", _BACKSLASH).replace(rb"\"", _QUOTE)
        began: Final = self._inside
        ends: Final = began ^ bool(text.count(b'"') % 2)
        cut: Final = self._cut(text, ends)
        self._carry, text = text[cut:], text[:cut]
        self._inside = ends and not self._carry.startswith(b'"')
        self._parts.add(b"".join(text.split(b'"')[began::2]))
        return text, began

    @staticmethod
    def _cut(text: bytes, inside: bool) -> int:
        """Where the last block has to wait for the next: at a string that is blank so far, or in an escape."""
        quote: Final = text.rfind(b'"', max(0, len(text) - _BLANK_BYTES)) if inside else -1
        if quote >= 0 and _BLANK_STRING.fullmatch(text, quote):
            return quote
        escape: Final = _ENDS_IN_ESCAPE.search(text, max(0, len(text) - _ESCAPE_BYTES))
        return len(text) if escape is None else escape.start()


def _ascii(escape: re.Match[bytes]) -> bytes:
    return bytes.fromhex(escape[1].decode("ascii"))


class Content(Protocol):
    """What a body costs, counted from the bytes of it that have arrived."""

    @property
    def cost(self) -> int:
        """Of a body that has arrived."""

    def cost_at(self, size: int) -> int:
        """The least a body of ``size`` bytes may be given that began like this: the rest may be any text."""

    def add(self, block: bytes) -> None: ...


class _EscapedMarks:
    """Counts the marks a string may hold as an escape (``\\u007b``), where it is not known what is a string."""

    def __init__(self, parts: _Tally) -> None:
        self._parts: Final = parts
        self._last = b""

    def add(self, block: bytes) -> None:
        text: Final = self._last + block.replace(b"\0", b"").lower()
        self._last = text[1 - len(rb"\u007b") :]
        if rb"\u00" in text:
            self._parts.objects += text.count(rb"\u007b")
            self._parts.arrays += text.count(rb"\u005b")
            self._parts.items += text.count(rb"\u002c")


class JsonContent:
    """What a JSON body costs, counted from its text in the order it arrives."""

    def __init__(self, rates: Rates = RATES, *, plain: bool = True) -> None:
        self._rates: Final = rates
        self._size = 0
        self._plain = plain
        self._wide = False  # there was a zero byte: JSON in UTF-16 or 32, or no JSON
        self._last = b""
        self._parts: Final = _Tally()
        self._wide_escapes: Final = _EscapedMarks(self._parts)
        self._arguments: Final = _Tally()
        self._texts: Final = _Tally()
        self._body: Final = _JsonText(self._parts)
        self._string: _JsonText | None = None  # the last block ended in a string that holds JSON
        self._before = b""

    @property
    def cost(self) -> int:
        """Of a body that has arrived."""
        return self._cost(self._size, self._rates.plain_byte if self._plain else self._rates.byte)

    def cost_at(self, size: int) -> int:
        """The least a body of ``size`` bytes may be given that began like this: the rest may be any text."""
        return self._cost(size, self._rates.byte)

    @property
    def values(self) -> int:
        """Of its objects, arrays and items alone."""
        return self._cost(0, 0)

    def _cost(self, size: int, byte: int) -> int:
        rates: Final = self._rates
        text: Final = max(size * byte, size * rates.plain_byte + self._texts.cost(rates.text))
        return text + self._parts.cost(rates.body) + self._arguments.cost(rates.arguments)

    def add(self, block: bytes) -> None:
        self._size += len(block)
        if not self._wide:
            text, zero, _ = block.partition(b"\0")
            self._add_text(text)
            self._wide = bool(zero)
        if self._wide:
            self._plain = False
            self._add_wide(block)

    def _add_wide(self, block: bytes) -> None:
        """An ASCII character has a zero byte on one side there. In a file that is no JSON few of these bytes do."""
        text: Final = self._last + block
        self._last = text[-1:]
        for left, right in ((b"", b"\0"), (b"\0", b"")):
            self._parts.objects += text.count(left + b"{" + right)
            self._parts.arrays += text.count(left + b"[" + right)
            self._parts.items += text.count(left + b"," + right)
        self._wide_escapes.add(block)

    def _add_text(self, block: bytes) -> tuple[bytes, bool]:
        """Count a block of text. What ``_JsonText.add`` gives of it."""
        text, inside = self._body.add(block)
        self._plain = self._plain and block.isascii() and b"\\u" not in text
        if self._string is not None:
            end: Final = text.find(b'"')
            self._read(self._string, text if end < 0 else text[:end])
            if end >= 0:
                self._string = None
        self._read_strings(text, inside)
        self._before = (self._before + text[-_BEFORE_BYTES:])[-_BEFORE_BYTES:]
        return text, inside

    def _read_strings(self, text: bytes, inside: bool) -> None:
        """Count the strings that begin in ``text`` and hold JSON. The last one may go on in the next block."""
        at = 0
        for found in _JSON_STRING.finditer(text):
            quote = found.start()
            inside ^= bool(text.count(b'"', at, quote) % 2)
            at = quote
            if inside:
                continue  # this quote ends a string
            before = text[max(0, quote - _BEFORE_BYTES) : quote]
            string = _JsonText(self._tally_after(before if quote >= _BEFORE_BYTES else self._before + before))
            end = text.find(b'"', quote + 1)
            self._read(string, text[quote + 1 : end if end > 0 else len(text)])
            if end < 0:
                self._string = string

    def _tally_after(self, before: bytes) -> _Tally:
        """Where a string that holds JSON is counted, by the name of its member. One in a list has none and is a text.
        ``before`` is cut: when it does not show what the string is, it counts as a part of the body."""
        name = before.rstrip()
        if name.endswith((b"[", b",", b"{")):
            return self._texts
        if not name.endswith(b":"):
            return self._parts
        name = name[:-1].rstrip()
        name = name[name.rfind(b'"', 0, -1) + 1 : -1]
        if name == _ARGUMENTS:
            return self._arguments
        return self._texts if name in _TEXTS else self._parts

    @staticmethod
    def _read(string: _JsonText, text: bytes) -> None:
        if rb"\u00" in text:
            text = _ESCAPED_ASCII.sub(_ascii, text)
        string.add(text.replace(_QUOTE, b'"').replace(_BACKSLASH, b"\\"))


class FormContent:
    """What a url-encoded form costs: LiteLLM reads the text of some of its fields as JSON."""

    _MARKS: Final = (b"{", b"[", b",")
    _ENCODED: Final = (b"%7b", b"%5b", b"%2c")

    def __init__(self, rates: Rates = RATES) -> None:
        self._rates: Final = rates
        self._size = 0
        self._marks = 0
        self._last = b""  # an encoded mark may arrive in two pieces

    @property
    def cost(self) -> int:
        return self.cost_at(self._size)

    def cost_at(self, size: int) -> int:
        return size * self._rates.byte + self._marks * self._rates.body.object

    def add(self, block: bytes) -> None:
        self._size += len(block)
        text: Final = self._last + block.lower()
        self._last = text[-2:]
        self._marks += sum(map(block.count, self._MARKS)) + sum(map(text.count, self._ENCODED))


class RecordsContent(JsonContent):
    """The JSON in a file of a form. LiteLLM reads a batch file line by line, and each line for itself: in its own
    encoding, and from the outside of a string."""

    def __init__(self, rates: Rates) -> None:
        super().__init__(replace(rates, body=rates.file, arguments=rates.file, text=rates.file))
        self._escaped: Final = _EscapedMarks(self._parts)
        self._clean = True  # so far every line ended outside of a string, and none was in UTF-16 or 32

    def add(self, block: bytes) -> None:
        if self._clean:
            text, inside = self._add_text(block)
            in_strings: Final = b"".join(text.split(b'"')[not inside :: 2])
            self._clean = not (b"\0" in block or b"\n" in in_strings or b"\r" in in_strings)
        if not self._clean:  # what is a string is not known from here on: every mark counts
            self._parts.add(block)
            self._escaped.add(block)


# The part of a form that is the JSON body of its route (LiteLLM's ``FORM_JSON_PART``), sent as a file or not.
_JSON_PART: Final = "request"


class MultipartContent:
    """What a form with files costs. LiteLLM reads text fields as JSON (``metadata``, on some routes all of them), and
    files record by record. The form is taken apart as Starlette does it, by the same parser. A body that is no form to
    it counts as JSON."""

    def __init__(self, content_type: str, rates: Rates = RATES) -> None:
        from python_multipart.multipart import MultipartParser, parse_options_header

        self._options: Final = parse_options_header
        _, options = parse_options_header(content_type)
        self._charset: Final = options.get(b"charset", b"utf-8").decode("latin-1")
        self._readable: Final = _writes_ascii_as_ascii(self._charset)
        self._rates: Final = rates
        self._size = 0
        self._fields = 0  # what the values in the parts that have ended take
        self._files = 0
        self._part: JsonContent | None = None
        self._is_file = False
        self._hidden = False  # a text field whose bytes do not show what is in it
        self._waiting = bytearray()
        self._header: tuple[bytearray, bytearray] = (bytearray(), bytearray())
        self._disposition = b""
        self._parser: MultipartParser | None = None
        if b"boundary" not in options:
            self._part = JsonContent(rates)
            return
        try:
            self._parser = MultipartParser(
                options[b"boundary"],
                {
                    "on_part_begin": self._begin,
                    "on_header_field": lambda data, start, end: self._header[0].extend(data[start:end]),
                    "on_header_value": lambda data, start, end: self._header[1].extend(data[start:end]),
                    "on_header_end": self._end_header,
                    "on_headers_finished": self._begin_content,
                    "on_part_data": lambda data, start, end: self._waiting.extend(data[start:end]),
                    "on_part_end": self._end,
                },
            )
        except ValueError:  # a boundary the parser does not take: Starlette gives the route no form either
            self._part = JsonContent(rates)

    @property
    def cost(self) -> int:
        return self.cost_at(self._size)

    def cost_at(self, size: int) -> int:
        fields, files = self._fields, self._files
        if self._part is not None:
            fields, files = (fields, files + self._part.values) if self._is_file else (fields + self._part.values, files)
        return max(size * self._rates.byte, size * self._rates.plain_byte + files) + fields

    def add(self, block: bytes) -> None:
        self._size += len(block)
        if self._parser is not None:
            try:
                self._parser.write(block)
            except ValueError:  # python-multipart's own errors: Starlette stops here too
                self._parser = None
                self._end()
                self._part, self._is_file, self._hidden = JsonContent(self._rates), False, False
        if self._parser is None:
            self._waiting.extend(block)
        self._count()

    def _begin(self) -> None:
        self._disposition = b""

    def _end_header(self) -> None:
        name, value = self._header
        if name.lower() == b"content-disposition":
            self._disposition = bytes(value)
        self._header = (bytearray(), bytearray())

    def _begin_content(self) -> None:
        _, options = self._options(self._disposition)
        self._is_file = b"filename" in options and _decoded(options.get(b"name", b""), self._charset) != _JSON_PART
        self._part = RecordsContent(self._rates) if self._is_file else JsonContent(self._rates)
        self._hidden = b"filename" not in options and not self._readable

    def _count(self) -> None:
        if self._part is not None and self._waiting:
            if self._hidden:
                self._fields += len(self._waiting) * self._rates.body.object
            else:
                self._part.add(bytes(self._waiting))
        self._waiting.clear()

    def _end(self) -> None:
        self._count()
        if self._part is not None:
            if self._is_file:
                self._files += self._part.values
            else:
                self._fields += self._part.values
        self._part = None


def _decoded(text: bytes, charset: str) -> str:
    """As Starlette decodes the names and the text fields of a form."""
    try:
        return text.decode(charset)
    except (UnicodeDecodeError, LookupError):
        return text.decode("latin-1")


def _writes_ascii_as_ascii(charset: str) -> bool:
    """Whether the marks of JSON are the same bytes in this charset. Only for the common ones; an unknown one is read as
    Latin-1."""
    try:
        return codecs.lookup(charset).name in ("utf-8", "ascii", "iso8859-1")
    except LookupError:
        return True


def content_of(scope: Mapping[str, Any], rates: Rates = RATES) -> Content:
    """The count for a body by what it is read as: JSON under every type but those of which Starlette makes a form, which
    it takes in small letters only when a parameter follows."""
    from python_multipart.multipart import parse_options_header
    from starlette.datastructures import Headers

    content_type: Final = Headers(scope=dict(scope)).get("content-type", "")
    media_type, _ = parse_options_header(content_type)
    if media_type == b"multipart/form-data":
        return MultipartContent(content_type, rates)
    if media_type == b"application/x-www-form-urlencoded":
        return FormContent(rates)
    # An encrypted body is plain ASCII whatever text is in it.
    return JsonContent(rates, plain=not content_type.lower().startswith(_ENCRYPTED_TYPE))


# --- the memory of a process ----------------------------------------------------------


def memory_limit(root: Path = Path("/sys/fs/cgroup"), own: Path = Path("/proc/self/cgroup")) -> int | None:
    """The smallest cgroup v2 ``memory.max`` over this process, in bytes. None when there is none."""

    def text(path: Path) -> str:
        try:
            return path.read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            return ""

    line: Final = next((line for line in text(own).splitlines() if line.startswith("0::")), "")
    parts: Final = [part for part in line.removeprefix("0::").split("/") if part not in ("", ".", "..")]
    values: Final = [text(root.joinpath(*parts[:depth], "memory.max")) for depth in range(len(parts) + 1)]
    return min((int(value) for value in values if value.isdigit()), default=None)


def worker_count() -> int:
    """The worker processes of this container: LiteLLM's command line sets ``NUM_WORKERS`` before it starts them."""
    value: Final = os.environ.get("NUM_WORKERS", "")
    return max(1, int(value)) if value.isdecimal() else 1


def budget_bytes(limit: int | None, workers: int) -> int:
    """The memory for the bodies of one process together, in whole MB."""
    memory: Final = UNKNOWN_MEMORY_BUDGET_BYTES if limit is None else max(0, limit - MEMORY_KEPT_BYTES)
    return memory // workers // MB * MB


@dataclass(frozen=True, slots=True)
class Memory:
    """The two parts of a budget, in bytes of memory."""

    keyed: int
    signed: int

    @property
    def limits(self) -> Limits:
        """No request may be larger than the part it is held in has room for, whatever text it is."""
        return Limits(
            request=min(LIMITS.request, body_bytes(self.keyed)), signed=min(LIMITS.signed, body_bytes(self.signed))
        )


def body_bytes(memory: int) -> int:
    """The size of a body of any text that ``memory`` has room for, in whole MB."""
    return memory // RATES.byte // MB * MB


def shared_out(budget: int) -> Memory:
    """One request of the whole limit comes first; the signed requests get what it leaves, or an eighth if that is more.
    1 MB each at least: as much as passes without asking."""
    least: Final = LIMITS.free * RATES.byte
    left: Final = max(budget - LIMITS.request * RATES.byte, budget // 8 // MB * MB)
    signed: Final = max(least, min(SIGNED_TOTAL_MB * MB * RATES.byte, left))
    return Memory(keyed=max(least, budget - signed), signed=signed)


class _Leavings:
    """What ended requests held since the last collection. Strings of a request stay in reference cycles, and Python
    collects by the number of objects, not by their size: it may not do it for many large ones."""

    def __init__(self, collect: Callable[[], object]) -> None:
        self._collect: Final = collect
        self.size = 0

    def fit(self, free: int) -> None:
        """Collect when what may be left is more than the memory that is ``free``."""
        if self.size > free:
            self.size = 0
            self._collect()


@dataclass(eq=False, slots=True)
class Share:
    """What one request holds of the budget. ``turn`` is its place in the line."""

    holder: str
    turn: int
    patience: float
    size: int = 0


@dataclass(frozen=True, eq=False, slots=True)
class _Waiting:
    share: Share
    size: int
    served: asyncio.Future[None]


class MemoryBudget:
    """Memory for request bodies, given out in the order the requests came."""

    def __init__(self, total: int, *, wait_s: float = WAIT_S, collect: Callable[[], object] = gc.collect) -> None:
        self.total: Final = total
        self.held = 0
        self._leavings: Final = _Leavings(collect)
        self.holders: Final[Counter[str]] = Counter()
        self._half: Final = total // 2
        self._wait_s: Final = wait_s
        self._line: Final[list[_Waiting]] = []
        self._turns: Final = itertools.count()

    def share(self, holder: str) -> Share:
        return Share(holder=holder, turn=next(self._turns), patience=self._wait_s)

    async def grow(self, share: Share, size: int) -> bool:
        """Raise ``share`` to ``size`` bytes, waiting for room. False when there was none in time."""
        if size <= share.size:
            return True
        place: Final = _Waiting(share, size, asyncio.get_running_loop().create_future())
        bisect.insort(self._line, place, key=lambda waiting: waiting.share.turn)
        try:
            self._serve()
            if not place.served.done():
                await self._wait(place)
        finally:
            if not place.served.done():
                self._line.remove(place)
                self._end_turn(share.holder, size)
                self._serve()
        return place.served.done()

    def shrink(self, share: Share, size: int) -> None:
        if size < share.size:
            before: Final = share.size
            self._hold(share, size)
            if size <= self._half:
                self._end_turn(share.holder, before)
            self._serve()

    def release(self, share: Share) -> None:
        self._leavings.size += share.size
        self.shrink(share, 0)

    async def _wait(self, place: _Waiting) -> None:
        """Up to what is left of the 20 seconds: a body that grows does not get them again for every step."""
        began: Final = time.monotonic()
        try:
            await asyncio.wait((place.served,), timeout=max(0.0, place.share.patience))
        finally:
            place.share.patience -= time.monotonic() - began

    def _hold(self, share: Share, size: int) -> None:
        self.held += size - share.size
        self.holders[share.holder] += size - share.size
        if not self.holders[share.holder]:
            del self.holders[share.holder]
        share.size = size

    def _end_turn(self, holder: str, size: int) -> None:
        """After a request larger than the half, the key's next ones go behind those of the keys that wait now.

        Not behind the ones that come later: the key would never get another turn. One that holds memory already keeps
        its place, since others may be waiting for that memory."""
        if size <= self._half:
            return
        own: Final = [place for place in self._line if place.share.holder == holder and not place.share.size]
        for place in own:
            self._line.remove(place)
            place.share.turn = next(self._turns)
        self._line.extend(own)

    def _serve(self) -> None:
        """Serve the line from its front, up to the first request that has to wait for other keys to give room back.

        One that its own key's requests keep out does not hold up the other keys."""
        passed: Final[set[str]] = set()
        for place in tuple(self._line):
            share = place.share
            if share.holder in passed:
                continue
            own = self.holders[share.holder] - share.size
            if own and own + place.size > self._half:
                passed.add(share.holder)
                continue
            others = self.held - share.size
            alone = place.size > self._half and not share.size  # one that holds memory grows when there is room
            if others + place.size > self.total or (others and alone):
                return
            self._line.remove(place)
            self._hold(share, place.size)
            self._leavings.fit(self.total - self.held)
            place.served.set_result(None)


class SignedMemory:
    """Memory for signed requests without a key: first come, first served, and no waiting. Used like the budget."""

    def __init__(self, total: int, collect: Callable[[], object] = gc.collect) -> None:
        self.total: Final = total
        self.held = 0
        self._leavings: Final = _Leavings(collect)

    def share(self, holder: str) -> Share:
        return Share(holder=holder, turn=0, patience=0.0)

    def has_room(self, size: int) -> bool:
        return self.held + size <= self.total

    async def grow(self, share: Share, size: int) -> bool:
        more: Final = max(0, size - share.size)
        if not self.has_room(more):
            return False
        self.held += more
        share.size += more
        self._leavings.fit(self.total - self.held)
        return True

    def shrink(self, share: Share, size: int) -> None:
        less: Final = max(0, share.size - size)
        self.held -= less
        share.size -= less

    def release(self, share: Share) -> None:
        self._leavings.size += share.size
        self.shrink(share, 0)


# --- the size of a body ----------------------------------------------------------------


def _values(scope: Mapping[str, Any], name: bytes) -> list[bytes]:
    """The values of a header, one for each of its lines and of the commas in them."""
    lines: Final = [bytes(value) for key, value in scope.get("headers") or () if bytes(key).lower() == name]
    return [value.strip() for line in lines for value in line.split(b",")]


def _declared_length(scope: Mapping[str, Any]) -> int:
    """The largest number among the ``Content-Length`` values; 0 without one, and the body is counted."""
    numbers: Final = [value.lstrip(b"0") or b"0" for value in _values(scope, b"content-length") if value.isdigit()]
    return max((10**_MAX_DIGITS if len(number) > _MAX_DIGITS else int(number) for number in numbers), default=0)


def _is_encoded(scope: Mapping[str, Any]) -> bool:
    return any(value.lower() not in (b"", b"identity") for value in _values(scope, b"content-encoding"))


def _unpacked_size(scope: Mapping[str, Any], sample: bytes, size: int, limit: int) -> int:
    """The most bytes that LiteLLM makes of a compressed body of ``size``; its own size when it does not unpack it."""
    from litellm.constants import MAX_REQUEST_BODY_DECOMPRESSION_RATIO
    from litellm.proxy.middleware.request_body_decompression_middleware import AVAILABLE_CODECS, CODING_ALIASES

    # Decoded before it is stripped, as LiteLLM does: more characters count as white space then.
    names: Final = [value.decode("latin-1").strip().lower() for value in _values(scope, b"content-encoding")]
    codec: Final = AVAILABLE_CODECS.get(CODING_ALIASES.get(names[0], names[0])) if len(names) == 1 else None
    if codec is None:
        return size
    most: Final = min(limit, size * MAX_REQUEST_BODY_DECOMPRESSION_RATIO)
    declared: Final = codec.declared_size(sample)
    return max(size, most if declared is None else min(most, declared))


# The request that this context works for, when it passed this module.
_current: Final[ContextVar[_Request | None]] = ContextVar("kubetee_request_size_current", default=None)


@dataclass(frozen=True, slots=True)
class UnpackedLimit:
    """The operator's limit, which LiteLLM asks for when it unpacks a body, or that of a signed request if smaller."""

    operator: Callable[[], int | float | None]

    def __call__(self) -> int | float | None:
        configured: Final = self.operator()
        request: Final = _current.get()
        own: Final = None if request is None else request.unpacked_mb
        if own is None or (configured is not None and 0 < configured < own):
            return configured
        return own


async def room_for(body: bytes) -> Refusal | None:
    """For a layer further in that makes ``body`` of the one it was sent: reserve what this one takes, in place of the
    other, before anything reads it. The refusal is for that layer to answer. None too for a request that needs no
    reservation."""
    request: Final = _current.get()
    return None if request is None else await request.replace(body)


def hold_until(work: asyncio.Task[Any]) -> None:
    """For work that may go on after the request of this context, such as an MCP tool call that was sent: it can still
    have the body, so what the request has reserved is not given out again before ``work`` has ended."""
    request: Final = _current.get()
    if request is not None:
        request.hold_until(work)


# --- the middleware --------------------------------------------------------------------


class _Request:
    """One request: what its caller may send, what it holds, and how much of its body has arrived."""

    def __init__(self, guard: RequestSizeMiddleware, scope: dict[str, Any], receive: Any, send: Any) -> None:
        self._guard: Final = guard
        self._scope = scope
        self._receive = receive
        self._send = send
        self._declared: Final = _declared_length(scope)
        self._encoded: Final = _is_encoded(scope)
        self._memory: MemoryBudget | SignedMemory = guard.budget
        self._share: Share | None = None
        self._limit = guard.limits.request
        self._time_left = guard.times.body
        self._step_time_left = math.inf
        self._size = 0
        self._ended = False
        self._content: Content | None = None
        self._counted = False
        self._head = b""
        self._tail = b""
        self._over = False
        self._working: Final[set[asyncio.Task[Any]]] = set()
        self.refusal: Refusal | None = None
        self.started = False

    async def before_reading(self) -> Refusal | None:
        limits: Final = self._guard.limits
        if self._declared > limits.request:
            return _too_large(limits.request)
        if self._declared <= limits.free and not self._encoded:
            return None
        return await self._admit()

    @property
    def unpacked_mb(self) -> int | None:
        return None if self._limit == self._guard.limits.request else self._limit // MB

    async def receive(self) -> dict[str, Any]:
        if self.refusal is None:
            message: Final = await self._next()
            if message is not None and message.get("type") != "http.request":
                return message
            self.refusal = _TOO_SLOW if message is None else await self._take(message)
            if message is not None and self.refusal is None:
                return message
        raise _refused_read(self.refusal)

    def counting(self, scope: Mapping[str, Any], receive: Any) -> Any:
        """``receive`` for what reads the body as it is without its compression. The last piece is passed on when there
        is room for all the body holds; the ones before it are bytes that nothing has read yet."""
        content: Final = content_of(scope, self._guard.rates)
        waiting: Final = bytearray()

        async def counted() -> dict[str, Any]:
            if self.refusal is None:
                message: Final = await receive()
                if message.get("type") != "http.request":
                    return message
                piece: Final = message.get("body", b"") or b""
                ended: Final = not message.get("more_body", False)
                share: Final = self._share
                if share is None and ended:
                    return message
                if share is None or not (ended or len(waiting) + len(piece) >= _BLOCK_BYTES):
                    waiting.extend(piece)
                    return message
                before: Final = bytes(waiting)
                waiting.clear()
                self.refusal = await self._count(share, content, before, piece, ended=ended)
                if self.refusal is None:
                    return message
            raise _refused_read(self.refusal)

        return counted

    async def replace(self, body: bytes) -> Refusal | None:
        if self._share is None:
            return None
        return await self._count(self._share, JsonContent(self._guard.rates), body, ended=True)

    async def send(self, message: dict[str, Any]) -> None:
        if self.refusal is not None and not self.started:
            return  # the application's own answer to the refused read: the refusal replaces it
        self.started = True
        await self._send(message)

    async def refuse(self, refusal: Refusal) -> None:
        from litellm.proxy.common_utils.anthropic_error_payload import route_error_content

        _record(refusal.reason, size_class(max(self._declared, self._size), self._encoded))
        openai: Final = {
            "error": {
                "message": refusal.message,
                "type": refusal.type,
                "param": refusal.param,
                "code": refusal.code,
            }
        }
        content: Final = route_error_content(self._scope, _ANTHROPIC_TYPES[refusal.status], refusal.message, openai)
        body: Final = json.dumps(content).encode("utf-8")
        headers: Final = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
        if refusal.status == 503:
            headers.append((b"retry-after", str(RETRY_AFTER_S).encode("ascii")))
        if not self._ended and str(self._scope.get("http_version", "1.1")).startswith("1"):
            headers.append((b"connection", b"close"))
        await self._send({"type": "http.response.start", "status": refusal.status, "headers": headers})
        await self._send({"type": "http.response.body", "body": body, "more_body": False})

    def release(self) -> None:
        self._receive, self._send = _client_gone, _sent_nowhere
        # The parsed body is in the scope, and a task with this request's context may go on after it: it must not keep
        # what is no longer counted.
        self._scope = {}
        self._over = True
        self._give_back()

    def hold_until(self, work: asyncio.Task[Any]) -> None:
        if not work.done():
            self._working.add(work)
            work.add_done_callback(self._worked)

    def _worked(self, work: asyncio.Task[Any]) -> None:
        self._working.discard(work)
        self._give_back()

    def _give_back(self) -> None:
        if self._over and not self._working and self._share is not None:
            self._memory.release(self._share)
            self._share = None

    async def _next(self) -> dict[str, Any] | None:
        """The next message from the server; None when the body has taken too long. Without a reservation, and after
        the end of the body, nothing is timed."""
        if self._share is None or self._ended:
            return await self._receive()
        began: Final = time.monotonic()
        try:
            async with asyncio.timeout(max(0.0, min(self._time_left, self._step_time_left))):
                return await self._receive()
        except TimeoutError:
            return None
        finally:
            waited: Final = time.monotonic() - began
            self._time_left -= waited
            self._step_time_left -= waited

    async def _admit(self) -> Refusal | None:
        """Check who is calling, and reserve room for the body."""
        key: Final = await self._guard.keys(self._scope)
        if not isinstance(key, Refusal):
            self._share = self._memory.share(key)
            return await self._reserve(self._share)
        if key.status != 401 or not self._guard.signed(self._scope):
            return key
        self._limit = self._guard.limits.signed
        if self._declared > self._limit:
            return _too_large(self._limit)
        if not self._guard.signed_memory.has_room(self._declared * self._guard.rates.byte):
            return _SIGNED_BUSY
        self._memory = self._guard.signed_memory
        self._time_left = self._guard.times.signed
        self._step_time_left = self._guard.times.signed_step
        self._share = self._memory.share(_SIGNED_HOLDER)
        return await self._reserve(self._share)

    @property
    def _most(self) -> int:
        """The memory one request may take: half of the part, or what a text of the whole limit takes if that is more."""
        total: Final = self._memory.total
        return min(total, max(total // 2, self._limit * self._guard.rates.byte))

    @property
    def _is_signed(self) -> bool:
        return self._memory is self._guard.signed_memory

    async def _reserve(self, share: Share) -> Refusal | None:
        if self._expected() > self._limit:
            return _too_large(self._limit)
        # Before its end a body is only bytes: one that may still turn out to fit is read on.
        if await self._memory.grow(share, min(self._needed(), self._most)):
            if self._over:  # a task of its own reads on after the request: nothing else would give this back
                self._share = share
                self._give_back()
            return None
        return _SIGNED_BUSY if self._is_signed else _BUSY

    async def _count(
        self, share: Share, content: Content, *pieces: bytes, ended: bool
    ) -> Refusal | None:
        """Count more of what the body holds, and make sure of the memory for it."""
        self._content, self._counted = content, False
        for number, block in enumerate(_blocks(*pieces)):
            if number:
                await asyncio.sleep(0)
            content.add(block)
            if content.cost > self._most:
                return _TOO_MANY_VALUES
        if self._share is not share:
            return None  # the request has ended meanwhile, and nothing would give the memory back
        self._counted = ended
        refusal: Final = await self._reserve(share)
        if ended:
            self._memory.shrink(share, self._needed())
        return refusal

    async def _take(self, message: Mapping[str, Any]) -> Refusal | None:
        """Count a piece that has arrived, and make sure of the memory for it before the application gets it."""
        piece: Final = message.get("body", b"") or b""
        step: Final = self._guard.limits.step
        if self._is_signed and (self._size + len(piece)) // step > self._size // step:
            self._step_time_left = self._guard.times.signed_step
        self._size += len(piece)
        self._ended = not message.get("more_body", False)
        if self._encoded:
            self._head += piece[: _SAMPLE_BYTES - len(self._head)]
            self._tail = (self._tail + piece[-_SAMPLE_BYTES:])[-_SAMPLE_BYTES:]
        if self._size > self._limit:
            return _too_large(self._limit)
        if self._share is None and self._size <= self._guard.limits.free:
            return None
        refusal: Final = await (self._admit() if self._share is None else self._reserve(self._share))
        if self._ended and self._share is not None:
            self._memory.shrink(self._share, self._needed())
        return refusal

    def _needed(self) -> int:
        """The memory for the body: for any text of its size, and for the values counted so far."""
        if self._content is None:
            return self._expected() * self._guard.rates.byte
        if not self._counted:
            return self._content.cost_at(self._expected())
        return self._content.cost + (self._size * self._guard.rates.packed_byte if self._encoded else 0)

    def _expected(self) -> int:
        """The declared size, or without one the steps that hold what has arrived; for a signed request what has arrived;
        in the end its size, or the one it unpacks to."""
        if not self._ended:
            if self._is_signed:
                return self._size
            if self._size <= self._declared:
                return self._declared
            step: Final = self._guard.limits.step
            return min(self._limit, -(-self._size // step) * step)
        if not self._encoded:
            return self._size
        sample: Final = self._head if self._size <= _SAMPLE_BYTES else self._head + self._tail
        return _unpacked_size(self._scope, sample, self._size, self._limit)


def _refused_read(refusal: Refusal) -> Exception:
    from fastapi import HTTPException

    return HTTPException(status_code=413, detail=refusal.message)


def _blocks(*pieces: bytes) -> Iterator[bytes]:
    return (piece[at : at + _BLOCK_BYTES] for piece in pieces for at in range(0, len(piece), _BLOCK_BYTES))


async def _client_gone() -> dict[str, Any]:
    return {"type": "http.disconnect"}


async def _sent_nowhere(_message: dict[str, Any]) -> None:
    return None


class RequestSizeMiddleware:
    """Ask a large or compressed request for a key and for room before its body is read; pass every other as it is."""

    def __init__(
        self,
        app: Any,
        *,
        budget: MemoryBudget,
        signed_memory: SignedMemory,
        limits: Limits,
        keys: KeyCheck = litellm_key,
        signed: SignedCheck | None = None,
        times: Times = TIMES,
        rates: Rates = RATES,
    ) -> None:
        self.app = app
        self.budget: Final = budget
        self.signed_memory: Final = signed_memory
        self.limits: Final = limits
        self.keys = keys
        self.signed: Final = signed or signed_by(app)
        self.times: Final = times
        self.rates: Final = rates

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        request: Final = _Request(self, scope, receive, send)
        try:
            request.refusal = await request.before_reading()
            if request.refusal is None:
                await self._pass_on(scope, request)
            # Outside any ``except`` block: an exception, and with it what was read of the body, is released first.
            if request.refusal is not None and not request.started:
                await request.refuse(request.refusal)
        finally:
            request.release()

    async def _pass_on(self, scope: dict[str, Any], request: _Request) -> None:
        current: Final = _current.set(request)
        try:
            await self.app(scope, request.receive, request.send)
        except Exception:
            if request.started or request.refusal is None:
                raise
        finally:
            _current.reset(current)


class RequestContentMiddleware:
    """Count what a large body holds as it is read, right inside LiteLLM's decompression: nothing outside of it reads
    a body as JSON."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        request: Final = _current.get()
        if request is not None and scope.get("type") == "http":
            await self.app(scope, request.counting(scope, receive), send)
        else:
            await self.app(scope, receive, send)


# --- installation -------------------------------------------------------------------


def _place(app: Any) -> None:
    """First of the user middlewares, or second when the error text one is already first (it moves itself there).

    LiteLLM's decompression gets this module's limits. Its own refusal of too many bodies at a time must not come
    before the line of the budget, so it may unpack as much at a time as the budget holds."""
    from starlette.middleware import Middleware

    memory: Final = shared_out(budget_bytes(memory_limit(), worker_count()))

    def limited(middleware: Any) -> Any:
        if getattr(middleware.cls, "__name__", "") != _DECOMPRESSION_MIDDLEWARE:
            return middleware
        given: Final = middleware.kwargs.get("get_max_request_size_mb", lambda: None)
        settings: Final = {
            **middleware.kwargs,
            "get_max_request_size_mb": given if isinstance(given, UnpackedLimit) else UnpackedLimit(given),
            "max_decompressed_body_size_mb": memory.limits.request // MB,
            "max_decoded_bodies_in_flight_mb": (memory.keyed + memory.signed) // RATES.plain_byte // MB,
        }
        return Middleware(middleware.cls, *middleware.args, **settings)

    others: Final[list[Middleware]] = []
    for entry in app.user_middleware:
        if entry.cls in (RequestSizeMiddleware, RequestContentMiddleware):
            continue
        others.append(limited(entry))
        if getattr(entry.cls, "__name__", "") == _DECOMPRESSION_MIDDLEWARE:
            others.append(Middleware(RequestContentMiddleware))
    first: Final = bool(others) and getattr(others[0].cls, "__name__", "") == _ERROR_TEXT_MIDDLEWARE
    own: Final = Middleware(
        RequestSizeMiddleware,
        budget=MemoryBudget(memory.keyed),
        signed_memory=SignedMemory(memory.signed),
        limits=memory.limits,
    )
    others.insert(1 if first else 0, own)
    app.user_middleware[:] = others


def install(app: Any) -> None:
    """Put the middleware on ``app``, in its place whatever is added to the application afterwards."""
    if getattr(app.state, _STATE_FLAG, False):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the request size middleware after the application has started")
    build: Final = app.build_middleware_stack

    # wraps() also copies the mark by which the error text middleware recognises its own build function.
    @functools.wraps(build)
    def build_middleware_stack() -> Any:
        _place(app)
        return build()

    app.build_middleware_stack = build_middleware_stack
    _place(app)
    setattr(app.state, _STATE_FLAG, True)


def built_layers(app: Any) -> list[Any]:
    """The layers a request passes, outermost first, from a stack built as the server builds it."""
    return _layers(app.build_middleware_stack())


def assert_installed(app: Any) -> str:
    """Fail unless the built application asks for a key and for room before any other layer can read a large body.
    Gives back what requests may have, as a line for the start log.

    Builds a stack of its own to look at: call it in the process that runs the start checks, not in a serving one.
    """
    layers: Final = built_layers(app)
    names: Final = [type(layer).__name__ for layer in layers]
    if sum(isinstance(layer, RequestSizeMiddleware) for layer in layers) != 1:
        raise RuntimeError("the request size middleware is not installed on this application")
    position: Final = names.index(RequestSizeMiddleware.__name__)
    outside: Final = [name for name in names[:position] if name not in _OUTSIDE]
    if outside:
        raise RuntimeError(f"the request size middleware must sit outside {', '.join(outside)}")
    unpacking: Final = [
        layer
        for layer, name in zip(layers[position:], names[position:], strict=True)
        if name == _DECOMPRESSION_MIDDLEWARE
    ]
    own: Final[RequestSizeMiddleware] = layers[position]
    most: Final = own.limits.request // MB
    found: Final = [getattr(layer, "max_decompressed_body_size_mb", None) for layer in unpacking]
    if found != [most]:
        raise RuntimeError(
            f"LiteLLM must limit a decompressed request body to {most} MB, the limit of a plain one; "
            f"this application has {found}"
        )
    if not isinstance(getattr(unpacking[0], "get_max_request_size_mb", None), UnpackedLimit):
        raise RuntimeError("LiteLLM's decompression does not ask for the limit of a signed request")
    counting: Final = [index for index, layer in enumerate(layers) if isinstance(layer, RequestContentMiddleware)]
    if counting != [layers.index(unpacking[0]) + 1]:
        raise RuntimeError("what a body holds must be counted once, right inside LiteLLM's decompression")
    limit: Final = memory_limit()
    memory: Final = "not known" if limit is None else f"{limit // MB} MB"
    lowered: Final = f". The memory does not allow the full {MAX_REQUEST_MB} MB for one request"
    return (
        f"request bodies: {body_bytes(own.budget.total) // MB} MB at a time and {most} MB each with a key, "
        f"{body_bytes(own.signed_memory.total) // MB} MB and {own.limits.signed // MB} MB signed without one "
        f"(memory limit of the container: {memory})" + (lowered if most < MAX_REQUEST_MB else "")
    )


def install_on_import() -> None:
    """Install on the proxy's application now if it is imported, else right after its import."""
    from kubetee_import_hooks import after_import

    after_import(PROXY_MODULE, _install_on_proxy)


def _install_on_proxy(module: Any) -> None:
    install(module.app)
