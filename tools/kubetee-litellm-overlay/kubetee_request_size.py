# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Refuse an oversized request early, with a 413 that names the limit.

LiteLLM reads and parses a request body before the route runs. This middleware
bounds the body first, on every HTTP route:

- A ``Content-Length`` over the limit is refused without reading the body.
- Every body is also counted as it arrives, whatever length it declares (none,
  several, or one that is not a number). The piece that passes the limit does
  not reach the application, and nothing after it is read.

The limit is ``MAX_REQUEST_MB``, 50 MB (LiteLLM's unit: 1024 * 1024 bytes). It
is LiteLLM's own default for a decompressed body, so a request has one limit
whether it is sent compressed or not. ``UPLOAD_MAX_MB`` has the routes with a
larger one, for ``multipart/form-data`` only: a form's files are kept as they
were sent, any other body is parsed whole.

- ``POST /v1/videos``: 64 MB, MiniMax's maximum for a MiniMax-H3 request. One of
  its reference videos may be 50 MB, which with the rest of the form is over the
  general limit.

Audio transcription (OpenAI: 25 MB a file) and image edits fit the general
limit. ``/v1/files`` has it too: OpenAI takes Batch API input files of up to
200 MB, but the route is not in the API this gateway publishes. LiteLLM's own
smaller limits (11 MB on the Skills Hub uploads) and that of client encryption
(16 MiB) apply after this one, further in.

A compressed body is counted here as it is sent. LiteLLM's decompression
middleware, further in, bounds what it unpacks: 50 MB and 200 times the size
received, by default and without a setting. It unpacks ``gzip`` and ``zstd``,
one encoding only; nothing else in the proxy unpacks a request body. The start
check reads that limit from the built application and refuses one above
``MAX_REQUEST_MB``, so an unpacked body cannot be larger than a plain one.

The answer has the error shape of the route, as LiteLLM's own errors have:
Anthropic's on ``/v1/messages`` and ``/anthropic/*``, OpenAI's elsewhere. Its
text is fixed, and nothing of the request is logged.

A read past the limit raises a 413 ``HTTPException`` in the application, which
LiteLLM's body readers let through. Whatever the application answers to it is
replaced by the 413 above. If its answer had already begun, the exception ends
the request and the server closes the connection.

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

import functools
import json
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, Final

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
MB: Final = 1024 * 1024
MAX_REQUEST_MB: Final = 50
UPLOAD_MAX_MB: Final[Mapping[tuple[str, str], int]] = MappingProxyType(
    {
        ("POST", "/v1/videos"): 64,
        ("POST", "/videos"): 64,
    }
)
ERROR_CODE: Final = "request_too_large"

_STATE_FLAG: Final = "kubetee_request_size_installed"
_ERROR_TEXT_MIDDLEWARE: Final = "ErrorTextMiddleware"
_DECOMPRESSION_MIDDLEWARE: Final = "RequestBodyDecompressionMiddleware"
# The layers that may sit outside this one: Starlette's own and the error text one. Neither reads a body.
_OUTSIDE: Final = ("ServerErrorMiddleware", _ERROR_TEXT_MIDDLEWARE)
# A declared length with more digits than this is over any limit; int() refuses very long ones.
_MAX_DIGITS: Final = 18


def _values(scope: Mapping[str, Any], name: bytes) -> list[bytes]:
    return [bytes(value) for key, value in scope.get("headers") or () if bytes(key).lower() == name]


def limit_mb(scope: Mapping[str, Any]) -> int:
    """The limit of this request: an upload route's own for a form, ``MAX_REQUEST_MB`` for everything else."""
    from starlette._utils import get_route_path

    types: Final = _values(scope, b"content-type")
    if len(types) != 1 or types[0].split(b";", 1)[0].strip().lower() != b"multipart/form-data":
        return MAX_REQUEST_MB
    return UPLOAD_MAX_MB.get((str(scope.get("method")), get_route_path(scope)), MAX_REQUEST_MB)


def _declares_more(values: Iterable[bytes], limit: int) -> bool:
    """True when a ``Content-Length`` value is a number over ``limit``. Any other form is left to the count."""
    for value in b",".join(values).split(b","):
        digits = value.strip()
        if digits.isdigit():
            digits = digits.lstrip(b"0")
            if len(digits) > _MAX_DIGITS or int(digits or b"0") > limit:
                return True
    return False


def _message(limit: int) -> str:
    return f"Request body is too large. The limit for this request is {limit} MB."


async def _refuse(scope: Any, send: Any, limit: int) -> None:
    from litellm.proxy.common_utils.anthropic_error_payload import route_error_content

    message: Final = _message(limit)
    openai: Final = {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": ERROR_CODE}}
    body: Final = json.dumps(route_error_content(scope, "request_too_large", message, openai)).encode("utf-8")
    headers: Final = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
    await send({"type": "http.response.start", "status": 413, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class RequestSizeMiddleware:
    """Refuse a request whose body is over its limit; pass every other one as it is."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        limit: Final = limit_mb(scope)
        limit_bytes: Final = limit * MB
        if _declares_more(_values(scope, b"content-length"), limit_bytes):
            await _refuse(scope, send, limit)
            return
        size = 0
        over = False
        started = False

        async def counted_receive() -> dict[str, Any]:
            nonlocal size, over
            if not over:
                message = await receive()
                if message.get("type") != "http.request":
                    return message
                size += len(message.get("body", b"") or b"")
                if size <= limit_bytes:
                    return message
                over = True
            from fastapi import HTTPException

            raise HTTPException(status_code=413, detail=_message(limit))

        async def watched_send(message: dict[str, Any]) -> None:
            nonlocal started
            if over and not started:
                return  # the application's own answer to the refused read: the 413 below replaces it
            started = True
            await send(message)

        try:
            await self.app(scope, counted_receive, watched_send)
        except Exception:
            if started or not over:
                raise
        # Outside the ``except`` block: the exception, and with it what was read of the body, is released first.
        if over and not started:
            await _refuse(scope, send, limit)


# --- installation -------------------------------------------------------------------


def _place(app: Any) -> None:
    """First of the user middlewares, or second when the error text one is already first (it moves itself there)."""
    from starlette.middleware import Middleware

    others: Final = [middleware for middleware in app.user_middleware if middleware.cls is not RequestSizeMiddleware]
    first: Final = bool(others) and getattr(others[0].cls, "__name__", "") == _ERROR_TEXT_MIDDLEWARE
    others.insert(1 if first else 0, Middleware(RequestSizeMiddleware))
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
    layers: Final[list[Any]] = []
    layer = app.build_middleware_stack()
    while layer is not None and all(layer is not seen for seen in layers):
        layers.append(layer)
        layer = getattr(layer, "app", None)
    return layers


def assert_installed(app: Any) -> None:
    """Fail unless the built application refuses an oversized body before any other layer can read it.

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
    unpacked: Final = [
        getattr(layer, "max_decompressed_body_size_mb", None)
        for layer, name in zip(layers[position:], names[position:], strict=True)
        if name == _DECOMPRESSION_MIDDLEWARE
    ]
    if len(unpacked) != 1 or not isinstance(unpacked[0], (int, float)) or not unpacked[0] <= MAX_REQUEST_MB:
        raise RuntimeError(
            f"LiteLLM must limit a decompressed request body to at most {MAX_REQUEST_MB} MB "
            f"(MAX_DECOMPRESSED_REQUEST_BODY_SIZE_MB); this application has {unpacked}"
        )


def install_on_import() -> None:
    """Install on the proxy's application now if it is imported, else right after its import."""
    from kubetee_import_hooks import after_import

    after_import(PROXY_MODULE, _install_on_proxy)


def _install_on_proxy(module: Any) -> None:
    install(module.app)
