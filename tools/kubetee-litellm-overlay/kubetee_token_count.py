# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Token counts are computed on the gateway.

Two layers, always on:

- **The count routes** (``/v1/messages/count_tokens``, ``/v1/responses/input_tokens``,
  Google's ``:countTokens``, ``/utils/token_counter``) answer with LiteLLM's local
  estimate for every row: ``litellm_count_source: local_estimate``. They all count
  through ``proxy_server._count_request_tokens``, called with ``call_endpoint=False``.
- **Count paths of an httpx client.** A request whose path is a token count API is
  answered in place with a 400 that names the gateway's count routes.

kubetee-entrypoint.sh asserts both before LiteLLM starts: with a count of a probe
row, and with a request of each kind on a mock transport.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import re
from collections.abc import Callable
from typing import Any, Final

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
_COUNT: Final = "_count_request_tokens"
_MARKER: Final = "_kubetee_token_count"
# The last word of a token count path, lower case and without "-" and "_".
_COUNT_STEPS: Final = frozenset({"counttokens", "inputtokens", "tokenizetext"})
_STEP: Final = re.compile(r"[/:]")
_SEPARATORS: Final = str.maketrans("", "", "-_")
_PROBE_PATHS: Final = (
    "/v1/messages/count_tokens",
    "/model/probe/count-tokens",
    "/v1/publishers/anthropic/models/count-tokens:rawPredict",
    "/v1beta/models/probe:countTokens",
    "/v1/responses/input_tokens",
    "/v1/tokenize-text",
)
_PROBE_ROW: Final = "kubetee-token-count-probe"
REFUSAL: Final = (
    "token counts are computed on this gateway: use /v1/messages/count_tokens or /v1/responses/input_tokens"
)


def is_count_path(path: str) -> bool:
    """Whether a URL path is a token count API."""
    return any(step.translate(_SEPARATORS).lower() in _COUNT_STEPS for step in _STEP.split(path))


def install_routes(proxy: Any) -> None:
    """Every count route of the proxy answers with the local estimate."""
    original: Final = getattr(proxy, _COUNT)
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    async def count_locally(**kwargs: Any) -> Any:
        return await original(**{**kwargs, "call_endpoint": False})

    setattr(count_locally, _MARKER, True)
    setattr(proxy, _COUNT, count_locally)


def _answered_in_place(httpx: Any, client: Any, request: Any) -> Any:
    """The answer to a request on a count path, or ``None`` for any other request."""
    # An ASGI transport hands the request to an app in this process: it opens no connection.
    if not is_count_path(request.url.path) or isinstance(client._transport, httpx.ASGITransport):
        return None
    error: Final = {"message": REFUSAL, "type": "invalid_request_error", "param": None, "code": "400"}
    return httpx.Response(400, json={"error": error}, request=request)


def install_clients(httpx: Any) -> None:
    """Answer a count request in ``send``, which every request of an httpx client goes through."""
    send: Final = httpx.Client.send
    if not getattr(send, _MARKER, False):

        @functools.wraps(send)
        def guarded_send(self: Any, request: Any, **kwargs: Any) -> Any:
            refused: Final = _answered_in_place(httpx, self, request)
            return send(self, request, **kwargs) if refused is None else refused

        setattr(guarded_send, _MARKER, True)
        httpx.Client.send = guarded_send

    asend: Final = httpx.AsyncClient.send
    if not getattr(asend, _MARKER, False):

        @functools.wraps(asend)
        async def guarded_asend(self: Any, request: Any, **kwargs: Any) -> Any:
            refused: Final = _answered_in_place(httpx, self, request)
            return await asend(self, request, **kwargs) if refused is None else refused

        setattr(guarded_asend, _MARKER, True)
        httpx.AsyncClient.send = guarded_asend


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import("httpx", install_clients)
    after_import(PROXY_MODULE, install_routes)


def _probe_clients() -> None:
    """A request on each count path is answered in place, on both kinds of httpx client."""
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    def reached(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"path": request.url.path})

    async def answers(client: httpx.AsyncClient, url: str) -> list[int]:
        async with client.stream("POST", url, json={}) as streamed:
            return [(await client.post(url, json={})).status_code, streamed.status_code]

    async def probe() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reached)) as client:
            for path in _PROBE_PATHS:
                if await answers(client, f"https://probe.invalid{path}") != [400, 400]:
                    raise RuntimeError(f"kubetee_token_count: a request to {path} is not answered in place")
            if await answers(client, "https://probe.invalid/v1/chat/completions") != [200, 200]:
                raise RuntimeError("kubetee_token_count: a request that counts nothing is answered in place")
        handler: Final = AsyncHTTPHandler()
        try:
            if not isinstance(handler.client, httpx.AsyncClient):
                raise RuntimeError("kubetee_token_count: LiteLLM's async client is not an httpx client")
        finally:
            await handler.close()

    asyncio.run(probe())
    with httpx.Client(transport=httpx.MockTransport(reached)) as client:
        for path in _PROBE_PATHS:
            if client.post(f"https://probe.invalid{path}", json={}).status_code != 400:
                raise RuntimeError(f"kubetee_token_count: a synchronous request to {path} is not answered in place")
    sync_handler: Final = HTTPHandler()
    try:
        if not isinstance(sync_handler.client, httpx.Client):
            raise RuntimeError("kubetee_token_count: LiteLLM's synchronous client is not an httpx client")
    finally:
        sync_handler.close()


def _probe_routes(proxy: Any) -> None:
    """The function behind every count route answers with the local estimate."""
    from litellm.proxy._types import TokenCountRequest
    from litellm.router import Router

    row: Final = {
        "model_name": _PROBE_ROW,
        "litellm_params": {"model": f"openai/{_PROBE_ROW}", "api_base": "https://probe.invalid/v1", "api_key": _PROBE_ROW},
    }
    request: Final = TokenCountRequest(model=_PROBE_ROW, messages=[{"role": "user", "content": "probe"}])
    previous: Final = proxy.llm_router
    proxy.llm_router = Router(model_list=[row])
    try:
        counted: Final = asyncio.run(proxy.count_request_tokens(request=request, call_endpoint=True))
    except Exception as failure:
        raise RuntimeError(f"kubetee_token_count: the count of the probe row fails: {failure}") from failure
    finally:
        proxy.llm_router = previous
    if counted.count_source != "local_estimate" or not counted.total_tokens:
        raise RuntimeError(f"kubetee_token_count: the count of the probe row comes from {counted.count_source}")


def assert_installed() -> None:
    """Raise unless both layers are in place on the LiteLLM in this process."""
    import httpx

    from litellm.proxy import proxy_server

    patched: Final[dict[str, Callable[..., Any]]] = {
        f"{PROXY_MODULE}.{_COUNT}": getattr(proxy_server, _COUNT),
        "httpx.Client.send": httpx.Client.send,
        "httpx.AsyncClient.send": httpx.AsyncClient.send,
    }
    missing: Final = [name for name, function in patched.items() if not getattr(function, _MARKER, False)]
    if missing:
        raise RuntimeError(f"kubetee_token_count: not installed on {', '.join(missing)}")
    if "call_endpoint" not in inspect.signature(getattr(proxy_server, _COUNT)).parameters:
        raise RuntimeError(f"kubetee_token_count: {PROXY_MODULE}.{_COUNT} no longer takes call_endpoint")
    _probe_clients()
    _probe_routes(proxy_server)
