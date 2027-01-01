# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The key a caller authenticates with to the gateway stays in the gateway when a tool is called.

An MCP server's row can name request headers to pass on (``extra_headers``), and a caller can send a credential for
one server. This module decides, each time a client for an MCP server is made and each time an OpenAPI tool is
called, which of those values may leave: a header whose value holds the caller's gateway key is left out, whatever
its name. The row is not read or changed, so it does not matter when it was saved. Every other header goes out as
before, also an ``Authorization`` for the tool server next to a gateway key in ``x-litellm-api-key``.

The caller's key is

- each part of a request header, plain or in base64, that LiteLLM's own hash turns into the token of the
  authenticated key, and the master key;
- the value of ``x-litellm-api-key`` and of the header named by ``litellm_key_header_name``;
- without any of these, the ``Authorization`` that LiteLLM itself says it admitted the request with (a sign-in).

A value for a token exchange is left out when it holds a gateway key; a sign-in token is what the exchange is for.

For some rows LiteLLM admits a request without checking its key (``true_passthrough``, or a refused key on an
``oauth_passthrough`` row). There is then no authenticated key to compare with, so such a request gets a 401 when it
would reach a tool server. With a gateway key in ``x-litellm-api-key`` the same rows can be used.

Before a session starts, LiteLLM asks an ``oauth_passthrough`` server with a request of its own whether it takes the
caller's token. That question goes out only without a token; the call that follows shows whether the token is good.
"""

from __future__ import annotations

import base64
import binascii
import functools
import importlib
import inspect
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final

MANAGER_MODULE: Final = "litellm.proxy.mcp_server.mcp_server_manager"
OPERATIONS_MODULE: Final = "litellm.proxy.mcp_server.operations"
SERVER_MODULE: Final = "litellm.proxy.mcp_server.server"
_MARKER: Final = "_kubetee_mcp_caller_key"
_SENT: Final = ("mcp_auth_header", "extra_headers", "stdio_env")  # the arguments that become headers or variables
_LOG: Final = logging.getLogger("kubetee.mcp_caller_key")
_SPLIT: Final = re.compile(r"[\s,;\"']+")
_WORD: Final = re.compile(r"[A-Za-z0-9._~+/\-]+")
_BASE64: Final = re.compile(r"[A-Za-z0-9+/_\-]{8,}={0,2}")


def _texts(value: str) -> tuple[str, ...]:
    """``value``, and each part of it that is base64 of a text."""
    found: Final = [value]
    for part in _BASE64.findall(value):
        raw = part.rstrip("=")
        try:
            text = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_" if set(raw) & {"-", "_"} else None)
            found.append(text.decode("utf-8"))
        except (binascii.Error, ValueError):
            continue
    return tuple(found)


def _parts(value: str) -> set[str]:
    return {
        part
        for text in _texts(value)
        for part in (text, text.strip(), *_SPLIT.split(text), *_WORD.findall(text))
        if part
    }


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(item for item in value.values() if isinstance(item, str)) if isinstance(value, Mapping) else ()


def _require_sign_in(raw_headers: Mapping[str, str] | None, auth: Any) -> None:
    """Refuse a caller LiteLLM did not authenticate; a call of the gateway's own has no headers and no caller."""
    from fastapi import HTTPException

    from litellm.types.proxy.auth.user_api_key_auth import MCPUnsignedCaller

    if auth is None and not raw_headers:
        return
    if auth is None or isinstance(auth, MCPUnsignedCaller) or not (auth.api_key or auth.token or auth.user_id):
        raise HTTPException(status_code=401, detail="sign in to the gateway to use this tool server")


class _CallerKeys:
    """The caller's gateway credentials: ``keys``, or the ``sign_in`` it was admitted with when it sent no key."""

    def __init__(self, raw_headers: Mapping[str, str] | None, auth: Any, outgoing: Iterable[object]) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy._types import hash_token

        _require_sign_in(raw_headers, auth)
        headers: Final = {
            str(name).lower(): value for name, value in (raw_headers or {}).items() if isinstance(value, str)
        }
        settings: Final = proxy_server.general_settings
        custom: Final = settings.get("litellm_key_header_name") if isinstance(settings, Mapping) else None
        tokens: Final = {
            token for token in (getattr(auth, "token", None), getattr(auth, "api_key", None)) if isinstance(token, str)
        }
        master: Final = proxy_server.master_key
        values: Final = (*headers.values(), *(text for value in outgoing for text in _strings(value)))
        self.keys: Final = {
            part
            for value in values
            for part in _parts(value)
            if (master and part == master) or (tokens and hash_token(part) in tokens)
        }
        for name in ("x-litellm-api-key", custom.lower() if isinstance(custom, str) else ""):
            self.keys.update(_without_scheme(headers.get(name, "")))
        manager: Final = importlib.import_module(MANAGER_MODULE)
        self.sign_in: Final = (
            _without_scheme(headers.get("authorization", ""))
            if not self.keys and manager._authorization_is_litellm_admission_credential(headers, auth)
            else set()
        )

    def in_value(self, value: str) -> bool:
        return any(key in text for text in _texts(value) for key in self.keys | self.sign_in)

    def kept(self, value: Any, server: object, name: str) -> Any:
        """``value`` (a text or a mapping of names to texts) without what holds the caller's credential."""
        if isinstance(value, str):
            if not self.in_value(value):
                return value
            _tell(name, server)
            return None
        if not isinstance(value, Mapping):
            return value
        held: Final = {key for key, text in value.items() if isinstance(text, str) and self.in_value(text)}
        if not held:
            return value
        for key in sorted(held):
            _tell(key, server)
        return {key: text for key, text in value.items() if key not in held}

    def subject(self, value: str | None, server: object) -> str | None:
        if value is None or not any(key in text for text in _texts(value) for key in self.keys):
            return value
        _tell("the exchanged token", server)
        return None


def _without_scheme(value: str) -> set[str]:
    """The credential in ``value``, after ``Bearer`` or another scheme when one is there."""
    return {value.split()[-1]} if value.strip() else set()


def _tell(name: str, server: object) -> None:
    _LOG.info("%s is not sent to MCP server %s: it holds the caller's gateway key", name, getattr(server, "name", "?"))


def _install_manager(module: Any) -> None:
    manager: Final = module.MCPServerManager
    make: Final = manager.create_mcp_client
    if getattr(make, _MARKER, False):
        return
    parameters: Final = inspect.signature(make)
    needed: Final = {*_SENT, "server", "subject_token", "user_api_key_auth", "raw_headers"}
    if missing := needed - set(parameters.parameters):
        raise RuntimeError(f"MCPServerManager.create_mcp_client has no {sorted(missing)}")
    resolve: Final = module.resolve_openapi_tool_auth
    resolve_parameters: Final = inspect.signature(resolve)
    if missing := {"mcp_server", "raw_headers", "user_api_key_auth"} - set(resolve_parameters.parameters):
        raise RuntimeError(f"resolve_openapi_tool_auth has no {sorted(missing)}")

    @functools.wraps(make)
    async def create_mcp_client(*args: Any, **kwargs: Any) -> Any:
        given: Final = parameters.bind(*args, **kwargs)
        values: Final = given.arguments
        server: Final = values["server"]
        outgoing: Final = tuple(values.get(name) for name in _SENT)
        caller: Final = _CallerKeys(
            values.get("raw_headers"), values.get("user_api_key_auth"), (*outgoing, values.get("subject_token"))
        )
        for name in _SENT:
            if values.get(name):
                values[name] = caller.kept(values[name], server, name)
        if values.get("subject_token"):
            values["subject_token"] = caller.subject(values["subject_token"], server)
        return await make(*given.args, **given.kwargs)

    @functools.wraps(resolve)
    def resolve_openapi_tool_auth(*args: Any, **kwargs: Any) -> Any:
        values: Final = resolve_parameters.bind(*args, **kwargs).arguments
        found: Final = resolve(*args, **kwargs)
        caller: Final = _CallerKeys(values["raw_headers"], values["user_api_key_auth"], found)
        return tuple(
            caller.kept(value, values["mcp_server"], name)
            for name, value in zip(("Authorization", "extra_headers", "mcp_auth_header"), found, strict=True)
        )

    for function in (create_mcp_client, resolve_openapi_tool_auth):
        setattr(function, _MARKER, True)
    manager.create_mcp_client = manager._create_mcp_client = create_mcp_client
    module.resolve_openapi_tool_auth = module._resolve_openapi_tool_auth = resolve_openapi_tool_auth


def _install_server(module: Any) -> None:
    ask: Final = module._probe_upstream_auth
    if getattr(ask, _MARKER, False):
        return

    @functools.wraps(ask)
    async def _probe_upstream_auth(url: str, auth_header: str, *args: Any, **kwargs: Any) -> tuple[int, str | None]:
        if auth_header:
            return 200, None  # LiteLLM's own answer when the server cannot be asked
        return await ask(url, auth_header, *args, **kwargs)

    setattr(_probe_upstream_auth, _MARKER, True)
    module._probe_upstream_auth = _probe_upstream_auth


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(MANAGER_MODULE, _install_manager)
    after_import(SERVER_MODULE, _install_server)


def assert_installed() -> None:
    """Fail unless every way to a tool server goes through this module."""
    module: Final = importlib.import_module(MANAGER_MODULE)
    operations: Final = importlib.import_module(OPERATIONS_MODULE)
    ways: Final[Mapping[str, Callable[..., object]]] = {
        "MCPServerManager.create_mcp_client": module.MCPServerManager.create_mcp_client,
        "MCPServerManager._create_mcp_client": module.MCPServerManager._create_mcp_client,
        "resolve_openapi_tool_auth": module.resolve_openapi_tool_auth,
        "resolve_openapi_tool_auth of the /mcp route": operations.resolve_openapi_tool_auth,
        "_probe_upstream_auth": importlib.import_module(SERVER_MODULE)._probe_upstream_auth,
    }
    unchanged: Final = [name for name, function in ways.items() if not getattr(function, _MARKER, False)]
    if unchanged:
        raise RuntimeError(f"kubetee_mcp_caller_key is not in place on {', '.join(unchanged)}")
