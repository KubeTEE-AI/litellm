# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Skills Hub: the list stays public, a download needs a LiteLLM key or btauth/1.

Stock LiteLLM has one switch, ``general_settings.claude_code_marketplace_auth_required``.
It makes downloads need a key, but it also empties ``/public/skill_hub`` and the
Agent Skills index, so the gateway could not list skills to everyone and serve
their files only to callers it knows. This gate does that without changing the
catalogs:

- ``GET /public/skill_hub``, ``GET /claude-code/marketplace.json`` and the Agent
  Skills index are not touched (anonymous, as LiteLLM serves them).
- ``/claude-code/plugins/{name}/archive/{digest}.zip``,
  ``/skill-hub/skills/{name}/archive``, ``/skill-hub/skills/{name}/content`` and
  ``/v1/skills/{skill_id}/archive`` need a credential the download handlers read
  themselves: ``Authorization``, ``x-litellm-api-key`` or the configured
  ``general_settings.litellm_key_header_name`` (LiteLLM's own
  ``marketplace_key_header_present``). Any other header (``x-goog-api-key``,
  ``api-key``, ``X-Bittensor-*``) is not one: the handlers would serve such a
  request anonymously. Without a credential the answer is 401 with
  ``WWW-Authenticate: Bearer`` and a LiteLLM error body.
- A credential is verified here with LiteLLM's own ``header_key_caller`` (the
  check the archive handlers run), because ``/v1/skills/{id}/archive`` checks no
  key at all. A refusal goes back as LiteLLM renders it; a verified request goes
  to the route unchanged, and the handler applies its own visibility rules.

btauth/1: the Gamma middleware verifies the signature and replaces the
``X-Bittensor-*`` headers with the hotkey's derived key in ``Authorization``.
The gate therefore sits inside it (it is installed innermost), sees that key and
verifies it like any other; Gamma rewrites the native refusal of a hotkey that
never paid to 402 ``insufficient_balance``.

Always on: ``sitecustomize`` installs it once ``litellm.proxy.proxy_server`` is
imported, and ``kubetee-entrypoint.sh`` refuses to start without it. The import
hook composes with the btauth/1 hook on the same module.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import logging
import re
import sys
from collections.abc import Awaitable, Callable
from typing import Any, Final

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
_STATE_FLAG: Final = "kubetee_skill_download_gate_installed"
_GAMMA_MIDDLEWARE: Final = "GammaHotkeyMiddleware"
DOWNLOAD_ROUTES: Final = (
    re.compile(r"/claude-code/plugins/[^/]+/archive/[^/]+"),
    re.compile(r"/skill-hub/skills/[^/]+/(?:archive|content)"),
    re.compile(r"/v1/skills/[^/]+/archive"),
)
MISSING_CREDENTIAL: Final = {
    "message": (
        "Authentication Error, downloading a skill needs a LiteLLM key (Authorization: Bearer <key>, or "
        "x-litellm-api-key) or a btauth/1 signature (X-Bittensor-* headers). The skill list at "
        "/public/skill_hub stays public."
    ),
    "type": "auth_error",
    "param": None,
    "code": "401",
}
_UNAVAILABLE: Final = {
    "message": "The skill download credential could not be checked",
    "type": "auth_unavailable",
    "param": None,
    "code": "503",
}
_LOG: Final = logging.getLogger("kubetee.skill_download_gate")

HasCredential = Callable[[Any], bool]
VerifyCredential = Callable[[Any], Awaitable[object]]


def _route_path(scope: dict[str, Any]) -> str:
    from starlette._utils import get_route_path

    return get_route_path(scope)


def is_download_route(path: str) -> bool:
    return any(route.fullmatch(path) for route in DOWNLOAD_ROUTES)


def native_has_credential(request: Any) -> bool:
    """Exactly the headers the download handlers authenticate (LiteLLM's own check)."""
    from litellm.proxy.common_utils.claude_code_marketplace_auth import marketplace_key_header_present

    return marketplace_key_header_present(request)


async def native_verify_credential(request: Any) -> object:
    """LiteLLM's header-key verification for the archive routes: 401 with ``WWW-Authenticate: Bearer``, 503 without DB."""
    from litellm.proxy.anthropic_endpoints.claude_code_endpoints.claude_code_marketplace import header_key_caller

    return await header_key_caller(request)


async def _empty_receive() -> dict[str, Any]:
    return {"type": "http.request", "body": b"", "more_body": False}


async def _send_json(send: Any, status: int, payload: object, headers: dict[str, str]) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    raw = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    raw += [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers.items()]
    await send({"type": "http.response.start", "status": status, "headers": raw})
    await send({"type": "http.response.body", "body": body})


def _native_refusal(error: BaseException) -> tuple[int, object, dict[str, str]] | None:
    """The response LiteLLM's exception handlers would send for a refusal from its own auth, or None."""
    from starlette.exceptions import HTTPException

    from litellm.proxy._types import ProxyException

    if isinstance(error, ProxyException):
        status = int(error.code) if error.code else 500
        return status, {"error": error.to_dict()}, dict(error.headers or {})
    if isinstance(error, HTTPException):
        return error.status_code, {"detail": error.detail}, dict(error.headers or {})
    return None


class SkillDownloadGate:
    """Refuse a skill download without a credential; verify the one it carries."""

    def __init__(self, app: Any, has_credential: HasCredential, verify_credential: VerifyCredential) -> None:
        if not callable(has_credential) or not callable(verify_credential):
            raise TypeError("the download gate checks must be callable")
        self.app = app
        self.has_credential = has_credential
        self.verify_credential = verify_credential

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS" or not is_download_route(_route_path(scope)):
            await self.app(scope, receive, send)
            return
        from starlette.requests import Request

        # The checks never see the caller's body stream: the route reads it untouched.
        request = Request(scope, _empty_receive)
        try:
            present = self.has_credential(request) is True
            if present:
                await self.verify_credential(request)
        except Exception as error:  # noqa: BLE001 - any doubt refuses
            refusal = _native_refusal(error)
            if refusal is None:
                _LOG.warning("skill download refused: credential check failed (%s)", type(error).__name__)
                await _send_json(send, 503, {"error": _UNAVAILABLE}, {"cache-control": "no-store"})
                return
            status, payload, headers = refusal
            await _send_json(send, status, payload, {"cache-control": "no-store", **headers})
            return
        if not present:
            await _send_json(
                send,
                401,
                {"error": MISSING_CREDENTIAL},
                {"www-authenticate": "Bearer", "cache-control": "no-store"},
            )
            return
        await self.app(scope, receive, send)


def install(
    app: Any,
    has_credential: HasCredential = native_has_credential,
    verify_credential: VerifyCredential = native_verify_credential,
) -> None:
    """Add the gate as ``app``'s innermost middleware (inside btauth/1, whichever was added first)."""
    if getattr(app.state, _STATE_FLAG, False):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the skill download gate after the application has started")
    from starlette.middleware import Middleware

    app.user_middleware.append(
        Middleware(SkillDownloadGate, has_credential=has_credential, verify_credential=verify_credential)
    )
    setattr(app.state, _STATE_FLAG, True)


def assert_installed(app: Any) -> None:
    """Fail unless the gate is on this exact application, inside any btauth/1 middleware."""
    classes = [middleware.cls for middleware in app.user_middleware]
    if getattr(app.state, _STATE_FLAG, False) is not True or SkillDownloadGate not in classes:
        raise RuntimeError("the skill download gate is not installed on this application")
    position = classes.index(SkillDownloadGate)
    if any(cls.__name__ == _GAMMA_MIDDLEWARE for cls in classes[position + 1 :]):
        raise RuntimeError("the skill download gate must sit inside the btauth/1 middleware")


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """Run ``install(module.app)`` right after ``module_name`` executes.

    The spec comes from the finders after this one, so another overlay's hook on the
    same module (btauth/1) still runs: its loader runs first, then this install.
    """

    def __init__(self, module_name: str) -> None:
        self.module_name = module_name
        # A later finder that walks the whole of sys.meta_path (ddtrace's
        # ModuleWatchdog) calls back into this one: that inner call finds nothing.
        self._finding = False

    def _later_spec(self, fullname: str, path: Any, target: Any) -> importlib.machinery.ModuleSpec | None:
        finders = list(sys.meta_path)
        later = finders[finders.index(self) + 1 :] if self in finders else finders
        for finder in later:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                return spec
        return None

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.module_name or self._finding:
            return None
        self._finding = True
        try:
            spec = self._later_spec(fullname, path, target)
        finally:
            self._finding = False
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        execute = loader.exec_module
        finder = self

        def exec_module(module: Any) -> None:
            execute(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            install(module.app)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def install_on_import(module_name: str = PROXY_MODULE) -> None:
    """Gate ``module_name``'s ``app`` now if it is imported, else right after its import."""
    module = sys.modules.get(module_name)
    if module is not None:
        install(module.app)
        return
    if not any(
        isinstance(finder, _InstallAfterImport) and finder.module_name == module_name for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _InstallAfterImport(module_name))
