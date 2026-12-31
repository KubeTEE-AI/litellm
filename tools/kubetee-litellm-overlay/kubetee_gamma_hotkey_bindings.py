# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Opt-in btauth/1 attachment for the KubeTEE gateway (Gamma V1.3).

``KUBETEE_GAMMA_AUTH_FACTORY=<module>:<callable>`` names a factory (this image ships
``kubetee_gamma_gateway:build``) that takes no arguments and returns exactly the
bindings in ``BINDINGS`` (a mapping, or an object with those attributes). Without
the variable nothing is imported and the application is left untouched.

``install_on_import`` is what ``sitecustomize`` calls: it attaches the
middleware as soon as ``litellm.proxy.proxy_server`` has been imported in this
process, without importing the proxy itself, so processes that never start the
proxy (the bootstrap) never build the factory.
"""

import importlib
import importlib.abc
import importlib.machinery
import ipaddress
import os
import re
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

FACTORY_ENV = "KUBETEE_GAMMA_AUTH_FACTORY"
PROXY_MODULE = "litellm.proxy.proxy_server"
_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_CALLABLE_BINDINGS = frozenset({"verify_identity", "key_for_hotkey", "reconciler_client"})
BINDINGS = _CALLABLE_BINDINGS | {"receiver_hotkey", "netuid", "reconciler_url", "public_base_url"}
_STATE_FLAG = "kubetee_gamma_hotkey_auth_installed"


def _native_credential_headers() -> frozenset[str]:
    from litellm.proxy import proxy_server
    from litellm.types.proxy.auth.special_headers import SpecialHeaders

    general_settings = getattr(proxy_server, "general_settings", None)
    if not isinstance(general_settings, Mapping):
        raise TypeError("litellm.proxy.proxy_server.general_settings must be a mapping")
    configured_name = general_settings.get("litellm_key_header_name")
    if configured_name is not None and (
        not isinstance(configured_name, str) or _HEADER_NAME.fullmatch(configured_name) is None
    ):
        raise ValueError("general_settings.litellm_key_header_name must be a valid HTTP header name")
    configured_headers = frozenset() if configured_name is None else frozenset({configured_name.lower()})
    return SpecialHeaders.litellm_credential_header_names() | configured_headers | {"litellm_user_api_key"}


def _base_url(value: object, name: str) -> str:
    """An https origin, or plain http to a loopback host (local test stacks only)."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    parts = urlsplit(value)
    host = parts.hostname or ""
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if (
        parts.scheme not in ("https", "http")
        or (parts.scheme == "http" and not loopback)
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"{name} must be an https URL without credentials, query or fragment")
    return value.rstrip("/")


def _validated_bindings(bindings: object) -> dict[str, Any]:
    if isinstance(bindings, Mapping):
        if frozenset(bindings) != BINDINGS:
            raise ValueError("Gamma auth factory must return exactly the supported bindings")
        values = dict(bindings)
    else:
        missing = [name for name in BINDINGS if not hasattr(bindings, name)]
        if missing:
            raise ValueError("Gamma auth factory must return exactly the supported bindings")
        values = {name: getattr(bindings, name) for name in BINDINGS}
    if any(not callable(values[name]) for name in _CALLABLE_BINDINGS):
        raise TypeError("Gamma auth callbacks must be callable")
    receiver = values["receiver_hotkey"]
    if not isinstance(receiver, str) or not receiver or not receiver.isascii():
        raise ValueError("receiver_hotkey must be a non-empty SS58 string")
    if type(values["netuid"]) is not int or values["netuid"] < 0:
        raise ValueError("netuid must be a nonnegative integer")
    values["reconciler_url"] = _base_url(values["reconciler_url"], "reconciler_url")
    values["public_base_url"] = _base_url(values["public_base_url"], "public_base_url")
    return values


def install(app: Any) -> bool:
    """Attach the btauth/1 middleware and the /gamma/* routes to ``app`` when configured."""
    if getattr(app.state, _STATE_FLAG, False):
        return True
    factory_path = os.environ.get(FACTORY_ENV)
    if factory_path is None:
        return False
    module_name, separator, function_name = factory_path.rpartition(":")
    if not separator or not module_name or not function_name:
        raise ValueError(f"{FACTORY_ENV} must have the form module:function")
    factory = getattr(importlib.import_module(module_name), function_name)
    if not callable(factory):
        raise TypeError(f"{FACTORY_ENV} must resolve to a callable")
    bindings = _validated_bindings(factory())
    from kubetee_gamma_account_key import make_key
    from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

    app.add_middleware(
        GammaHotkeyMiddleware,
        **bindings,
        native_credential_headers=_native_credential_headers,
        openapi_source=lambda: app.openapi(),
        make_key=make_key,
    )
    setattr(app.state, _STATE_FLAG, True)
    return True


def assert_installed(app: Any) -> None:
    """Fail if opt-in btauth/1 was configured but is not attached to this exact application, or cannot make keys."""
    if os.environ.get(FACTORY_ENV) is None:
        return
    from kubetee_gamma_account_key import make_key
    from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

    attached = [middleware for middleware in app.user_middleware if middleware.cls is GammaHotkeyMiddleware]
    if getattr(app.state, _STATE_FLAG, False) is not True or not attached:
        raise RuntimeError("btauth/1 is not installed on this application")
    if any(middleware.kwargs.get("make_key") is not make_key for middleware in attached):
        raise RuntimeError("btauth/1 on this application cannot make an account's key")


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """Run ``install(module.app)`` right after ``module_name`` executes in this process.

    The spec comes from the finders after this one, so other overlay hooks on the
    same module (kubetee_privacy's) still run: their loaders run first, then this
    install. Taking it from ``PathFinder`` directly would skip them.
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
    """Attach btauth/1 to ``module_name``'s ``app`` now if it is imported, else right after its import."""
    if os.environ.get(FACTORY_ENV) is None:
        return
    module = sys.modules.get(module_name)
    if module is not None:
        install(module.app)
        return
    if not any(
        isinstance(finder, _InstallAfterImport) and finder.module_name == module_name for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _InstallAfterImport(module_name))
