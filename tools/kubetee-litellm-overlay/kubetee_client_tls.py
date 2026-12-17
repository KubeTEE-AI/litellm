"""Refuse request fields that choose how the gateway connects to a model.

LiteLLM hands the root fields of a request body to the provider call as
keyword arguments, and a fallback entry given as an object the same way. Some
of those names are LiteLLM's own connection settings rather than model
parameters:

- ``ssl_verify`` decides how the outbound connection checks the model
  backend's certificate. ``false`` (or the string ``"false"``) switches the
  check off, ``true`` replaces the gateway's trust anchor with the system
  store, and a string that is a file on the gateway is used as the CA bundle.
  Each value moves the call to another TLS context than the one the gateway
  configured for its backends.
- ``client``, ``http_client`` and ``shared_session`` are the HTTP client
  object and session a call should use. A request can only carry text or JSON
  there, so the call fails inside the provider code after the router has
  picked a deployment.
- ``ssl_certificate``, ``ssl_key``, ``ssl_security_level`` and
  ``ssl_ecdh_curve`` are LiteLLM's other TLS setting names. The pinned base
  reads them from the gateway's settings only; they are refused with the rest
  so that a base update cannot start honouring them from a request unnoticed.

How the gateway reaches a model is the gateway's configuration (the
deployment and ``litellm_settings``), never the caller's choice, so a request
that carries one of these names is answered with a 400 that names the field.
Upstream's own refused-parameter list (``_BANNED_REQUEST_BODY_PARAMS``) is
fixed and has no setting that adds names; ``allow_client_side_credentials``
and ``configurable_clientside_auth_params`` only open that list, and neither
opens this one.

Where: ``litellm.proxy.auth.auth_utils.is_request_body_safe``, the check
LiteLLM runs on every request's fields at the start of authentication (and on
each item of a LiteLLM-executed batch, RAG and prompt-test bodies), before a
key is looked up, a deployment is chosen or any connection is opened. So the
refusal is the same for every key, admin keys included, and on every route.
Checked places, the ones where upstream looks for its own refused names that
become keyword arguments: the root fields (query-string fields included, where
LiteLLM merges them), ``extra_body`` and ``litellm_embedding_config``, and
each fallback entry given as an object. ``metadata``, messages, tool
definitions and every other nested value are left alone: a tool parameter or
a metadata tag may be called ``client``.

On the request path the refusal is a ``ProxyException`` with status 400, which
authentication's error mapping returns unchanged (an ``HTTPException`` would
become an ``auth_error``, a plain ``ValueError`` a 401). It is a ``ValueError``
too, because LiteLLM's other callers of the check catch that and report the
text the way they report upstream's refusals.

Unconditional: sitecustomize installs it in every gateway process, and
kubetee-entrypoint.sh asserts it on the loaded proxy before LiteLLM starts.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable, Iterator, Mapping
from functools import cache
from typing import Any, Final

AUTH_UTILS_MODULE: Final = "litellm.proxy.auth.auth_utils"
_CHECK: Final = "is_request_body_safe"
_MARKER: Final = "_kubetee_client_tls"

# The connection settings a request may not carry, in the order they are reported.
REFUSED_FIELDS: Final[tuple[str, ...]] = (
    "ssl_verify",
    "ssl_certificate",
    "ssl_key",
    "ssl_security_level",
    "ssl_ecdh_curve",
    "client",
    "http_client",
    "shared_session",
)
# Request fields whose value LiteLLM treats as more keyword arguments of the call
# (upstream's ``_NESTED_CONFIG_KEYS``; the overlay tests fail when that list grows).
KEYWORD_CONTAINERS: Final[tuple[str, ...]] = ("extra_body", "litellm_embedding_config")
ERROR_TYPE: Final = "invalid_request_error"


def refusal_message(field: str) -> str:
    return (
        f"{field} is not accepted in a request: how the gateway connects to a model is set by the gateway, "
        "not by the caller. Remove the field and send the request again."
    )


@cache
def _refusal_class() -> type[Exception]:
    proxy_exception = importlib.import_module("litellm.proxy._types").ProxyException

    class ConnectionParameterRefused(proxy_exception, ValueError):  # type: ignore[misc, valid-type]
        """A 400 on the request path, and a ValueError for LiteLLM's other callers of the check."""

    return ConnectionParameterRefused


def _refusal(field: str) -> Exception:
    return _refusal_class()(message=refusal_message(field), type=ERROR_TYPE, param=field, code=400)


def _as_mapping(value: object) -> Mapping[str, object] | None:
    """``value`` as a mapping: form fields carry a nested object as JSON text."""
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            decoded = json.loads(value)
        except ValueError:
            return None
        return decoded if isinstance(decoded, dict) else None
    return None


def _first_refused(fields: Mapping[str, object]) -> str | None:
    return next((name for name in REFUSED_FIELDS if name in fields), None)


def _places(body: Mapping[str, object], auth_utils: Any) -> Iterator[tuple[str, Mapping[str, object]]]:
    """Every mapping of the request whose keys become keyword arguments of the call, with its name."""
    yield "", body
    for container in KEYWORD_CONTAINERS:
        nested = _as_mapping(body.get(container))
        if nested is not None:
            yield f"{container}.", nested
    for target in auth_utils.iter_request_fallback_targets(body):
        if isinstance(target, Mapping):
            yield "fallbacks[].", target


def refused_field(body: object, auth_utils: Any | None = None) -> str | None:
    """The first refused connection setting ``body`` carries, as the client wrote it, or None."""
    if not isinstance(body, Mapping):
        return None
    module = auth_utils if auth_utils is not None else importlib.import_module(AUTH_UTILS_MODULE)
    for prefix, fields in _places(body, module):
        name = _first_refused(fields)
        if name is not None:
            return prefix + name
    return None


def _guard(original: Callable[..., bool], auth_utils: Any) -> Callable[..., bool]:
    def is_request_body_safe(*args: Any, **kwargs: Any) -> bool:
        body = kwargs["request_body"] if "request_body" in kwargs else (args[0] if args else None)
        field = refused_field(body, auth_utils)
        if field is not None:
            raise _refusal(field)
        return original(*args, **kwargs)

    setattr(is_request_body_safe, _MARKER, True)
    is_request_body_safe.__wrapped__ = original  # type: ignore[attr-defined]
    return is_request_body_safe


def install(auth_utils: Any) -> None:
    """Replace ``auth_utils.is_request_body_safe`` and every name already bound to it."""
    current = getattr(auth_utils, _CHECK)
    if getattr(current, _MARKER, False):
        return
    guarded = _guard(current, auth_utils)
    setattr(auth_utils, _CHECK, guarded)
    for module in list(sys.modules.values()):
        if module is not auth_utils and getattr(module, _CHECK, None) is current:
            setattr(module, _CHECK, guarded)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(AUTH_UTILS_MODULE, install)


def assert_installed() -> None:
    """Fail unless every loaded LiteLLM module checks request fields through the refusing function.

    Run it after the proxy is imported: it reads the modules that are loaded, then calls the
    check the way authentication does and requires the refusal for a root field and for a
    fallback entry, so a base whose check no longer sees those places stops the start.
    """
    auth_utils = importlib.import_module(AUTH_UTILS_MODULE)
    importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    for name, module in list(sys.modules.items()):
        if not name.startswith("litellm"):
            continue
        check = getattr(module, _CHECK, None)
        if check is not None and not getattr(check, _MARKER, False):
            raise RuntimeError(f"connection settings in a request are not refused in {name}")
    for body, expected in (
        ({"model": "probe", "ssl_verify": False}, "ssl_verify"),
        ({"model": "probe", "extra_body": {"ssl_verify": False}}, "extra_body.ssl_verify"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "ssl_verify": False}]}, "fallbacks[].ssl_verify"),
    ):
        try:
            auth_utils.is_request_body_safe(request_body=body, general_settings={}, llm_router=None, model="probe")
        except _refusal_class() as refusal:
            if str(getattr(refusal, "code", "")) == "400" and getattr(refusal, "param", None) == expected:
                continue
        raise RuntimeError(f"a request that carries {expected} is not refused")
