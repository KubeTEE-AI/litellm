"""Refuse request fields that choose how the gateway connects to a model.

LiteLLM hands the root fields of a request body to the provider call as
keyword arguments, and a fallback entry given as an object the same way. Some
of those names are LiteLLM's own connection settings rather than model
parameters. Three groups are refused.

Connection settings (``REFUSED_FIELDS``), on every route:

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

Call arguments (``CALL_ARGUMENT_FIELDS``), where a request becomes a model call:

- ``custom_llm_provider`` replaces the deployment's provider for the call: the
  same host is then called with another provider's path, headers and
  credential lookup.
- ``api_key`` replaces the deployment's key: the model backend receives the
  caller's value in place of the gateway's.

Headers (``REFUSED_HEADERS`` inside ``extra_headers``, ``headers`` and
``default_headers``), where a request becomes a model call: a request can add
headers to the outbound call, and ``Host`` and the credential headers
(``Authorization``, ``x-api-key``, ...) there replace the ones the gateway
sends. Those names are refused, whether the headers are written as an object or
as a list of pairs; other header names are left alone.

"Where a request becomes a model call" is every route LiteLLM runs its
inference checks on (``RouteChecks.runs_inference_checks``: chat, responses,
messages, embeddings, images, videos, files, batches, pass-through, ...), every
body checked without a route (a batch item, a RAG or prompt-test body), and a
fallback entry on any route. On the other routes ``api_key`` and
``custom_llm_provider`` are parameters of the route itself (the key filter of
a spend report, the provider of a model lookup) and never reach a model call,
so they are left alone there. One value is accepted on an inference route:
``custom_llm_provider=litellm_proxy`` on ``/v1/skills``, which selects the
gateway's own skill registry and opens no connection.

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
each fallback entry given as an object. A fallback entry in the
``router_settings`` of a key or team write is checked too: LiteLLM applies the
saved settings to every request of that key or team after authentication, so
the write is where they can be refused. ``metadata``, messages, tool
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
# Arguments of the model call that a request may not set: refused where a request becomes a
# model call (see the module docstring), left alone on the routes that own these names.
CALL_ARGUMENT_FIELDS: Final[tuple[str, ...]] = ("custom_llm_provider", "api_key")
# Request fields that add headers to the outbound call, and the header names refused in them
# (compared in lower case): the target and the credential the gateway sends.
HEADER_FIELDS: Final[tuple[str, ...]] = ("extra_headers", "headers", "default_headers")
REFUSED_HEADERS: Final[frozenset[str]] = frozenset(
    {"host", "authorization", "proxy-authorization", "x-api-key", "api-key", "x-goog-api-key"}
)
# The one accepted use of a call argument on an inference route: the gateway's own skill registry.
SKILLS_ROUTE: Final = "/v1/skills"
OWN_REGISTRY_PROVIDER: Final = "litellm_proxy"
# Request fields whose value LiteLLM treats as more keyword arguments of the call
# (upstream's ``_NESTED_CONFIG_KEYS``; the overlay tests fail when that list grows).
KEYWORD_CONTAINERS: Final[tuple[str, ...]] = ("extra_body", "litellm_embedding_config")
ERROR_TYPE: Final = "invalid_request_error"


def refusal_message(field: str) -> str:
    message = (
        f"{field} is not accepted in a request: how the gateway connects to a model is set by the gateway, "
        "not by the caller. Remove the field and send the request again."
    )
    if field.rsplit(".", 1)[-1] == "api_key":
        return message + " Your gateway key goes in the Authorization header."
    return message


@cache
def _refusal_class() -> type[Exception]:
    proxy_exception = importlib.import_module("litellm.proxy._types").ProxyException

    class ConnectionParameterRefused(proxy_exception, ValueError):  # type: ignore[misc, valid-type]
        """A 400 on the request path, and a ValueError for LiteLLM's other callers of the check."""

    return ConnectionParameterRefused


def _refusal(field: str) -> Exception:
    return _refusal_class()(message=refusal_message(field), type=ERROR_TYPE, param=field, code=400)


def _as_mapping(value: object, auth_utils: Any | None = None) -> Mapping[str, object] | None:
    """``value`` as a mapping: form fields carry a nested object as JSON text.

    Text is decoded by the function upstream's own check uses for the same fields
    (``_coerce_metadata_to_dict``), so both read one request the same way; the standard
    decoder stands in when a base no longer has it.
    """
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str):
        return None
    upstream = getattr(auth_utils, "_coerce_metadata_to_dict", None)
    try:
        decoded = upstream(value) if upstream is not None else json.loads(value)
    except Exception:  # noqa: BLE001  # not a JSON object: nothing to read keyword arguments from
        return None
    return decoded if isinstance(decoded, Mapping) else None


def _runs_a_model_call(route: object) -> bool:
    """Whether a body checked for ``route`` becomes the arguments of a model call.

    No route: a nested body (a batch item, a RAG or prompt-test body), which does. A route LiteLLM
    cannot classify is treated as one that does.
    """
    if not isinstance(route, str):
        return True
    checks = importlib.import_module("litellm.proxy.auth.route_checks").RouteChecks
    classify = getattr(checks, "runs_inference_checks", None) or checks.is_llm_api_route
    try:
        return bool(classify(route=route))
    except Exception:  # noqa: BLE001  # a classifier that fails must not open the fields
        return True


def _is_skills_route(route: object) -> bool:
    return isinstance(route, str) and (route == SKILLS_ROUTE or route.startswith(SKILLS_ROUTE + "/"))


def _header_names(value: object, auth_utils: Any) -> Iterator[str]:
    """The header names ``value`` sets, in every shape LiteLLM merges into the outbound headers.

    An object, or a list of pairs: Python builds a dict from either, and takes the first item of
    each pair as the name, whether the pair is written as a list or as an object with two keys.
    """
    headers = _as_mapping(value, auth_utils)
    if headers is not None:
        yield from (name for name in headers if isinstance(name, str))
        return
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return
    if isinstance(value, (list, tuple)):
        for pair in value:
            if isinstance(pair, (list, tuple, Mapping)):
                name = next(iter(pair), None)
                if isinstance(name, str):
                    yield name


def _refused_header(fields: Mapping[str, object], auth_utils: Any) -> str | None:
    for field in HEADER_FIELDS:
        for name in _header_names(fields.get(field), auth_utils):
            if name.strip().lower() in REFUSED_HEADERS:
                return f"{field}.{name.strip()}"
    return None


def _first_refused(fields: Mapping[str, object], *, call_arguments: bool, route: object, auth_utils: Any) -> str | None:
    """The first refused name among ``fields``; ``call_arguments`` says whether they reach a model call."""
    name = next((name for name in REFUSED_FIELDS if name in fields), None)
    if name is not None or not call_arguments:
        return name
    for name in CALL_ARGUMENT_FIELDS:
        if name not in fields:
            continue
        if name == "custom_llm_provider" and fields[name] == OWN_REGISTRY_PROVIDER and _is_skills_route(route):
            continue
        return name
    return _refused_header(fields, auth_utils)


def _places(body: Mapping[str, object], auth_utils: Any) -> Iterator[tuple[str, Mapping[str, object], bool]]:
    """Every mapping of the request whose keys become keyword arguments of a call, with its name.

    The third value is True for a fallback entry: it becomes the arguments of the fallback call
    on whichever route carries it.
    """
    yield "", body, False
    for container in KEYWORD_CONTAINERS:
        nested = _as_mapping(body.get(container), auth_utils)
        if nested is not None:
            yield f"{container}.", nested, False
    for target in auth_utils.iter_request_fallback_targets(body):
        if isinstance(target, Mapping):
            yield "fallbacks[].", target, True
    # A key or team write: the saved settings become every request's router_settings_override.
    saved = _as_mapping(body.get("router_settings"), auth_utils)
    if saved is not None:
        for target in auth_utils.iter_request_fallback_targets({"router_settings_override": saved}):
            if isinstance(target, Mapping):
                yield "router_settings.fallbacks[].", target, True


def refused_field(body: object, auth_utils: Any | None = None, route: object = None) -> str | None:
    """The first refused field ``body`` carries on ``route``, as the client wrote it, or None.

    Without ``route`` the body is taken as one that becomes a model call.
    """
    if not isinstance(body, Mapping):
        return None
    module = auth_utils if auth_utils is not None else importlib.import_module(AUTH_UTILS_MODULE)
    runs_a_model_call = _runs_a_model_call(route)
    for prefix, fields, is_fallback in _places(body, module):
        name = _first_refused(
            fields,
            call_arguments=is_fallback or runs_a_model_call,
            route=None if is_fallback else route,
            auth_utils=module,
        )
        if name is not None:
            return prefix + name
    return None


def _guard(original: Callable[..., bool], auth_utils: Any) -> Callable[..., bool]:
    def is_request_body_safe(*args: Any, **kwargs: Any) -> bool:
        body = kwargs["request_body"] if "request_body" in kwargs else (args[0] if args else None)
        field = refused_field(body, auth_utils, kwargs.get("route"))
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
    check the way authentication does and requires the refusal for a root field, a fallback
    entry, a call argument on an inference route and a saved fallback entry, so a base whose
    check no longer sees those places, or no longer tells an inference route from a management
    route, stops the start.
    """
    auth_utils = importlib.import_module(AUTH_UTILS_MODULE)
    importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    for name, module in list(sys.modules.items()):
        if not name.startswith("litellm"):
            continue
        check = getattr(module, _CHECK, None)
        if check is not None and not getattr(check, _MARKER, False):
            raise RuntimeError(f"connection settings in a request are not refused in {name}")
    inference, management = "/v1/chat/completions", "/spend/logs"
    if not _runs_a_model_call(inference) or _runs_a_model_call(management):
        raise RuntimeError("LiteLLM's route classification no longer tells a model call from a management route")
    for body, route, expected in (
        ({"model": "probe", "ssl_verify": False}, None, "ssl_verify"),
        ({"model": "probe", "ssl_verify": False}, management, "ssl_verify"),
        ({"model": "probe", "extra_body": {"ssl_verify": False}}, None, "extra_body.ssl_verify"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "ssl_verify": False}]}, None, "fallbacks[].ssl_verify"),
        ({"model": "probe", "api_key": "probe"}, inference, "api_key"),
        ({"model": "probe", "api_key": "probe"}, None, "api_key"),
        ({"model": "probe", "custom_llm_provider": "probe"}, inference, "custom_llm_provider"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "api_key": "probe"}]}, management, "fallbacks[].api_key"),
        ({"model": "probe", "extra_headers": {"Authorization": "probe"}}, inference, "extra_headers.Authorization"),
        (
            {"router_settings": {"fallbacks": [{"model": "probe", "api_key": "probe"}]}},
            "/key/update",
            "router_settings.fallbacks[].api_key",
        ),
    ):
        try:
            auth_utils.is_request_body_safe(
                request_body=body, general_settings={}, llm_router=None, model="probe", route=route
            )
        except _refusal_class() as refusal:
            if str(getattr(refusal, "code", "")) == "400" and getattr(refusal, "param", None) == expected:
                continue
        raise RuntimeError(f"a request that carries {expected} is not refused")
    # A management route keeps its own api_key parameter (the key filter of a spend report).
    auth_utils.is_request_body_safe(
        request_body={"api_key": "probe"}, general_settings={}, llm_router=None, model="", route=management
    )
