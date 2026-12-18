"""Refuse request parameters that choose how the gateway connects to a model.

LiteLLM hands the root fields of a request body to the provider call as
keyword arguments, and a fallback entry given as an object the same way. Some
of those names are LiteLLM's own connection settings rather than model
parameters. How the gateway reaches a model is the gateway's configuration
(the deployment and ``litellm_settings``), never the caller's choice, so a
request that carries one of them is answered with a 400 that names it.

Refused on every route (``REFUSED_FIELDS``):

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
- ``provider_specific_header`` carries headers for the outbound call
  (``{"custom_llm_provider": ..., "extra_headers": {...}}``), merged over the
  ones the gateway sends. It is a field the proxy fills in itself, from the
  HTTP headers of a request (``anthropic-beta`` and the like), after
  authentication; a request body has no use for it.

Refused on every route too (``SELECTOR_FIELDS``), the names that pick another
provider protocol, another API of the backend, another stored credential or
another account than the deployment's:

- ``deployment_id`` and ``azure`` switch the call to the Azure protocol: the
  deployment's host is called at ``/openai/deployments/<id>/...`` with the
  deployment's key in an ``api-key`` header.
- ``use_litellm_proxy`` switches the call to LiteLLM's proxy provider.
- ``text_completion`` and ``use_chat_completions_api`` pick which API of the
  backend a call uses (``/completions`` for a chat request, ``/chat/completions``
  for a Responses request). The route a client calls decides that, and the
  deployment where it sets ``use_chat_completions_api``.
- ``litellm_credential_name`` replaces the stored credential a deployment
  names: the call goes to that credential's host with that credential's key.
- ``organization`` sets the ``OpenAI-Organization`` header of an ``openai/``
  deployment: the account the gateway's key is used under.

Refused on every route but the ones that own the name:

- ``api_key`` (``CALL_ARGUMENT_FIELDS``) replaces the deployment's key: the
  model backend receives the caller's value in place of the gateway's. It is
  accepted only on ``KEY_FILTER_ROUTES``, LiteLLM's usage and spend reports,
  where ``api_key`` is the report's own filter and no model is called.
- ``custom_llm_provider`` (``CALL_ARGUMENT_FIELDS``) replaces the deployment's
  provider for the call: the same host is then called with another provider's
  path, headers and credential lookup. One value is accepted:
  ``custom_llm_provider=litellm_proxy`` on ``/v1/skills``, which selects the
  gateway's own skill registry and opens no connection.

Headers a request adds to the outbound call (``extra_headers``, ``headers``,
``default_headers``) are an allow list, on every route: ``ALLOWED_HEADERS``
(``anthropic-beta``, ``anthropic-version``, ``openai-beta``) and the
``x-stainless-*`` telemetry headers of the provider SDKs, with a plain text
value. Every other name is refused, whether the headers are written as an
object or as a list of pairs: ``Host`` and the credential headers replace the
ones the gateway sends, ``Content-Length``, ``Transfer-Encoding`` and
``Connection`` change the framing of the request on a pooled connection, and
``Forwarded``, ``X-Forwarded-*``, ``Cookie`` and ``OpenAI-Organization`` tell
the backend who is calling. A deny list would have to name every such header,
and the next one a backend or a proxy in front of it starts to read; the three
names and one prefix above are the ones the provider APIs define for a caller.
A header value that is not plain text, and a header field whose value is
neither an object nor a list, are refused too.

The rule is "refused unless the route is listed", not "refused where LiteLLM
classifies the route as inference": LiteLLM's classification reads the path
text, and a model name with a slash in it (``/engines/org/model/chat/completions``)
or a provider prefix (``/azure/v1/files``) is enough to fall outside it while
the same handler runs. A route this module does not know, and a body checked
without a route (a batch item, a RAG or prompt-test body), are refused.

Two more places name the provider outside the body, and are refused in the
request itself (``PROVIDER_HEADER``, ``PROVIDER_PATH_PREFIX``): the
``custom-llm-provider`` request header, which the file, batch, video,
container and vector-store-file routes read before the body, and the provider
written as the first path segment (``/{provider}/v1/files``,
``/{provider}/v1/batches``).

Upstream's own refused-parameter list (``_BANNED_REQUEST_BODY_PARAMS``) is
fixed and has no setting that adds names; ``allow_client_side_credentials``
and ``configurable_clientside_auth_params`` only open that list, and neither
opens this one.

Where: ``litellm.proxy.auth.auth_utils.is_request_body_safe``, the check
LiteLLM runs on every request's fields at the start of authentication (and on
each item of a LiteLLM-executed batch, RAG and prompt-test bodies), and
``pre_db_read_auth_checks``, the function that calls it with the request in
hand. Both run before a key is looked up, a deployment is chosen or any
connection is opened, so the refusal is the same for every key, admin keys
included. Checked places, the ones where upstream looks for its own refused
names that become keyword arguments: the root fields (query-string and form
fields included, where LiteLLM merges them), ``extra_body`` and
``litellm_embedding_config``, and each fallback entry given as an object. A
fallback entry in the ``router_settings`` of a key or team write is checked
too: LiteLLM applies the saved settings to every request of that key or team
after authentication, so the write is where they can be refused. ``metadata``,
messages, tool definitions and every other nested value are left alone: a tool
parameter or a metadata tag may be called ``client``, and a model row written
through ``/model/new`` keeps its key inside ``litellm_params``.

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
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from functools import cache
from typing import Any, Final

AUTH_UTILS_MODULE: Final = "litellm.proxy.auth.auth_utils"
_CHECK: Final = "is_request_body_safe"
_REQUEST_CHECK: Final = "pre_db_read_auth_checks"
_MARKER: Final = "_kubetee_client_tls"

# The fields a request may not carry on any route, in the order they are reported.
REFUSED_FIELDS: Final[tuple[str, ...]] = (
    "ssl_verify",
    "ssl_certificate",
    "ssl_key",
    "ssl_security_level",
    "ssl_ecdh_curve",
    "client",
    "http_client",
    "shared_session",
    "provider_specific_header",
)
# The names that pick another provider protocol, API, stored credential or account than the
# deployment's: refused on every route. No route of the pinned base owns one of them, but for
# ``litellm_credential_name`` on the vector store registry (``/vector_store/new``).
SELECTOR_FIELDS: Final[tuple[str, ...]] = (
    "deployment_id",
    "azure",
    "use_litellm_proxy",
    "text_completion",
    "use_chat_completions_api",
    "litellm_credential_name",
    "organization",
)
# Arguments of the model call that a request may not set: refused on every route but the ones
# that own the name (see the module docstring).
CALL_ARGUMENT_FIELDS: Final[tuple[str, ...]] = ("custom_llm_provider", "api_key")
# Request fields that add headers to the outbound call, and the only header names a request may
# set in them (compared in lower case): the feature and version headers of the provider APIs, and
# the telemetry headers their SDKs send. Every other name is refused: the target and credential
# the gateway sends, the framing of the outbound request, the hop-by-hop and forwarding headers.
HEADER_FIELDS: Final[tuple[str, ...]] = ("extra_headers", "headers", "default_headers")
ALLOWED_HEADERS: Final[frozenset[str]] = frozenset({"anthropic-beta", "anthropic-version", "openai-beta"})
ALLOWED_HEADER_PREFIXES: Final[tuple[str, ...]] = ("x-stainless-",)
# The routes where ``api_key`` is the route's own parameter: the key filter of a usage or spend
# report. Each is a literal path of the pinned base (v1.112.7) whose handler declares ``api_key``
# and calls no model; ``assert_installed`` checks that on the loaded app, and the overlay tests
# fail when the base adds a route that declares one of the names and is not classified there.
_ACTIVITY_OWNERS: Final = ("agent", "customer", "end_user", "organization", "tag", "team", "user")
_ACTIVITY_VIEWS: Final = (
    "",
    "/aggregated",
    "/aggregated/keys",
    "/aggregated/model_top_keys",
    "/aggregated/search",
    "/export",
)
KEY_FILTER_ROUTES: Final[frozenset[str]] = frozenset(
    {
        *(f"/{owner}/daily/activity{view}" for owner in _ACTIVITY_OWNERS for view in _ACTIVITY_VIEWS),
        "/user/daily/activity/aggregated/cache_leakage_keys",
        "/user/daily/activity/aggregated/users",
        "/management/v1/customer_members/daily/activity",
        "/management/v1/customer_organizations/daily/activity",
        "/management/v1/customer_organizations/daily/activity/aggregated",
        "/management/v1/customer_teams/daily/activity",
        "/auto_router/benchmarks",
        "/global/spend/end_users",
        "/global/spend/logs",
        "/global/spend/report",
        "/key/spend/report",
        "/model/metrics",
        "/model/metrics/exceptions",
        "/model/metrics/slow_responses",
        "/spend/logs",
        "/spend/logs/ui",
        "/spend/logs/v2",
    }
)
# The one accepted provider selector: the gateway's own skill registry.
SKILLS_ROUTE: Final = "/v1/skills"
OWN_REGISTRY_PROVIDER: Final = "litellm_proxy"
# The provider named outside the body: a request header, and the first path segment of a route.
PROVIDER_HEADER: Final = "custom-llm-provider"
PROVIDER_PATH_PREFIX: Final = "/{provider}/"
# Request fields whose value LiteLLM treats as more keyword arguments of the call
# (upstream's ``_NESTED_CONFIG_KEYS``; the overlay tests fail when that list grows).
KEYWORD_CONTAINERS: Final[tuple[str, ...]] = ("extra_body", "litellm_embedding_config")
ERROR_TYPE: Final = "invalid_request_error"
ALLOWED_HEADER_NAMES: Final = ", ".join(
    (*sorted(ALLOWED_HEADERS), *(prefix + "*" for prefix in ALLOWED_HEADER_PREFIXES))
)
# A refused header as it is reported: ``extra_headers.Host``, ``fallbacks[].headers.Cookie``.
_HEADER_PARAM: Final = re.compile(r"(?:^|[.\]])(?:" + "|".join(HEADER_FIELDS) + r")\.")


def refusal_message(field: str) -> str:
    """The text of the refusal; ``field`` is the body field, or the header or path part, as written."""
    message = (
        f"{field} is not accepted in a request: how the gateway connects to a model is set by the gateway, "
        "not by the caller. Remove it and send the request again."
    )
    if field.rsplit(".", 1)[-1] == "api_key":
        return message + " Your gateway key goes in the Authorization header."
    if _HEADER_PARAM.search(field):
        return message + f" The header names a request can set there are: {ALLOWED_HEADER_NAMES}."
    return message


@cache
def _refusal_class() -> type[Exception]:
    proxy_exception = importlib.import_module("litellm.proxy._types").ProxyException

    class ConnectionParameterRefused(proxy_exception, ValueError):  # type: ignore[misc, valid-type]
        """A 400 on the request path, and a ValueError for LiteLLM's other callers of the check."""

    return ConnectionParameterRefused


def _refusal(field: str, described_as: str | None = None) -> Exception:
    return _refusal_class()(message=refusal_message(described_as or field), type=ERROR_TYPE, param=field, code=400)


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


def _is_model_call_route(route: str) -> bool:
    """LiteLLM's own classification of ``route``; only ``assert_installed`` reads it, for the listed routes."""
    checks = importlib.import_module("litellm.proxy.auth.route_checks").RouteChecks
    classify = getattr(checks, "runs_inference_checks", None) or checks.is_llm_api_route
    return bool(classify(route=route))


def _is_skills_route(route: object) -> bool:
    return isinstance(route, str) and (route == SKILLS_ROUTE or route.startswith(SKILLS_ROUTE + "/"))


def _is_allowed_header(name: object, value: object) -> bool:
    """Whether a request may set this header: a listed name, with a plain text value."""
    if not isinstance(name, str) or not isinstance(value, str):
        return False
    lowered = name.lower()
    if lowered not in ALLOWED_HEADERS and not lowered.startswith(ALLOWED_HEADER_PREFIXES):
        return False
    return value.isascii() and value.isprintable()


def _header_items(value: object, auth_utils: Any) -> Iterator[tuple[object, object]] | None:
    """The headers ``value`` sets as ``(name, value)``, in every shape LiteLLM merges into the outbound headers.

    An object, or a list of pairs: Python builds a dict from either, and takes the first item of
    each pair as the name and the second as the value, whether the pair is written as a list, as
    an object with two keys or as a text of two characters. Any other list item that is text is
    not a pair (the MCP and agent routes take ``extra_headers`` as a list of header names to
    forward). None for a value that is none of these: what a call would make of it cannot be
    told here.
    """
    if value is None:
        return iter(())
    headers = _as_mapping(value, auth_utils)
    if headers is not None:
        return iter(tuple(headers.items()))
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
        if isinstance(value, Mapping):
            return iter(tuple(value.items()))
    if not isinstance(value, (list, tuple)):
        return None
    pairs: list[tuple[object, object]] = []
    for pair in value:
        if isinstance(pair, str) and len(pair) != 2:
            continue
        if not isinstance(pair, (str, list, tuple, Mapping)):
            return None
        parts = tuple(pair)
        pairs.append((parts[0] if parts else None, parts[1] if len(parts) > 1 else None))
    return iter(pairs)


def _refused_header(fields: Mapping[str, object], auth_utils: Any) -> str | None:
    """The first header a header field of ``fields`` sets that is not an allowed one; no route owns a name.

    The field itself is reported when its value has no shape this module can read headers from.
    """
    for field in HEADER_FIELDS:
        if field not in fields:
            continue
        items = _header_items(fields[field], auth_utils)
        if items is None:
            return field
        for name, value in items:
            if not _is_allowed_header(name, value):
                shown = name.strip() if isinstance(name, str) else repr(name)
                return f"{field}.{shown}"
    return None


def _first_refused(fields: Mapping[str, object], *, route: object, auth_utils: Any) -> str | None:
    """The first refused name among ``fields``.

    ``route`` is the route the fields are the root of, or None for anything else (a body checked
    without a route, a keyword container, a fallback entry): only a route can own a name.
    """
    name = next((name for name in (*REFUSED_FIELDS, *SELECTOR_FIELDS) if name in fields), None)
    if name is not None:
        return name
    for name in CALL_ARGUMENT_FIELDS:
        if name not in fields:
            continue
        if name == "api_key" and isinstance(route, str) and route in KEY_FILTER_ROUTES:
            continue
        if name == "custom_llm_provider" and fields[name] == OWN_REGISTRY_PROVIDER and _is_skills_route(route):
            continue
        return name
    return _refused_header(fields, auth_utils)


def _places(body: Mapping[str, object], auth_utils: Any) -> Iterator[tuple[str, Mapping[str, object], bool]]:
    """Every mapping of the request whose keys become keyword arguments of a call, with its name.

    The third value is True for the root fields, the only place a route's own parameter is read.
    """
    yield "", body, True
    for container in KEYWORD_CONTAINERS:
        nested = _as_mapping(body.get(container), auth_utils)
        if nested is not None:
            yield f"{container}.", nested, False
    for target in auth_utils.iter_request_fallback_targets(body):
        if isinstance(target, Mapping):
            yield "fallbacks[].", target, False
    # A key or team write: the saved settings become every request's router_settings_override.
    saved = _as_mapping(body.get("router_settings"), auth_utils)
    if saved is not None:
        for target in auth_utils.iter_request_fallback_targets({"router_settings_override": saved}):
            if isinstance(target, Mapping):
                yield "router_settings.fallbacks[].", target, False


def refused_field(body: object, auth_utils: Any | None = None, route: object = None) -> str | None:
    """The first refused field ``body`` carries on ``route``, as the client wrote it, or None.

    Without ``route``, or on a route this module does not list, no name is the route's own.
    """
    if not isinstance(body, Mapping):
        return None
    module = auth_utils if auth_utils is not None else importlib.import_module(AUTH_UTILS_MODULE)
    for prefix, fields, is_root in _places(body, module):
        name = _first_refused(fields, route=route if is_root else None, auth_utils=module)
        if name is not None:
            return prefix + name
    return None


def refused_in_request(request: object) -> tuple[str, str] | None:
    """The provider a request names outside its body, as ``(param, description)``, or None.

    The ``custom-llm-provider`` header on any route, and the first path segment of a route
    declared as ``/{provider}/...``.
    """
    headers = getattr(request, "headers", None)
    try:
        if headers is not None and PROVIDER_HEADER in headers:
            return PROVIDER_HEADER, f"The {PROVIDER_HEADER} header"
    except TypeError:  # not a header mapping: nothing to read
        pass
    scope = getattr(request, "scope", None)
    template = getattr(scope.get("route"), "path", None) if isinstance(scope, Mapping) else None
    if isinstance(template, str) and template.startswith(PROVIDER_PATH_PREFIX):
        return "provider", "A provider in the request path"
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


def _guard_request(original: Callable[..., Any]) -> Callable[..., Any]:
    async def pre_db_read_auth_checks(*args: Any, **kwargs: Any) -> Any:
        refused = refused_in_request(kwargs["request"] if "request" in kwargs else (args[0] if args else None))
        if refused is not None:
            raise _refusal(*refused)
        return await original(*args, **kwargs)

    setattr(pre_db_read_auth_checks, _MARKER, True)
    pre_db_read_auth_checks.__wrapped__ = original  # type: ignore[attr-defined]
    return pre_db_read_auth_checks


def install(auth_utils: Any) -> None:
    """Replace the two checks in ``auth_utils`` and every name already bound to either."""
    for name, guard in ((_CHECK, lambda check: _guard(check, auth_utils)), (_REQUEST_CHECK, _guard_request)):
        current = getattr(auth_utils, name)
        if getattr(current, _MARKER, False):
            continue
        guarded = guard(current)
        setattr(auth_utils, name, guarded)
        for module in list(sys.modules.values()):
            if module is not auth_utils and getattr(module, name, None) is current:
                setattr(module, name, guarded)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(AUTH_UTILS_MODULE, install)


def _model_fields(annotation: object) -> frozenset[str]:
    """The field names of a request body model, through ``Optional`` and unions."""
    fields = getattr(annotation, "model_fields", None)
    names = set(fields) if isinstance(fields, Mapping) else set()
    for argument in getattr(annotation, "__args__", ()) or ():
        names |= _model_fields(argument)
    return frozenset(names)


def _declares(route: Any, name: str) -> bool:
    """Whether the handler of ``route`` declares ``name`` as a query parameter or a body field."""
    flat = importlib.import_module("fastapi.dependencies.utils").get_flat_dependant(route.dependant)
    if any(name in (param.name, getattr(param, "alias", None)) for param in flat.query_params):
        return True
    return any(name in _model_fields(getattr(param.field_info, "annotation", None)) for param in flat.body_params)


def assert_route_list(app: Any) -> None:
    """Fail unless every listed route is, on ``app``, a report route that owns ``api_key``.

    For each path of ``KEY_FILTER_ROUTES``: the app serves it from a route declared with exactly
    that path (no wildcard route answers first), the handler declares ``api_key`` itself, and
    LiteLLM does not classify it as a model call. A base that drops, renames or repurposes one
    stops the start until the list is read again.

    LiteLLM mounts part of its routes on the first request that needs them; they are all mounted
    on ``app`` here first, so call this in the process that runs the start checks, not in a
    serving one.
    """
    if not getattr(app.state, _MARKER, False):
        importlib.import_module("litellm.proxy._lazy_features").register_all_features(app)
        setattr(app.state, _MARKER, True)
    full_match = importlib.import_module("starlette.routing").Match.FULL
    for path in sorted(KEY_FILTER_ROUTES):
        served = [
            route
            for method in ("GET", "POST")
            for route in app.routes
            if route.matches({"type": "http", "path": path, "method": method, "root_path": ""})[0] == full_match
        ][:1]
        if not served or getattr(served[0], "path", None) != path:
            raise RuntimeError(f"{path} is listed as a report route that owns api_key, and the app does not serve it")
        if not _declares(served[0], "api_key"):
            raise RuntimeError(f"{path} is listed as a report route that owns api_key, and no longer declares it")
        if _is_model_call_route(path):
            raise RuntimeError(f"{path} is listed as a report route that owns api_key, and LiteLLM runs a model on it")


class _ProbeRequest:
    """What ``refused_in_request`` reads of a request: its headers and its matched route."""

    def __init__(self, headers: Mapping[str, str], template: str) -> None:
        self.headers = headers
        self.scope = {"type": "http", "route": type("Route", (), {"path": template})()}


def _refused_before_the_first_await(call: Any, expected: str) -> bool:
    """Whether the coroutine ``call`` raises the refusal for ``expected`` before it awaits anything."""
    try:
        call.send(None)
    except _refusal_class() as refusal:
        return str(getattr(refusal, "code", "")) == "400" and getattr(refusal, "param", None) == expected
    except BaseException:  # noqa: BLE001  # anything else means the request went past the refusal
        return False
    finally:
        call.close()
    return False


def assert_installed(app: Any | None = None) -> None:
    """Fail unless every loaded LiteLLM module checks requests through the refusing functions.

    Run it after the proxy is imported: it reads the modules that are loaded, then calls the
    checks the way authentication does and requires the refusal for a root field, a keyword
    container, a fallback entry, a saved fallback entry, a route LiteLLM does not classify as a
    model call, a route the module does not know, the provider header and the provider path, so a
    base whose checks no longer see those places stops the start. With ``app``, the listed report
    routes are checked on it too (``assert_route_list``).
    """
    auth_utils = importlib.import_module(AUTH_UTILS_MODULE)
    importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    for name, module in list(sys.modules.items()):
        if not name.startswith("litellm"):
            continue
        for check_name in (_CHECK, _REQUEST_CHECK):
            check = getattr(module, check_name, None)
            if check is not None and not getattr(check, _MARKER, False):
                raise RuntimeError(f"connection settings in a request are not refused in {name} ({check_name})")
    chat, report, unknown = "/v1/chat/completions", "/spend/logs", "/kubetee/a-route-the-module-does-not-know"
    slash_model = "/engines/org/model/chat/completions"
    header = {"provider_specific_header": {"custom_llm_provider": "probe", "extra_headers": {"Host": "probe"}}}
    for body, route, expected in (
        ({"model": "probe", "ssl_verify": False}, None, "ssl_verify"),
        ({"model": "probe", "ssl_verify": False}, report, "ssl_verify"),
        ({"model": "probe", "extra_body": {"ssl_verify": False}}, None, "extra_body.ssl_verify"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "ssl_verify": False}]}, None, "fallbacks[].ssl_verify"),
        ({"model": "probe", **header}, chat, "provider_specific_header"),
        ({"model": "probe", **header}, report, "provider_specific_header"),
        ({"model": "probe", "fallbacks": [{"model": "probe", **header}]}, chat, "fallbacks[].provider_specific_header"),
        ({"model": "probe", "api_key": "probe"}, chat, "api_key"),
        ({"model": "probe", "api_key": "probe"}, None, "api_key"),
        ({"api_key": "probe"}, slash_model, "api_key"),
        ({"api_key": "probe"}, unknown, "api_key"),
        ({"extra_body": {"api_key": "probe"}}, report, "extra_body.api_key"),
        ({"model": "probe", "custom_llm_provider": "probe"}, chat, "custom_llm_provider"),
        ({"custom_llm_provider": "probe"}, slash_model, "custom_llm_provider"),
        ({"custom_llm_provider": "probe"}, report, "custom_llm_provider"),
        ({"custom_llm_provider": "probe"}, unknown, "custom_llm_provider"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "api_key": "probe"}]}, report, "fallbacks[].api_key"),
        ({"model": "probe", "extra_headers": {"Authorization": "probe"}}, chat, "extra_headers.Authorization"),
        ({"model": "probe", "extra_headers": {"Content-Length": "5"}}, chat, "extra_headers.Content-Length"),
        (
            {"model": "probe", "extra_headers": [["Transfer-Encoding", "chunked"]]},
            chat,
            "extra_headers.Transfer-Encoding",
        ),
        (
            {"model": "probe", "extra_headers": {"anthropic-beta": "probe\r\nHost: probe"}},
            chat,
            "extra_headers.anthropic-beta",
        ),
        ({"model": "probe", "extra_headers": 5}, chat, "extra_headers"),
        ({"model": "probe", "deployment_id": "probe"}, chat, "deployment_id"),
        ({"model": "probe", "azure": True}, slash_model, "azure"),
        ({"model": "probe", "litellm_credential_name": "probe"}, unknown, "litellm_credential_name"),
        ({"model": "probe", "extra_body": {"deployment_id": "probe"}}, chat, "extra_body.deployment_id"),
        ({"model": "probe", "fallbacks": [{"model": "probe", "azure": True}]}, report, "fallbacks[].azure"),
        ({"model": "probe", "organization": "probe"}, None, "organization"),
        ({"extra_headers": {"Host": "probe"}}, slash_model, "extra_headers.Host"),
        ({"headers": {"Host": "probe"}}, unknown, "headers.Host"),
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
    # A report route keeps its own api_key parameter (the key filter of a spend report), and a
    # model call the headers the provider APIs define for a caller.
    auth_utils.is_request_body_safe(
        request_body={"api_key": "probe"}, general_settings={}, llm_router=None, model="", route=report
    )
    auth_utils.is_request_body_safe(
        request_body={"model": "probe", "extra_headers": {"anthropic-beta": "probe", "X-Stainless-Lang": "probe"}},
        general_settings={},
        llm_router=None,
        model="probe",
        route=chat,
    )
    for request, expected in (
        (_ProbeRequest({PROVIDER_HEADER: "probe"}, "/v1/files"), PROVIDER_HEADER),
        (_ProbeRequest({}, PROVIDER_PATH_PREFIX + "v1/files"), "provider"),
    ):
        call = auth_utils.pre_db_read_auth_checks(request=request, request_data={}, route="/v1/files")
        if not _refused_before_the_first_await(call, expected):
            raise RuntimeError(f"a request that names the provider through {expected} is not refused")
    if app is not None:
        assert_route_list(app)
