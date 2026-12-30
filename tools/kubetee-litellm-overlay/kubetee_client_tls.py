# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Refuse request parameters that choose how the gateway connects to a model.

LiteLLM hands the root fields of a request body to the provider call as
keyword arguments, and a fallback entry given as an object the same way. Some
of those names are LiteLLM's own connection settings rather than model
parameters. How the gateway reaches a model is the gateway's configuration
(the deployment and ``litellm_settings``), never the caller's choice, so a
request that carries one of them is answered with a 400 that names it.

The same check refuses what a request could use to stand in for the model or
for the gateway's own bookkeeping: any key but ``model`` in a fallback entry,
the proxy's own control names in ``extra_body``, and a timeout that is not a
number (the three paragraphs before "Where" below).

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
value. Every other name is refused: ``Host`` and the credential headers
replace the ones the gateway sends, ``Content-Length``, ``Transfer-Encoding``
and ``Connection`` change the framing of the request on a pooled connection,
and ``Forwarded``, ``X-Forwarded-*``, ``Cookie`` and ``OpenAI-Organization``
tell the backend who is calling. A deny list would have to name every such
header, and the next one a backend or a proxy in front of it starts to read;
the three names and one prefix above are the ones the provider APIs define
for a caller. What a header field must be:

- a JSON object of text to text. JSON text, a list of pairs and any other
  value are refused as the field itself: the HTTP client builds headers from
  some of them and fails on the others with a 500;
- each name a token of RFC 7230, at most ``MAX_HEADER_NAME`` characters,
  compared in lower case. ``x-stainless-a Host`` starts with the allowed
  prefix and is not a header name: sent on a pooled HTTP/1.1 connection, a
  lenient backend reads it as the end of one header and the start of another,
  and the next request on that connection, from another caller, gets the
  error;
- each value plain ASCII text of at most ``MAX_HEADER_VALUE`` characters;
- not ``x-stainless-raw-response`` (``REFUSED_HEADERS``), which tells the
  client library that sends the call to return the raw HTTP response: the
  call then fails after the backend has answered.

On the routes whose own ``extra_headers`` parameter is a list of header names
to forward to an MCP server or an agent (``HEADER_NAME_LIST_ROUTES``), a list
of header names is accepted at the root: it sets no header and calls no model.

A fallback entry written as an object may carry ``model`` and nested fallback
lists, and nothing else (``FALLBACK_ENTRY_FIELDS``). LiteLLM merges the other
keys of an entry over the arguments of the fallback call after the proxy has
cleaned the root of the request and filled in its own fields, so an entry is
where a request could still set what the root cannot: ``mock_response``
returns the caller's text as the model's answer without calling a backend,
``metadata`` replaces the key and user the call is logged under, and
``base_model`` the model the call is priced as. A list of the names to refuse
there would have to follow every field the proxy owns; the entry names a model
instead. This holds for ``fallbacks``, ``context_window_fallbacks`` and
``content_policy_fallbacks``, at the root, inside ``router_settings_override``,
nested in another entry or in a ``{"group": [...]}`` mapping, and in the
``router_settings`` a key or team write saves; also when one object stands in
place of a list, or the list is JSON text. A fallback written as a model
name, and a mapping of a group to model names, are unchanged.

In ``extra_body`` and ``litellm_embedding_config`` the names the proxy sets
itself are refused (``control_fields``): upstream's own list of them
(``_UNTRUSTED_ROOT_CONTROL_FIELDS``, read from the loaded base, not copied)
and every ``mock_*`` name. Upstream removes those names from the root of a
request and from nowhere else, and keeps ``mock_response`` and
``mock_tool_calls`` there for a key or team whose metadata carries
``allow_client_mock_response``. So every ``mock_*`` name is refused at the
root too, whatever the key, and so is that metadata key in a request body
(a key, team or user write). The other names stay upstream's to remove.

An entry's ``model`` is text: the router reads ``{"model": [...]}`` as the
fallbacks of a group called "model", so every list in a fallback object is
walked, whatever its key.

``timeout``, ``request_timeout`` and ``stream_timeout`` in a body, the
``timeout`` of a ``router_settings_override``, and LiteLLM's
``x-litellm-timeout`` and ``x-litellm-stream-timeout`` request headers,
must be a number of seconds from 0 to ``MAX_TIMEOUT_SECONDS``, and
``x-litellm-num-retries`` a whole number: the base converts the value inside
the call, and answers 500 for one it cannot convert.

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
after authentication, so the write is where they can be refused. The root
``metadata``, messages, tool definitions and every other nested value are left
alone: a tool parameter or a metadata tag may be called ``client``, and a
model row written through ``/model/new`` keeps its key inside
``litellm_params``.

On the request path the refusal is a ``ProxyException`` with status 400, which
authentication's error mapping returns unchanged (an ``HTTPException`` would
become an ``auth_error``, a plain ``ValueError`` a 401). It is a ``ValueError``
too, because LiteLLM's other callers of the check catch that and report the
text the way they report upstream's refusals.

The text of a refusal stays short. A refused name the client made up (a key of
a fallback entry, a ``mock_`` name) is reported by its first
``MAX_REPORTED_NAME`` characters. Two sentences of upstream's own check repeat
a value of the request; when such a refusal is longer than ``REFUSAL_LIMIT``
characters, the value is left out and its number of characters stands in its
place, between upstream's reason and upstream's advice
(``without_the_value``). A shorter refusal of upstream is passed on unchanged.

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
# One name under the prefix is an instruction to the client library that sends the call, not
# telemetry: it makes the library hand back the raw HTTP response, which the call then fails on
# after the backend has answered.
REFUSED_HEADERS: Final[frozenset[str]] = frozenset({"x-stainless-raw-response"})
# A header name is a token of RFC 7230 (no space, no separator, no control character), so that a
# name cannot carry a second header or break the framing of a request on a pooled connection.
HEADER_NAME: Final = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
MAX_HEADER_NAME: Final = 64
MAX_HEADER_VALUE: Final = 1024
# How much of a refused name the refusal repeats.
MAX_REPORTED_NAME: Final = 128
# Routes whose own ``extra_headers`` parameter is a list of header names to forward to an MCP
# server or an agent: no header is set from it, and no model is called. A path under one of these.
HEADER_NAME_LIST_ROUTES: Final[tuple[str, ...]] = ("/v1/agents", "/v1/mcp/server", "/mcp-rest/test")
# The routes where ``api_key`` is the route's own parameter: the key filter of a usage or spend
# report. Each is a literal path of the pinned base (v1.115.1) whose handler declares ``api_key``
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
# The keys a fallback entry written as an object may carry: the model it names, and the fallback
# lists nested in it (upstream's ``_FALLBACK_FIELDS``, read the same way). LiteLLM merges every
# other key of an entry over the arguments of the fallback call, after the proxy has cleaned and
# filled in the root of the request: an entry is where a request could still set what the root no
# longer can (a canned answer, the key a call is logged under, the model a call is priced as).
FALLBACK_ENTRY_FIELDS: Final[frozenset[str]] = frozenset(
    {"model", "fallbacks", "context_window_fallbacks", "content_policy_fallbacks"}
)
# The names the proxy sets itself, and removes from the root of a request before it does:
# upstream's list, read from the loaded base and not copied here, and every ``mock_*`` name.
CONTROL_FIELDS_MODULE: Final = "litellm.proxy.litellm_pre_call_utils"
CONTROL_FIELDS_LIST: Final = "_UNTRUSTED_ROOT_CONTROL_FIELDS"
MOCK_PREFIX: Final = "mock_"
# Key or team metadata that makes upstream keep a canned answer a request sends at its root.
MOCK_OPT_IN: Final = "allow_client_mock_response"
# How long a request asks the gateway to wait for a model, in the body and in LiteLLM's headers.
TIMEOUT_FIELDS: Final[tuple[str, ...]] = ("timeout", "request_timeout", "stream_timeout")
TIMEOUT_HEADERS: Final[tuple[str, ...]] = ("x-litellm-timeout", "x-litellm-stream-timeout")
RETRIES_HEADER: Final = "x-litellm-num-retries"
MAX_TIMEOUT_SECONDS: Final = 86400
OVERRIDE_TIMEOUT: Final = "router_settings_override.timeout"
ERROR_TYPE: Final = "invalid_request_error"
ALLOWED_HEADER_NAMES: Final = ", ".join(
    (*sorted(ALLOWED_HEADERS), *(prefix + "*" for prefix in ALLOWED_HEADER_PREFIXES))
)
# A refused header as it is reported: ``extra_headers.Host``, ``extra_body.headers.Cookie``.
_HEADER_PARAM: Final = re.compile(r"(?:^|[.\]])(?:" + "|".join(HEADER_FIELDS) + r")\.")
# A refused key of a fallback entry as it is reported: ``fallbacks[].messages``.
_ENTRY_PARAM: Final = re.compile(r"fallbacks\[\]\.")
_NUMBER_RULES: Final[Mapping[str, str]] = {
    **{name: f"a number of seconds from 0 to {MAX_TIMEOUT_SECONDS}" for name in TIMEOUT_FIELDS},
    **{f"The {name} header": f"a number of seconds from 0 to {MAX_TIMEOUT_SECONDS}" for name in TIMEOUT_HEADERS},
    f"The {RETRIES_HEADER} header": "a whole number, 0 or more",
    OVERRIDE_TIMEOUT: f"a number of seconds from 0 to {MAX_TIMEOUT_SECONDS}",
}


def refusal_message(field: str) -> str:
    """The text of the refusal; ``field`` is the body field, or the header or path part, as written."""
    if field.endswith("fallbacks[].model"):
        return f"{field} must be the name of a model, as text. Correct it and send the request again."
    if _ENTRY_PARAM.search(field):
        return (
            f"{field} is not accepted in a request: a fallback entry names a model and carries no arguments "
            "of its own. Remove it and send the request again."
        )
    if field in _NUMBER_RULES:
        return f"{field} must be {_NUMBER_RULES[field]}. Correct it and send the request again."
    last = field.rpartition(".")[2]
    if not _HEADER_PARAM.search(field) and (last == MOCK_OPT_IN or is_control_field(last)):
        return (
            f"{field} is not accepted in a request: it is a setting the gateway keeps for its own use, "
            "not a parameter of a model call. Remove it and send the request again."
        )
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
def control_fields() -> frozenset[str]:
    """Upstream's list of the names the proxy removes from the root of a request, from the loaded base.

    Read on first use and not at import: the module that holds the list imports the one this
    module is installed into. A base without the list, or one whose list no longer names the
    canned answer, raises here; ``assert_installed`` calls it before LiteLLM starts.
    """
    names = getattr(importlib.import_module(CONTROL_FIELDS_MODULE), CONTROL_FIELDS_LIST)
    found = frozenset(name for name in names if isinstance(name, str))
    if not {"mock_response", "mock_tool_calls", "callbacks"} <= found:
        raise RuntimeError(f"{CONTROL_FIELDS_MODULE}.{CONTROL_FIELDS_LIST} is not the list this module expects")
    return found


def is_control_field(name: object) -> bool:
    return isinstance(name, str) and (name.startswith(MOCK_PREFIX) or name in control_fields())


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


def _is_header_name(name: object) -> bool:
    return isinstance(name, str) and len(name) <= MAX_HEADER_NAME and HEADER_NAME.fullmatch(name) is not None


def _is_allowed_header(name: object, value: object) -> bool:
    """Whether a request may set this header: a listed name written as a token, with a short plain text value."""
    if not _is_header_name(name) or not isinstance(value, str):
        return False
    lowered = name.lower()  # type: ignore[union-attr]  # a header name is text
    if lowered in REFUSED_HEADERS:
        return False
    if lowered not in ALLOWED_HEADERS and not lowered.startswith(ALLOWED_HEADER_PREFIXES):
        return False
    return len(value) <= MAX_HEADER_VALUE and value.isascii() and value.isprintable()


def _takes_header_names(route: object) -> bool:
    return isinstance(route, str) and any(
        route == prefix or route.startswith(prefix + "/") for prefix in HEADER_NAME_LIST_ROUTES
    )


def _shown(name: object) -> str:
    """A header name as the refusal reports it: no more of it than a name can be long."""
    return name.strip()[:MAX_HEADER_NAME] if isinstance(name, str) else repr(name)[:MAX_HEADER_NAME]


def _refused_header(fields: Mapping[str, object], *, takes_names: bool) -> str | None:
    """The first header a header field of ``fields`` sets that is not an allowed one.

    A header field is a JSON object of text to text. Anything else is reported as the field
    itself: JSON text, a list of pairs and a value that is not text all reach the HTTP client as
    something it builds a header from or fails on. ``takes_names`` is True at the root of a
    route whose own ``extra_headers`` is a list of header names to forward; such a list is
    accepted there when every item is a header name.
    """
    for field in HEADER_FIELDS:
        value = fields.get(field)
        if value is None:
            continue
        if takes_names and field == "extra_headers" and isinstance(value, list):
            if all(_is_header_name(name) for name in value):
                continue
            return field
        if not isinstance(value, Mapping):
            return field
        for name, header in value.items():
            if not _is_allowed_header(name, header):
                return f"{field}.{_shown(name)}"
    return None


def _is_seconds(value: object) -> bool:
    """Whether ``value`` is a wait the gateway can apply: absent, or a number of seconds in range.

    LiteLLM converts a text value to a number, so text that is a number is one. Text that is
    not, a list and an object fail in the call with a 500; a value that is not finite, below
    zero or longer than a day is not a wait any request needs.
    """
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False
    return isinstance(value, (int, float)) and 0 <= value <= MAX_TIMEOUT_SECONDS


def _is_count(value: object) -> bool:
    try:
        return int(value) >= 0  # type: ignore[call-overload]  # text or a number, as LiteLLM converts it
    except (TypeError, ValueError):
        return False


_ROOT: Final = "root"
_CONTAINER: Final = "container"
_ENTRY: Final = "entry"


def _first_refused(fields: Mapping[str, object], *, route: object, place: str) -> str | None:
    """The first refused name among ``fields``.

    ``place`` says what the fields are: the root of a body, a keyword container or a fallback
    entry. ``route`` is the route the fields are the root of, or None for anything else (a body
    checked without a route, a keyword container): only a route can own a name.
    """
    if place == _ENTRY:
        name = next((str(name) for name in fields if name not in FALLBACK_ENTRY_FIELDS), None)
        if name is None and "model" in fields and not isinstance(fields["model"], str):
            # The router reads ``{"model": [...]}`` as the fallbacks of a group called "model".
            return "model"
        return name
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
    header = _refused_header(fields, takes_names=place == _ROOT and _takes_header_names(route))
    if header is not None:
        return header
    if place == _CONTAINER:
        return next((name for name in fields if is_control_field(name)), None)
    # At the root upstream removes its own names before a call is made, but keeps a canned answer
    # for a key or team whose metadata opts in: no ``mock_*`` name is taken from a request at all.
    name = next((name for name in fields if isinstance(name, str) and name.startswith(MOCK_PREFIX)), None)
    if name is not None:
        return name
    return next((name for name in TIMEOUT_FIELDS if not _is_seconds(fields.get(name))), None)


def _fallback_list(value: object) -> list[object] | None:
    """``value`` as a list of fallbacks: a list, one object, or JSON text of either (a form field)."""
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            value = json.loads(value)
        except Exception:  # noqa: BLE001  # not JSON: the name of a model, which carries nothing
            return None
    if isinstance(value, Mapping):
        return [value]
    return value if isinstance(value, list) else None


def _fallback_entries(value: object, limit: int, depth: int = 0) -> Iterator[Mapping[str, object]]:
    """Every object of a fallback list that the router can read as a target, at any depth.

    Upstream's own walk (``_iter_fallback_targets``) takes an object whose values are all lists
    for a ``{"group": [targets]}`` mapping, whatever its keys; here an object with a ``model``
    key is an entry in every shape, and so is one object given in place of a list, or JSON text
    of a list. Past ``limit`` levels the walk stops: upstream's check, which runs next, refuses
    a request nested that deep.
    """
    items = _fallback_list(value)
    if items is None or depth > limit:
        return
    for item in items:
        if isinstance(item, list):
            yield from _fallback_entries(item, limit, depth + 1)
        if not isinstance(item, Mapping):
            continue
        nested = tuple(item.values())
        if "model" in item or not (nested and all(isinstance(targets, list) for targets in nested)):
            yield item
        # Every list is walked, whatever its key: the router reads ``{"model": [...]}`` as the
        # fallbacks of a group called "model". Of an entry's own fallback lists, also one written
        # as an object or as JSON text.
        for name, targets in item.items():
            if isinstance(targets, list) or name in FALLBACK_ENTRY_FIELDS - {"model"}:
                yield from _fallback_entries(targets, limit, depth + 1)


def _places(body: Mapping[str, object], auth_utils: Any) -> Iterator[tuple[str, Mapping[str, object], str]]:
    """Every mapping of the request whose keys become keyword arguments of a call, with its name and place."""
    yield "", body, _ROOT
    for container in KEYWORD_CONTAINERS:
        nested = _as_mapping(body.get(container), auth_utils)
        if nested is not None:
            yield f"{container}.", nested, _CONTAINER
    limit = 2 * importlib.import_module("litellm").ROUTER_MAX_FALLBACKS
    # The request's own fallback lists and those of its ``router_settings_override``, as upstream
    # reads them; an override written as JSON text (a form field) is read as the object it holds.
    override = body.get("router_settings_override")
    as_text = _as_mapping(override, auth_utils) if isinstance(override, str) else None
    for source in (body, {"router_settings_override": as_text} if as_text is not None else {}):
        for value in auth_utils._iter_fallback_field_values(source):  # upstream's reader of the same fields
            for entry in _fallback_entries(value, limit):
                yield "fallbacks[].", entry, _ENTRY
    # A key or team write: the saved settings become every request's router_settings_override.
    saved = _as_mapping(body.get("router_settings"), auth_utils)
    if saved is not None:
        for value in auth_utils._iter_fallback_field_values({"router_settings_override": saved}):
            for entry in _fallback_entries(value, limit):
                yield "router_settings.fallbacks[].", entry, _ENTRY


def refused_field(body: object, auth_utils: Any | None = None, route: object = None) -> str | None:
    """The first refused field ``body`` carries on ``route``, as the client wrote it, or None.

    A name longer than ``MAX_REPORTED_NAME`` is given by its first characters.

    Without ``route``, or on a route this module does not list, no name is the route's own.
    """
    if not isinstance(body, Mapping):
        return None
    module = auth_utils if auth_utils is not None else importlib.import_module(AUTH_UTILS_MODULE)
    for prefix, fields, place in _places(body, module):
        name = _first_refused(fields, route=route if place == _ROOT else None, place=place)
        if name is not None:
            # A name the client made up is reported by its beginning; every listed name is shorter.
            return prefix + name[:MAX_REPORTED_NAME]
    # The same wait, set through the per-request router settings.
    override = _as_mapping(body.get("router_settings_override"), module)
    if override is not None and not _is_seconds(override.get("timeout")):
        return OVERRIDE_TIMEOUT
    # The opt-in that makes upstream keep a request's canned answer, on a key, team or user write.
    metadata = _as_mapping(body.get("metadata"), module)
    if metadata is not None and MOCK_OPT_IN in metadata:
        return f"metadata.{MOCK_OPT_IN}"
    return None


def refused_in_request(request: object) -> tuple[str, str] | None:
    """What a request sets outside its body that is refused, as ``(param, description)``, or None.

    The ``custom-llm-provider`` header on any route, the first path segment of a route declared
    as ``/{provider}/...``, and a value of LiteLLM's timeout or retry headers that is not a
    number the call can use.
    """
    headers = getattr(request, "headers", None)
    try:
        if headers is not None and PROVIDER_HEADER in headers:
            return PROVIDER_HEADER, f"The {PROVIDER_HEADER} header"
        for name, is_valid in (*((name, _is_seconds) for name in TIMEOUT_HEADERS), (RETRIES_HEADER, _is_count)):
            if headers is not None and name in headers and not is_valid(headers[name]):
                return name, f"The {name} header"
    except TypeError:  # not a header mapping: nothing to read
        pass
    scope = getattr(request, "scope", None)
    template = getattr(scope.get("route"), "path", None) if isinstance(scope, Mapping) else None
    if isinstance(template, str) and template.startswith(PROVIDER_PATH_PREFIX):
        return "provider", "A provider in the request path"
    return None


# A refusal of upstream's check up to this length is passed on as it is.
REFUSAL_LIMIT: Final = 1280
# The sentences of that check that repeat a value of the request: the text before the value and the text after it.
# The first repeats a fallback given as a URL, the second a name whose value is a secret reference.
REFUSAL_SENTENCES: Final = (
    (
        "Rejected Request: URL-valued fallback destination '",
        "' is not allowed. Configure custom endpoints with api_base instead, or add the destination host to "
        "`provider_url_destination_allowed_hosts` in litellm_settings.",
    ),
    (
        "Rejected Request: ",
        " holds a secret reference, which only a deployment or credential a proxy admin configures can carry.",
    ),
)
REFUSAL_OTHER: Final = "Rejected Request: the request body is not allowed"


def without_the_value(text: str) -> str:
    """A refusal longer than ``REFUSAL_LIMIT`` with the number of characters of the repeated value in its place.

    The reason before the value and the advice after it are upstream's own words and stay as they are. The value
    is everything between them, whatever it holds (quotes, the sentences themselves, several lines), and it is
    left out as a whole: no part of it is repeated, so nothing of it needs to be cleaned. A long text with
    other words than the listed sentences is answered with ``REFUSAL_OTHER`` and its length.
    """
    for before, after in REFUSAL_SENTENCES:
        left_out = len(text) - len(before) - len(after)
        if left_out > 0 and text.startswith(before) and text.endswith(after):
            return f"{before}({left_out:,} characters left out){after}"
    return f"{REFUSAL_OTHER} ({len(text):,} characters left out)."


def _guard(original: Callable[..., bool], auth_utils: Any) -> Callable[..., bool]:
    def is_request_body_safe(*args: Any, **kwargs: Any) -> bool:
        body = kwargs["request_body"] if "request_body" in kwargs else (args[0] if args else None)
        field = refused_field(body, auth_utils, kwargs.get("route"))
        if field is not None:
            raise _refusal(field)
        try:
            return original(*args, **kwargs)
        except ValueError as error:
            text = error.args[0] if type(error) is ValueError and len(error.args) == 1 else None
            if not isinstance(text, str) or len(text) <= REFUSAL_LIMIT:
                raise
            short = without_the_value(text)
        raise ValueError(short)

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
    container, a fallback entry in each form a request can write one, a saved fallback entry, a
    route LiteLLM does not classify as a model call, a route the module does not know, the
    provider header and the provider path, so a base whose checks no longer see those places
    stops the start. It reads upstream's list of proxy-owned names too, and fails without it.
    With ``app``, the listed report routes are checked on it too (``assert_route_list``).
    """
    auth_utils = importlib.import_module(AUTH_UTILS_MODULE)
    importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    control_fields()  # raises on a base whose list of proxy-owned names is gone or renamed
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
        ({"model": "probe", "extra_headers": [["Transfer-Encoding", "chunked"]]}, chat, "extra_headers"),
        ({"model": "probe", "extra_headers": '{"anthropic-beta": "probe"}'}, chat, "extra_headers"),
        (
            {"model": "probe", "extra_headers": {"x-stainless-a Host": "probe"}},
            chat,
            "extra_headers.x-stainless-a Host",
        ),
        (
            {"model": "probe", "extra_headers": {"X-Stainless-Raw-Response": "true"}},
            chat,
            "extra_headers.X-Stainless-Raw-Response",
        ),
        (
            {"model": "probe", "extra_headers": {"anthropic-beta": "p" * (MAX_HEADER_VALUE + 1)}},
            chat,
            "extra_headers.anthropic-beta",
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
        # A fallback entry names a model and nothing else, in every form a request can write one.
        (
            {"model": "probe", "fallbacks": [{"model": "probe", "mock_response": "probe"}]},
            chat,
            "fallbacks[].mock_response",
        ),
        (
            {"model": "probe", "fallbacks": [{"probe": [{"model": "probe", "metadata": {}}]}]},
            chat,
            "fallbacks[].metadata",
        ),
        (
            {"model": "probe", "fallbacks": [{"model": ["probe"], "mock_response": ["probe"]}]},
            chat,
            "fallbacks[].mock_response",
        ),
        (
            {"model": "probe", "context_window_fallbacks": [{"model": "probe", "base_model": "probe"}]},
            chat,
            "fallbacks[].base_model",
        ),
        (
            {"model": "probe", "content_policy_fallbacks": [{"model": "probe", "messages": []}]},
            None,
            "fallbacks[].messages",
        ),
        (
            {"model": "probe", "router_settings_override": {"fallbacks": [{"model": "probe", "mock_response": "p"}]}},
            chat,
            "fallbacks[].mock_response",
        ),
        (
            {"model": "probe", "fallbacks": [{"model": "probe", "fallbacks": [{"model": "probe", "user": "p"}]}]},
            chat,
            "fallbacks[].user",
        ),
        # The names the proxy sets itself, in the places upstream does not clean.
        ({"model": "probe", "extra_body": {"mock_response": "probe"}}, chat, "extra_body.mock_response"),
        ({"model": "probe", "extra_body": {"mock_anything": "probe"}}, chat, "extra_body.mock_anything"),
        (
            {"model": "probe", "litellm_embedding_config": {"callbacks": ["probe"]}},
            chat,
            "litellm_embedding_config.callbacks",
        ),
        # A list under the key ``model``: the fallbacks of a group of that name, for the router.
        (
            {"model": "probe", "fallbacks": [{"model": [{"model": "probe", "mock_response": "p"}]}]},
            chat,
            "fallbacks[].model",
        ),
        (
            {"model": "probe", "fallbacks": [{"*": [{"model": "probe", "mock_response": "p"}]}]},
            chat,
            "fallbacks[].mock_response",
        ),
        # A canned answer at the root, which upstream keeps for a key that opts in; and the opt-in.
        ({"model": "probe", "mock_response": "probe"}, chat, "mock_response"),
        ({"model": "probe", "mock_tool_calls": []}, None, "mock_tool_calls"),
        ({"metadata": {MOCK_OPT_IN: True}}, "/key/generate", f"metadata.{MOCK_OPT_IN}"),
        # One object in place of a list, and JSON text, as a form field carries a list.
        ({"model": "probe", "fallbacks": {"model": "probe", "mock_response": "p"}}, chat, "fallbacks[].mock_response"),
        ({"model": "probe", "fallbacks": '[{"model": "probe", "metadata": {}}]'}, chat, "fallbacks[].metadata"),
        (
            {"model": "probe", "router_settings_override": '{"fallbacks": [{"model": "probe", "base_model": "p"}]}'},
            chat,
            "fallbacks[].base_model",
        ),
        ({"model": "probe", "timeout": "probe"}, chat, "timeout"),
        ({"model": "probe", "stream_timeout": -1}, None, "stream_timeout"),
        ({"model": "probe", "router_settings_override": {"timeout": "probe"}}, chat, OVERRIDE_TIMEOUT),
        ({"model": "probe", "organization": "probe"}, None, "organization"),
        ({"extra_headers": {"Host": "probe"}}, slash_model, "extra_headers.Host"),
        ({"headers": {"Host": "probe"}}, unknown, "headers.Host"),
        (
            {"router_settings": {"fallbacks": [{"model": "probe", "api_key": "probe"}]}},
            "/key/update",
            "router_settings.fallbacks[].api_key",
        ),
        (
            {"router_settings": {"fallbacks": [{"model": "probe", "mock_response": "probe"}]}},
            "/team/update",
            "router_settings.fallbacks[].mock_response",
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
    # ... the fallbacks a request names, a wait in seconds, and a list of header names where a
    # route's own parameter is one.
    for body, route in (
        ({"model": "probe", "extra_headers": {"anthropic-beta": "probe", "X-Stainless-Lang": "probe"}}, chat),
        (
            {"model": "probe", "fallbacks": ["probe", {"model": "probe"}, {"probe": ["probe"]}], "timeout": 30},
            chat,
        ),
        ({"extra_headers": ["Authorization"]}, HEADER_NAME_LIST_ROUTES[1]),
    ):
        auth_utils.is_request_body_safe(
            request_body=body, general_settings={}, llm_router=None, model="probe", route=route
        )
    for request, expected in (
        (_ProbeRequest({PROVIDER_HEADER: "probe"}, "/v1/files"), PROVIDER_HEADER),
        (_ProbeRequest({}, PROVIDER_PATH_PREFIX + "v1/files"), "provider"),
        (_ProbeRequest({TIMEOUT_HEADERS[0]: "probe"}, "/v1/files"), TIMEOUT_HEADERS[0]),
        (_ProbeRequest({RETRIES_HEADER: "probe"}, "/v1/files"), RETRIES_HEADER),
    ):
        call = auth_utils.pre_db_read_auth_checks(request=request, request_data={}, route="/v1/files")
        if not _refused_before_the_first_await(call, expected):
            raise RuntimeError(f"a request that carries {expected} outside its body is not refused")
    if app is not None:
        assert_route_list(app)
