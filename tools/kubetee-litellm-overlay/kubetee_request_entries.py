# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A request names at most 100 of each thing that only the gateway reads.

Some lists of a request are instructions to the gateway and never reach a model provider. Each of them has one
limit, ``MAX_ENTRIES`` (100), which is far more than a client sends (the documentation of LiteLLM shows two or three
tags, one or two guardrails, a few fallbacks):

- **Header fields** of a request, and the **parameters of its query string**.
- **Tags**: the header ``x-litellm-tags``, and ``tags`` in the body, in its ``metadata`` and in its
  ``litellm_metadata``, each counted for itself.
- **Guardrails**: ``guardrails`` in the body, in its ``metadata`` and in its ``litellm_metadata``.
- **Model names** in one request, wherever it names them: ``model`` and ``target_model_names`` in the body and in
  the query string, the header ``x-litellm-model``, ``session.model``, ``completion.model``, the names inside a
  file or batch id, and a model named in the path. A text with commas holds one name for each piece, alone or as
  an entry of a list.
- **Fallbacks**: ``fallbacks`` in the body.
- **The path** of a request: at most 32 segments (``MAX_SEGMENTS``), 100 names between commas, and 8192
  characters (``MAX_PATH``), counted on the decoded path. The longest route of LiteLLM has 7 segments and the
  deepest path of a provider that a pass-through route carries has under 20; an id that holds model names is a few
  hundred characters. The query string is not part of this.

A request over the limit is refused with 400 and a sentence that names the list, how many entries it has and the
limit: the head when the request arrives, the body when LiteLLM has parsed it. Nothing that a provider receives is
limited here: messages, tools, stop sequences, inputs and the like pass whatever their number.

How:

1. A layer right inside the check of large request bodies (``kubetee_request_size``) counts the path (of a
   WebSocket too), the header fields, the query parameters, the tags of ``x-litellm-tags`` and the model names of
   the head (``x-litellm-model``, and ``model`` and ``target_model_names`` in the query string), and answers 400 in
   the error shape of the route. The answer does not repeat any part of the request.
2. LiteLLM's reader of a request body (``read_request_body``) is wrapped before any module binds it: what it
   returns is counted, and a body over the limit raises the error LiteLLM raises for a body it cannot read (a
   ``ProxyException`` with 400), which every route already turns into its own error shape. A ``metadata`` that is
   sent as a string of JSON is read when it has more than 100 commas, and counted the same way. The result is kept
   with the request: a body that was refused is refused again at every later reading.
3. Two functions of LiteLLM get a second check, for a list that reaches them by a way the reader does not see:
   the merge of two tag lists (``merge_tags``) and the guardrails named in the metadata
   (``_process_guardrail_metadata``) refuse more than 1000 entries in all.
4. LiteLLM's removal of repeated model names (``_dedupe_model_candidates``) is replaced by one that gives the same
   list.
5. Model names are counted where LiteLLM collects them from all the places of a request
   (``_append_model_candidates``): the list it builds for one request holds at most 100, whichever places they
   came from. A refusal made while LiteLLM reads the names inside an id
   (``_extract_models_from_managed_resource_id``) is raised again when that function returns.
6. LiteLLM's two readers of the tool servers a text names (``extract_target_server_names_from_path`` and
   ``_get_mcp_servers_in_path``) are replaced by one that gives the same names (``servers_in_path``).
7. The step that sends one request to several models (``_route_request_single_attempt``) refuses a ``model`` with
   more than 100 names before it splits it, with and without ``stream``, whatever way the names came.

Always on; the limit is a constant of this file, not a setting. ``sitecustomize`` installs it, and
``kubetee-entrypoint.sh`` refuses to start when it is missing, when a function named above is gone or has another
text than the one this module was written for (``KNOWN``), or when a rehearsal of each check does not refuse.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, Final
from urllib.parse import parse_qsl

MAX_ENTRIES: Final = 100
# The second check, on what LiteLLM has put together from all the places of one request and of its key.
MAX_ENTRIES_IN_ALL: Final = 10 * MAX_ENTRIES
# The path of a request, decoded as the server hands it over: its segments, and its length in characters. The
# names between its commas have the limit of every list.
MAX_SEGMENTS: Final = 32
MAX_PATH: Final = 8192
_PATH_START: Final = 256

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
READER_MODULE: Final = "litellm.proxy.common_utils.http_parsing_utils"
MODELS_MODULE: Final = "litellm.proxy.auth.auth_utils"
ROUTE_MODULE: Final = "litellm.proxy.route_llm_request"
TAGS_MODULE: Final = "litellm.proxy.litellm_pre_call_utils"
GUARDRAILS_MODULE: Final = "litellm.proxy.utils"
SERVERS_MODULE: Final = "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp"
SERVERS_OF_ROUTE_MODULE: Final = "litellm.proxy.mcp_server.server"
_TAGS_HEADER: Final = b"x-litellm-tags"
_MODEL_HEADER: Final = b"x-litellm-model"
# The parameters of a query string that LiteLLM reads model names from, whatever their case.
_MODEL_PARAMETERS: Final = ("model", "target_model_names")
MODEL_NAMES: Final = "its model names"
# What the ``param`` of a refusal names, for the lists that are no member of the body.
PATH: Final = "its path"
_PARAMS: Final[Mapping[str, str]] = {
    PATH: "path",
    "its header fields": "headers",
    "its query string": "query",
    "its tags": "tags",
    "its guardrails": "guardrails",
    MODEL_NAMES: "model",
}
_STATE_FLAG: Final = "kubetee_request_entries_installed"
_MARK: Final = "__kubetee_request_entries__"
# The layers this one stays inside of, by name: they move themselves to the front when the stack is built.
_OUTSIDE: Final = ("ErrorTextMiddleware", "RequestSizeMiddleware", "RequestErrorsMiddleware")
_SIZE_MIDDLEWARE: Final = "RequestSizeMiddleware"
_METADATA: Final = ("metadata", "litellm_metadata")
_LISTS: Final = ("tags", "guardrails")
_LOG_EVERY_S: Final = 60.0
_log: Final = logging.getLogger("kubetee.request_entries")
_logged_at: Final[dict[str, float]] = {}

# The functions of LiteLLM this module wraps or replaces, with the SHA-256 of their source text at the pinned
# base. Another text stops the start: read the new function, see that the check still fits, then put its hash here.
KNOWN: Final[Mapping[tuple[str, str], str]] = {
    (READER_MODULE, "read_request_body"): "60d1365a0e9d7b8223f147a38792ab1d7926bcd90f63b7c17d8395c087cc6c56",
    (MODELS_MODULE, "_dedupe_model_candidates"): "1c0b10ff7cac315dccc3b9b7c155197e45b3a557181794731eeab976b7b258b9",
    (MODELS_MODULE, "_append_model_candidates"): "2d0d85a2bb5f90c45201e5f90fbeee7ae8b72ea95e3c9574eecef2004aebfa87",
    (MODELS_MODULE, "_extract_models_from_managed_resource_id"): (
        "1606617245beed91157997cf47e4b1189206c39fd710030023f5cff64c0825d9"
    ),
    (ROUTE_MODULE, "_route_request_single_attempt"): "45bf921d272629dba49c915a449085120ef9d474fbf0d61e859920815cdc2377",
    (TAGS_MODULE, "LiteLLMProxyRequestSetup.merge_tags"): "b758448c00a3016ce1674f3695949968f607fd822983d67026e46a3aa297011a",
    (GUARDRAILS_MODULE, "ProxyLogging._process_guardrail_metadata"): (
        "2d39b1c85b73236576d56c6d4e8967b01e2fe0f14f0c403623125d22f7084c19"
    ),
    (SERVERS_MODULE, "MCPRequestHandler.extract_target_server_names_from_path"): (
        "febef8420cdd4d0353a0d6212f6af01adbdae72ac4c95d745267b6dc6abff55b"
    ),
    (SERVERS_OF_ROUTE_MODULE, "_get_mcp_servers_in_path"): (
        "099f2ebb1b1ae9624bf310a7c7670f3d2916d423cd6aa5f07c0597c89c187f15"
    ),
}


# --- counting -----------------------------------------------------------------------


def sentence(where: str, count: int, limit: int = MAX_ENTRIES, what: str = "entries") -> str:
    return f"This request has {count} {what} in {where}. The gateway accepts at most {limit}."


def param(where: str) -> str:
    """What the ``param`` of a refusal names: the member, header or parameter in quotes, else the kind of list."""
    return _PARAMS.get(where) or where.split("'")[1]


def _names(value: object) -> int:
    """How many model names a value holds as LiteLLM reads it: a text is one name for each piece between its
    commas, alone or as an entry of a list."""
    if isinstance(value, str):
        return value.count(",") + 1
    if isinstance(value, (list, tuple, set)):
        return sum(item.count(",") + 1 if isinstance(item, str) else 1 for item in value if item is not None)
    return 0


def _metadata(value: object) -> object:
    """A ``metadata`` that came as a string of JSON, read when it can hold more entries than the limit."""
    if not isinstance(value, str) or value.count(",") < MAX_ENTRIES:
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        # Not JSON, or nested deeper than the parser goes: not counted, and passed on as it came.
        return None


def _lists(body: Mapping[str, object]) -> Iterator[tuple[str, int]]:
    for name in (*_LISTS, "fallbacks"):
        value = body.get(name)
        if isinstance(value, list):
            yield f"'{name}'", len(value)
    for name in ("model", "target_model_names"):
        yield f"'{name}'", _names(body.get(name))
    for slot in _METADATA:
        metadata = _metadata(body.get(slot))
        if isinstance(metadata, Mapping):
            for name in _LISTS:
                value = metadata.get(name)
                if isinstance(value, list):
                    yield f"'{slot}.{name}'", len(value)


def body_excess(body: object) -> tuple[str, int] | None:
    """The first list of a parsed body with more entries than the limit, and how many it has."""
    if not isinstance(body, Mapping):
        return None
    return next(((where, count) for where, count in _lists(body) if count > MAX_ENTRIES), None)


def _query_names(query: bytes) -> Iterator[tuple[str, int]]:
    """The model names in a query string, for each parameter LiteLLM reads them from. Read as the application
    reads it, and only when it has the commas and the parameters for more names than the limit."""
    if query.count(b",") + query.count(b"%2c") + query.count(b"%2C") + query.count(b"&") < MAX_ENTRIES:
        return
    counts: Final[dict[str, int]] = {}
    for name, value in parse_qsl(query.decode("latin-1"), keep_blank_values=True):
        parameter = name.lower()
        if parameter in _MODEL_PARAMETERS:
            counts[parameter] = counts.get(parameter, 0) + value.count(",") + 1
    for parameter, count in counts.items():
        yield f"the parameter '{parameter}' of its query string", count


def head_excess(scope: Mapping[str, Any]) -> tuple[str, int] | None:
    """The same for the head of a request: its header fields, its query parameters, the tags and the model names
    in its headers and in its query string."""
    headers: Final = scope.get("headers") or ()
    if len(headers) > MAX_ENTRIES:
        return "its header fields", len(headers)
    query: Final = scope.get("query_string") or b""
    if query.count(b"&") >= MAX_ENTRIES:
        parameters: Final = sum(1 for piece in query.split(b"&") if piece)
        if parameters > MAX_ENTRIES:
            return "its query string", parameters
    tags: Final = sum(value.count(b",") + 1 for name, value in headers if name.lower() == _TAGS_HEADER)
    if tags > MAX_ENTRIES:
        return "the header 'x-litellm-tags'", tags
    models: Final = sum(value.count(b",") + 1 for name, value in headers if name.lower() == _MODEL_HEADER)
    if models > MAX_ENTRIES:
        return "the header 'x-litellm-model'", models
    return next(((where, count) for where, count in _query_names(query) if count > MAX_ENTRIES), None)


def path_excess(scope: Mapping[str, Any]) -> tuple[str, int, int] | None:
    """What the path of a request has too many of (segments, names or characters), how many, and the limit. Three
    counts over the decoded path, before anything reads a name out of it."""
    path: Final = scope.get("path")
    if not isinstance(path, str):
        return None
    if len(path) > MAX_PATH:
        return "characters", len(path), MAX_PATH
    segments: Final = path.count("/")
    if segments > MAX_SEGMENTS:
        return "segments", segments, MAX_SEGMENTS
    names: Final = path.count(",") + 1
    if names > MAX_ENTRIES:
        return "names", names, MAX_ENTRIES
    return None


def _note(where: str, limit: int = MAX_ENTRIES) -> None:
    """One log line a minute for each list. Nothing of the request is in it."""
    now: Final = time.monotonic()
    if now - _logged_at.get(where, -_LOG_EVERY_S) >= _LOG_EVERY_S:
        _logged_at[where] = now
        _log.warning("refused a request with more than %d entries in %s", limit, where)


def refusal(where: str, count: int, limit: int = MAX_ENTRIES) -> Exception:
    """The error LiteLLM raises for a body it cannot read, which each route answers in its own shape."""
    from litellm.proxy._types import ProxyException

    _note(where, limit)
    return ProxyException(
        message=sentence(where, count, limit), type="invalid_request_error", param=param(where), code=400
    )


# --- the head of a request ----------------------------------------------------------


class RequestEntriesMiddleware:
    """Refuse a request whose head has too many entries, before anything works on them."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind: Final = scope.get("type")
        of_path: Final = path_excess(scope) if kind in ("http", "websocket") else None
        excess: Final = head_excess(scope) if kind == "http" and of_path is None else None
        if of_path is None and excess is None:
            await self.app(scope, receive, send)
            return
        from litellm.proxy.common_utils.anthropic_error_payload import route_error_content

        if of_path is not None:
            what, count, limit = of_path
            where = PATH
            # The shape of the error is chosen by how the path begins: nothing reads the rest of it. It is chosen
            # as for an HTTP request, which the answer to a WebSocket that is not accepted is.
            scope = {**scope, "type": "http", "path": scope["path"][:_PATH_START]}
        else:
            where, count = excess
            what, limit = "entries", MAX_ENTRIES
        _note(where, limit)
        message: Final = sentence(where, count, limit, what)
        # The members LiteLLM gives the refusal of a body, with the same values.
        openai: Final = {
            "error": {"message": message, "type": "invalid_request_error", "param": param(where), "code": "400"}
        }
        body: Final = json.dumps(route_error_content(scope, "invalid_request_error", message, openai)).encode("utf-8")
        headers: Final = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
        # The body was not read: over HTTP/1 the connection cannot be used for another request.
        if str(scope.get("http_version", "1.1")).startswith("1"):
            headers.append((b"connection", b"close"))
        if kind == "websocket":
            # Before the connection is accepted: the same answer where the server can send one, else a refusal.
            if "websocket.http.response" not in (scope.get("extensions") or {}):
                await send({"type": "websocket.close", "code": 1008})
                return
            await send({"type": "websocket.http.response.start", "status": 400, "headers": headers[:2]})
            await send({"type": "websocket.http.response.body", "body": body, "more_body": False})
            return
        await send({"type": "http.response.start", "status": 400, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})


# --- the body, and the functions of LiteLLM -----------------------------------------


def _marked(function: Any) -> Any:
    setattr(function, _MARK, True)
    return function


def _is_ours(function: object) -> bool:
    return getattr(function, _MARK, False) is True


def _fingerprint(function: Any) -> str:
    return hashlib.sha256(inspect.getsource(inspect.unwrap(function)).encode("utf-8")).hexdigest()


def _known(module_name: str, name: str, function: Any) -> Any:
    """``function`` when its text is the one this module was written for; else the start stops here."""
    found: Final = _fingerprint(function)
    if found != KNOWN[(module_name, name)]:
        raise RuntimeError(
            f"{module_name}.{name} is not the function kubetee_request_entries was written for "
            f"(its source has SHA-256 {found}): read it, see that the limit on entries still fits, "
            "and put the new hash in kubetee_request_entries.KNOWN"
        )
    return function


# The entry of a request's scope that holds what the count of its body found: the list over the limit and its
# number of entries, or an empty tuple.
_COUNTED: Final = "kubetee_request_entries_counted"


def is_refused(scope: Mapping[str, Any]) -> bool:
    """True when the body of this request was read and refused for a list over the limit. It is refused again at
    every later reading, so a caller that reads ahead of the application can leave the answer to the application."""
    return bool(scope.get(_COUNTED))


def _wrap_reader(module: Any) -> None:
    original: Final = module.read_request_body
    if _is_ours(original):
        return
    _known(READER_MODULE, "read_request_body", original)

    @functools.wraps(original)
    async def read_request_body(request: Any, *args: Any, **kwargs: Any) -> Any:
        body: Final = await original(request, *args, **kwargs)
        # Counted once for a request, at its first reading: LiteLLM keeps the parsed body with the request and adds
        # the tags of the key and of the team to that same object, so a later reading holds more than the caller
        # sent. What the count found stays with the request, and a refused body is refused at every reading.
        scope: Final = getattr(request, "scope", None)
        found = scope.get(_COUNTED) if isinstance(scope, dict) else None
        if found is None:
            found = body_excess(body) or ()
            if isinstance(scope, dict):
                scope[_COUNTED] = found
        if found:
            raise refusal(*found)
        return body

    wrapped: Final = _marked(read_request_body)
    # Both names, before any other module of LiteLLM imports them.
    module.read_request_body = wrapped
    module._read_request_body = wrapped


def unique_in_order(candidates: Any) -> list[str]:
    """Each model name once, in the order of its first place: what LiteLLM's own function gives."""
    return list(dict.fromkeys(candidates))


def _replace_dedupe(module: Any) -> None:
    original: Final = module._dedupe_model_candidates
    if _is_ours(original):
        return
    _known(MODELS_MODULE, "_dedupe_model_candidates", original)
    replacement: Final = _marked(functools.wraps(original)(lambda candidates: unique_in_order(candidates)))
    module._dedupe_model_candidates = replacement


# While LiteLLM reads the names inside an id, where it ignores errors: the numbers of names that were refused.
_INSIDE_AN_ID: Final[ContextVar[list[int] | None]] = ContextVar("kubetee_request_entries_inside_an_id", default=None)


def _distinct(value: object) -> set[str]:
    """The model names of a value as LiteLLM's ``_append_model_candidates`` reads them, each once."""
    items: Final = value if isinstance(value, (list, tuple, set)) else (value,)
    names: Final[set[str]] = set()
    for item in items:
        if isinstance(item, str):
            names.update(piece.strip() for piece in item.split(","))
        elif item is not None:
            names.add(str(item).strip())
    names.discard("")
    return names


def _wrap_collection(module: Any) -> None:
    """One limit on the model names LiteLLM collects for a request, from whichever places it reads them."""
    append: Final = module._append_model_candidates
    if _is_ours(append):
        return
    _known(MODELS_MODULE, "_append_model_candidates", append)
    from_id: Final = _known(
        MODELS_MODULE, "_extract_models_from_managed_resource_id", module._extract_models_from_managed_resource_id
    )

    @functools.wraps(append)
    def _append_model_candidates(candidates: list[str], value: object) -> None:
        if len(candidates) + _names(value) > MAX_ENTRIES:
            # Each name once, as LiteLLM leaves them: it reads the same name from more than one place of a request.
            count: Final = len(_distinct(value).union(candidates))
            if count > MAX_ENTRIES:
                inside_an_id: Final = _INSIDE_AN_ID.get()
                if inside_an_id is not None:
                    inside_an_id.append(count)
                raise refusal(MODEL_NAMES, count)
        append(candidates, value)

    @functools.wraps(from_id)
    def _extract_models_from_managed_resource_id(*args: Any, **kwargs: Any) -> Any:
        refused: Final[list[int]] = []
        before: Final = _INSIDE_AN_ID.set(refused)
        try:
            names: Final = from_id(*args, **kwargs)
        finally:
            _INSIDE_AN_ID.reset(before)
        if refused:
            raise refusal(MODEL_NAMES, refused[0])
        return names

    module._append_model_candidates = _marked(_append_model_candidates)
    module._extract_models_from_managed_resource_id = _marked(_extract_models_from_managed_resource_id)


# A text names tool servers after ``/mcp/``, up to its first ``?`` or ``#``.
_SERVERS: Final = "/mcp/"
_ONE_SERVER: Final = re.compile(r"^([^/]+(?:/[^/]+)?)(?:/.*)?$")
# Texts for the start check: every form the readers tell apart.
_SERVER_TEXTS: Final = (
    "/mcp",
    "/mcp/",
    "/mcp/sse/",
    "/mcp/a",
    "/mcp/a/b/c/d",
    "/mcp/a,b",
    "/mcp/a, b/c,d/e/f",
    "/mcp/a,b/c//d,/e",
    "/mcp/a,b/c//d",
    "/mcp/a,b/c/",
    "/mcp/a,b/c?d#e",
    "/mcp/a?b\nc",
    "/a/mcp/b,c",
    "/v1/mcp",
    "/v1/files/a,b",
)


def servers_in_path(path: str) -> list[str] | None:
    """The tool servers a text names, or None when it names none: what LiteLLM's own two readers give."""
    if path.rstrip("/") in ("/mcp/sse", "/mcp/sse/messages"):
        return None
    segments: Final = [segment for segment in path.split("/") if segment]
    if len(segments) >= 2 and segments[1] == "mcp" and segments[0] != "mcp":
        return [segments[0]]
    if not path.startswith(_SERVERS):
        return None
    start: Final = len(_SERVERS)
    end: Final = min(at for at in (path.find("?", start), path.find("#", start), len(path)) if at >= 0)
    # After the names: a query and a fragment of one line, as LiteLLM's pattern takes them.
    if end == start or "\n" in path[end:].removesuffix("\n"):
        return None
    named: Final = path[start:end]
    if "," not in named:
        one: Final = _ONE_SERVER.match(named)
        return [one.group(1) if one else named]
    # Several names, and maybe a path after them: it begins at the first slash from which on the text has no comma
    # and no empty segment.
    after: Final = max(named.rfind(","), named.rfind("//")) + 1
    cut: Final = -1 if named.endswith("/") else named.find("/", after)
    names: Final = named if cut < 0 else named[:cut]
    return [name.strip() for name in names.split(",") if name.strip()]


def _replace_servers(module: Any) -> None:
    handler: Final = module.MCPRequestHandler
    original: Final = handler.extract_target_server_names_from_path
    if _is_ours(original):
        return
    _known(SERVERS_MODULE, "MCPRequestHandler.extract_target_server_names_from_path", original)
    replacement: Final = _marked(functools.wraps(original)(lambda path: servers_in_path(path) or []))
    handler.extract_target_server_names_from_path = staticmethod(replacement)


def _replace_servers_of_route(module: Any) -> None:
    original: Final = module._get_mcp_servers_in_path
    if _is_ours(original):
        return
    _known(SERVERS_OF_ROUTE_MODULE, "_get_mcp_servers_in_path", original)
    module._get_mcp_servers_in_path = _marked(functools.wraps(original)(lambda path: servers_in_path(path)))


def _wrap_route(module: Any) -> None:
    """The same limit where one request is sent to each model its ``model`` names."""
    original: Final = module._route_request_single_attempt
    if _is_ours(original):
        return
    _known(ROUTE_MODULE, "_route_request_single_attempt", original)

    @functools.wraps(original)
    async def _route_request_single_attempt(*args: Any, **kwargs: Any) -> Any:
        data: Final = kwargs["data"] if "data" in kwargs else args[0] if args else None
        count: Final = _names(data.get("model")) if isinstance(data, Mapping) else 0
        if count > MAX_ENTRIES:
            raise refusal(MODEL_NAMES, count)
        return await original(*args, **kwargs)

    module._route_request_single_attempt = _marked(_route_request_single_attempt)


def _wrap_tags(module: Any) -> None:
    setup: Final = module.LiteLLMProxyRequestSetup
    original: Final = setup.merge_tags
    if _is_ours(original):
        return
    _known(TAGS_MODULE, "LiteLLMProxyRequestSetup.merge_tags", original)

    @functools.wraps(original)
    def merge_tags(request_tags: Any, tags_to_add: Any) -> Any:
        count: Final = sum(len(tags) for tags in (request_tags, tags_to_add) if isinstance(tags, list))
        if count > MAX_ENTRIES_IN_ALL:
            raise refusal("its tags", count, MAX_ENTRIES_IN_ALL)
        return original(request_tags, tags_to_add)

    wrapped: Final = _marked(merge_tags)
    setup.merge_tags = staticmethod(wrapped)
    setup._merge_tags = staticmethod(wrapped)


def _wrap_guardrails(module: Any) -> None:
    logging_class: Final = module.ProxyLogging
    original: Final = logging_class._process_guardrail_metadata
    if _is_ours(original):
        return
    _known(GUARDRAILS_MODULE, "ProxyLogging._process_guardrail_metadata", original)

    @functools.wraps(original)
    def _process_guardrail_metadata(self: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
        for slot in _METADATA:
            metadata = data.get(slot) if isinstance(data, Mapping) else None
            named = metadata.get("guardrails") if isinstance(metadata, Mapping) else None
            if isinstance(named, list) and len(named) > MAX_ENTRIES_IN_ALL:
                raise refusal("its guardrails", len(named), MAX_ENTRIES_IN_ALL)
        return original(self, data, *args, **kwargs)

    logging_class._process_guardrail_metadata = _marked(_process_guardrail_metadata)


_WRAPS: Final[tuple[tuple[str, Callable[[Any], None]], ...]] = (
    (READER_MODULE, _wrap_reader),
    (MODELS_MODULE, _replace_dedupe),
    (MODELS_MODULE, _wrap_collection),
    (ROUTE_MODULE, _wrap_route),
    (TAGS_MODULE, _wrap_tags),
    (GUARDRAILS_MODULE, _wrap_guardrails),
    (SERVERS_MODULE, _replace_servers),
    (SERVERS_OF_ROUTE_MODULE, _replace_servers_of_route),
)


# --- installation -------------------------------------------------------------------


def _place(app: Any) -> None:
    """Right inside the layers named in ``_OUTSIDE``, which read no list of a request."""
    from starlette.middleware import Middleware

    others: Final = [entry for entry in app.user_middleware if entry.cls is not RequestEntriesMiddleware]
    position = 0
    while position < len(others) and getattr(others[position].cls, "__name__", "") in _OUTSIDE:
        position += 1
    others.insert(position, Middleware(RequestEntriesMiddleware))
    app.user_middleware[:] = others


def install(app: Any) -> None:
    """Put the layer on ``app``, in its place whatever is added to the application afterwards."""
    if getattr(app.state, _STATE_FLAG, False):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the request entries middleware after the application has started")
    build: Final = app.build_middleware_stack

    # wraps() also copies the mark by which the error text middleware recognises its own build function.
    @functools.wraps(build)
    def build_middleware_stack() -> Any:
        _place(app)
        return build()

    app.build_middleware_stack = build_middleware_stack
    _place(app)
    setattr(app.state, _STATE_FLAG, True)


def _layers(app: Any) -> list[Any]:
    layers: Final[list[Any]] = []
    layer = app.build_middleware_stack()
    while layer is not None:
        layers.append(layer)
        layer = getattr(layer, "app", None)
    return layers


def assert_placed(app: Any) -> None:
    names: Final = [type(layer).__name__ for layer in _layers(app)]
    if names.count(RequestEntriesMiddleware.__name__) != 1:
        raise RuntimeError("the request entries middleware is not installed on this application")
    position: Final = names.index(RequestEntriesMiddleware.__name__)
    if _SIZE_MIDDLEWARE not in names[:position]:
        raise RuntimeError("the request entries middleware must sit inside the check of large request bodies")
    outside: Final = [name for name in names[:position] if name not in ("ServerErrorMiddleware", *_OUTSIDE)]
    if outside:
        raise RuntimeError(f"the request entries middleware must sit outside {', '.join(outside)}")


def _run(work: Any) -> Any:
    """The result of a coroutine, also when this thread already runs an event loop."""
    result: Final[list[Any]] = []

    def run() -> None:
        try:
            result.append((True, asyncio.run(work)))
        except BaseException as error:  # noqa: BLE001  # handed to the caller below
            result.append((False, error))

    thread: Final = threading.Thread(target=run)
    thread.start()
    thread.join()
    done, value = result[0]
    if not done:
        raise value
    return value


def _refuses(call: Callable[[], object]) -> bool:
    from litellm.proxy._types import ProxyException

    try:
        call()
    except ProxyException as error:
        return str(error.code) == "400" and "The gateway accepts at most" in str(error.message)
    return False


def _read(body: Mapping[str, object]) -> object:
    """``body`` as a request, through LiteLLM's reader as the routes have bound it."""
    from starlette.requests import Request

    from litellm.proxy.auth import user_api_key_auth as auth_module

    text: Final = json.dumps(body).encode("utf-8")
    sent: Final = iter([{"type": "http.request", "body": text, "more_body": False}])

    async def receive() -> dict[str, Any]:
        return next(sent)

    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(text)).encode("ascii"))],
    }
    return _run(auth_module._read_request_body(Request(scope, receive)))


def _read_twice(body: Mapping[str, object]) -> object:
    """``body`` read a second time by a caller that set the refusal of its first reading aside."""
    from starlette.requests import Request

    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth import user_api_key_auth as auth_module

    text: Final = json.dumps(body).encode("utf-8")

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": text, "more_body": False}

    async def twice() -> object:
        scope: Final = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(text)).encode("ascii"))],
        }
        try:
            await auth_module._read_request_body(Request(scope, receive))
        except ProxyException:
            pass
        if not is_refused(scope):
            raise RuntimeError("a refused request body is not kept as refused with its request")
        return await auth_module._read_request_body(Request(scope, receive))

    return _run(twice())


def _assert_model_names(models: Any, route: Any, most: list[str], over: list[str]) -> None:
    """A rehearsal of each place LiteLLM collects model names from, at the limit and one over it."""
    import base64

    def collect(path: str, body: Mapping[str, object], **more: Any) -> object:
        return models._extract_model_candidates_from_request(request_data=body, route=path, **more)

    def held_in_id(names: list[str]) -> str:
        text: Final = f"litellm_proxy:application/octet-stream;unified_id,a;target_model_names,{','.join(names)}"
        return base64.urlsafe_b64encode(text.encode("ascii")).decode("ascii").rstrip("=")

    def places(names: list[str]) -> tuple[tuple[str, Mapping[str, object], Mapping[str, Any]], ...]:
        joined: Final = ",".join(names)
        return (
            ("/v1/chat/completions", {"model": joined}, {}),
            ("/v1/chat/completions", {"model": [",".join(names[:60]), *names[60:]]}, {}),
            ("/v1/chat/completions", {"target_model_names": joined}, {}),
            ("/v1/realtime/client_secrets", {"session": {"model": joined}}, {}),
            ("/v1/evals/a/runs", {"completion": {"model": joined}}, {}),
            ("/v1/files", {}, {"request_query_params": {"model": joined}}),
            ("/v1/files", {}, {"request_headers": {_MODEL_HEADER.decode("ascii"): joined}}),
            ("/v1/files", {}, {"request_query_params": {"target_model_names": joined}}),
            ("/v1/batches", {"input_file_id": held_in_id(names)}, {}),
            # From several places together: one list, one limit.
            ("/v1/files", {"model": names[:50]}, {"request_headers": {"X-LiteLLM-Model": ",".join(names[50:])}}),
        )

    for (path, body, more), (_, over_body, over_more) in zip(places(most), places(over)):
        if collect(path, body, **more) != most:
            raise RuntimeError(f"100 model names of a request to {path} are not collected as LiteLLM collects them")
        if not _refuses(lambda path=path, body=over_body, more=over_more: collect(path, body, **more)):
            raise RuntimeError(f"101 model names in a request to {path} are not refused where they are collected")

    def send(names: list[str], **more: Any) -> object:
        data: Final = {"model": ",".join(names), "messages": [], **more}
        return _run(route.route_request(data=data, llm_router=None, user_model=None, route_type="acompletion"))

    for more in ({}, {"stream": True}):
        if not _refuses(lambda more=more: send(over, **more)):
            raise RuntimeError("a request to more than 100 models is not refused before it is sent to each")


async def _head(scope: dict[str, Any]) -> int | None:
    answered: Final[list[int]] = []

    async def application(_scope: Any, _receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def send(message: dict[str, Any]) -> None:
        if message["type"] in ("http.response.start", "websocket.http.response.start"):
            answered.append(message["status"])
        elif message["type"] == "websocket.close":
            answered.append(403)  # what a server answers to a WebSocket that is closed before it is accepted

    await RequestEntriesMiddleware(application)(scope, None, send)
    return answered[0] if answered else None


def assert_functions() -> None:
    """Fail unless each function of LiteLLM is wrapped where LiteLLM calls it, and refuses in a rehearsal."""
    quiet: Final = _log.disabled
    _log.disabled = True  # the refusals of the rehearsal are not requests
    try:
        _assert_functions()
    finally:
        _log.disabled = quiet
        _logged_at.clear()


def _assert_functions() -> None:
    import importlib

    reader: Final = importlib.import_module(READER_MODULE)
    models: Final = importlib.import_module(MODELS_MODULE)
    route: Final = importlib.import_module(ROUTE_MODULE)
    setup: Final = importlib.import_module(TAGS_MODULE).LiteLLMProxyRequestSetup
    logging_class: Final = importlib.import_module(GUARDRAILS_MODULE).ProxyLogging
    auth: Final = importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    handler: Final = importlib.import_module(SERVERS_MODULE).MCPRequestHandler
    of_route: Final = importlib.import_module(SERVERS_OF_ROUTE_MODULE)
    wrapped: Final = {
        f"{READER_MODULE}.read_request_body": reader.read_request_body,
        f"{READER_MODULE}._read_request_body": reader._read_request_body,
        "the reader as the key check has bound it": auth._read_request_body,
        f"{MODELS_MODULE}._dedupe_model_candidates": models._dedupe_model_candidates,
        f"{MODELS_MODULE}._append_model_candidates": models._append_model_candidates,
        f"{MODELS_MODULE}._extract_models_from_managed_resource_id": models._extract_models_from_managed_resource_id,
        f"{ROUTE_MODULE}._route_request_single_attempt": route._route_request_single_attempt,
        f"{TAGS_MODULE}.LiteLLMProxyRequestSetup.merge_tags": setup.merge_tags,
        f"{TAGS_MODULE}.LiteLLMProxyRequestSetup._merge_tags": setup._merge_tags,
        f"{GUARDRAILS_MODULE}.ProxyLogging._process_guardrail_metadata": logging_class._process_guardrail_metadata,
        f"{SERVERS_MODULE}.MCPRequestHandler.extract_target_server_names_from_path": (
            handler.extract_target_server_names_from_path
        ),
        f"{SERVERS_OF_ROUTE_MODULE}._get_mcp_servers_in_path": of_route._get_mcp_servers_in_path,
    }
    for name, function in wrapped.items():
        if not _is_ours(function):
            raise RuntimeError(f"{name} is not wrapped by kubetee_request_entries")
    for (module_name, name), _ in KNOWN.items():
        target = importlib.import_module(module_name)
        for part in name.split("."):
            target = getattr(target, part)
        _known(module_name, name, target)

    over: Final = [str(number) for number in range(MAX_ENTRIES + 1)]
    most: Final = over[:MAX_ENTRIES]
    for body in ({"tags": most, "metadata": {"tags": most, "guardrails": most}, "model": ",".join(most)},):
        if _read(body) != body:
            raise RuntimeError("a request body with 100 entries in a list is not read as it was sent")
    for body in (
        {"tags": over},
        {"guardrails": over},
        {"fallbacks": over},
        {"model": over},
        {"model": ",".join(over)},
        {"model": [",".join(over)]},
        {"target_model_names": ",".join(over)},
        {"metadata": {"tags": over}},
        {"litellm_metadata": {"guardrails": over}},
        {"metadata": json.dumps({"tags": over})},
    ):
        if not _refuses(lambda body=body: _read(body)):
            raise RuntimeError(f"a request body with 101 entries in {next(iter(body))} is not refused when it is read")
    if not _refuses(lambda: _read_twice({"tags": over})):
        raise RuntimeError("a request body that was refused is not refused when it is read again")

    names: Final = ["b", "a", "b", "c", "a"]
    if models._dedupe_model_candidates(names) != ["b", "a", "c"] or models._dedupe_model_candidates(()) != []:
        raise RuntimeError("repeated model names are not removed as LiteLLM removes them")
    _assert_model_names(models, route, most, over)
    in_all: Final = [str(number) for number in range(MAX_ENTRIES_IN_ALL + 1)]
    if setup.merge_tags(["a", "b"], ["b", "c"]) != ["a", "b", "c"]:
        raise RuntimeError("two tag lists are not merged as LiteLLM merges them")
    if not _refuses(lambda: setup.merge_tags(in_all[:1], in_all[1:])):
        raise RuntimeError("a merge of more than 1000 tags is not refused")
    if not _refuses(lambda: logging_class._process_guardrail_metadata(None, {"metadata": {"guardrails": in_all}})):
        raise RuntimeError("more than 1000 guardrails in the metadata of a request are not refused")

    # The pinned text of LiteLLM's own readers is behind each replacement: the same answers, text by text.
    for reader_of_servers in (handler.extract_target_server_names_from_path, of_route._get_mcp_servers_in_path):
        for text in _SERVER_TEXTS:
            if reader_of_servers(text) != inspect.unwrap(reader_of_servers)(text):
                raise RuntimeError("the tool servers of a text are not read as LiteLLM reads them")

    field: Final = (b"x-a", b"1")
    names_most: Final = b"model=" + b",".join([b"a"] * MAX_ENTRIES)
    scopes: Final = (
        ({"headers": [field] * MAX_ENTRIES, "query_string": b"&".join([b"a=1"] * MAX_ENTRIES)}, 200),
        ({"headers": [(_TAGS_HEADER, b",".join([b"a"] * MAX_ENTRIES))]}, 200),
        ({"headers": [field] * (MAX_ENTRIES + 1)}, 400),
        ({"headers": [field], "query_string": b"&".join([b"a=1"] * (MAX_ENTRIES + 1))}, 400),
        ({"headers": [(_TAGS_HEADER, b",".join([b"a"] * (MAX_ENTRIES + 1)))]}, 400),
        ({"headers": [(_MODEL_HEADER, b",".join([b"a"] * MAX_ENTRIES))], "query_string": names_most}, 200),
        ({"headers": [(_MODEL_HEADER, b",".join([b"a"] * (MAX_ENTRIES + 1)))]}, 400),
        ({"headers": [field], "query_string": b"model=" + b",".join([b"a"] * (MAX_ENTRIES + 1))}, 400),
        ({"headers": [field], "query_string": b"Target_Model_Names=" + b"%2C".join([b"a"] * (MAX_ENTRIES + 1))}, 400),
    )
    for scope, status in scopes:
        if _run(_head({"type": "http", "path": "/v1/chat/completions", "http_version": "1.1", **scope})) != status:
            raise RuntimeError(f"the head of a request is not answered with {status} at the limit of entries")
    answers: Final = {"websocket.http.response": {}}
    deepest: Final = "/mcp/" + ",".join(["a"] * MAX_ENTRIES) + "/b" * (MAX_SEGMENTS - 2)
    paths: Final = (
        ({"path": deepest}, 200),
        ({"path": deepest + "c" * (MAX_PATH - len(deepest))}, 200),
        ({"path": deepest + "/b"}, 400),
        ({"path": "/mcp/a," + deepest[len("/mcp/") :]}, 400),
        ({"path": deepest + "c" * (MAX_PATH - len(deepest) + 1)}, 400),
        ({"path": deepest, "type": "websocket", "extensions": answers}, 200),
        ({"path": deepest + "/b", "type": "websocket", "extensions": answers}, 400),
        ({"path": deepest + "/b", "type": "websocket"}, 403),
    )
    for scope, status in paths:
        if _run(_head({"type": "http", "http_version": "1.1", "headers": [field], **scope})) != status:
            raise RuntimeError(f"a request is not answered with {status} at the limits of its path")


def assert_installed(app: Any) -> str:
    """Fail unless the layer is in its place and every function of LiteLLM is wrapped and refuses.
    Gives back a line for the start log.

    Builds a stack of its own to look at: call it in the process that runs the start checks, not in a serving one.
    """
    assert_placed(app)
    assert_functions()
    return (
        f"request entries: at most {MAX_ENTRIES} header fields, query parameters, tags, guardrails, "
        f"model names and fallbacks in one request, and a path of at most {MAX_SEGMENTS} segments, "
        f"{MAX_ENTRIES} names and {MAX_PATH} characters"
    )


def install_on_import() -> None:
    """Wrap each function of LiteLLM right after its module is executed, and install on the proxy's application."""
    from kubetee_import_hooks import after_import

    for module_name, wrap in _WRAPS:
        after_import(module_name, wrap)
    after_import(PROXY_MODULE, _install_on_proxy)


def _install_on_proxy(module: Any) -> None:
    install(module.app)
