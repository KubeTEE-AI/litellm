# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-facing error text without backend internals; the reason a client needs stays.

LiteLLM passes a backend's error text through to the client almost verbatim, and
its router appends its own narration. Measured on the KubeTEE gateway
(2026-12-13), one invalid request could return:

- the exception chain: ``litellm.BadRequestError: OpenAIException - ``;
- the serving engine's traceback (``File "/…/http_server.py", line N, in …``), a
  C++ source path and line with a log timestamp, and raw pydantic error dicts
  (``{'type': …, 'loc': ('body', …, 'ChatCompletionMessageUserParam', …), …}``);
- an inference provider's nested envelope (``Error code: 400 - {'detail': …}``);
- a JSON Schema library's metaschema dump;
- the router's narration: ``LiteLLM: model group '…' failed with the error
  above. Fallback to <internal row> also failed: <the whole error again>``, or
  the list of model groups that have fallbacks configured;
- cooldown internals (``pre-call-checks=…, cooldown_list=[<deployment ids>]``);
- and, as response headers, the backend's URL (``x-litellm-model-api-base``) and
  the backend's model string (``x-litellm-model-name``).

This module rewrites what the client receives, on client routes only
(inference, search tools, batches, files, vector stores, the Anthropic
passthrough and the MCP gateway):

- JSON error bodies (``{"error": {...}}``, ``{"error": "..."}``, Anthropic's
  ``{"type": "error", "error": {...}}``, FastAPI ``{"detail": ...}`` and
  ``{"detail": {"error": ...}}``), ``data:`` error frames in event streams, a
  Responses object with ``status: failed``, and MCP JSON-RPC errors (a failed
  tool result is the tool's own report: only in-cluster hosts and system-root
  paths are removed from it): ``message`` keeps the field and the reason ("messages[0].role:
  'role' must be one of … (got 'wizard')", "max_completion_tokens is too large:
  99999999. This model supports at most 1048576 completion tokens.") and loses
  the items above. The HTTP status and ``type`` are never changed, so client
  retry logic keeps working. ``code`` is changed only when it merely echoes the
  HTTP status and the provider's envelope has its own ``code`` member
  (``rate_limit_exceeded``); a 400 or 413 whose reason (the client's echoed
  values removed) says the context length was exceeded gets
  ``context_length_exceeded``. ``param`` is filled when the
  reason names exactly one field. ``provider_specific_fields`` (a copy of the
  raw provider error) keeps only a guardrail's ``detection_message``,
  ``guardrail_name`` and ``guardrail_mode``; the detection message is also added
  to ``message``. A client's own echoed value stays, cut to 60 characters; its
  own paths (under /home and /tmp, or relative outside engine packages) and
  version strings stay, and so do public KubeTEE names (``llm.kubetee.ai``,
  ``kbs.kubetee.ai``); backend serving names (``*.inference.kubetee.ai``),
  cluster names, bare service URLs and private addresses go. The shape stays: a string error stays a
  string, a JSON-RPC error keeps only its members.
- An outside provider's text about its account with the gateway (prices, the
  gateway's balance or plan, a header or key setting only the gateway can
  change) is not cleaned but replaced: "This model is not available right now.
  Try again later or use another model.", or the text for a configuration error
  when the status is about the request (400, 404, 413, 415, 422). There only a
  header or key setting counts, because a client's own tool can have a "price".
  None of the provider's code, parameter or extra fields is sent; status and
  type stay. The gateway's own words to a client about its budget are not
  touched (``provider_terms``).
- Every error object carries ``request_id``: the response's ``x-litellm-call-id``
  (added when LiteLLM set none). One WARNING line on the ``LiteLLM Proxy``
  logger records the rewrite under that id: status, route, type, code, row id,
  backend model string, model group, the classes of detail removed, a SHA-256
  prefix and length of the original, and the provider's own error code when it
  sent one. It carries no error text: provider and engine text can quote the
  request, and ``kubetee_privacy`` keeps request
  content off stdout (its alerts name the class, status and call id the same
  way). It clears that module's INFO floor.
- If cleaning itself fails, the client gets the original status, type and code
  with a generic message (a 4xx never becomes a 500, a stream is not cut), and
  the WARNING line names the exception class.
- ``x-litellm-model-api-base``, ``x-litellm-model-name``,
  ``x-litellm-fallback-errors`` (the raw text of failed fallback hops, on a
  successful response) and every ``llm_provider-*`` header (the backend's own
  response headers) are removed from every response. ``x-litellm-model-id``
  stays: session-affinity verification compares it across turns. The retry and
  fallback counts and the proof headers are not touched.

Admin and management routes are not rewritten: an operator's write refusal
(for example the RedPill row guard naming the required ``api_base``) keeps its
full text.

Event streams are not buffered: a frame passes as soon as its line is
complete, and only lines that carry an error object are parsed. A successful
JSON body on a route that can report a failure in a 200 (Responses, MCP) is
buffered up to 1 MiB and parsed only if it contains a failure marker. A
larger one passes through untouched unless its first 1 MiB shows a real
failure (``"status": "failed"``, an ``"error"`` object, ``"isError": true``):
then it is buffered up to 8 MiB and cleaned. If cleaning a 200 body fails,
its shape stays and only its error text becomes the generic message.

It stays the outermost user middleware even when another is added later with
``add_middleware`` (the opt-in btauth/1 middleware is): the order is fixed when
the stack is built on the first request.

Always on: ``sitecustomize`` installs it once ``litellm.proxy.proxy_server`` is
imported, and ``kubetee-entrypoint.sh`` refuses to start without it.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.machinery
import ipaddress
import json
import logging
import re
import sys
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Final

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
_STATE_FLAG: Final = "kubetee_error_text_installed"
_LOG: Final = logging.getLogger("LiteLLM Proxy")

# The backend's URL and model string, and the raw error text of failed fallback
# hops (sent on a successful response). ``llm_provider-*`` (the backend's own
# response headers: server, date, its request id) is dropped by prefix. The
# retry and fallback counts (``x-litellm-attempted-*``) stay: numbers only.
DROPPED_HEADERS: Final = frozenset({b"x-litellm-model-api-base", b"x-litellm-model-name", b"x-litellm-fallback-errors"})
DROPPED_HEADER_PREFIXES: Final = (b"llm_provider-",)
CALL_ID_HEADER: Final = b"x-litellm-call-id"
ECHO_MAX: Final = 60
# Cleaning works on at most this much text (bounded regex work per error); the
# reason a client needs is at the start.
CLEAN_MAX: Final = 16384
# A successful body on a route that can report a failure in a 200 is buffered
# up to this size; a larger one passes through untouched. An error body larger
# than this is replaced by a generic error.
BUFFER_MAX: Final = 1 << 20
# Answers of a layer inside this middleware that it must pass as they are (kubetee_client_e2ee: an
# answer it encrypted, whose error text this middleware's inner run cleaned on the plaintext, and
# its own fixed refusals with the instance's attestation). The layer says so per request, on an
# object this middleware puts on the scope under this key; a response cannot say it for itself.
# Nothing is put on the scope until ``accept_layer_answers`` was called, which that layer does when
# it is installed.
LAYER_ANSWER: Final = "kubetee.error_text.layer_answer"
_layer_answers = False


class LayerAnswer:
    """``own`` is set by the inner layer when the answer of this request is its own."""

    __slots__ = ("own",)

    def __init__(self) -> None:
        self.own = False


def accept_layer_answers() -> None:
    """From now on a layer inside this middleware can mark an answer as its own (see ``LAYER_ANSWER``)."""
    global _layer_answers
    _layer_answers = True
# A successful body whose first BUFFER_MAX bytes show a real failure (a failed
# Responses object, a JSON-RPC error object, a failed tool result) is buffered
# up to this size and cleaned; beyond it, it passes and the WARNING line says so.
FAILED_BUFFER_MAX: Final = 8 << 20
_REAL_FAILURE: Final = re.compile(rb'"status"\s*:\s*"failed"|"error"\s*:\s*\{|"isError"\s*:\s*true')

# Client routes: inference after an optional /v1, /openai/deployments/<name> or
# /engines/<name> prefix, search tools, batches, files, vector stores, the
# Anthropic passthrough and the MCP gateway. Admin routes (/model/*, /key/*,
# /config/*, /v1/mcp/server ...) keep their full error text.
_INFERENCE: Final = re.compile(
    r"^(?:(?:/v1)?(?:/openai/deployments/[^/]+|/engines/[^/]+)?"
    r"/(?:chat/completions|completions|embeddings|responses|messages|images|videos|audio|rerank|moderations"
    r"|models/[^/]+$|realtime|search|batches|files|vector_stores)(?:/|$)"
    r"|/anthropic/|/mcp(?:-rest)?(?:/|$)|/[^/]+/mcp/?$)"
)
# Routes whose successful (200) JSON bodies can carry an error: a Responses
# object with ``status: failed``, and MCP JSON-RPC errors and failed tool results.
_ERRORS_IN_200: Final = re.compile(r"^(?:/v1)?/responses(?:/|$)|^/mcp(?:-rest)?(?:/|$)|^/[^/]+/mcp/?$")

# --- message cleaning -------------------------------------------------------

_ROUTER_OUTCOME: Final = "\n\nLiteLLM: model group '"
_CHAIN_PREFIX: Final = re.compile(
    r"^(?:litellm\.[A-Za-z]+:\s*|[A-Z]\w*(?:Error|Exception):\s+|[A-Z]\w*(?:Error|Exception)\s+-\s+)"
)
_ENVELOPE: Final = re.compile(r"^Error code:\s*\d{3}\s*-\s*", re.S)
_PROVIDER_FAILED: Final = re.compile(r"^Provider failed for model '[^']*':\s*")
_RETRIED: Final = re.compile(r"LiteLLM Retried: \d+ times?(?:, LiteLLM Max Retries: \d+)?")
# The marker and the exception class after it go; the reason after them stays.
_ORIGINAL_EXCEPTION: Final = re.compile(r"Original exception:\s*(?:[\w.]+(?:Error|Exception):\s*)?")
# Router narration lines, only at the start of a line (a client sentence that
# mentions ``model_group=`` mid-line is kept).
_ROUTER_LINES: Final = re.compile(
    r"^[ \t]*(?:Received Model Group=|Available Model Group Fallbacks=|Error doing the fallback:|model_group="
    r"|model=[^\n]*?context_window_fallbacks=|Set 'context_window_fallback')[^\n]*",
    re.M,
)
# What ``_drop_cooldown`` removes. The pattern is kept as the meaning only: the function gives its
# result, and the tests compare the two.
_COOLDOWN: Final = re.compile(r"Passed model=[^\n]*?pre-call-checks=\S+,\s*cooldown_list=\[[^\]]*\]")
_COOLDOWN_START: Final = "Passed model="
_COOLDOWN_CHECKS: Final = "pre-call-checks="
_COOLDOWN_LIST: Final = re.compile(r",\s*cooldown_list=\[")
_NOT_SPACE: Final = re.compile(r"\S*")
_TRACEBACK_HEAD: Final = re.compile(r"^\s*Traceback \(most recent call last\):\s*$")
_TRACEBACK_FRAME: Final = re.compile(r"^\s*File \"[^\"]*\", line \d+(?:, in .*)?$")
_LOG_STAMP: Final = re.compile(r"\[\d{2}:\d{2}:\d{2}(?:\.\d+)?\]\s*")
# Atomic path token, absolute or relative (no backtracking into it), anchored at a token start; the
# extension is checked in Python, so a long path-like input stays linear.
_PATH_TOKEN: Final = re.compile(r"(?<![\w.\-+@/\\])(?:[A-Za-z]:|(?>[\w.\-+@]+))?(?>(?:[/\\][\w.\-+@]+)+)(?::\d+)*:?\s*")
_SOURCE_EXT: Final = re.compile(r"\.(?:py|pyx|pyi|cc|cpp|cxx|c|h|hh|hpp|cu|cuh|rs|go|js|ts|java|so)(?::\d+)*:?\s*$")
# System and image roots. /home and /tmp are left out: a client's own file
# (``/home/user/notes.txt``, ``/tmp/data.csv``) is part of its reason and stays.
_INTERNAL_PATH: Final = re.compile(
    r"(?<![\w/])/(?:sgl-workspace|vllm-workspace|workspace|project|app|opt|usr|root|models|mnt|var|srv"
    r"|run|etc|proc|dev|nix)/[^\s'\"`,;)\]]*"
)
_HOST_SUFFIXES: Final = (
    # Backend serving endpoints only: public names (llm., staging-llm., kbs.,
    # docs.) stay readable in a message.
    ".inference.kubetee.ai",
    ".svc",
    ".svc.cluster.local",
    ".cluster.local",
    ".internal",
    ".local",
    ".localdomain",
    "redpill.ai",
    "chutes.ai",
    ".phala.com",
    ".near.ai",
)
_URL: Final = re.compile(r"\b(?:https?|wss?|grpcs?)://[^\s'\"`<>)\]]+")
_HOSTNAME: Final = re.compile(
    r"(?<![\w.@/-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:inference\.kubetee\.ai|svc(?:\.cluster\.local)?|cluster\.local"
    r"|internal|redpill\.ai|chutes\.ai|phala\.com|near\.ai)(?::\d+)?(?![\w-]|\.\w)",  # a full stop may follow
    re.I,
)
_IPV4: Final = re.compile(r"(?<![\w.])((?:\d{1,3}\.){3}\d{1,3})(:\d{1,5})?(?![\w.])")
_SHARED_NET: Final = ipaddress.ip_network("100.64.0.0/10")
_LOCALHOST: Final = re.compile(r"(?<![\w.-])localhost(?::\d+)?(?![\w.-])", re.I)
_SCHEMA_WHERE: Final = re.compile(r"\nOn ((?:schema|instance)(?:\[[^\n]*\])?):\n[ \t]*")
_SENTENCE_GLUE: Final = re.compile(r"(\d)\.([A-Z])")
_PUBLIC_LITELLM_HOSTS: Final = frozenset({"docs.litellm.ai"})
_CONFIG_ERRORS: Final = (
    "Unmapped LLM provider",
    "LLM Provider NOT provided",
    "custom_llm_provider=",
)
CONFIG_ERROR_MESSAGE: Final = (
    "This model is not available right now: the gateway could not route the request. "
    "Quote the request_id when contacting support."
)
EMPTY_MESSAGE: Final = "The model backend rejected the request."
# An outside provider's words about its account with the gateway: its prices, the gateway's
# balance or plan, a header or key setting that only the gateway can change. A client can do
# nothing with them, so none of the text is sent (see ``provider_terms``).
NOT_AVAILABLE_MESSAGE: Final = "This model is not available right now. Try again later or use another model."
# How LiteLLM marks an upstream's text; the gateway's own refusals carry neither form.
# Only searched for, never replaced: letters in front of "Exception" change nothing.
_UPSTREAM_TEXT: Final = re.compile(r"Exception\s+-\s|\bError code:\s*\d{3}\s*-\s")
_ACCOUNT_SETTING: Final = re.compile(r"\b(?:api[ _-]?key|account)(?:['’]s|s)?\s+settings?\b", re.I)
_PRIVATE_HEADER: Final = re.compile(r"(?<![\w./-])x-[a-z0-9]+(?:-[a-z0-9]+)+(?![\w/-]|\.\w)", re.I)
_HEADER_WORD: Final = re.compile(r"\bheaders?\b", re.I)
# The header the gateway adds to a request (redpill_tee.NO_ALIASING): a refusal over it is about the gateway's row.
_ADDED_HEADER: Final = re.compile(r"(?<![\w-])x-no-aliasing(?![\w-])", re.I)
# The state of the gateway's own key with the provider: its spend limit, a key or a workspace the provider does not know.
_KEY_STATE: Final = re.compile(
    r"\bapi[ _-]?key\s+spend(?:ing)?\s+limit\b|\binvalid\s+or\s+expired\s+api[ _-]?key\b|\bworkspace\s+not\s+found\b", re.I)
_COMMERCIAL: Final = re.compile(
    r"(?<![a-z])(?:discount(?:s|ed)?|pric(?:e|es|ed|ing)|balance|credits?|billing|billed|invoices?|payments?"
    r"|top[ _-]?up)(?![a-z])|\d\s?% off\b",
    re.I,
)
# Refusals about the request itself: their reason can use the same words about the client's own
# content (a tool with a ``price`` field), so there only a header or key setting counts.
_REQUEST_STATUSES: Final = frozenset({400, 404, 413, 415, 422})
FAILED_MESSAGE: Final = "The request failed. Quote the request_id when contacting support."
# ``provider_specific_fields`` keys a client needs: which guardrail refused and why.
KEPT_PROVIDER_FIELDS: Final = ("detection_message", "guardrail_name", "guardrail_mode")
_CODE_TOKEN: Final = re.compile(r"""["']code["']\s*:\s*["']([A-Za-z][\w.-]{2,63})["']""")
_CONTEXT_LENGTH: Final = re.compile(
    r"maximum context length|context length exceeded|exceeds? the (?:model's )?context window"
    r"|prompt is too long: \d+ tokens",
    re.I,
)


def _scan_literal(text: str, start: int) -> int:
    """End index (exclusive) of the Python literal that starts at ``start``."""
    length = len(text)
    i = start
    if i >= length:
        return i
    if text[i] in "'\"":
        quote = text[i]
        i += 1
        while i < length:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == quote:
                return i + 1
            i += 1
        return length
    depth = 0
    while i < length:
        char = text[i]
        if char in "'\"":
            i = _scan_literal(text, i)
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                return i
            depth -= 1
            if depth == 0:
                return i + 1
        elif char == "," and depth == 0:
            return i
        i += 1
    return length


def _field(item: str, name: str, after: int = 0) -> tuple[str | None, int]:
    marker = f"'{name}': "
    at = item.find(marker, after)
    if at < 0:
        return None, after
    begin = at + len(marker)
    end = _scan_literal(item, begin)
    return item[begin:end], end


def _loc_path(raw: str) -> str | None:
    try:
        loc = ast.literal_eval(raw)
    except Exception:  # noqa: BLE001 - any malformed literal (TypeError on {[1]: 2}) means no path
        return None
    parts: Iterable[object]
    if isinstance(loc, str):
        parts = loc.split(".")
    elif isinstance(loc, (tuple, list)):
        parts = loc
    else:
        return None
    path = ""
    for index, part in enumerate(parts):
        if index == 0 and part in ("body", "query", "path", "header"):
            continue
        if isinstance(part, int) or (isinstance(part, str) and part.isdigit()):
            path += f"[{part}]"
        elif isinstance(part, str) and re.fullmatch(r"[a-z_][a-z0-9_]*", part):
            path += f".{part}" if path else part
    return path or None


def _echo(raw: str | None) -> str | None:
    if raw is None:
        return None
    raw = raw.strip()
    if len(raw) > ECHO_MAX:
        return raw[: ECHO_MAX - 1] + "…"
    return raw


def _pydantic_reason(text: str) -> tuple[str, str | None] | None:
    """``(reason, param)`` from pydantic error dicts in ``text``, or None."""
    entries: dict[str, tuple[list[str], str | None]] = {}
    unnamed: list[str] = []
    position = 0
    found = False
    while True:
        start = text.find("{'type': ", position)
        if start < 0:
            break
        end = _scan_literal(text, start)
        item = text[start:end]
        position = max(end, start + 1)
        loc_raw, after = _field(item, "loc")
        msg_raw, after = _field(item, "msg", after)
        if msg_raw is None:
            continue
        try:
            msg = ast.literal_eval(msg_raw)
        except Exception:  # noqa: BLE001 - a malformed literal is skipped, never raised
            continue
        if not isinstance(msg, str):
            continue
        found = True
        msg = re.sub(r"^Value error,\s*", "", msg).strip()
        input_raw, _ = _field(item, "input", after)
        path = _loc_path(loc_raw) if loc_raw else None
        if path is None:
            if msg not in unnamed:
                unnamed.append(msg)
            continue
        msgs, echoed = entries.setdefault(path, ([], _echo(input_raw)))
        if msg not in msgs:
            msgs.append(msg)
    if not found:
        return None
    parts = []
    for path, (msgs, echoed) in entries.items():
        reason = "; or ".join(msg.rstrip(".") for msg in msgs)
        parts.append(f"{path}: {reason}" + (f" (got {echoed})" if echoed else ""))
    parts.extend(unnamed)
    param = next(iter(entries)) if len(entries) == 1 else None
    return "; ".join(parts), param


def _dig(value: object) -> str | None:
    """The innermost human message in a decoded error envelope."""
    if isinstance(value, dict):
        for key in ("error", "detail", "message", "msg"):
            if key not in value:
                continue
            inner = value[key]
            if isinstance(inner, (dict, list)):
                found = _dig(inner)
                if found:
                    return found
            elif isinstance(inner, str) and inner.strip():
                return _dig_text(inner) or inner
        return None
    if isinstance(value, list):
        if value and all(isinstance(item, dict) and "msg" in item for item in value):
            return None  # FastAPI-style validation list: handled as pydantic text by the caller
        for item in value:
            found = _dig(item)
            if found:
                return found
    return None


def _decode(text: str) -> object | None:
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except Exception:  # noqa: BLE001 - undecodable text is not an envelope
            continue
    return None


def _dig_text(text: str) -> str | None:
    """Unwrap an envelope written as text (``{...}``, or ``Invalid request: {...}``)."""
    stripped = text.strip()
    if "{" not in stripped:
        return None
    if stripped.startswith("{'type': ", stripped.find("{")):
        return None  # pydantic dicts: the caller turns them into a reason
    decoded = _decode(stripped)
    if decoded is None:
        brace = stripped.find("{")
        decoded = _decode(stripped[brace:])
    if decoded is not None:
        return _dig(decoded)
    for pattern in (r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', r"'message':\s*'((?:[^'\\]|\\.)*)'"):
        match = re.search(pattern, stripped)
        if match:
            try:
                return json.loads(f'"{match.group(1)}"')
            except ValueError:
                return match.group(1)
    return None


def _drop_cooldown(text: str) -> str:
    """What ``_COOLDOWN.sub("", text)`` gives."""
    if _COOLDOWN_START not in text:
        return text
    last_close: Final = text.rfind("]")
    # The commas after which a list opens that is closed later, and where each list opens.
    commas: Final[list[int]] = []
    opened: Final[list[int]] = []
    for found in _COOLDOWN_LIST.finditer(text):
        if found.end() <= last_close:
            commas.append(found.start())
            opened.append(found.end())
    if not commas:
        return text
    # Every "pre-call-checks=" whose value (no blank in it) ends at one of those commas: the last one.
    checks: Final[list[int]] = []
    lists: Final[list[int]] = []
    run_from = run_end = -1
    at = text.find(_COOLDOWN_CHECKS)
    while at >= 0:
        value = at + len(_COOLDOWN_CHECKS)
        if not run_from <= value <= run_end:
            run_from, run_end = value, _NOT_SPACE.match(text, value).end()  # type: ignore[union-attr]
        index = bisect_right(commas, run_end - 1) - 1
        if index >= 0 and commas[index] > value:
            checks.append(at)
            lists.append(index)
        at = text.find(_COOLDOWN_CHECKS, at + 1)
    if not checks:
        return text
    pieces: Final[list[str]] = []
    kept = 0
    line_from = line_end = -1
    start = text.find(_COOLDOWN_START)
    while start >= 0:
        after = start + len(_COOLDOWN_START)
        if not line_from <= after <= line_end:
            line_from, line_end = after, text.find("\n", after)
            if line_end < 0:
                line_end = len(text)
        index = bisect_left(checks, after)
        if index < len(checks) and checks[index] < line_end:
            end = text.index("]", opened[lists[index]]) + 1
            pieces.append(text[kept:start])
            kept = end
            start = text.find(_COOLDOWN_START, end)
        else:
            start = text.find(_COOLDOWN_START, start + 1)
    pieces.append(text[kept:])
    return "".join(pieces)


def _strip_chain(text: str) -> str:
    while True:
        stripped = _CHAIN_PREFIX.sub("", text, count=1)
        stripped = _PROVIDER_FAILED.sub("", stripped, count=1)
        if stripped == text:
            return text
        text = stripped


_CLIENT_ROOTS: Final = ("/home/", "/tmp/", "~/")
# Relative paths inside serving engines and libraries (sglang/srt/..., vllm/...,
# site-packages): removed even without a line number.
_ENGINE_PACKAGE: Final = re.compile(
    r"(?:[\w.-]+[/\\])*?(?:sglang|vllm|vllm_omni|sgl_kernel|litellm|torch|transformers|xgrammar|flashinfer|triton"
    r"|fastapi|starlette|uvicorn|pydantic|openai|httpx|aiohttp|site-packages|dist-packages|python3?(?:\.\d+)?)[/\\]"
)


def _source_path(match: re.Match[str]) -> str:
    """Remove an engine source path; a client's own file (/home, /tmp, or relative without a line) stays."""
    token = match.group(0)
    if not _SOURCE_EXT.search(token):
        return token
    path = token.strip()
    if path.startswith(_CLIENT_ROOTS):
        return token
    absolute = path.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", path) is not None
    if not absolute and re.search(r":\d+:?$", path) is None and not _ENGINE_PACKAGE.match(path):
        return token  # src/main.py: a relative file named by the client
    return ""


def _hidden_host(host: str) -> bool:
    host = host.lower().split(":", 1)[0].rstrip(".")
    if host in _PUBLIC_LITELLM_HOSTS:
        return False
    # ``redacted``: kubetee_privacy has already replaced the host in this text.
    if host in ("localhost", "redacted") or re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        return True
    if host.startswith("["):  # an IPv6 literal
        return True
    if "." not in host:  # a bare in-cluster service name (http://sglang-kimi:30000)
        return True
    return any(host == suffix.lstrip(".") or host.endswith(suffix) for suffix in _HOST_SUFFIXES)


def _scrub_hosts(text: str) -> str:
    def url(match: re.Match[str]) -> str:
        value = match.group(0)
        host = re.sub(r"^[a-z]+://(?:[^@/]*@)?", "", value, flags=re.I).split("/", 1)[0]
        if host.startswith("["):
            host = host.split("]", 1)[0] + "]"
        return "the model backend" if _hidden_host(host) else value

    def ipv4(match: re.Match[str]) -> str:
        # A private, loopback, link-local or shared address, or any address with
        # a port, is a host. A bare public-looking dotted quad may be a version
        # string ("4.51.3.1") and stays.
        try:
            address = ipaddress.ip_address(match.group(1))
        except ValueError:
            return match.group(0)
        internal = (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_unspecified
            or address in _SHARED_NET
        )
        return "the model backend" if internal or match.group(2) else match.group(0)

    text = _URL.sub(url, text)
    text = _HOSTNAME.sub("the model backend", text)
    text = _IPV4.sub(ipv4, text)
    return _LOCALHOST.sub("the model backend", text)


def _drop_tracebacks(text: str) -> str:
    lines = text.split("\n")
    kept: list[str] = []
    skip_indent: int | None = None
    for line in lines:
        if _TRACEBACK_HEAD.match(line):
            continue
        if _TRACEBACK_FRAME.match(line):
            skip_indent = len(line) - len(line.lstrip())
            continue
        if skip_indent is not None:
            indent = len(line) - len(line.lstrip())
            skip_indent = None
            if line.strip() and indent > 0:
                continue  # the source line under a frame
        kept.append(line)
    return "\n".join(kept)


def _dedupe(text: str) -> str:
    seen: set[str] = set()
    kept: list[str] = []
    for line in text.split("\n"):
        key = line.strip()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        kept.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _model_like(name: str) -> bool:
    """A backend model id, not a plain word: a bare name like "default" stays in the text."""
    return len(name) >= 4 and re.search(r"[\d._/-]", name) is not None


def _replace_names(text: str, names: Iterable[str], replacement: str) -> str:
    for name in sorted({n for n in names if n and _model_like(n)}, key=len, reverse=True):
        text = re.sub(rf"(?<![\w./-]){re.escape(name)}(?![\w./-])", replacement, text)
    return text


def clean_message(
    message: str,
    *,
    backend_model: str | None = None,
    model_group: str | None = None,
) -> tuple[str, str | None]:
    """``(client message, param)`` for one error message; param is None unless one field is named."""
    text = message
    if len(text) > CLEAN_MAX:
        # Never leave half a host or path at the cut, where the patterns would miss it.
        cut = text[:CLEAN_MAX]
        end = len(cut)
        while end and not cut[end - 1].isspace():
            end -= 1
        text = cut[:end] + " …"
    text = text.replace("\r\n", "\n")
    text = text.split(_ROUTER_OUTCOME, 1)[0]
    text = _ORIGINAL_EXCEPTION.sub("\n", text)
    text = _RETRIED.sub("", text)
    text = _strip_chain(text.strip())
    if any(marker in text for marker in _CONFIG_ERRORS):
        return CONFIG_ERROR_MESSAGE, None
    if _ENVELOPE.match(text):
        text = _ENVELOPE.sub("", text, count=1)
        text = _dig_text(text) or text
        text = _strip_chain(text.strip())
    elif text.lstrip().startswith("{"):
        text = _dig_text(text) or text
    pydantic = _pydantic_reason(text)
    param: str | None = None
    if pydantic is not None:
        text, param = pydantic
    dump = text.find("\nFailed validating ")
    if dump >= 0:
        where = _SCHEMA_WHERE.search(text, dump)
        text = text[:dump].rstrip() + (f" (at {where.group(1)})" if where else "")
    text = _drop_tracebacks(text)
    text = _drop_cooldown(text)
    text = _ROUTER_LINES.sub("", text)
    text = _LOG_STAMP.sub("", text)
    text = _scrub_hosts(text)
    text = _PATH_TOKEN.sub(_source_path, text)
    text = _INTERNAL_PATH.sub("", text)
    if backend_model:
        bare = backend_model.split("/", 1)[1] if "/" in backend_model else backend_model
        text = _replace_names(text, (backend_model, bare), model_group or "the model")
    text = re.sub(r"^[ \t]*(?:POST|GET|PUT|DELETE|PATCH) /\S*[ \t]*$", "", text, flags=re.M)
    text = re.sub(r"^(?:Invalid request:\s*)+", "", text.strip())
    text = re.sub(r"(?<!\d)\d+ validation errors?[ \t]*(?:REDACTED|:)[ \t\n]*", "", text)
    text = _SENTENCE_GLUE.sub(r"\1. \2", text)
    text = _dedupe(text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip(" :\n")
    return (text or EMPTY_MESSAGE), param


def provider_terms(message: str, status: int) -> str | None:
    """The neutral message for an upstream's text about its account with the gateway, or None to clean it as usual.

    Only text that LiteLLM marks as an upstream's is looked at, so the gateway's own words to a client (its
    budget, its prepaid balance) are never replaced. Prices are looked for without the client's echoed values.
    """
    if not _UPSTREAM_TEXT.search(message[:CLEAN_MAX]):
        return None
    text = clean_message(message)[0]
    about_the_request = status in _REQUEST_STATUSES
    if not (_ACCOUNT_SETTING.search(text) or _ADDED_HEADER.search(text)
            or (_PRIVATE_HEADER.search(text) and _HEADER_WORD.search(text))):
        words = f"{_without_echo(text, ' ')} {_envelope_code(message) or ''}"
        if about_the_request or not (_COMMERCIAL.search(words) or _KEY_STATE.search(words)):
            return None
    return CONFIG_ERROR_MESSAGE if about_the_request else NOT_AVAILABLE_MESSAGE


def removed_categories(message: str) -> list[str]:
    """Which internal-detail classes the original text carried (names only, never the text)."""
    checks = (
        ("exception_chain", _CHAIN_PREFIX.match(message.strip()) is not None),
        ("router_narration", _ROUTER_OUTCOME in message),
        ("traceback", 'File "' in message or "Traceback (most recent call last)" in message),
        ("validation_dicts", "{'type': " in message),
        ("provider_envelope", "Error code:" in message),
        ("schema_dump", "\nFailed validating " in message),
        ("cooldown_ids", "cooldown_list=" in message),
        ("config_error", any(marker in message for marker in _CONFIG_ERRORS)),
        ("oversized", len(message) > CLEAN_MAX),
    )
    return [name for name, hit in checks if hit]


# --- body rewriting -----------------------------------------------------------


def _log_token(value: object) -> str:
    """A short single-token rendering of an operator-side identifier for the log line."""
    if value is None or value == "":
        return "-"
    return re.sub(r"[^\w./:@+-]", "_", str(value))[:120]


class _Context:
    __slots__ = ("backend_model", "logged", "model_group", "model_id", "path", "request_id", "status")

    def __init__(
        self,
        path: str,
        status: int,
        request_id: str,
        backend_model: str | None,
        model_group: str | None,
        model_id: str | None = None,
    ):
        self.model_id = model_id
        self.path = path
        self.status = status
        self.request_id = request_id
        self.backend_model = backend_model
        self.model_group = model_group
        self.logged = False


def _log_rewrite(message: str, error: dict[str, Any], ctx: _Context, *, terms: bool = False) -> None:
    if ctx.logged:
        return
    ctx.logged = True
    fields = error.get("provider_specific_fields")
    upstream_code = fields.get("code") if isinstance(fields, dict) else None
    if not (isinstance(upstream_code, str) and _TOKEN.fullmatch(upstream_code)):
        upstream_code = _envelope_code(message)
    # No error text: provider and engine text can quote the request, and
    # stdout is readable by the host (kubetee_privacy). The line names what
    # was removed and fingerprints the original for correlation.
    _LOG.warning(
        "kubetee_error_text request_id=%s status=%s path=%s type=%s code=%s model_id=%s "
        "backend_model=%s model_group=%s removed=%s original_sha256=%s original_chars=%d upstream_code=%s",
        ctx.request_id,
        ctx.status,
        _log_token(ctx.path),
        _log_token(error.get("type")),
        _log_token(error.get("code")),
        _log_token(ctx.model_id),
        _log_token(ctx.backend_model),
        _log_token(ctx.model_group),
        ",".join([*removed_categories(message), *(["provider_terms"] if terms else [])]) or "-",
        hashlib.sha256(message.encode("utf-8", "replace")).hexdigest()[:16],
        len(message),
        _log_token(upstream_code),
    )


_TOKEN: Final = re.compile(r"[A-Za-z][\w.-]{2,63}")
# A client's value echoed back: "(got …)", or a quoted string ('…' or "…" that
# opens and closes at a word boundary, so "model's" is not a quote).
_ECHO: Final = re.compile(r"""\(got [^)]*\)|(?<!\w)'[^'\n]*'(?!\w)|(?<!\w)"[^"\n]*"(?!\w)""")
_ECHO_QUOTED: Final = re.compile(r"""(?<!\w)'[^'\n]*'(?!\w)|(?<!\w)"[^"\n]*"(?!\w)""")
_ECHO_OPEN: Final = re.compile(r"""(?P<got>\(got )|""" + _ECHO_QUOTED.pattern)


def _without_echo(text: str, instead: str) -> str:
    """What ``_ECHO.sub(instead, text)`` gives.

    After the last ")" no "(got …)" can close, so only quoted values are replaced from there on.
    Up to it, a "(got " always closes at the next ")".
    """
    last_close: Final = text.rfind(")")
    pieces: Final[list[str]] = []
    kept = 0
    found = _ECHO_OPEN.search(text)
    while found is not None:
        start, end = found.span()
        if found.lastgroup == "got":
            if end > last_close:
                break
            end = text.index(")", end) + 1
        pieces.append(text[kept:start])
        pieces.append(instead)
        kept = end
        found = _ECHO_OPEN.search(text, end)
    if found is not None:  # a "(got " that cannot close: only quoted values are left to replace
        # Searched from the character after its "(": the opening holds no quote, so its end gives the same.
        for quoted in _ECHO_QUOTED.finditer(text, found.start() + 1):
            pieces.append(text[kept:quoted.start()])
            pieces.append(instead)
            kept = quoted.end()
    pieces.append(text[kept:])
    return "".join(pieces)


def _envelope_code(message: str) -> str | None:
    """The ``code`` member of the provider's own error envelope in ``message``, never text inside it."""
    text = _strip_chain(message[:CLEAN_MAX].split(_ROUTER_OUTCOME, 1)[0].strip())
    if _ENVELOPE.match(text):
        text = _strip_chain(_ENVELOPE.sub("", text, count=1).strip())
    if not text.startswith("{"):
        return None
    decoded = _decode(text)
    if not isinstance(decoded, dict):
        return None
    inner = decoded.get("error")
    code = inner.get("code") if isinstance(inner, dict) else decoded.get("code")
    if isinstance(code, str) and _TOKEN.fullmatch(code) and not code.isdigit():
        return code
    return None


def provider_code(message: str, status: int, cleaned: str | None = None, param: str | None = None) -> str | None:
    """The provider's own error code for this error (``context_length_exceeded``), or None.

    LiteLLM sets ``code`` to the HTTP status, so the provider's token survives
    only in the text this module rewrites. It is read from the provider's
    envelope (a structured ``code`` member), never from text that may quote the
    request. A context-length error is also recognised from the cleaned
    message on a 400 or 413 that is not a request-validation error, with the
    client's echoed values removed.
    """
    token = _envelope_code(message)
    if token == "context_length_exceeded" and status not in (400, 413):
        token = None
    if token:
        return token
    if status in (400, 413) and param is None:
        reason = _without_echo(cleaned if cleaned is not None else clean_message(message)[0], "")
        if _CONTEXT_LENGTH.search(reason):
            return "context_length_exceeded"
    return None


def _status_echo(code: object, status: int) -> bool:
    return code is None or code == "" or str(code) == str(status) or (isinstance(code, str) and code.isdigit())


def _kept_provider_fields(fields: object, ctx: _Context) -> dict[str, str] | None:
    if not isinstance(fields, dict):
        return None
    kept: dict[str, str] = {}
    for key in KEPT_PROVIDER_FIELDS:
        value = fields.get(key)
        if isinstance(value, str) and value.strip():
            kept[key] = clean_message(value, backend_model=ctx.backend_model, model_group=ctx.model_group)[0]
    return kept or None


def _error_status(error: dict[str, Any], ctx: _Context) -> int:
    """The error's own status: an error inside a started stream carries it in ``code``, under HTTP 200."""
    code = str(error.get("code") or "")
    return int(code) if ctx.status < 400 and re.fullmatch(r"[45]\d\d", code) else ctx.status


def _neutral_error_object(error: dict[str, Any], neutral: str, ctx: _Context, *, add_request_id: bool) -> None:
    """Replace an upstream's words about its terms: no text, field, code or parameter of it is left."""
    _log_rewrite(str(error["message"]), error, ctx, terms=True)
    status = _error_status(error, ctx)
    error["message"] = neutral
    error.pop("provider_specific_fields", None)
    if not _status_echo(error.get("code"), status) and _COMMERCIAL.search(str(error["code"])):
        error["code"] = str(status)
    if error.get("param") is not None:
        error["param"] = None
    for name in [name for name in error if _COMMERCIAL.search(name)]:
        del error[name]
    if add_request_id:
        error["request_id"] = ctx.request_id


def _clean_error_object(error: dict[str, Any], ctx: _Context, *, add_request_id: bool = True) -> bool:
    message = error.get("message")
    if isinstance(message, str) and (neutral := provider_terms(message, _error_status(error, ctx))) is not None:
        _neutral_error_object(error, neutral, ctx, add_request_id=add_request_id)
        return True
    changed = False
    kept = _kept_provider_fields(error.get("provider_specific_fields"), ctx)
    if isinstance(message, str):
        cleaned, param = clean_message(message, backend_model=ctx.backend_model, model_group=ctx.model_group)
        detection = kept.get("detection_message") if kept else None
        if detection and detection not in cleaned:
            # A guardrail refusal: the client learns which tool or rule refused.
            cleaned = f"{cleaned.rstrip('.')}: {detection}"
        if cleaned != message:
            error["message"] = cleaned
            changed = True
            _log_rewrite(message, error, ctx)
        token = provider_code(message, ctx.status, cleaned, param)
        if add_request_id and token and _status_echo(error.get("code"), ctx.status):
            error["code"] = token
            changed = True
        current_param = error.get("param")
        if param and current_param in (None, "", "None"):
            error["param"] = param
            changed = True
        elif isinstance(current_param, str) and current_param.startswith("body."):
            error["param"] = current_param[len("body.") :]
            changed = True
    if "provider_specific_fields" in error:
        if kept:
            if error["provider_specific_fields"] != kept:
                error["provider_specific_fields"] = kept
                changed = True
        else:
            del error["provider_specific_fields"]
            changed = True
    if add_request_id and error.get("request_id") != ctx.request_id:
        error["request_id"] = ctx.request_id
        changed = True
    return changed


def _clean_text(value: str, ctx: _Context) -> str:
    return provider_terms(value, ctx.status) or clean_message(
        value, backend_model=ctx.backend_model, model_group=ctx.model_group
    )[0]


def _clean_jsonrpc(payload: dict[str, Any], ctx: _Context) -> bool:
    """A JSON-RPC (MCP) message: the error message and a failed tool result's text.

    The JSON-RPC error object keeps exactly its members (``code`` is a JSON-RPC
    integer); the request id is in the ``x-litellm-call-id`` header.
    """
    changed = False
    error = payload.get("error")
    if isinstance(error, dict):
        changed |= _clean_error_object(error, ctx, add_request_id=False)
    result = payload.get("result")
    if isinstance(result, dict) and result.get("isError") is True:
        for item in result.get("content") or []:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                # The tool's own report (a program's traceback, the user's paths)
                # is the tool's content: only in-cluster hosts and system-root
                # paths go; tracebacks, /home and /tmp paths and the length stay.
                cleaned = _INTERNAL_PATH.sub("", _scrub_hosts(item["text"]))
                if cleaned != item["text"]:
                    _log_rewrite(item["text"], {"type": "mcp_tool_error"}, ctx)
                    item["text"] = cleaned
                    changed = True
    return changed


def clean_payload(payload: object, ctx: _Context) -> bool:
    """Clean an error payload in place; True when something changed."""
    if not isinstance(payload, dict):
        return False
    if "jsonrpc" in payload:
        return _clean_jsonrpc(payload, ctx)
    changed = False
    error = payload.get("error")
    if isinstance(error, dict):
        changed |= _clean_error_object(error, ctx)
    elif isinstance(error, str) and payload.get("type") != "error":
        # Keep the shape: a string stays a string (the id is in x-litellm-call-id).
        cleaned = _clean_text(error, ctx)
        if cleaned != error:
            _log_rewrite(error, {}, ctx)
            payload["error"] = cleaned
            changed = True
    response = payload.get("response")
    if isinstance(response, dict) and isinstance(response.get("error"), dict):
        changed |= _clean_error_object(response["error"], ctx)
    if payload.get("type") == "error" and isinstance(payload.get("message"), str):
        changed |= _clean_error_object(payload, ctx)
    detail = payload.get("detail")
    if isinstance(detail, str):
        cleaned = _clean_text(detail, ctx)
        if cleaned != detail:
            _log_rewrite(detail, {}, ctx)
            payload["detail"] = cleaned
            changed = True
    elif isinstance(detail, dict):
        if isinstance(detail.get("message"), str):
            changed |= _clean_error_object(detail, ctx)
        elif "error" in detail:
            changed |= clean_payload(detail, ctx)  # {"detail": {"error": ...}}
    return changed


def _clean_success_payload(payload: object, ctx: _Context) -> bool:
    """A 200 body that reports a failure: a failed Responses object, or JSON-RPC."""
    if not isinstance(payload, dict):
        return False
    if "jsonrpc" in payload:
        return _clean_jsonrpc(payload, ctx)
    if payload.get("status") == "failed" and isinstance(payload.get("error"), dict):
        return _clean_error_object(payload["error"], ctx)
    return False


def _failure_log(ctx: _Context, exc: BaseException) -> None:
    _LOG.warning(
        "kubetee_error_text cleaning failed request_id=%s status=%s path=%s exception=%s; sent a generic error",
        ctx.request_id,
        ctx.status,
        _log_token(ctx.path),
        type(exc).__name__,
    )


def _generic_error(original: object, ctx: _Context) -> dict[str, Any]:
    """The error object sent when cleaning failed: no original text, the original type and code."""
    error: dict[str, Any] = {"message": FAILED_MESSAGE, "type": None, "param": None, "code": str(ctx.status)}
    source = original.get("error") if isinstance(original, dict) else None
    if isinstance(source, dict):
        for key in ("type", "code"):
            value = source.get(key)
            if isinstance(value, (str, int)) or value is None:
                error[key] = value
    error["request_id"] = ctx.request_id
    return {"error": error}


_FAILURE_MARKERS: Final = (b'"failed"', b'"error"', b'"isError"')


def clean_json_body(body: bytes, ctx: _Context, *, success: bool = False) -> bytes:
    if success and not any(marker in body for marker in _FAILURE_MARKERS):
        return body  # most 200 bodies: not parsed at all
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return body
    try:
        changed = _clean_success_payload(payload, ctx) if success else clean_payload(payload, ctx)
        if not changed:
            return body
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except Exception as exc:  # noqa: BLE001 - the client gets a safe body with the original status
        _failure_log(ctx, exc)
        if success:
            return _generic_in_place(payload, body)
        return _generic_bytes(payload, ctx)


def _generic_in_place(payload: object, original: bytes) -> bytes:
    """A 200 object whose cleaning failed: same shape, only its error text replaced."""
    try:
        if not isinstance(payload, dict):
            return original
        error = payload.get("error")
        if isinstance(error, dict):
            error["message"] = FAILED_MESSAGE
        result = payload.get("result")
        if isinstance(result, dict) and result.get("isError") is True:
            for item in result.get("content") or []:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    item["text"] = FAILED_MESSAGE
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except Exception:  # noqa: BLE001 - nothing safer is left to send
        return original


def _generic_bytes(original: object, ctx: _Context) -> bytes:
    if isinstance(original, dict) and "jsonrpc" in original:
        generic: dict[str, Any] = {"jsonrpc": original.get("jsonrpc"), "id": original.get("id")}
        generic["error"] = {"code": -32603, "message": FAILED_MESSAGE}
        return json.dumps(generic).encode("utf-8")
    return json.dumps(_generic_error(original, ctx), ensure_ascii=False).encode("utf-8")


def clean_sse_lines(block: bytes, ctx: _Context) -> bytes:
    """Rewrite complete SSE lines whose ``data:`` payload is an error object."""
    if b'"error"' not in block and b'"isError"' not in block:
        return block
    lines = block.split(b"\n")
    for index, line in enumerate(lines):
        if not line.startswith(b"data:") or (b'"error"' not in line and b'"isError"' not in line):
            continue
        raw = line[5:].strip()
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError, RecursionError):
            continue
        try:
            if clean_payload(payload, ctx):
                lines[index] = b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except Exception as exc:  # noqa: BLE001 - a safe frame instead of an aborted stream
            _failure_log(ctx, exc)
            lines[index] = b"data: " + _generic_bytes(payload, ctx)
    return b"\n".join(lines)


# --- ASGI middleware ------------------------------------------------------------


def is_inference_path(path: str) -> bool:
    return bool(_INFERENCE.match(path))


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _dropped(name: bytes) -> bool:
    lowered = name.lower()
    return lowered in DROPPED_HEADERS or lowered.startswith(DROPPED_HEADER_PREFIXES)


def _route_path(scope: dict[str, Any]) -> str:
    """The path the router matches: ``root_path`` removed, repeated slashes collapsed."""
    path = scope.get("path") or ""
    root = scope.get("root_path") or ""
    if root and path.startswith(root):
        path = path[len(root) :]
    return re.sub(r"/{2,}", "/", path) or "/"


class ErrorTextMiddleware:
    """Clean client-facing error text on client routes; drop backend-identifying headers everywhere."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = _route_path(scope)
        rewrite = is_inference_path(path)
        errors_in_200 = rewrite and bool(_ERRORS_IN_200.match(path))
        mode: str | None = None
        success = False
        overflow = False
        ctx: _Context | None = None
        held_start: dict[str, Any] | None = None
        buffered: list[bytes] = []
        size = 0
        failure_seen: bool | None = None
        pending = b""
        layer: LayerAnswer | None = None
        if _layer_answers and rewrite:
            layer = LayerAnswer()
            scope = {**scope, LAYER_ANSWER: layer}

        async def release_raw() -> None:
            """Send the held start and the buffered chunks unchanged, then pass through."""
            nonlocal mode, held_start
            assert held_start is not None
            await send(held_start)
            held_start, mode = None, None
            for chunk in buffered:
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            buffered.clear()

        async def wrapped(message: dict[str, Any]) -> None:
            nonlocal mode, ctx, held_start, pending, success, overflow, size, failure_seen
            kind = message.get("type")
            if kind == "http.response.start":
                headers = [(bytes(k), bytes(v)) for k, v in message.get("headers") or []]
                backend_model = _header(headers, b"x-litellm-model-name")
                model_group = _header(headers, b"x-litellm-model-group")
                headers = [(k, v) for k, v in headers if not _dropped(k)]
                status = int(message.get("status", 200))
                content_type = (_header(headers, b"content-type") or "").lower()
                encoded = (_header(headers, b"content-encoding") or "identity").lower() != "identity"
                if rewrite and not encoded and not (layer is not None and layer.own):
                    if "text/event-stream" in content_type:
                        mode = "sse"
                        # Rewritten frames change the length; a stream is sent chunked.
                        headers = [(k, v) for k, v in headers if k.lower() != b"content-length"]
                    elif "json" in content_type and (status >= 400 or errors_in_200):
                        mode = "json"
                        success = status < 400
                if mode is not None:
                    request_id = _header(headers, CALL_ID_HEADER)
                    if not request_id:
                        request_id = str(uuid.uuid4())
                        headers.append((CALL_ID_HEADER, request_id.encode("latin-1")))
                    ctx = _Context(
                        path, status, request_id, backend_model, model_group, _header(headers, b"x-litellm-model-id")
                    )
                message = {**message, "headers": headers}
                if mode == "json":
                    held_start = message
                    return
                await send(message)
                return
            if kind != "http.response.body":
                if mode == "json" and held_start is not None:
                    # Trailers or a path send before the body ended: never reorder
                    # them ahead of the start; what is held goes out unchanged.
                    await release_raw()
                await send(message)
                return
            if mode is None or ctx is None:
                await send(message)
                return
            body = message.get("body", b"") or b""
            more = bool(message.get("more_body", False))
            if mode == "json":
                size += len(body)
                if success and size > BUFFER_MAX and failure_seen is None:
                    # Decided once, on the first 1 MiB: does this 200 report a failure?
                    failure_seen = _REAL_FAILURE.search((b"".join(buffered) + body)[:BUFFER_MAX]) is not None
                limit = FAILED_BUFFER_MAX if failure_seen else BUFFER_MAX
                if size > limit:
                    if success:
                        if limit == FAILED_BUFFER_MAX:
                            _failure_log(ctx, OverflowError("failed 200 body larger than FAILED_BUFFER_MAX"))
                        # A large successful body is not an error report: pass it through.
                        buffered.append(body)
                        await release_raw()
                        if not more:
                            await send({"type": "http.response.body", "body": b"", "more_body": False})
                        return
                    overflow = True
                elif not overflow:
                    buffered.append(body)
                if more:
                    return
                if overflow:
                    _failure_log(ctx, OverflowError("error body larger than BUFFER_MAX"))
                    cleaned = json.dumps(_generic_error(None, ctx)).encode("utf-8")
                else:
                    cleaned = clean_json_body(b"".join(buffered), ctx, success=success)
                assert held_start is not None
                headers = [(k, v) for k, v in held_start["headers"] if k.lower() != b"content-length"]
                headers.append((b"content-length", str(len(cleaned)).encode("latin-1")))
                await send({**held_start, "headers": headers})
                await send({"type": "http.response.body", "body": cleaned, "more_body": False})
                return
            data = pending + body
            cut = data.rfind(b"\n")
            if more and cut < 0:
                pending = data
                return
            if more:
                complete, pending = data[: cut + 1], data[cut + 1 :]
            else:
                complete, pending = data, b""
            await send({**message, "body": clean_sse_lines(complete, ctx)})

        await self.app(scope, receive, wrapped)


# --- installation -----------------------------------------------------------------

_BUILD_MARK: Final = "__kubetee_error_text__"


def _put_first(app: Any) -> None:
    from starlette.middleware import Middleware

    app.user_middleware[:] = [m for m in app.user_middleware if m.cls is not ErrorTextMiddleware]
    app.user_middleware.insert(0, Middleware(ErrorTextMiddleware))


def install(app: Any) -> None:
    """Make the middleware ``app``'s outermost user middleware, also against later ``add_middleware``.

    A middleware added after this one (the opt-in btauth/1 middleware is added
    with ``add_middleware``, which inserts at the front) would otherwise end up
    outside it. The stack is built on the first request, so the move happens
    there.
    """
    if getattr(app.state, _STATE_FLAG, False):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the error text middleware after the application has started")
    build = app.build_middleware_stack

    def build_middleware_stack() -> Any:
        _put_first(app)
        return build()

    setattr(build_middleware_stack, _BUILD_MARK, True)
    app.build_middleware_stack = build_middleware_stack
    _put_first(app)
    setattr(app.state, _STATE_FLAG, True)


def assert_installed(app: Any | None = None) -> None:
    """Fail unless the middleware is on the proxy application and will be built outermost."""
    if app is None:
        module = sys.modules.get(PROXY_MODULE)
        if module is None:
            raise RuntimeError("the error text middleware is checked after the proxy is imported")
        app = module.app
    classes = [middleware.cls for middleware in app.user_middleware]
    if (
        getattr(app.state, _STATE_FLAG, False) is not True
        or ErrorTextMiddleware not in classes
        or getattr(app.build_middleware_stack, _BUILD_MARK, False) is not True
    ):
        raise RuntimeError("the error text middleware is not installed on this application")


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """Run ``install(module.app)`` right after ``module_name`` executes.

    The spec comes from the finders after this one, so other overlay hooks on the
    same module (btauth/1, the Skills Hub download gate) still run.
    """

    def __init__(self, module_name: str) -> None:
        self.module_name = module_name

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
        if fullname != self.module_name:
            return None
        spec = self._later_spec(fullname, path, target)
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
    """Install on ``module_name``'s ``app`` now if it is imported, else right after its import."""
    module = sys.modules.get(module_name)
    if module is not None:
        install(module.app)
        return
    if not any(
        isinstance(finder, _InstallAfterImport) and finder.module_name == module_name for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _InstallAfterImport(module_name))
