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

This module rewrites what the client receives, on inference routes only:

- JSON error bodies (``{"error": {...}}``, Anthropic's ``{"type": "error",
  "error": {...}}``, FastAPI ``{"detail": ...}``) and ``data:`` error frames in
  event streams: ``message`` keeps the field and the reason ("messages[0].role:
  'role' must be one of … (got 'wizard')", "max_completion_tokens is too large:
  99999999. This model supports at most 1048576 completion tokens.") and loses
  the items above. ``type`` and ``code`` and the HTTP status are never changed,
  so client retry logic keeps working. ``param`` is filled when the reason names
  exactly one field. ``provider_specific_fields`` (a copy of the raw provider
  error) is dropped. A client's own echoed value stays, cut to 60 characters.
- Every error carries ``request_id``: the response's ``x-litellm-call-id``
  (added when LiteLLM set none). One WARNING line on the ``LiteLLM Proxy``
  logger records the rewrite under that id: status, route, type, code, row id,
  backend model string, model group, the classes of detail removed and a
  SHA-256 prefix and length of the original. It carries no error text: provider
  and engine text can quote the request, and ``kubetee_privacy`` keeps request
  content off stdout (its alerts name the class, status and call id the same
  way). It clears that module's INFO floor.
- ``x-litellm-model-api-base`` and ``x-litellm-model-name`` are removed from
  every response. ``x-litellm-model-id`` stays: session-affinity verification
  compares it across turns, and the proof headers are not touched.

Admin and management routes are not rewritten: an operator's write refusal
(for example the RedPill row guard naming the required ``api_base``) keeps its
full text.

Event streams are not buffered: a frame passes as soon as its line is
complete, and only lines that carry an error object are parsed.

Always on: ``sitecustomize`` installs it once ``litellm.proxy.proxy_server`` is
imported, and ``kubetee-entrypoint.sh`` refuses to start without it.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
import logging
import re
import sys
import uuid
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Final

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
_STATE_FLAG: Final = "kubetee_error_text_installed"
_LOG: Final = logging.getLogger("LiteLLM Proxy")

DROPPED_HEADERS: Final = frozenset({b"x-litellm-model-api-base", b"x-litellm-model-name"})
CALL_ID_HEADER: Final = b"x-litellm-call-id"
ECHO_MAX: Final = 60
# Cleaning works on at most this much text (bounded regex work per error); the
# reason a client needs is at the start.
CLEAN_MAX: Final = 16384

# Inference routes, after an optional /v1, /openai/deployments/<name> or
# /engines/<name> prefix. Admin routes (/model/*, /key/*, /config/*, ...) keep
# their full error text.
_INFERENCE: Final = re.compile(
    r"^(?:/v1)?(?:/openai/deployments/[^/]+|/engines/[^/]+)?"
    r"/(?:chat/completions|completions|embeddings|responses|messages|images|videos|audio|rerank|moderations"
    r"|models/[^/]+$|realtime)(?:/|$)"
)

# --- message cleaning -------------------------------------------------------

_ROUTER_OUTCOME: Final = "\n\nLiteLLM: model group '"
_CHAIN_PREFIX: Final = re.compile(
    r"^(?:litellm\.[A-Za-z]+:\s*|[A-Z][A-Za-z]*(?:Error|Exception):\s+|[A-Z][A-Za-z]*(?:Error|Exception)\s+-\s+)"
)
_ENVELOPE: Final = re.compile(r"^Error code:\s*\d{3}\s*-\s*", re.S)
_PROVIDER_FAILED: Final = re.compile(r"^Provider failed for model '[^']*':\s*")
_RETRIED: Final = re.compile(r"LiteLLM Retried: \d+ times?(?:, LiteLLM Max Retries: \d+)?")
_ORIGINAL_EXCEPTION: Final = re.compile(r"Original exception: .*$", re.S)
_ROUTER_LINES: Final = re.compile(
    r"\n?(?:Received Model Group=|Available Model Group Fallbacks=|Error doing the fallback:|model_group=)[^\n]*"
)
_COOLDOWN: Final = re.compile(r"Passed model=[^\n]*?pre-call-checks=\S+,\s*cooldown_list=\[[^\]]*\]")
_TRACEBACK_HEAD: Final = re.compile(r"^\s*Traceback \(most recent call last\):\s*$")
_TRACEBACK_FRAME: Final = re.compile(r"^\s*File \"[^\"]*\", line \d+(?:, in .*)?$")
_LOG_STAMP: Final = re.compile(r"\[\d{2}:\d{2}:\d{2}(?:\.\d+)?\]\s*")
# Atomic path token, absolute or relative (no backtracking into it), anchored at a token start; the
# extension is checked in Python, so a long path-like input stays linear.
_PATH_TOKEN: Final = re.compile(r"(?<![\w.\-+@/\\])(?:[A-Za-z]:|(?>[\w.\-+@]+))?(?>(?:[/\\][\w.\-+@]+)+)(?::\d+)*:?\s*")
_SOURCE_EXT: Final = re.compile(r"\.(?:py|pyx|pyi|cc|cpp|cxx|c|h|hh|hpp|cu|cuh|rs|go|js|ts|java|so)(?::\d+)*:?\s*$")
_INTERNAL_PATH: Final = re.compile(
    r"(?<![\w/])/(?:sgl-workspace|vllm-workspace|workspace|project|app|opt|usr|root|home|tmp|models|mnt|var|srv"
    r"|run|etc|proc|dev|nix)/[^\s'\"`,;)\]]*"
)
_HOST_SUFFIXES: Final = (
    ".kubetee.ai",
    ".svc",
    ".svc.cluster.local",
    ".cluster.local",
    ".internal",
    ".local",
    ".localdomain",
    "redpill.ai",
    "chutes.ai",
)
_URL: Final = re.compile(r"\b(?:https?|wss?|grpcs?)://[^\s'\"`<>)\]]+")
_HOSTNAME: Final = re.compile(
    r"(?<![\w.@/-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:kubetee\.ai|svc(?:\.cluster\.local)?|cluster\.local"
    r"|internal|redpill\.ai|chutes\.ai)(?::\d+)?(?![\w.-])",
    re.I,
)
_IPV4: Final = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\w.])")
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
    except (ValueError, SyntaxError):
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
        except (ValueError, SyntaxError):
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
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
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


def _strip_chain(text: str) -> str:
    while True:
        stripped = _CHAIN_PREFIX.sub("", text, count=1)
        stripped = _PROVIDER_FAILED.sub("", stripped, count=1)
        if stripped == text:
            return text
        text = stripped


def _hidden_host(host: str) -> bool:
    host = host.lower().split(":", 1)[0].rstrip(".")
    if host in _PUBLIC_LITELLM_HOSTS:
        return False
    if host == "localhost" or re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        return True
    return any(host == suffix.lstrip(".") or host.endswith(suffix) for suffix in _HOST_SUFFIXES)


def _scrub_hosts(text: str) -> str:
    def url(match: re.Match[str]) -> str:
        value = match.group(0)
        host = re.sub(r"^[a-z]+://(?:[^@/]*@)?", "", value, flags=re.I).split("/", 1)[0]
        return "the model backend" if _hidden_host(host) else value

    text = _URL.sub(url, text)
    text = _HOSTNAME.sub("the model backend", text)
    text = _IPV4.sub("the model backend", text)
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


def _replace_names(text: str, names: Iterable[str], replacement: str) -> str:
    for name in sorted({n for n in names if n and len(n) >= 3}, key=len, reverse=True):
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
    text = _ORIGINAL_EXCEPTION.sub("", text)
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
    text = _COOLDOWN.sub("", text)
    text = _ROUTER_LINES.sub("", text)
    text = _LOG_STAMP.sub("", text)
    text = _scrub_hosts(text)
    text = _PATH_TOKEN.sub(lambda m: "" if _SOURCE_EXT.search(m.group(0)) else m.group(0), text)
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


def _clean_error_object(error: dict[str, Any], ctx: _Context) -> bool:
    message = error.get("message")
    changed = False
    if isinstance(message, str):
        cleaned, param = clean_message(message, backend_model=ctx.backend_model, model_group=ctx.model_group)
        if cleaned != message:
            error["message"] = cleaned
            changed = True
            if not ctx.logged:
                ctx.logged = True
                # No error text: provider and engine text can quote the request, and
                # stdout is readable by the host (kubetee_privacy). The line names what
                # was removed and fingerprints the original for correlation.
                _LOG.warning(
                    "kubetee_error_text request_id=%s status=%s path=%s type=%s code=%s model_id=%s "
                    "backend_model=%s model_group=%s removed=%s original_sha256=%s original_chars=%d",
                    ctx.request_id,
                    ctx.status,
                    _log_token(ctx.path),
                    _log_token(error.get("type")),
                    _log_token(error.get("code")),
                    _log_token(ctx.model_id),
                    _log_token(ctx.backend_model),
                    _log_token(ctx.model_group),
                    ",".join(removed_categories(message)) or "-",
                    hashlib.sha256(message.encode("utf-8", "replace")).hexdigest()[:16],
                    len(message),
                )
        current_param = error.get("param")
        if param and current_param in (None, "", "None"):
            error["param"] = param
            changed = True
        elif isinstance(current_param, str) and current_param.startswith("body."):
            error["param"] = current_param[len("body.") :]
            changed = True
    if "provider_specific_fields" in error:
        del error["provider_specific_fields"]
        changed = True
    if error.get("request_id") != ctx.request_id:
        error["request_id"] = ctx.request_id
        changed = True
    return changed


def clean_payload(payload: object, ctx: _Context) -> bool:
    """Clean an error payload in place; True when something changed."""
    if not isinstance(payload, dict):
        return False
    changed = False
    error = payload.get("error")
    if isinstance(error, dict):
        changed |= _clean_error_object(error, ctx)
    elif isinstance(error, str) and payload.get("type") != "error":
        cleaned, _ = clean_message(error, backend_model=ctx.backend_model, model_group=ctx.model_group)
        payload["error"] = {"message": cleaned, "request_id": ctx.request_id}
        changed = True
    response = payload.get("response")
    if isinstance(response, dict) and isinstance(response.get("error"), dict):
        changed |= _clean_error_object(response["error"], ctx)
    if payload.get("type") == "error" and isinstance(payload.get("message"), str):
        changed |= _clean_error_object(payload, ctx)
    detail = payload.get("detail")
    if isinstance(detail, str):
        cleaned, _ = clean_message(detail, backend_model=ctx.backend_model, model_group=ctx.model_group)
        if cleaned != detail:
            payload["detail"] = cleaned
            changed = True
    elif isinstance(detail, dict) and isinstance(detail.get("message"), str):
        changed |= _clean_error_object(detail, ctx)
    return changed


def clean_json_body(body: bytes, ctx: _Context) -> bytes:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return body
    if not clean_payload(payload, ctx):
        return body
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def clean_sse_lines(block: bytes, ctx: _Context) -> bytes:
    """Rewrite complete SSE lines whose ``data:`` payload is an error object."""
    if b'"error"' not in block:
        return block
    lines = block.split(b"\n")
    for index, line in enumerate(lines):
        if not line.startswith(b"data:") or b'"error"' not in line:
            continue
        raw = line[5:].strip()
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            continue
        if clean_payload(payload, ctx):
            lines[index] = b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return b"\n".join(lines)


# --- ASGI middleware ------------------------------------------------------------


def is_inference_path(path: str) -> bool:
    return bool(_INFERENCE.match(path))


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class ErrorTextMiddleware:
    """Clean client-facing error text on inference routes; drop backend-identifying headers everywhere."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""
        rewrite = is_inference_path(path)
        mode: str | None = None
        ctx: _Context | None = None
        held_start: dict[str, Any] | None = None
        buffered: list[bytes] = []
        pending = b""

        async def wrapped(message: dict[str, Any]) -> None:
            nonlocal mode, ctx, held_start, pending
            kind = message.get("type")
            if kind == "http.response.start":
                headers = [(bytes(k), bytes(v)) for k, v in message.get("headers") or []]
                backend_model = _header(headers, b"x-litellm-model-name")
                model_group = _header(headers, b"x-litellm-model-group")
                headers = [(k, v) for k, v in headers if k.lower() not in DROPPED_HEADERS]
                status = int(message.get("status", 200))
                content_type = (_header(headers, b"content-type") or "").lower()
                encoded = (_header(headers, b"content-encoding") or "identity").lower() != "identity"
                if rewrite and not encoded:
                    if "text/event-stream" in content_type:
                        mode = "sse"
                    elif status >= 400 and "json" in content_type:
                        mode = "json"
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
            if kind != "http.response.body" or mode is None or ctx is None:
                await send(message)
                return
            body = message.get("body", b"") or b""
            more = bool(message.get("more_body", False))
            if mode == "json":
                buffered.append(body)
                if more:
                    return
                cleaned = clean_json_body(b"".join(buffered), ctx)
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


def install(app: Any) -> None:
    """Add the middleware as ``app``'s outermost user middleware."""
    if getattr(app.state, _STATE_FLAG, False):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the error text middleware after the application has started")
    from starlette.middleware import Middleware

    app.user_middleware.insert(0, Middleware(ErrorTextMiddleware))
    setattr(app.state, _STATE_FLAG, True)


def assert_installed(app: Any | None = None) -> None:
    """Fail unless the middleware is on the proxy application."""
    if app is None:
        module = sys.modules.get(PROXY_MODULE)
        if module is None:
            raise RuntimeError("the error text middleware is checked after the proxy is imported")
        app = module.app
    classes = [middleware.cls for middleware in app.user_middleware]
    if getattr(app.state, _STATE_FLAG, False) is not True or ErrorTextMiddleware not in classes:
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
