# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""btauth/1 for the KubeTEE gateway, Gamma V1.3 (one LiteLLM team per hotkey).

Requests without ``X-Bittensor-*`` headers reach LiteLLM untouched. A request
that carries them is a btauth/1 request: the signature is verified, every
caller credential header is removed, and then

- ``POST /key/generate|update|block|unblock|delete`` and ``GET /key/list`` are
  forwarded with the verified hotkey to the reconciler, which holds the only
  management key. For a ``/key/generate`` with ``"agent": true`` the reconciler
  only says yes or no, and the gateway makes the key (kubetee_gamma_account_key);
- ``GET /model/info`` and ``GET /v1/model/info`` go to native LiteLLM, which
  lists only the caller's models; other management routes are refused with 403;
- everything else goes to native LiteLLM with the hotkey's derived btauth key
  injected as ``Authorization``. Native LiteLLM enforces routes, models and the
  team budget; only its budget refusal (402) and its refusal of the injected key
  (401) are rewritten to ``{"error": "insufficient_balance"}``. On the MCP routes
  that refusal is either LiteLLM's key text (``{"detail": "Authentication Error,
  …"}``) or, where the gateway offers its own MCP sign-in, its RFC 9728 challenge
  for a bearer that failed admission (``{"detail": {"error":
  "authentication_required", …}}`` with ``WWW-Authenticate: Bearer
  error="invalid_token"``); the 402 drops the challenge. Any other 401, such as an
  MCP server's own OAuth challenge, is passed through.

The gateway also serves ``GET /gamma/balance`` (read from the caller's own
native ``/team/info``), ``GET /gamma/services.json``, ``GET
/gamma/openapi.json`` and ``GET /gamma/pricing.json``. A browser page on
https://kubetee.ai, and on no other origin, may read the replies to a signed
``GET /gamma/balance``, ``POST /key/generate``, ``GET /key/list`` and ``POST
/key/block``. There is no account lookup, balance pre-check or body cap
here: LiteLLM's own limits apply.
"""

import asyncio
import copy
import inspect
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from decimal import ROUND_HALF_EVEN, Context, Decimal, Inexact, InvalidOperation
from typing import Any, NamedTuple

import bittensor as bt
import httpx
import kubetee_gamma_account_key as account_key
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, QueryParams
from starlette.types import ASGIApp, Message, Receive, Scope, Send

VerifyIdentity = Callable[[str, str, Mapping[str, str], bytes], Awaitable[str]]
KeyForHotkey = Callable[[str], str]
ReconcilerClient = Callable[[], httpx.AsyncClient]
NativeCredentialHeaders = Callable[[], frozenset[str]]
OpenAPISource = Callable[[], Mapping[str, Any]]

_EXACT = Context(prec=4096, traps=[Inexact, InvalidOperation])
_BT_HEADER_PREFIX = b"x-bittensor-"
_BT_VERSION_HEADER = b"x-bittensor-version"
_BT_NONCE_HEADER = b"x-bittensor-nonce"
_BT_SIGNATURE_HEADER = b"x-bittensor-signature"
_BT_RECEIVER_HEADER = b"x-bittensor-receiver"
_BT_REQUIRED_HEADERS = frozenset(
    {
        _BT_VERSION_HEADER,
        b"x-bittensor-hotkey",
        _BT_NONCE_HEADER,
        _BT_SIGNATURE_HEADER,
        _BT_RECEIVER_HEADER,
    }
)

# btauth/1 key management executed by the reconciler (INTERFACES.md section 2).
KEY_ADMIN_ACTIONS: Mapping[tuple[str, str], str] = {
    ("POST", "/key/generate"): "generate",
    ("GET", "/key/list"): "list",
    ("POST", "/key/update"): "update",
    ("POST", "/key/block"): "block",
    ("POST", "/key/unblock"): "unblock",
    ("POST", "/key/delete"): "delete",
}
# First path segment (after an optional /v1) of management routes a btauth/1
# caller never reaches. Native LiteLLM refuses them for a team key as well.
_MANAGEMENT_SEGMENTS = frozenset(
    {
        "key",
        "team",
        "user",
        "model",
        "global",
        "config",
        "organization",
        "customer",
        "end_user",
        "budget",
        "tag",
        "credentials",
        "spend",
        "invitation",
        "sso",
        "cache",
    }
)
# Read-only management routes native LiteLLM already scopes to the caller's own models, as it does for sk- keys.
_NATIVE_READS = frozenset({("GET", "/model/info"), ("GET", "/v1/model/info")})
_BALANCE_PATH = "/gamma/balance"
_SERVICES_PATH = "/gamma/services.json"
_OPENAPI_PATH = "/gamma/openapi.json"
_PRICING_PATH = "/gamma/pricing.json"
_DISCOVERY_PATHS = frozenset({_SERVICES_PATH, _OPENAPI_PATH, _PRICING_PATH})
PUBLIC_HUBS: Mapping[str, str] = {
    "models": "/public/model_hub",
    "mcp_servers": "/public/mcp_hub",
    "skills": "/public/skill_hub",
    "agents": "/public/agent_hub",
}
_PRICING_TTL_SECONDS = 60.0
_CORS_HEADERS = {"access-control-allow-origin": "*"}
# kubetee.ai/start signs btauth/1 in the visitor's browser. That page, and no other origin, may read the
# replies of the signed routes it calls. A constant: no setting can widen it without a new image.
_WEB_ORIGIN = b"https://kubetee.ai"
_WEB_ROUTES = frozenset(
    {("GET", _BALANCE_PATH), ("POST", "/key/generate"), ("GET", "/key/list"), ("POST", "/key/block")}
)
_WEB_ORIGIN_HEADERS = ((b"access-control-allow-origin", _WEB_ORIGIN), (b"vary", b"Origin"))
_MAPPED_STATUSES = frozenset({401, 402})
# Scope key under which a btauth/1 request carries ``_native_response_send`` (kubetee_client_e2ee.BTAUTH_MAPPER).
NATIVE_RESPONSE_SCOPE_KEY = "kubetee.btauth.native_response_send"
_MAX_MAPPED_ERROR_BYTES = 64 * 1024
_BUDGET_TEXT = re.compile(r"Budget has been exceeded!|^ExceededBudget:|exceeded budget for model=")
# LiteLLM's own refusal of the injected key: auth_error (blocked team or key, generic) or, in 1.110.2,
# token_not_found_in_db for a key that does not exist (a hotkey whose team was never funded).
_NATIVE_KEY_REFUSAL_TYPES = frozenset({"auth_error", "token_not_found_in_db"})
# The same refusal on an MCP route without gateway sign-in, rendered by FastAPI as {"detail": "<message>"}:
# "Authentication Error, Invalid API key provided." (missing key), "…, Key is blocked. …", "…, Team=… is
# blocked. …". Other {"detail": "<string>"} 401s on MCP routes are an MCP server's own OAuth challenge
# ("Unauthorized", the token-exchange subject error) or an expired key (expired_key), which the API path
# does not map either.
_NATIVE_KEY_REFUSAL_PREFIX = "Authentication Error, "
# LiteLLM's MCP sign-in challenge (user_api_key_auth_mcp._gateway_dcr_challenge), exactly as rendered. On
# /mcp, /mcp/, an x-mcp-servers scope and servers that advertise gateway sign-in, LiteLLM answers a bearer
# that fails admission (the injected key of a hotkey that never paid) with it instead of the key text.
_MCP_SIGN_IN_CHALLENGE = {
    "detail": {
        "error": "authentication_required",
        "message": "Authenticate with the gateway to use the MCP endpoint.",
    }
}
_HTTP_TOKEN = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_BEARER_SCHEME = re.compile(r"Bearer +", re.IGNORECASE)
_AUTH_PARAM = re.compile(rf'[ \t]*({_HTTP_TOKEN})[ \t]*=[ \t]*({_HTTP_TOKEN}|"(?:[^"\\]|\\.)*")[ \t]*')
_QUOTED_PAIR = re.compile(r"\\(.)")
_CORRELATION_HEADERS = frozenset({b"x-litellm-call-id", b"x-request-id", b"traceparent", b"b3"})
_LOG = logging.getLogger("kubetee.gamma")


def _decimal_string(value: Decimal) -> str:
    if value.is_zero():
        return "0"
    formatted = format(value, "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


_MICRO_USD = Decimal("0.000001")


def _micro_usd(value: Decimal) -> Decimal:
    """Round to whole micro-USD: LiteLLM keeps spend as a float."""
    return value.quantize(_MICRO_USD, rounding=ROUND_HALF_EVEN, context=Context(prec=4096))


def _wire_decimal(value: Any, field: str) -> Decimal:
    if type(value) not in (int, Decimal):
        raise ValueError(f"native {field} must be a finite JSON number")
    result = Decimal(value)
    if not result.is_finite() or result < 0:
        raise ValueError(f"native {field} must be nonnegative and finite")
    return result


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return dict(pairs)


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _strict_json(body: bytes) -> Any:
    return json.loads(
        body,
        object_pairs_hook=_unique_json_object,
        parse_constant=_invalid_json_constant,
        parse_float=Decimal,
    )


def balance_from_team_info(hotkey: str, payload: Any) -> dict[str, str]:
    """Project native ``/team/info`` into the standard balance record, exactly."""
    if not isinstance(payload, dict) or payload.get("team_id") != hotkey:
        raise ValueError("native team-info response is not the caller's team")
    team = payload.get("team_info")
    if not isinstance(team, dict) or team.get("team_id") != hotkey:
        raise ValueError("native team-info response has no team record")
    try:
        credited = _micro_usd(_wire_decimal(team.get("max_budget"), "max_budget"))
        used = _micro_usd(_wire_decimal(team.get("spend", 0), "spend"))
        remaining = max(Decimal(0), _EXACT.subtract(credited, used))
    except (Inexact, InvalidOperation) as error:
        raise ValueError("native balance requires unsupported exact arithmetic precision") from error
    return {
        "hotkey": hotkey,
        "credited_usd": _decimal_string(credited),
        "used_usd": _decimal_string(used),
        "remaining_usd": _decimal_string(remaining),
    }


def _zero_balance(hotkey: str) -> dict[str, str]:
    return {"hotkey": hotkey, "credited_usd": "0", "used_usd": "0", "remaining_usd": "0"}


async def _json(
    payload: Any,
    status_code: int,
    scope: Scope,
    send: Send,
    headers: Mapping[str, str] | None = None,
) -> None:
    await JSONResponse(payload, status_code=status_code, headers=headers)(scope, _empty_receive, send)


async def _failure(
    status_code: int,
    code: str,
    scope: Scope,
    send: Send,
    headers: Mapping[str, str] | None = None,
) -> None:
    if scope["type"] == "websocket" and "websocket.http.response" not in scope.get("extensions", {}):
        await send(
            {
                "type": "websocket.close",
                "code": 1011 if status_code >= 500 else 1008,
                "reason": code[:123],
            }
        )
        return
    await _json({"error": code}, status_code, scope, send, headers)


async def _empty_receive() -> Message:
    return {"type": "http.disconnect"}


def _bearer_challenge_params(value: bytes) -> dict[str, str] | None:
    """The auth-params of one ``Bearer`` challenge (RFC 9110 section 11.6.1), or None if it is not one.

    Strict: every element must be a ``name=value`` pair, separated by single commas, with no empty
    or trailing element. LiteLLM never emits one, and anything this parser refuses stays a 401."""
    try:
        text = value.decode("ascii")
    except UnicodeDecodeError:
        return None
    scheme = _BEARER_SCHEME.match(text)
    if scheme is None:
        return None
    params: dict[str, str] = {}
    position = scheme.end()
    while True:
        match = _AUTH_PARAM.match(text, position)
        if match is None:
            return None
        name, raw = match.group(1).lower(), match.group(2)
        if name in params:
            return None
        params[name] = _QUOTED_PAIR.sub(r"\1", raw[1:-1]) if raw.startswith('"') else raw
        position = match.end()
        if position == len(text):
            return params
        if text[position] != ",":
            return None
        position += 1


def _is_invalid_token_challenge(headers: Iterable[tuple[bytes, bytes]]) -> bool:
    """One ``WWW-Authenticate`` header: LiteLLM's Bearer challenge refusing the bearer that was presented."""
    challenges = [value for name, value in headers if name.lower() == b"www-authenticate"]
    if len(challenges) != 1:
        return False
    params = _bearer_challenge_params(challenges[0])
    return params is not None and params.get("error") == "invalid_token" and "resource_metadata" in params


def is_native_refusal(status: int, body: bytes, headers: Iterable[tuple[bytes, bytes]] = ()) -> bool:
    """True for LiteLLM's own budget refusal (402) or refusal of the injected key (401).

    ``headers`` are the response's raw headers: the MCP sign-in challenge counts only with its
    ``WWW-Authenticate: Bearer error="invalid_token"``, which says the injected key was refused."""
    try:
        payload = _strict_json(body)
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if isinstance(error, dict):
        markers = {error.get("type"), error.get("litellm_error_type")}
        if status == 402:
            return "budget_exceeded" in markers or (
                payload.get("type") == "error" and error.get("type") == "billing_error"
            )
        return status == 401 and not markers.isdisjoint(_NATIVE_KEY_REFUSAL_TYPES)
    detail = payload.get("detail")
    if status == 401 and isinstance(detail, dict):
        return payload == _MCP_SIGN_IN_CHALLENGE and _is_invalid_token_challenge(headers)
    if set(payload) != {"detail"} or not isinstance(detail, str):
        return False
    if status == 402:
        return _BUDGET_TEXT.search(detail) is not None
    return status == 401 and detail.startswith(_NATIVE_KEY_REFUSAL_PREFIX)


def _is_native_refusal_or_unsure(status: int, body: bytes, headers: Iterable[tuple[bytes, bytes]]) -> bool:
    """``is_native_refusal``, failing open: a body it cannot judge goes to the caller as LiteLLM sent it."""
    try:
        return is_native_refusal(status, body, headers)
    except Exception as exc:  # noqa: BLE001  # e.g. an unhashable error type or a deeply nested body
        _LOG.warning("gamma: native %s response not judged (%s); sent unchanged", status, type(exc).__name__)
        return False


async def _insufficient_balance(start: Message, send: Send) -> None:
    preserved = [pair for pair in start.get("headers", []) if pair[0] in _CORRELATION_HEADERS]
    response = JSONResponse({"error": "insufficient_balance"}, status_code=402)
    body_type = (
        "websocket.http.response.body" if start["type"] == "websocket.http.response.start" else "http.response.body"
    )
    await send({"type": start["type"], "status": 402, "headers": [*preserved, *response.raw_headers]})
    await send({"type": body_type, "body": response.body})


def _native_response_send(send: Send) -> Send:
    """Hold back only 401/402 error bodies (bounded); stream everything else as sent."""
    start: Message | None = None
    buffered: list[Message] = []
    size = 0
    mapped = False

    async def flush() -> None:
        nonlocal start
        assert start is not None
        await send(start)
        for item in buffered:
            await send(item)
        start = None
        buffered.clear()

    async def native_send(message: Message) -> None:
        nonlocal start, size, mapped
        if mapped:
            return
        message_type = message["type"]
        if start is None:
            if (
                message_type in ("http.response.start", "websocket.http.response.start")
                and message.get("status") in _MAPPED_STATUSES
            ):
                start = message
                buffered.clear()
                size = 0
                return
            await send(message)
            return
        if message_type not in ("http.response.body", "websocket.http.response.body"):
            await flush()
            await send(message)
            return
        buffered.append(message)
        size += len(message.get("body", b""))
        if size > _MAX_MAPPED_ERROR_BYTES:
            await flush()
            return
        if message.get("more_body", False):
            return
        body = b"".join(item.get("body", b"") for item in buffered)
        if _is_native_refusal_or_unsure(start["status"], body, start.get("headers", ())):
            mapped = True
            await _insufficient_balance(start, send)
            return
        await flush()

    return native_send


def _is_web_origin(scope: Scope) -> bool:
    return [value for name, value in scope.get("headers", []) if name == b"origin"] == [_WEB_ORIGIN]


def _web_page_send(scope: Scope, send: Send) -> Send:
    """Let the onboarding page read this reply, refusals included; any other request keeps ``send`` as it is."""
    if scope["type"] != "http" or (scope["method"], scope["path"]) not in _WEB_ROUTES or not _is_web_origin(scope):
        return send

    async def web_send(message: Message) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": [*message.get("headers", []), *_WEB_ORIGIN_HEADERS]}
        await send(message)

    return web_send


def _wire_target(scope: Scope) -> str:
    raw_path = scope.get("raw_path") or scope["path"].encode("utf-8")
    query = scope.get("query_string", b"")
    target = raw_path.decode("latin-1")
    return f"{target}?{query.decode('latin-1')}" if query else target


def _is_management_route(path: str) -> bool:
    segments = path.split("/")
    if len(segments) < 2:
        return False
    first = segments[1]
    if first == "v1" and len(segments) > 2:
        first = segments[2]
    return first in _MANAGEMENT_SEGMENTS


def _is_auth_error(error: BaseException) -> bool:
    return any(cls.__name__.endswith("AuthError") for cls in type(error).__mro__)


class _Denied(Exception):
    pass


class _Authenticated(NamedTuple):
    hotkey: str
    receive: Receive
    credential_headers: frozenset[bytes]
    body: bytes


class GammaHotkeyMiddleware:
    """Verify btauth/1, then forward key management, deny other management, or inject the btauth key."""

    def __init__(
        self,
        app: ASGIApp,
        verify_identity: VerifyIdentity,
        key_for_hotkey: KeyForHotkey,
        receiver_hotkey: str,
        netuid: int,
        reconciler_url: str,
        reconciler_client: ReconcilerClient,
        public_base_url: str,
        native_credential_headers: NativeCredentialHeaders,
        openapi_source: OpenAPISource,
        clock: Callable[[], float] = time.monotonic,
        make_key: account_key.MakeKey | None = None,
    ) -> None:
        if not all(
            callable(value)
            for value in (
                verify_identity,
                key_for_hotkey,
                reconciler_client,
                native_credential_headers,
                openapi_source,
                clock,
            )
        ):
            raise TypeError("Gamma callbacks must be callable")
        if not isinstance(receiver_hotkey, str) or not receiver_hotkey:
            raise ValueError("receiver_hotkey must be a non-empty string")
        if type(netuid) is not int or netuid < 0:
            raise ValueError("netuid must be a nonnegative integer")
        if not isinstance(reconciler_url, str) or not isinstance(public_base_url, str):
            raise TypeError("reconciler_url and public_base_url must be strings")
        self.app = app
        self.verify_identity = verify_identity
        self.key_for_hotkey = key_for_hotkey
        self.receiver_hotkey = receiver_hotkey
        self.netuid = netuid
        self.reconciler_url = reconciler_url.rstrip("/")
        self.reconciler_client = reconciler_client
        self.public_base_url = public_base_url.rstrip("/")
        self.native_credential_headers = native_credential_headers
        self.openapi_source = openapi_source
        self.make_key = make_key
        self._services = json.dumps(
            build_services_document(self.public_base_url, netuid, receiver_hotkey), separators=(",", ":")
        ).encode()
        self._openapi: bytes | None = None
        self._openapi_lock = asyncio.Lock()
        self.clock = clock
        self._pricing: tuple[float, bytes] | None = None

    @staticmethod
    def _valid_bt_header_shape(headers: list[tuple[bytes, bytes]]) -> bool:
        bt_headers = tuple(pair for pair in headers if pair[0].startswith(_BT_HEADER_PREFIX))
        names = tuple(name for name, _ in bt_headers)
        values = dict(bt_headers)
        if len(set(names)) != len(names) or not _BT_REQUIRED_HEADERS <= values.keys():
            return False
        if any(not values[name] for name in _BT_REQUIRED_HEADERS):
            return False
        if values[_BT_VERSION_HEADER] != str(bt.http_auth.VERSION).encode("ascii"):
            return False
        if not values[_BT_NONCE_HEADER].isdigit():
            return False
        signature = values[_BT_SIGNATURE_HEADER].removeprefix(b"0x")
        try:
            bytes.fromhex(signature.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            return False
        return bool(signature)

    async def _read_body(self, receive: Receive) -> tuple[bytes, Receive]:
        """Buffer the exact bytes for signature verification and replay them chunk by chunk."""
        messages: list[Message] = []
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                raise _Denied
            if not message.get("more_body", False):
                break
        body = b"".join(message.get("body", b"") for message in messages)
        remaining = iter(messages)

        async def replay() -> Message:
            buffered = next(remaining, None)
            return await receive() if buffered is None else buffered

        return body, replay

    def _derived_key(self, hotkey: str) -> str:
        secret = self.key_for_hotkey(hotkey)
        if inspect.isawaitable(secret):
            if inspect.iscoroutine(secret):
                secret.close()
            raise TypeError("key_for_hotkey must be synchronous")
        if not isinstance(secret, str) or not secret:
            raise ValueError("derived btauth key is unavailable")
        secret.encode("ascii")
        return secret

    async def _authenticate(self, scope: Scope, receive: Receive, send: Send) -> "_Authenticated | None":
        """Verify btauth/1 once (the nonce is consumed). Send the refusal and return None on failure."""
        headers = scope.get("headers", [])
        try:
            credential_headers = frozenset(
                name.lower().encode("ascii") for name in self.native_credential_headers()
            ) | {b"authorization"}
        except Exception:
            await _failure(503, "gamma_auth_unavailable", scope, send)
            return None
        if not self._valid_bt_header_shape(headers) or dict(headers)[_BT_RECEIVER_HEADER] != (
            self.receiver_hotkey.encode("ascii")
        ):
            await _failure(401, "gamma_auth_failed", scope, send)
            return None
        if scope["type"] == "websocket":
            body, replay, method = b"", receive, "GET"
        else:
            try:
                body, replay = await self._read_body(receive)
            except _Denied:
                await _failure(400, "invalid_request", scope, send)
                return None
            method = scope["method"]
        try:
            hotkey = await self.verify_identity(method, _wire_target(scope), Headers(raw=headers), body)
        except Exception as error:
            await _failure(
                401 if _is_auth_error(error) else 503,
                "gamma_auth_failed" if _is_auth_error(error) else "gamma_auth_unavailable",
                scope,
                send,
            )
            return None
        if not isinstance(hotkey, str) or not hotkey:
            await _failure(503, "gamma_auth_unavailable", scope, send)
            return None
        return _Authenticated(hotkey, replay, credential_headers, body)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith("/gamma/"):
            await self._gamma_route(scope, receive, _web_page_send(scope, send))
            return
        headers = scope.get("headers", [])
        if scope["type"] not in ("http", "websocket") or not any(
            name.startswith(_BT_HEADER_PREFIX) for name, _ in headers
        ):
            await self.app(scope, receive, send)
            return
        # Only signed requests: LiteLLM puts its own CORS header on what it answers itself.
        send = _web_page_send(scope, send)
        authenticated = await self._authenticate(scope, receive, send)
        if authenticated is None:
            return
        hotkey = authenticated.hotkey
        path = scope["path"]
        if scope["type"] == "http":
            action = KEY_ADMIN_ACTIONS.get((scope["method"], path))
            if action is not None:
                await self._forward_key_admin(action, hotkey, authenticated.body, scope, send)
                return
        native_read = scope["type"] == "http" and (scope["method"], path) in _NATIVE_READS
        if _is_management_route(path) and not native_read:
            await _failure(403, "forbidden", scope, send)
            return
        try:
            secret = self._derived_key(hotkey)
        except Exception:
            await _failure(503, "gamma_auth_unavailable", scope, send)
            return
        native_headers = [
            pair
            for pair in headers
            if pair[0] != b"authorization"
            and pair[0] not in authenticated.credential_headers
            and not pair[0].startswith(_BT_HEADER_PREFIX)
        ]
        native_headers.append((b"authorization", f"Bearer {secret}".encode("ascii")))
        # The mapping of native refusals is also left on the scope: a layer further in that encrypts
        # the answer (kubetee_client_e2ee) applies it to the plaintext, where it can still be read.
        await self.app(
            {**scope, "headers": native_headers, NATIVE_RESPONSE_SCOPE_KEY: _native_response_send},
            authenticated.receive,
            _native_response_send(send),
        )

    async def _forward_key_admin(self, action: str, hotkey: str, body: bytes, scope: Scope, send: Send) -> None:
        request_id = str(uuid.uuid4())
        payload = b"{}" if action == "list" or not body.strip() else body

        async def ask(content: bytes) -> httpx.Response:
            return await self.reconciler_client().post(
                f"{self.reconciler_url}/v1/key-admin/{action}",
                content=content,
                headers={
                    "content-type": "application/json",
                    "x-kubetee-gamma-hotkey": hotkey,
                    "x-kubetee-request-id": request_id,
                },
            )

        try:
            alias = account_key.requested_alias(payload) if action == "generate" else None
            if alias is not None:
                answer = await account_key.account_key(hotkey, alias, ask, self.make_key)
            else:
                response = await ask(payload)
                answer = account_key.Answer(
                    response.status_code, response.content, response.headers.get("content-type", "application/json")
                )
        except account_key.Refused as refused:
            answer = refused.answer
        except Exception:
            await _failure(503, "unavailable", scope, send)
            return
        await send(
            {
                "type": "http.response.start",
                "status": answer.status,
                "headers": [
                    (b"content-type", answer.content_type.encode("latin-1")),
                    (b"content-length", str(len(answer.content)).encode("ascii")),
                    (b"x-kubetee-request-id", request_id.encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": answer.content})

    async def _gamma_route(self, scope: Scope, receive: Receive, send: Send) -> None:
        path, method = scope["path"], scope["method"]
        if path in _DISCOVERY_PATHS:
            if method == "OPTIONS":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 204,
                        "headers": [
                            (b"access-control-allow-origin", b"*"),
                            (b"access-control-allow-methods", b"GET, OPTIONS"),
                            (b"access-control-allow-headers", b"*"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            if method not in ("GET", "HEAD"):
                await _failure(405, "method_not_allowed", scope, send, {**_CORS_HEADERS, "allow": "GET, OPTIONS"})
                return
            try:
                if path == _SERVICES_PATH:
                    document = self._services
                elif path == _PRICING_PATH:
                    document = await self._pricing_document(scope.get("state"))
                else:
                    document = await self._openapi_document()
            except Exception as error:
                # The body stays generic, so the log carries the cause.
                _LOG.warning("%s unavailable: %s: %s", path, type(error).__name__, error)
                await _failure(503, "unavailable", scope, send, _CORS_HEADERS)
                return
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(document)).encode("ascii")),
                        (b"access-control-allow-origin", b"*"),
                        (b"cache-control", b"public, max-age=300"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b"" if method == "HEAD" else document})
            return
        if path != _BALANCE_PATH:
            await _failure(404, "not_found", scope, send)
            return
        if method == "OPTIONS" and _is_web_origin(scope):
            await send(
                {
                    "type": "http.response.start",
                    "status": 204,
                    "headers": [
                        *_WEB_ORIGIN_HEADERS,
                        (b"access-control-allow-methods", b"GET"),
                        (b"access-control-allow-headers", b", ".join(sorted(_BT_REQUIRED_HEADERS))),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        if method != "GET":
            await _failure(405, "method_not_allowed", scope, send, {"allow": "GET"})
            return
        if not any(name.startswith(_BT_HEADER_PREFIX) for name, _ in scope.get("headers", [])):
            await _failure(401, "signature_required", scope, send)
            return
        authenticated = await self._authenticate(scope, receive, send)
        if authenticated is None:
            return
        hotkey = authenticated.hotkey
        requested = QueryParams(scope.get("query_string", b"")).getlist("hotkey")
        if len(requested) != 1 or not requested[0]:
            await _failure(400, "invalid_request", scope, send)
            return
        if requested[0] != hotkey:
            await _failure(403, "forbidden", scope, send)
            return
        try:
            balance = await self._read_balance(hotkey)
        except Exception:
            await _failure(503, "unavailable", scope, send)
            return
        await _json(balance, 200, scope, send)

    async def _read_balance(self, hotkey: str) -> dict[str, str]:
        """Read the caller's own team through native ``/team/info`` with its derived btauth key."""
        secret = self._derived_key(hotkey)
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gamma-balance.internal") as client:
            response = await client.get(
                "/team/info",
                params={"team_id": hotkey},
                headers={"authorization": f"Bearer {secret}"},
            )
        if response.status_code in (401, 404):
            return _zero_balance(hotkey)
        if response.status_code != 200:
            raise RuntimeError(f"native team info answered {response.status_code}")
        return balance_from_team_info(hotkey, _strict_json(response.content))

    async def _openapi_document(self) -> bytes:
        if self._openapi is not None:
            return self._openapi
        async with self._openapi_lock:
            if self._openapi is None:
                native = await asyncio.to_thread(self.openapi_source)
                spec = build_customer_openapi(native, self.public_base_url)
                self._openapi = json.dumps(spec, separators=(",", ":")).encode()
        return self._openapi

    async def _pricing_document(self, lifespan_state: Mapping[str, Any] | None) -> bytes:
        """Build the price list from LiteLLM's own public hubs, the data the charges come from.

        The hubs are called in process, so each call carries the server's lifespan state, from which LiteLLM
        reads its database (``/public/skill_hub``).
        """
        now = self.clock()
        if self._pricing is not None and now - self._pricing[0] < _PRICING_TTL_SECONDS:
            return self._pricing[1]

        async def app_with_lifespan_state(scope: Scope, receive: Receive, send: Send) -> None:
            if lifespan_state is not None:
                scope = {**scope, "state": dict(lifespan_state)}
            await self.app(scope, receive, send)

        transport = httpx.ASGITransport(app=app_with_lifespan_state)
        async with httpx.AsyncClient(transport=transport, base_url="http://gamma-pricing.internal") as client:
            responses = {name: await client.get(path) for name, path in PUBLIC_HUBS.items()}
        failed = {name: response.status_code for name, response in responses.items() if response.status_code != 200}
        if failed:
            raise RuntimeError(f"public hubs answered {failed}")
        hubs = {name: response.json() for name, response in responses.items()}
        document = json.dumps(build_pricing_document(self.public_base_url, hubs), separators=(",", ":")).encode()
        self._pricing = (now, document)
        return document


# Discovery documents --------------------------------------------------------------------------

BTAUTH_SCHEME = {
    "type": "apiKey",
    "in": "header",
    "name": "X-Bittensor-Signature",
    "description": "btauth/1: sign each request with your hotkey, receiver = the service hotkey.",
}
_SIGNED = [{"btauth": []}]
_KEY_HASH = {
    "type": "string",
    "description": "Token hash of the key, as returned by generateKey or listKeys (never the sk- value).",
}
_KEY_ALIAS = {
    "type": "string",
    "pattern": "^[A-Za-z0-9._-]{1,64}$",
    "description": "Name of the key, unique for your hotkey.",
    "example": "my-agent",
}
_GAMMA_COMPONENTS: dict[str, Any] = {
    "KubeTEEGammaError": {
        "type": "object",
        "description": "Gateway refusal, for example insufficient_balance (402) or gamma_auth_failed (401).",
        "required": ["error"],
        "properties": {"error": {"type": "string"}},
    },
    "KubeTEEGammaKeyAdminError": {
        "type": "object",
        "description": "Key management refusal (invalid_request, unknown_account, forbidden, not_found,"
        " alias_taken, limit_reached, rate_limited, unavailable).",
        "required": ["error"],
        "properties": {
            "error": {
                "type": "object",
                "required": ["code"],
                "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
            }
        },
    },
    "KubeTEEGammaKey": {
        "type": "object",
        "properties": {
            "token": {"type": "string"},
            "key_alias": {"type": "string"},
            "spend": {"type": "number"},
            "max_budget": {"type": ["number", "null"]},
            "blocked": {"type": ["boolean", "null"]},
            "expires": {"type": ["string", "null"]},
            "created_at": {"type": ["string", "null"]},
            "models": {"type": "array", "items": {"type": "string"}},
        },
    },
    "KubeTEEGammaKeyStatus": {
        "type": "object",
        "required": ["token", "status"],
        "properties": {"token": {"type": "string"}, "status": {"type": "string", "const": "ok"}},
    },
    "KubeTEEGammaBalance": {
        "type": "object",
        "required": ["hotkey", "credited_usd", "used_usd", "remaining_usd"],
        "properties": {
            "hotkey": {"type": "string"},
            "credited_usd": {"type": "string", "description": "Lifetime gamma credited, in USD (decimal string, rounded to 6 places)."},
            "used_usd": {"type": "string", "description": "Spent so far, in USD (decimal string, rounded to 6 places)."},
            "remaining_usd": {"type": "string", "description": "What the hotkey can still spend, in USD (credited minus used, at least 0)."},
        },
    },
}


def _json_content(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"application/json": {"schema": dict(schema)}}


def _ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/components/schemas/{name}"}


def _body(properties: Mapping[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "required": True,
        "content": _json_content(
            {"type": "object", "required": required, "properties": dict(properties), "additionalProperties": False}
        ),
    }


def _key_admin_responses(success: Mapping[str, Any]) -> dict[str, Any]:
    error = {"description": "Refused", "content": _json_content(_ref("KubeTEEGammaKeyAdminError"))}
    return {
        "200": {"description": "Done", "content": _json_content(success)},
        **{status: error for status in ("400", "403", "404", "409", "429")},
    }


_KEY_OPERATIONS: dict[tuple[str, str], dict[str, Any]] = {
    ("/key/generate", "post"): {
        "description": "Create a new sk- key in your hotkey's account. The sk- value is returned once, here only."
        " All keys of a hotkey spend from its one gamma balance.",
        "requestBody": _body(
            {
                "key_alias": _KEY_ALIAS,
                "max_budget": {"type": "number", "minimum": 0, "description": "Optional cap for this key, in USD."},
                "duration": {
                    "type": "string",
                    "description": "Optional lifetime of the key (LiteLLM duration, such as 30d or 12h).",
                    "example": "30d",
                },
                "models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of the account's models this key may use.",
                },
            },
            ["key_alias"],
        ),
        "responses": _key_admin_responses(
            {
                "type": "object",
                "required": ["key", "token", "key_alias"],
                "properties": {
                    "key": {"type": "string", "description": "The sk- value. Store it now: it is not shown again."},
                    "token": {"type": "string"},
                    "key_alias": {"type": "string"},
                    "expires": {"type": ["string", "null"]},
                    "max_budget": {"type": ["number", "null"]},
                    "models": {"type": "array", "items": {"type": "string"}},
                },
            }
        ),
    },
    ("/key/list", "get"): {
        "description": "List your hotkey's keys: alias, spend, limits, state. Never key values.",
        "responses": _key_admin_responses(
            {"type": "object", "properties": {"keys": {"type": "array", "items": _ref("KubeTEEGammaKey")}}}
        ),
    },
    ("/key/update", "post"): {
        "description": "Rename one of your keys. Only the alias can change.",
        "requestBody": _body({"key": _KEY_HASH, "key_alias": _KEY_ALIAS}, ["key", "key_alias"]),
        "responses": _key_admin_responses(_ref("KubeTEEGammaKeyStatus")),
    },
    ("/key/block", "post"): {
        "description": "Block one of your keys. Its requests are refused until it is unblocked.",
        "requestBody": _body({"key": _KEY_HASH}, ["key"]),
        "responses": _key_admin_responses(_ref("KubeTEEGammaKeyStatus")),
    },
    ("/key/unblock", "post"): {
        "description": "Unblock one of your keys.",
        "requestBody": _body({"key": _KEY_HASH}, ["key"]),
        "responses": _key_admin_responses(_ref("KubeTEEGammaKeyStatus")),
    },
    ("/key/delete", "post"): {
        "description": "Delete one of your keys. What it spent stays on your balance. Rotate a key by"
        " generating a new one, then deleting the old one.",
        "requestBody": _body({"key": _KEY_HASH}, ["key"]),
        "responses": _key_admin_responses(_ref("KubeTEEGammaKeyStatus")),
    },
    ("/gamma/balance", "get"): {
        "description": "Read the prepaid balance of the signing hotkey. An unknown hotkey reads zeros.",
        "parameters": [
            {
                "name": "hotkey",
                "in": "query",
                "required": True,
                "description": "The signing hotkey (SS58).",
                "schema": {"type": "string"},
            }
        ],
        "responses": {
            "200": {"description": "Balance", "content": _json_content(_ref("KubeTEEGammaBalance"))},
            "403": {"description": "hotkey is not the signer", "content": _json_content(_ref("KubeTEEGammaError"))},
        },
    },
}
_MESSAGES_BODY = {
    "required": True,
    "content": _json_content(
        {
            "type": "object",
            "required": ["model", "messages", "max_tokens"],
            "properties": {
                "model": {"type": "string"},
                "messages": {"type": "array", "items": {"type": "object"}},
                "max_tokens": {"type": "integer", "minimum": 1},
                "system": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
                "stream": {"type": "boolean"},
                "temperature": {"type": "number"},
            },
            "additionalProperties": True,
        }
    ),
}
_MODEL_FIELD = {"type": "string", "description": "Model id, as listed by listModels and in pricing.json."}
_BINARY = {"type": "string", "format": "binary"}
_MEDIA_REFERENCE = {
    "type": "string",
    "description": "One form field: a JSON object such as {\"image_url\": \"https://...\"} (video_url, audio_url"
    " for the other fields; the URL may be a base64 data URL), or a JSON list of such objects, in order, for"
    " several references. Send the field once: a repeated field keeps only its last value.",
}
_IMAGES_RESPONSE = {
    "type": "object",
    "required": ["data"],
    "properties": {
        "created": {"type": "integer"},
        "data": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "b64_json": {"type": "string", "description": "The image, base64-encoded (PNG or JPEG)."},
                    "url": {"type": "string"},
                    "revised_prompt": {"type": "string"},
                },
            },
        },
        "usage": {"type": "object"},
    },
}
_VIDEO_OBJECT = {
    "type": "object",
    "description": "A video job (OpenAI Videos API object).",
    "required": ["id", "object", "status"],
    "properties": {
        "id": {"type": "string", "description": "Job id. Keep it: jobs cannot be listed."},
        "object": {"type": "string", "const": "video"},
        "status": {"type": "string", "description": "queued, then in_progress, then completed or failed."},
        "model": {"type": ["string", "null"]},
        "seconds": {"type": ["string", "null"], "description": "The billed length, in seconds."},
        "size": {"type": ["string", "null"]},
        "progress": {"type": ["integer", "null"]},
        "created_at": {"type": ["integer", "null"], "description": "Unix time."},
        "completed_at": {"type": ["integer", "null"], "description": "Unix time."},
        "expires_at": {
            "type": ["integer", "null"],
            "description": "Unix time after which the result can no longer be downloaded.",
        },
        "error": {"type": ["object", "null"]},
    },
}
_VIDEO_ID = {
    "name": "video_id",
    "in": "path",
    "required": True,
    "description": "The id createVideo returned.",
    "schema": {"type": "string"},
}
_NOT_FOUND = {"description": "Unknown or expired video id", "content": _json_content({"type": "object"})}
# Inference routes native LiteLLM serves but documents without a usable body or answer: the customer spec
# writes them here, from what the gateway accepts (the video fields are the ones kubetee_videos reads).
_MEDIA_OPERATIONS: dict[tuple[str, str], dict[str, Any]] = {
    ("/v1/images/generations", "post"): {
        "description": "Generate images from a text prompt (OpenAI Images API). Billed per image.",
        "requestBody": {
            "required": True,
            "content": _json_content(
                {
                    "type": "object",
                    "required": ["model", "prompt"],
                    "properties": {
                        "model": _MODEL_FIELD,
                        "prompt": {"type": "string"},
                        "n": {"type": "integer", "minimum": 1, "description": "Number of images."},
                        "size": {"type": "string", "description": "WIDTHxHEIGHT.", "example": "1024x1024"},
                    },
                    "additionalProperties": True,
                }
            ),
        },
        "responses": {"200": {"description": "The images", "content": _json_content(_IMAGES_RESPONSE)}},
    },
    ("/v1/images/edits", "post"): {
        "description": "Edit one or more input images from a text prompt (OpenAI Images API). Billed per image.",
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["model", "prompt", "image"],
                        "properties": {
                            "model": _MODEL_FIELD,
                            "prompt": {"type": "string"},
                            "image": {
                                "description": "Input image file (PNG, JPEG or WebP). Repeat the part for several.",
                                "anyOf": [_BINARY, {"type": "array", "items": _BINARY}],
                            },
                            "n": {"type": "integer", "minimum": 1, "description": "Number of images."},
                            "size": {"type": "string", "description": "WIDTHxHEIGHT."},
                        },
                    }
                }
            },
        },
        "responses": {"200": {"description": "The images", "content": _json_content(_IMAGES_RESPONSE)}},
    },
    ("/v1/videos", "post"): {
        "description": "Create a video job (OpenAI Videos API, multipart form). The job is billed per requested"
        " second when it is accepted. Poll getVideo until it is completed, then download it with"
        " downloadVideo. A text-to-video request names aspect_ratio; a request with references takes the"
        " task from them.",
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["model", "prompt", "seconds"],
                        "properties": {
                            "model": _MODEL_FIELD,
                            "prompt": {"type": "string"},
                            "seconds": {
                                "type": "string",
                                "pattern": "^[1-9][0-9]*$",
                                "description": "Length in whole seconds, at least 4; this is the billed length.",
                                "example": "6",
                            },
                            "aspect_ratio": {"type": "string", "example": "16:9"},
                            "size": {"type": "string", "description": "Output size, WIDTHxHEIGHT."},
                            "input_reference": {**_BINARY, "description": "One reference file."},
                            "input_references": {
                                "type": "array",
                                "items": _BINARY,
                                "description": "Several reference files (images, video, audio): repeat the part"
                                " once per file, in order.",
                            },
                            "image_reference": _MEDIA_REFERENCE,
                            "video_reference": _MEDIA_REFERENCE,
                            "audio_reference": _MEDIA_REFERENCE,
                            "extra_params": {
                                "type": "string",
                                "description": "JSON object of model options, for example {\"task\": \"ref2va\"}.",
                            },
                        },
                    }
                }
            },
        },
        "responses": {"200": {"description": "The job, queued", "content": _json_content(_VIDEO_OBJECT)}},
    },
    ("/v1/videos/{video_id}", "get"): {
        "description": "Read a video job's status.",
        "parameters": [_VIDEO_ID],
        "responses": {"200": {"description": "The job", "content": _json_content(_VIDEO_OBJECT)}, "404": _NOT_FOUND},
    },
    ("/v1/videos/{video_id}/content", "get"): {
        "description": "Download a completed video (MP4) before expires_at.",
        "parameters": [_VIDEO_ID],
        "responses": {
            "200": {"description": "The video", "content": {"video/mp4": {"schema": _BINARY}}},
            "404": _NOT_FOUND,
        },
    },
}
# (path, method, operationId, summary, tag, documented from native LiteLLM's own spec). Every route here is
# served by native LiteLLM except /key/* and /gamma/balance; the others are written in _KEY_OPERATIONS and
# _MEDIA_OPERATIONS.
CUSTOMER_OPERATIONS: tuple[tuple[str, str, str, str, str, bool], ...] = (
    ("/v1/chat/completions", "post", "createChatCompletion", "Chat with a model (OpenAI API)", "inference", True),
    ("/v1/responses", "post", "createResponse", "Create a model response (OpenAI Responses API)", "inference", True),
    ("/v1/messages", "post", "createMessage", "Create a message (Anthropic Messages API)", "inference", True),
    ("/v1/embeddings", "post", "createEmbedding", "Create embeddings", "inference", True),
    ("/v1/systemone", "post", "createSystemOneDecision", "Ask a decision model named questions", "decisions", True),
    ("/v1/decisions", "post", "createDecision", "Ask a decision model a list of questions", "decisions", True),
    ("/v1/images/generations", "post", "createImage", "Generate images", "images", False),
    ("/v1/images/edits", "post", "editImage", "Edit images", "images", False),
    ("/v1/videos", "post", "createVideo", "Create a video job", "videos", False),
    ("/v1/videos/{video_id}", "get", "getVideo", "Read a video job", "videos", False),
    ("/v1/videos/{video_id}/content", "get", "downloadVideo", "Download a video", "videos", False),
    ("/v1/models", "get", "listModels", "List the models you can use", "inference", True),
    ("/key/generate", "post", "generateKey", "Create an sk- key for an agent or app", "keys", False),
    ("/key/list", "get", "listKeys", "List your keys", "keys", False),
    ("/key/update", "post", "renameKey", "Rename a key", "keys", False),
    ("/key/block", "post", "blockKey", "Block a key", "keys", False),
    ("/key/unblock", "post", "unblockKey", "Unblock a key", "keys", False),
    ("/key/delete", "post", "deleteKey", "Delete a key", "keys", False),
    ("/gamma/balance", "get", "getBalance", "Read your gamma balance", "balance", False),
)
# The services document's ``keys`` block: the signed operations ``btcli service key --netuid 90
# {create,list,revoke}`` (bittensor >= 11.3.11) calls by operationId. btcli passes each operation's inputs
# and answer through unchanged, so these are the same operations ``btcli service call`` reaches by name.
SERVICE_KEY_OPERATIONS: Mapping[str, str] = {"create": "generateKey", "list": "listKeys", "revoke": "deleteKey"}
_TAGS = [
    {"name": "inference", "description": "OpenAI- and Anthropic-compatible model APIs, paid from your gamma balance."},
    {"name": "decisions", "description": "Decision models: yes/no, choice and score answers with probabilities."},
    {"name": "images", "description": "Image generation and editing (OpenAI Images API)."},
    {"name": "videos", "description": "Video generation jobs: create, poll, download (OpenAI Videos API)."},
    {"name": "keys", "description": "Manage the sk- keys of your hotkey for agents that take only an API key."},
    {"name": "balance", "description": "Read your prepaid gamma balance."},
]


def _collect_refs(node: Any, found: list[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            found.append(ref)
        for value in node.values():
            _collect_refs(value, found)
    elif isinstance(node, list):
        for value in node:
            _collect_refs(value, found)


def _referenced_components(roots: Any, components: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The native components the given nodes reference, transitively, so the spec is one file."""
    selected: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    _collect_refs(roots, pending)
    while pending:
        ref = pending.pop()
        parts = ref.split("/")
        if len(parts) != 4 or parts[:2] != ["#", "components"]:
            raise ValueError(f"unsupported $ref {ref!r}")
        kind, name = parts[2], parts[3]
        if name in selected.get(kind, {}):
            continue
        section = components.get(kind)
        if not isinstance(section, Mapping) or name not in section:
            raise ValueError(f"unresolved $ref {ref!r}")
        value = copy.deepcopy(section[name])
        selected.setdefault(kind, {})[name] = value
        _collect_refs(value, pending)
    return selected


def customer_refused_body_fields() -> frozenset[str]:
    """Top-level request-body fields a customer cannot use, read from native LiteLLM (imported, never copied).

    - ``_BANNED_REQUEST_BODY_PARAMS``: ``is_request_body_safe`` -> ``_check_banned_params`` refuses each with 400
      unless an admin opts in (``allow_client_side_credentials`` / ``configurable_clientside_auth_params``).
    - ``clientside_credential_keys`` (``api_key``) and ``CredentialLiteLLMParams`` fields (``api_version``,
      regions, Vertex/AWS/Azure credentials): ``router_attempt.attempt_kwargs`` merges the request over the
      deployment (``{**params, **call}``), so a body value replaces the operator's upstream credential or
      endpoint setting; a customer holds no credential for KubeTEE backends.
    - ``custom_llm_provider`` and ``api_type``: provider routing, overridden by the same merge (``api_type`` is
      in ``clientside_credential_handler``'s admin-config list).
    - ``_UNTRUSTED_ROOT_CONTROL_FIELDS`` (``logger_fn``, ``callbacks``, ...): ``add_litellm_data_to_request``
      pops them from every request body.
    - ``litellm_call_id`` and ``litellm_logging_obj``: the proxy overwrites both on every request
      (``common_request_processing``); the logging object is not JSON at all.
    """
    from litellm.litellm_core_utils.clientside_credential_handler import clientside_credential_keys
    from litellm.proxy.auth.auth_utils import _BANNED_REQUEST_BODY_PARAMS
    from litellm.proxy.litellm_pre_call_utils import _UNTRUSTED_ROOT_CONTROL_FIELDS
    from litellm.types.router import CredentialLiteLLMParams

    return (
        frozenset(_BANNED_REQUEST_BODY_PARAMS)
        | frozenset(clientside_credential_keys)
        | frozenset(CredentialLiteLLMParams.model_fields)
        | frozenset(_UNTRUSTED_ROOT_CONTROL_FIELDS)
        | {"custom_llm_provider", "api_type", "litellm_call_id", "litellm_logging_obj"}
    )


def customer_chat_parameters() -> frozenset[str]:
    """The OpenAI chat parameters native LiteLLM accepts on ``/v1/chat/completions``, read from litellm.

    The native spec documents the body from ``ProxyChatCompletionRequest``, which leaves out several of them
    (``reasoning_effort``, ``max_completion_tokens``, ...). Clients that build requests only from the spec,
    such as ``btcli service call``, refuse an input the spec does not list.
    """
    from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS, OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS

    return frozenset(OPENAI_CHAT_COMPLETION_PARAMS) - OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS


def customer_messages_parameters() -> frozenset[str]:
    """The Anthropic Messages parameters native LiteLLM keeps on ``/v1/messages``, read from litellm.

    The customer spec types only six fields of the Messages body, so a client that builds requests from the
    spec, such as ``btcli service call``, refuses ``tools``, ``thinking`` and the rest. LiteLLM forwards
    exactly these optional keys (``anthropic_messages_optional_param_keys``) besides ``model`` and
    ``messages``.
    """
    from litellm.llms.anthropic.messages.native.utils import anthropic_messages_optional_param_keys

    return anthropic_messages_optional_param_keys()


_CHAT_PARAMETER_SCHEMA = {
    "description": "OpenAI Chat Completions parameter, passed to the model."
    " See https://platform.openai.com/docs/api-reference/chat/create."
}
_MESSAGES_PARAMETER_SCHEMA = {
    "description": "Anthropic Messages parameter, passed to the model."
    " See https://docs.anthropic.com/en/api/messages."
}


def _add_body_parameters(
    operation: Mapping[str, Any], schemas: dict[str, Any], names: frozenset[str], parameter: Mapping[str, Any]
) -> None:
    """Add the accepted body parameters the body schema does not list; the ones it lists keep their schema."""
    for media in operation.get("requestBody", {}).get("content", {}).values():
        schema = media.get("schema")
        reference = schema.get("$ref") if isinstance(schema, dict) else None
        if isinstance(reference, str):
            schema = schemas.get(reference.rsplit("/", 1)[1])
        if not isinstance(schema, dict):
            continue
        properties = schema.setdefault("properties", {})
        for name in sorted(names - properties.keys()):
            properties[name] = copy.deepcopy(dict(parameter))


def _drop_refused_body_fields(
    paths: Mapping[str, Mapping[str, Any]], schemas: dict[str, Any], refused: frozenset[str]
) -> None:
    """Remove refused fields from each operation's top-level request-body schema and its ``required`` list.

    Native refuses them at the body's top level, so nested schemas (messages, tools) and response schemas are
    left as LiteLLM wrote them. A body given as a ``$ref`` (or ``allOf`` of refs) is edited in this spec's own
    copy of the component.
    """

    def strip(schema: Any, seen: set[str]) -> None:
        if not isinstance(schema, dict):
            return
        reference = schema.get("$ref")
        if isinstance(reference, str):
            name = reference.rsplit("/", 1)[1]
            if name not in seen:
                seen.add(name)
                strip(schemas.get(name), seen)
            return
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for field in refused & properties.keys():
                del properties[field]
        required = schema.get("required")
        if isinstance(required, list):
            kept = [field for field in required if field not in refused]
            if kept:
                schema["required"] = kept
            else:
                del schema["required"]
        for part in schema.get("allOf", []):
            strip(part, seen)

    for item in paths.values():
        for operation in item.values():
            for media in operation.get("requestBody", {}).get("content", {}).values():
                strip(media.get("schema"), set())


_INFO_DESCRIPTION = (
    "Confidential AI inference in a TEE on Bittensor subnet 90, paid with gamma: chat, embeddings, decisions,"
    " image and video generation. Sign every request with btauth/1. Agents that take only an API key use an"
    " sk- key from generateKey (Authorization: Bearer sk-...) on the same operations.\n\n"
    "Evidence (optional request headers on model requests):\n"
    "- X-KubeTEE-Nonce: exactly 64 hex characters. The response carries the gateway's fresh attestation evidence"
    " bound to that nonce (X-KubeTEE-* response headers). Fresh evidence is limited to 1 per minute per key:"
    " over the limit the whole request is refused with a 429 before the model runs (the X-KubeTEE-Proof header"
    " below is the unlimited alternative). A nonce of another form returns X-KubeTEE-Attestation-Error and no evidence.\n"
    "- X-KubeTEE-Evidence-Format: compact. The evidence arrives in header values of at most 6,000 characters instead"
    " of one of about 26,000, for HTTP clients that refuse a long header value (aiohttp does above 8,190 bytes).\n"
    "- X-KubeTEE-Proof: 1, or 64 hex characters (your nonce as the anchor). The response carries a signed proof"
    " of inference (X-KubeTEE-Proof-* headers) on chat, messages and the decision routes; other routes answer"
    " X-KubeTEE-Proof-Error.\n"
    "GET /v1/attestation?nonce=<64 hex> returns the same gateway evidence without a request."
)


def build_customer_openapi(native: Mapping[str, Any], public_base_url: str) -> dict[str, Any]:
    """Filter LiteLLM's own OpenAPI spec to the customer operations, signed with btauth/1."""
    native_paths = native.get("paths")
    if not isinstance(native_paths, Mapping):
        raise ValueError("native OpenAPI spec has no paths")
    paths: dict[str, dict[str, Any]] = {}
    for path, method, operation_id, summary, tag, served_natively in CUSTOMER_OPERATIONS:
        if served_natively:
            source = native_paths.get(path, {}).get(method)
            if not isinstance(source, Mapping):
                raise ValueError(f"native OpenAPI spec has no {method.upper()} {path}")
            operation = {key: copy.deepcopy(source[key]) for key in ("description", "requestBody") if key in source}
            parameters = [
                copy.deepcopy(parameter)
                for parameter in source.get("parameters", [])
                if isinstance(parameter, Mapping) and parameter.get("in") in ("query", "path")
            ]
            if parameters:
                operation["parameters"] = parameters
            if "requestBody" not in operation and method == "post":
                if path != "/v1/messages":
                    raise ValueError(f"native OpenAPI spec has no request body for {path}")
                operation["requestBody"] = copy.deepcopy(_MESSAGES_BODY)
            operation["responses"] = {
                "200": copy.deepcopy(source.get("responses", {}).get("200", {"description": "OK"}))
            }
        elif (path, method) in _MEDIA_OPERATIONS:
            if not isinstance(native_paths.get(path, {}).get(method), Mapping):
                raise ValueError(f"native OpenAPI spec has no {method.upper()} {path}")
            operation = copy.deepcopy(_MEDIA_OPERATIONS[(path, method)])
        else:
            operation = copy.deepcopy(_KEY_OPERATIONS[(path, method)])
        operation["operationId"] = operation_id
        operation["summary"] = summary
        operation["tags"] = [tag]
        operation["security"] = copy.deepcopy(_SIGNED)
        operation["responses"].setdefault(
            "401",
            {
                "description": "Missing or invalid btauth/1 signature",
                "content": _json_content(_ref("KubeTEEGammaError")),
            },
        )
        if tag not in ("keys", "balance") and operation_id != "listModels":
            operation["responses"].setdefault(
                "429",
                {
                    "description": "Fresh evidence (X-KubeTEE-Nonce) over the per-key limit: the request is refused"
                    " before the model runs",
                    "content": _json_content({"type": "object"}),
                },
            )
        if path != "/gamma/balance":
            operation["responses"].setdefault(
                "402",
                {
                    "description": "The balance cannot cover the request (insufficient_balance)",
                    "content": _json_content(_ref("KubeTEEGammaError")),
                },
            )
        paths.setdefault(path, {})[method] = operation

    native_components = native.get("components", {})
    if not isinstance(native_components, Mapping):
        raise ValueError("native OpenAPI components are malformed")
    own_refs = {f"#/components/schemas/{name}" for name in _GAMMA_COMPONENTS}
    roots: list[str] = []
    _collect_refs(paths, roots)
    components = _referenced_components([{"$ref": ref} for ref in roots if ref not in own_refs], native_components)
    schemas = components.setdefault("schemas", {})
    if set(schemas) & set(_GAMMA_COMPONENTS):
        raise ValueError("native OpenAPI schema names clash with KubeTEE Gamma schemas")
    schemas.update(copy.deepcopy(_GAMMA_COMPONENTS))
    _add_body_parameters(
        paths["/v1/chat/completions"]["post"], schemas, customer_chat_parameters(), _CHAT_PARAMETER_SCHEMA
    )
    _add_body_parameters(
        paths["/v1/messages"]["post"], schemas, customer_messages_parameters(), _MESSAGES_PARAMETER_SCHEMA
    )
    _drop_refused_body_fields(paths, schemas, customer_refused_body_fields())
    components["securitySchemes"] = {"btauth": dict(BTAUTH_SCHEME)}
    info = native.get("info", {})
    return {
        "openapi": native.get("openapi", "3.1.0"),
        "info": {
            "title": "KubeTEE",
            "version": str(info.get("version", "1")) if isinstance(info, Mapping) else "1",
            "description": _INFO_DESCRIPTION,
        },
        "servers": [{"url": public_base_url}],
        "tags": copy.deepcopy(_TAGS),
        "security": copy.deepcopy(_SIGNED),
        "paths": paths,
        "components": components,
    }


def build_services_document(public_base_url: str, netuid: int, receiver_hotkey: str) -> dict[str, Any]:
    return {
        "version": 1,
        "name": "KubeTEE",
        "description": "Confidential AI inference in trusted execution environments: OpenAI- and"
        " Anthropic-compatible APIs for chat and embeddings, decision models, image and video generation, and"
        " an MCP gateway, paid with gamma.",
        "publishers": [{"netuid": netuid, "hotkey": receiver_hotkey}],
        "services": [
            {"type": "openapi", "endpoint": f"{public_base_url}{_OPENAPI_PATH}"},
            {"type": "mcp", "endpoint": f"{public_base_url}/mcp/"},
        ],
        "payments": [{"type": "gamma", "signature": "btauth/1", "balance": f"{public_base_url}{_BALANCE_PATH}"}],
        "keys": {action: {"operationId": operation_id} for action, operation_id in SERVICE_KEY_OPERATIONS.items()},
        "pricing": f"{public_base_url}{_PRICING_PATH}",
        "docs": "https://kubetee.ai",
    }


def _model_prices(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every distinct per-deployment price of a model group; the router bills the deployment that served."""
    prices: list[dict[str, Any]] = []
    for deployment in row.get("deployment_pricing") or ():
        price = dict(deployment.get("costs") or {})
        if deployment.get("tiered_pricing"):
            price["tiered_pricing"] = deployment["tiered_pricing"]
        if price and price not in prices:
            prices.append(price)
    if prices:
        return prices
    flat = {
        name: row[name]
        for name in ("input_cost_per_token", "output_cost_per_token", "input_cost_per_pixel")
        if row.get(name) is not None
    }
    return [flat] if flat else []


def _mcp_pricing(mcp_info: Mapping[str, Any]) -> dict[str, Any]:
    """Translate ``mcp_server_cost_info`` into the charge a tool call gets, free when nothing is configured."""
    cost: Mapping[str, Any] = mcp_info.get("mcp_server_cost_info") or {}
    pricing: dict[str, Any] = {}
    if cost.get("default_cost_per_query") is not None:
        pricing["usd_per_call"] = cost["default_cost_per_query"]
    if cost.get("tool_name_to_cost_per_query"):
        pricing["usd_per_call_by_tool"] = cost["tool_name_to_cost_per_query"]
    if cost.get("response_cost_field"):
        metered: dict[str, Any] = {
            "tool_result_field": cost["response_cost_field"],
            "usd_per_unit": cost.get("credit_rate_usd", 1),
        }
        if cost.get("fallback_credits_by_tool"):
            metered["units_when_not_reported"] = cost["fallback_credits_by_tool"]
        pricing["metered"] = metered
    if not pricing:
        pricing["free"] = True
    return pricing


def build_pricing_document(public_base_url: str, hubs: Mapping[str, Any]) -> dict[str, Any]:
    """The price list of every paid surface, from LiteLLM's public model, MCP, skill and agent hubs."""
    models = [
        {
            "model": row["model_group"],
            "mode": row.get("mode") or "chat",
            "max_input_tokens": row.get("max_input_tokens"),
            "max_output_tokens": row.get("max_output_tokens"),
            "usd_per_token": _model_prices(row),
        }
        for row in hubs["models"]
    ]
    mcp_servers = [
        {
            "server": server.get("alias") or server.get("server_name") or server["name"],
            "description": (server.get("mcp_info") or {}).get("description"),
            "pricing": _mcp_pricing(server.get("mcp_info") or {}),
        }
        for server in hubs["mcp_servers"]
    ]
    skills = [
        {"name": plugin["name"], "version": plugin.get("version"), "pricing": {"free": True}}
        for plugin in hubs["skills"].get("plugins", ())
    ]
    agents = [{"name": card.get("name"), "url": card.get("url")} for card in hubs["agents"]]
    return {
        "version": 1,
        "currency": "USD",
        "description": "Charged to the prepaid gamma credit of the hotkey that signs the request. Models are"
        " priced by the deployment that served the request, in the units its usd_per_token fields name: per"
        " token (cache_read_input_token_cost applies to cached prompt tokens), per image"
        " (output_cost_per_image) or per second of video (output_cost_per_video_per_second). MCP tools are"
        " priced per call or metered from the tool result.",
        "models": models,
        "mcp_servers": mcp_servers,
        "skills": skills,
        "agents": agents,
        "sources": {name: f"{public_base_url}{path}" for name, path in PUBLIC_HUBS.items()},
    }
