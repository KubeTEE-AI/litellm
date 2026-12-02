import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Context, Decimal, Inexact, InvalidOperation
from typing import Any, Protocol

import bittensor as bt
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

NativeKeyInfo = dict[str, Any]


@dataclass(frozen=True, slots=True)
class VerifiedIdentity:
    hotkey: str
    receiver: str


@dataclass(frozen=True, slots=True)
class GammaAccountScope:
    receiver: str
    netuid: int
    service_generation: int
    service_namespace: str
    team_id: str


VerifyIdentity = Callable[[Request, bytes], Awaitable[VerifiedIdentity]]
LookupAccount = Callable[[str], Awaitable[NativeKeyInfo | None]]
KeyForHotkey = Callable[[str], Awaitable[str]]
NativeCredentialHeaders = Callable[[], frozenset[str]]


class HotkeyIdentityVerifier(Protocol):
    @property
    def receiver_hotkey(self) -> str: ...

    async def verify(self, request: Request, raw_body: bytes | None = None) -> bt.http_auth.Caller: ...


def adapt_hotkey_identity_verifier(verifier: HotkeyIdentityVerifier) -> VerifyIdentity:
    """Call the raw-body verifier once, bypassing its legacy bounded __call__ without repeating nonce verification."""

    async def verify(request: Request, body: bytes) -> VerifiedIdentity:
        caller = await verifier.verify(request, raw_body=body)
        return VerifiedIdentity(hotkey=caller.hotkey_ss58, receiver=verifier.receiver_hotkey)

    return verify


_EXACT = Context(prec=4096, traps=[Inexact, InvalidOperation])
_GAMMA_PROOF_FIELDS = frozenset(
    {
        "service_namespace",
        "customer_hotkey",
        "receiver_hotkey",
        "netuid",
        "service_generation",
        "last_finalized_block",
        "budget_scope",
        "credit_units",
        "zero_credit_block",
    }
)
_BT_HEADER_PREFIX = b"x-bittensor-"
_BT_VERSION_HEADER = b"x-bittensor-version"
_BT_NONCE_HEADER = b"x-bittensor-nonce"
_BT_SIGNATURE_HEADER = b"x-bittensor-signature"
_BT_REQUIRED_HEADERS = frozenset(
    {
        _BT_VERSION_HEADER,
        b"x-bittensor-hotkey",
        _BT_NONCE_HEADER,
        _BT_SIGNATURE_HEADER,
        b"x-bittensor-receiver",
    }
)


def _wire_decimal(value: Any, field: str) -> Decimal:
    if type(value) not in (int, float, Decimal):
        raise ValueError(f"native {field} must be a finite JSON number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"native {field} is not a decimal") from error
    if not result.is_finite() or result < 0:
        raise ValueError(f"native {field} must be nonnegative and finite")
    return result


def _decimal_string(value: Decimal) -> str:
    if value.is_zero():
        return "0"
    formatted = format(value, "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


def _credit_units(value: Any, field: str) -> Decimal:
    if (
        not isinstance(value, str)
        or not value.isascii()
        or not value.isdigit()
        or (len(value) > 1 and value.startswith("0"))
    ):
        raise ValueError(f"Gamma {field} must be a canonical nonnegative decimal string")
    return Decimal(value)


def _validate_account_record(hotkey: str, key_info: NativeKeyInfo, account_scope: GammaAccountScope) -> None:
    if not isinstance(key_info, dict) or not isinstance(key_info.get("info"), dict):
        raise ValueError("native key-info response has no key record")
    info = key_info["info"]
    if info.get("key_alias") != hotkey or info.get("team_id") != account_scope.team_id:
        raise ValueError("native key is outside the configured Gamma account")
    if info.get("key_type") not in (None, "default"):
        raise ValueError("native Gamma key must not carry a route preset")
    blocked = info.get("blocked")
    if blocked is not None and type(blocked) is not bool:
        raise ValueError("native Gamma blocked state is malformed")
    status = info.get("status")
    if status == "deleted" or any(info.get(field) is not None for field in ("deleted_at", "deleted_by")):
        raise ValueError("deleted native Gamma keys cannot be used")
    if not ((status == "active" and blocked is not True) or (status == "revoked" and blocked is True)):
        raise ValueError("native Gamma key has an inconsistent lifecycle")
    if any(
        info.get(field) is not None
        for field in ("budget_id", "litellm_budget_table", "expires", "budget_duration", "budget_reset_at")
    ):
        raise ValueError("native Gamma key has an unsupported budget lifecycle")
    if info.get("budget_limits") not in (None, []):
        raise ValueError("native Gamma key has per-window budget limits")

    metadata = info.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("native Gamma ownership metadata is missing")
    if type(metadata.get("kubetee_operator_hold", False)) is not bool:
        raise ValueError("native Gamma operator hold must be a boolean")
    for source in (info, metadata):
        if any(
            source.get(field) is not None
            for field in (
                "temp_budget_increase",
                "temp_budget_expiry",
                "end_user_budget_id",
                "max_end_user_budget_id",
            )
        ):
            raise ValueError("native Gamma key has an unsupported budget override")
        if source.get("throttle_on_budget_exceeded") not in (None, False):
            raise ValueError("native Gamma key has unsupported budget throttling")
        if source.get("model_max_budget") not in (None, {}):
            raise ValueError("native Gamma key has an unsupported model budget")
        if source.get("budget_fallbacks") not in (None, {}, []):
            raise ValueError("native Gamma key has unsupported budget fallbacks")

    proof = metadata.get("gamma_v1_3")
    if not isinstance(proof, dict):
        raise ValueError("native key has no Gamma ownership proof")
    expected_text = {
        "service_namespace": account_scope.service_namespace,
        "customer_hotkey": hotkey,
        "receiver_hotkey": account_scope.receiver,
        "budget_scope": "lifetime_gamma_spent",
    }
    if any(proof.get(field) != expected for field, expected in expected_text.items()):
        raise ValueError("native Gamma ownership identity does not match trusted configuration")
    for field, expected in (("netuid", account_scope.netuid), ("service_generation", account_scope.service_generation)):
        if type(proof.get(field)) is not int or proof[field] != expected:
            raise ValueError("native Gamma service scope does not match trusted configuration")
    finalized_block = proof.get("last_finalized_block")
    if type(finalized_block) is not int or finalized_block < 0:
        raise ValueError("native Gamma finalized block is invalid")
    credit = _credit_units(proof.get("credit_units"), "credit_units")
    zero_credit_block = proof.get("zero_credit_block")
    if type(zero_credit_block) is not bool or zero_credit_block != (credit == 0):
        raise ValueError("native Gamma zero-credit marker is invalid")


def project_balance(hotkey: str, key_info: NativeKeyInfo) -> dict[str, str]:
    """Project native /key/info into the V1.3 balance representation."""
    if not isinstance(key_info, dict) or not isinstance(key_info.get("info"), dict):
        raise ValueError("native key-info response has no key record")
    info = key_info["info"]
    if info.get("key_alias") != hotkey:
        raise ValueError("native key alias does not match the authenticated hotkey")
    metadata = info.get("metadata")
    proof = metadata.get("gamma_v1_3") if isinstance(metadata, dict) else None
    if not isinstance(proof, dict) or proof.get("customer_hotkey") != hotkey:
        raise ValueError("native key has no matching Gamma ownership proof")
    if proof.get("budget_scope") != "lifetime_gamma_spent":
        raise ValueError("native key is not scoped to lifetime Gamma credit")
    if set(proof) != _GAMMA_PROOF_FIELDS:
        raise ValueError("native key must contain exactly the supported Gamma proof fields")

    credit = _credit_units(proof.get("credit_units"), "credit_units")
    cap = _wire_decimal(info.get("max_budget"), "max_budget")
    spend = _wire_decimal(info.get("spend"), "spend")
    try:
        cap_units = _EXACT.multiply(cap, Decimal(1_000_000_000))
        if cap_units != credit:
            raise ValueError("native credit and max_budget disagree")
        exact_remaining = _EXACT.subtract(cap, spend)
    except (Inexact, InvalidOperation) as error:
        raise ValueError("native balance requires unsupported exact arithmetic precision") from error
    remaining = max(Decimal(0), exact_remaining)
    return {
        "hotkey": hotkey,
        "credited_usd": _decimal_string(cap),
        "used_usd": _decimal_string(spend),
        "remaining_usd": _decimal_string(remaining),
    }


async def _failure(
    status_code: int,
    code: str,
    scope: Scope,
    send: Send,
    detail: str | None = None,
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
    error = {"code": code, **({} if detail is None else {"detail": detail})}
    await JSONResponse({"error": error}, status_code=status_code)(scope, _empty_receive, send)


async def _empty_receive() -> Message:
    return {"type": "http.disconnect"}


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return dict(pairs)


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _native_budget_error(body: bytes) -> bool | None:
    try:
        payload = json.loads(body, object_pairs_hook=_unique_json_object, parse_constant=_invalid_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("error"), dict):
        return False
    return payload["error"].get("type") == "budget_exceeded"


def _safe_response_start(message: Message) -> Message:
    forbidden = frozenset({b"x-gamma-remaining-usd", b"x-gamma-notice", b"notice"})
    headers = message.get("headers", [])
    if not any(name in forbidden for name, _ in headers):
        return message
    return {**message, "headers": [pair for pair in headers if pair[0] not in forbidden]}


async def _mapped_budget_failure(start: Message, send: Send) -> None:
    correlation_headers = frozenset({b"x-litellm-call-id", b"x-request-id", b"traceparent", b"b3"})
    preserved = [pair for pair in start.get("headers", []) if pair[0] in correlation_headers]
    response = JSONResponse({"error": {"code": "insufficient_balance"}}, status_code=402)
    body_type = (
        "websocket.http.response.body" if start["type"] == "websocket.http.response.start" else "http.response.body"
    )
    await send({"type": start["type"], "status": 402, "headers": [*preserved, *response.raw_headers]})
    await send({"type": body_type, "body": response.body})


def _native_response_send(scope: Scope, send: Send) -> Send:
    start: Message | None = None
    buffered: list[Message] = []
    completed = False

    async def native_send(message: Message) -> None:
        nonlocal start, completed
        if completed:
            return
        message_type = message["type"]
        if start is not None and message_type in ("http.response.body", "websocket.http.response.body"):
            buffered.append(message)
            if sum(len(item.get("body", b"")) for item in buffered) > 64 * 1024:
                completed = True
                await _failure(503, "gamma_auth_unavailable", scope, send)
                return
            if message.get("more_body", False):
                return
            body = b"".join(item.get("body", b"") for item in buffered)
            budget_error = _native_budget_error(body)
            completed = True
            if budget_error is None:
                await _failure(503, "gamma_auth_unavailable", scope, send)
            elif budget_error:
                await _mapped_budget_failure(start, send)
            else:
                await send(_safe_response_start(start))
                for item in buffered:
                    await send(item)
            return
        if message_type in ("http.response.start", "websocket.http.response.start"):
            if message.get("status") == 422:
                start = message
                buffered.clear()
                return
            await send(_safe_response_start(message))
            return
        await send(message)

    return native_send


class _AccountBlockedError(Exception):
    pass


class GammaHotkeyMiddleware:
    """Map verified bt auth to existing keys with funded admission on every signed non-balance route.

    Native model, route and role checks stay native, with only exact budget refusals and financial headers mapped publicly.
    """

    def __init__(
        self,
        app: ASGIApp,
        verify_identity: VerifyIdentity,
        lookup_account: LookupAccount,
        key_for_hotkey: KeyForHotkey,
        native_credential_headers: NativeCredentialHeaders,
        account_scope: GammaAccountScope,
        max_body_bytes: int | None = None,
    ) -> None:
        if max_body_bytes is not None and (type(max_body_bytes) is not int or max_body_bytes <= 0):
            raise ValueError("max_body_bytes must be None or a positive integer")
        self.app = app
        self.verify_identity = verify_identity
        self.lookup_account = lookup_account
        self.key_for_hotkey = key_for_hotkey
        self.native_credential_headers = native_credential_headers
        self.account_scope = account_scope
        self.max_body_bytes = max_body_bytes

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

    @staticmethod
    def _has_native_credentials(scope: Scope, credential_headers: frozenset[bytes]) -> bool:
        return any(name in credential_headers and bool(value) for name, value in scope.get("headers", []))

    async def _read_body(self, receive: Receive) -> tuple[bytes, Receive]:
        """Buffer exact bytes for signature verification and replay, using request-sized memory unless bounded."""
        messages: list[Message] = []
        body_size = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] == "http.disconnect":
                raise HTTPException(status_code=400, detail="client disconnected")
            if message["type"] != "http.request":
                raise HTTPException(status_code=400, detail="invalid request stream")
            body_size += len(message.get("body", b""))
            if self.max_body_bytes is not None and body_size > self.max_body_bytes:
                raise HTTPException(status_code=413, detail="signed request body exceeds the configured limit")
            if not message.get("more_body", False):
                break
        body = b"".join(message.get("body", b"") for message in messages)
        remaining = iter(messages)

        async def replay() -> Message:
            buffered = next(remaining, None)
            return await receive() if buffered is None else buffered

        return body, replay

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = scope.get("headers", [])
        if scope["type"] not in ("http", "websocket") or not any(
            name.startswith(_BT_HEADER_PREFIX) for name, _ in headers
        ):
            await self.app(scope, receive, send)
            return
        try:
            credential_headers = frozenset(
                name.lower().encode("ascii") for name in self.native_credential_headers()
            ) | {b"authorization"}
        except Exception:
            await _failure(503, "gamma_auth_unavailable", scope, send)
            return
        if self._has_native_credentials(scope, credential_headers):
            await self.app(scope, receive, send)
            return
        if not self._valid_bt_header_shape(headers):
            await _failure(401, "gamma_auth_failed", scope, send)
            return
        try:
            if scope["type"] == "websocket":
                body = b""
                replay = receive
                request = Request({**scope, "type": "http", "method": "GET"}, receive=_empty_receive)
            else:
                body, replay = await self._read_body(receive)
                request = Request(scope, receive=replay)
            identity = await self.verify_identity(request, body)
            if not isinstance(identity, VerifiedIdentity) or not identity.hotkey:
                raise HTTPException(status_code=401, detail="invalid sender identity")
            if identity.receiver != self.account_scope.receiver:
                raise HTTPException(
                    status_code=503, detail="authenticated receiver does not match trusted configuration"
                )
            hotkey = identity.hotkey
            del body
            if scope["type"] == "http" and scope["method"] == "GET" and scope["path"] == "/key/info":
                requested_hotkeys = request.query_params.getlist("hotkey")
                if len(requested_hotkeys) != 1 or not requested_hotkeys[0]:
                    raise HTTPException(status_code=400, detail="one hotkey query parameter is required")
                if requested_hotkeys[0] != hotkey:
                    raise HTTPException(status_code=403, detail="authenticated sender does not match the query")
                key_info = await self.lookup_account(hotkey)
                if key_info is not None:
                    _validate_account_record(hotkey, key_info, self.account_scope)
                balance = (
                    {
                        "hotkey": hotkey,
                        "credited_usd": "0",
                        "used_usd": "0",
                        "remaining_usd": "0",
                    }
                    if key_info is None
                    else project_balance(hotkey, key_info)
                )
                await JSONResponse(balance)(scope, _empty_receive, send)
                return
            key_info = await self.lookup_account(hotkey)
            if key_info is None:
                raise HTTPException(status_code=402, detail="no funded Gamma account for authenticated sender")
            _validate_account_record(hotkey, key_info, self.account_scope)
            balance = project_balance(hotkey, key_info)
            if Decimal(balance["remaining_usd"]) <= 0:
                raise HTTPException(status_code=402, detail="Gamma balance is exhausted")
            if (
                key_info["info"].get("blocked") is True
                or key_info["info"]["metadata"].get("kubetee_operator_hold") is True
            ):
                raise _AccountBlockedError
            secret = await self.key_for_hotkey(hotkey)
            if not isinstance(secret, str) or not secret:
                raise ValueError("native Gamma virtual key is unavailable")
            secret_bytes = secret.encode("ascii")
            expected_hash = key_info.get("key")
            derived_hash = hashlib.sha256(secret_bytes).hexdigest()
            if not isinstance(expected_hash, str) or not hmac.compare_digest(derived_hash, expected_hash):
                raise ValueError("derived key does not match the native key record")
        except _AccountBlockedError:
            await _failure(403, "account_blocked", scope, send)
            return
        except bt.http_auth.AuthError:
            await _failure(401, "gamma_auth_failed", scope, send)
            return
        except HTTPException as error:
            known_statuses = {400, 401, 402, 403, 413, 503}
            if error.status_code not in known_statuses:
                await _failure(503, "gamma_auth_unavailable", scope, send)
                return
            codes = {
                400: "invalid_request",
                401: "gamma_auth_failed",
                402: "insufficient_balance",
                403: "permission_denied",
                413: "payload_too_large",
                503: "gamma_auth_unavailable",
            }
            code = codes.get(error.status_code, "gamma_auth_unavailable")
            await _failure(error.status_code, code, scope, send, str(error.detail))
            return
        except Exception:
            await _failure(503, "gamma_auth_unavailable", scope, send)
            return

        native_headers = [
            pair
            for pair in headers
            if pair[0] != b"authorization"
            and pair[0] not in credential_headers
            and not pair[0].startswith(_BT_HEADER_PREFIX)
        ]
        native_headers.append((b"authorization", f"Bearer {secret}".encode("ascii")))
        await self.app({**scope, "headers": native_headers}, replay, _native_response_send(scope, send))
