from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
from collections.abc import Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import wraps
from types import SimpleNamespace
from typing import Any

from fastapi import HTTPException, Request, Response, status
from fastapi.dependencies.utils import get_dependant, get_parameterless_sub_dependant
from fastapi.routing import APIRoute, request_response

from litellm.proxy import proxy_server
from litellm.proxy.auth import user_api_key_auth as _user_api_key_auth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.management_endpoints import key_management_endpoints as _native
from litellm.proxy.spend_tracking import spend_management_endpoints as _spend_management

METADATA_SHA256_HEADER = "x-kubetee-gamma-metadata-sha256"
VERIFIED_METADATA_SHA256_HEADER = "x-kubetee-gamma-metadata-sha256-verified"
GUARD_STATUS_PATH = "/gamma/credit-guard/status"
GUARD_VERSION = 1
# The one LiteLLM team that holds every Gamma key. Gamma contract enforcement
# is scoped to it, so keys outside the team keep LiteLLM's default behaviour
# and the proxy-wide ``fail_closed_budget_enforcement`` flag stays unset.
GAMMA_TEAM_ENV = "KUBETEE_GAMMA_TEAM_ID"
LOCK_TTL_SECONDS = 60
UNITS_PER_CREDIT = Decimal(1_000_000_000)
_ALLOWED_UPDATE_FIELDS = frozenset({"key", "key_alias", "max_budget", "metadata", "blocked"})
# ``key_type`` is admitted only for an explicit JSON null; non-null values are
# rejected below so native ``llm_api`` handling cannot replace literal routes.
_ALLOWED_CREATE_FIELDS = _ALLOWED_UPDATE_FIELDS | {"models", "allowed_routes", "key_type", "team_id"}
_GAMMA_LITERAL_ROUTES = ("/v1/chat/completions", "/v1/models")
_GAMMA_BUDGET_SCOPE = "lifetime_gamma_spent"
_UNSCOPED_REQUEST_FIELDS = frozenset(
    {
        "extra_body",
        "fastest_response",
        "target_model_names",
        "fallbacks",
        "context_window_fallback_dict",
        "additional_drop_params",
        "drop_params",
    }
)
_MUTABLE_GAMMA_FIELDS = frozenset({"credit_units", "last_finalized_block", "zero_credit_block"})
_TEXT_IDENTITY_FIELDS = ("service_namespace", "customer_hotkey", "receiver_hotkey")
_INTEGER_FIELDS = ("netuid", "service_generation", "last_finalized_block")
_GAMMA_FIELDS = frozenset(
    {*_TEXT_IDENTITY_FIELDS, *_INTEGER_FIELDS, "budget_scope", "credit_units", "zero_credit_block"}
)


@dataclass(frozen=True, slots=True)
class _UpdateOperation:
    expected_hash: str
    data: Any
    exact_cap: Decimal


@dataclass(frozen=True, slots=True)
class _CreateOperation:
    data: Any
    exact_cap: Decimal
    models: tuple[Any, ...]
    allowed_routes: tuple[Any, ...]


_active_update: ContextVar[_UpdateOperation | None] = ContextVar("gamma_credit_update", default=None)
_active_create: ContextVar[_CreateOperation | None] = ContextVar("gamma_credit_create", default=None)
_in_flight: set[str] = set()
_original_row_update = _native._update_key_row
_original_generate_helper = _native.generate_key_helper_fn
# There is deliberately no estimate-based reservation wrapper here; the
# existing LiteLLM budget and actual-cost path remains in charge.
_original_reserve_after_common_checks = _user_api_key_auth._reserve_budget_after_common_checks
_reserve_after_common_checks_signature = inspect.signature(_original_reserve_after_common_checks)
_original_run_centralized_common_checks = _user_api_key_auth.run_centralized_common_checks
_run_centralized_common_checks_signature = inspect.signature(_original_run_centralized_common_checks)
_original_single_key_update = _native._process_single_key_update
_original_key_regeneration = _native._execute_virtual_key_regeneration
_original_persist_deleted = _native.persist_deleted_verification_tokens
_original_reset_spend_value = _native._validate_reset_spend_value
_original_global_spend_reset = _spend_management.global_spend_reset
# A direct UserAPIKeyAuth custom-auth response returns before this native
# check. Reuse its actual-spend accounting on the supported custom-auth path.
_native_budget_check = _user_api_key_auth.virtual_key_max_budget_check
_single_key_update_signature = inspect.signature(_original_single_key_update)
_persist_deleted_signature = inspect.signature(_original_persist_deleted)
_reset_spend_value_signature = inspect.signature(_original_reset_spend_value)
checked_row_update = _original_row_update
checked_generate_helper = _original_generate_helper


def metadata_sha256(metadata: dict[str, Any]) -> str:
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": message})


def _conflict(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"error": message})


def _forbidden(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"error": message})


def _lock_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"error": "Gamma credit lock unavailable; retry the request"},
        headers={"Retry-After": "1"},
    )


def _configured_team() -> str | None:
    team_id = os.environ.get(GAMMA_TEAM_ENV, "").strip()
    return team_id or None


def _required_team() -> str:
    team_id = _configured_team()
    if team_id is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": f"{GAMMA_TEAM_ENV} is not configured; Gamma keys cannot be created or funded"},
        )
    return team_id


async def _validate_create_team(data: Any) -> None:
    team_id = _required_team()
    if data.team_id != team_id:
        raise _bad_request("A Gamma key must be created in the configured Gamma team")
    try:
        # An admin caller may otherwise name a team that does not exist.
        team = await _native.get_team_object(
            team_id=team_id,
            prisma_client=proxy_server.prisma_client,
            user_api_key_cache=proxy_server.user_api_key_cache,
            check_db_only=True,
        )
    except Exception as error:
        raise _bad_request("The configured Gamma team does not exist") from error
    if team is None or team.team_id != team_id:
        raise _bad_request("The configured Gamma team does not exist")


def _expected_hash(request: Request) -> str:
    value = request.headers.get(METADATA_SHA256_HEADER)
    if value is None:
        raise _bad_request(f"{METADATA_SHA256_HEADER} is required for Gamma credit mutations")
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise _bad_request(f"{METADATA_SHA256_HEADER} must be a lowercase SHA256 hex digest")
    return value


def _current_hash(metadata: dict[str, Any]) -> str:
    try:
        return metadata_sha256(metadata)
    except (TypeError, ValueError) as error:
        raise _bad_request("Gamma metadata is not canonical monetary JSON") from error


def _gamma_state(metadata: object) -> dict[str, Any] | None:
    if not isinstance(metadata, dict) or "gamma_v1_3" not in metadata:
        return None
    state = metadata["gamma_v1_3"]
    if not isinstance(state, dict):
        raise _bad_request("metadata.gamma_v1_3 must be a JSON object")
    return state


def _required_gamma_state(metadata: dict[str, Any]) -> dict[str, Any]:
    state = _gamma_state(metadata)
    if state is None:
        raise _bad_request("metadata.gamma_v1_3 is required")
    if set(state) != _GAMMA_FIELDS:
        raise _bad_request(f"metadata.gamma_v1_3 must carry exactly {', '.join(sorted(_GAMMA_FIELDS))}")
    for field in _TEXT_IDENTITY_FIELDS:
        if not isinstance(state[field], str) or not state[field]:
            raise _bad_request(f"metadata.gamma_v1_3.{field} must be a non-empty string")
    for field in _INTEGER_FIELDS:
        if type(state[field]) is not int or state[field] < 0:
            raise _bad_request(f"metadata.gamma_v1_3.{field} must be a nonnegative integer")
    if state["budget_scope"] != _GAMMA_BUDGET_SCOPE:
        raise _bad_request(f"metadata.gamma_v1_3.budget_scope must be {_GAMMA_BUDGET_SCOPE}")
    if state["zero_credit_block"] is not (_units(state) == 0):
        raise _bad_request("metadata.gamma_v1_3.zero_credit_block must state whether credit_units is zero")
    return state


def _units(state: dict[str, Any]) -> int:
    value = state.get("credit_units")
    if not isinstance(value, str) or not value.isascii() or not value.isdigit() or str(int(value)) != value:
        raise _bad_request("metadata.gamma_v1_3.credit_units must be a canonical nonnegative decimal string")
    return int(value)


def _without_credit_version(metadata: dict[str, Any]) -> dict[str, Any]:
    state = _required_gamma_state(metadata)
    return {
        key: value
        for key, value in {
            **metadata,
            "gamma_v1_3": {key: value for key, value in state.items() if key not in _MUTABLE_GAMMA_FIELDS},
        }.items()
        # The operator hold has its own rule and is set or cleared by the
        # operator through the same conditional write, not by the credit proof.
        if key != "kubetee_operator_hold"
    }


def _validate_credit_cap(metadata: dict[str, Any], exact_cap: Decimal) -> int:
    state = _required_gamma_state(metadata)
    units = _units(state)
    try:
        representable = exact_cap.is_finite() and Decimal(units) == exact_cap * UNITS_PER_CREDIT
    except InvalidOperation as error:
        raise _bad_request("max_budget is not representable exactly") from error
    if not representable:
        raise _bad_request("max_budget and metadata.gamma_v1_3.credit_units must represent the same exact credit cap")
    return units


def _validate_operator_state(metadata: dict[str, Any], blocked: object, units: int) -> None:
    hold = metadata.get("kubetee_operator_hold", False)
    if type(hold) is not bool:
        raise _bad_request("metadata.kubetee_operator_hold must be a boolean")
    if blocked is not None and type(blocked) is not bool:
        raise _bad_request("blocked must be a boolean")
    if hold and blocked is not True:
        raise HTTPException(status_code=423, detail={"error": "An operator hold requires blocked=true"})
    if units == 0 and blocked is not True:
        raise _bad_request("A zero-credit Gamma key requires blocked=true")


def _validate_model_scope(models: object) -> tuple[str, ...]:
    if not isinstance(models, list) or not models:
        raise _bad_request("Gamma keys require a nonempty exact model allow-set")
    if any(not isinstance(model, str) or not model or "*" in model for model in models):
        raise _bad_request("Gamma model scope must contain only nonempty literal model names")
    if any(model in {"all-proxy-models", "all-team-models"} for model in models):
        raise _bad_request("Gamma model scope cannot use proxy-wide model aliases")
    if len(set(models)) != len(models):
        raise _bad_request("Gamma model scope cannot contain duplicate entries")
    return tuple(models)


def _validate_route_scope(routes: object) -> tuple[str, ...]:
    if not isinstance(routes, list):
        raise _bad_request("Gamma route scope must be an explicit list")
    scope = tuple(routes)
    if len(scope) != 2 or set(scope) != set(_GAMMA_LITERAL_ROUTES):
        raise _bad_request("Gamma route scope must be exactly /v1/chat/completions + /v1/models")
    return scope


def _validate_existing_scope(row: Any) -> None:
    if row.team_id != _required_team():
        raise _bad_request("A Gamma key outside the configured Gamma team cannot be funded")
    _validate_model_scope(row.models)
    _validate_route_scope(row.allowed_routes)
    if row.key_type not in (None, "default"):
        raise _bad_request("Gamma keys must not carry a route-broadening key_type")
    if row.object_permission_id is not None or row.object_permission is not None or row.permissions:
        raise _bad_request("Gamma keys cannot preserve permission drift")
    for field in ("budget_id", "budget_duration", "budget_reset_at", "expires"):
        if getattr(row, field, None) is not None:
            raise _bad_request(f"Gamma credit mutations cannot preserve time or linked-budget field {field}")
    for field in ("budget_limits", "model_max_budget", "budget_fallbacks"):
        if getattr(row, field, None):
            raise _bad_request(f"Gamma credit mutations cannot preserve budget-tier field {field}")
    metadata = row.metadata
    if metadata.get("throttle_on_budget_exceeded") is True or metadata.get("end_user_budget_id"):
        raise _bad_request("Gamma credit mutations cannot preserve throttling or end-user budget links")
    if getattr(row, "deleted_at", None) is not None:
        raise _conflict("Archived Gamma rows require administrative ledger recovery")


def _validate_requested_fields(data: Any, *, creating: bool = False) -> None:
    fields = set(data.model_fields_set)
    allowed_fields = _ALLOWED_CREATE_FIELDS if creating else _ALLOWED_UPDATE_FIELDS
    if not fields <= allowed_fields:
        description = "key, key_alias, max_budget, metadata and blocked"
        if creating:
            description += " plus exact models, allowed_routes and key_type"
        raise _bad_request(f"Gamma credit mutations permit only {description}")
    if not {"max_budget", "metadata"} <= fields:
        raise _bad_request("Gamma credit mutations require max_budget and the complete metadata object")
    if data.metadata is None or data.max_budget is None:
        raise _bad_request("Gamma credit mutations require non-null max_budget and metadata")
    _current_hash(data.metadata)


def _validate_update(current: Any, data: Any, exact_cap: Decimal) -> None:
    _validate_requested_fields(data)
    current_state = _required_gamma_state(current.metadata)
    desired_state = _required_gamma_state(data.metadata)
    if _without_credit_version(current.metadata) != _without_credit_version(data.metadata):
        raise _bad_request("Gamma owner identity and non-credit metadata are immutable")
    owner = current_state["customer_hotkey"]
    if current.key_alias != owner or ("key_alias" in data.model_fields_set and data.key_alias != owner):
        raise _bad_request("A Gamma key alias must be its customer hotkey")

    if (
        desired_state["last_finalized_block"] == current_state["last_finalized_block"]
        and desired_state["credit_units"] != current_state["credit_units"]
    ):
        raise _conflict("credit_units cannot change within the same finalized_block")
    if desired_state["last_finalized_block"] < current_state["last_finalized_block"]:
        raise _bad_request("Gamma finalized block cannot move backwards")
    current_units = _units(current_state)
    desired_units = _validate_credit_cap(data.metadata, exact_cap)
    if desired_units < current_units:
        raise _bad_request("Gamma credit cannot decrease within a generation")
    blocked = data.blocked if "blocked" in data.model_fields_set else current.blocked
    _validate_operator_state(data.metadata, blocked, desired_units)
    _validate_existing_scope(current)


def _validate_create(data: Any, exact_cap: Decimal) -> None:
    _validate_requested_fields(data, creating=True)
    _validate_model_scope(data.models)
    _validate_route_scope(data.allowed_routes)
    if "key_type" in data.model_fields_set and data.key_type is not None:
        raise _bad_request("Gamma creation requires key_type to be unset or null")
    if not isinstance(data.key, str) or not data.key:
        raise _bad_request("Gamma creation requires an explicit key")
    units = _validate_credit_cap(data.metadata, exact_cap)
    if data.key_alias != data.metadata["gamma_v1_3"]["customer_hotkey"]:
        raise _bad_request("A Gamma key alias must be its customer hotkey")
    _validate_operator_state(data.metadata, data.blocked, units)


async def _raw_body(request: Request, *, creating: bool = False) -> dict[str, Any]:
    try:
        body = json.loads(
            (await request.body()).decode("utf-8"),
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=Decimal,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, InvalidOperation) as error:
        raise _bad_request("Gamma credit mutation body is not canonical monetary JSON") from error
    if not isinstance(body, dict):
        raise _bad_request("Gamma credit mutation body must be a JSON object")
    allowed_fields = _ALLOWED_CREATE_FIELDS if creating else _ALLOWED_UPDATE_FIELDS
    if not set(body) <= allowed_fields:
        raise _bad_request("Gamma credit mutation body contains fields outside the exact credit contract")
    return body


def _exact_cap(body: dict[str, Any], data: Any) -> Decimal:
    raw_cap = body.get("max_budget")
    if type(raw_cap) is bool or not isinstance(raw_cap, (Decimal, str, int, float)):
        raise _bad_request("max_budget must be an exact JSON number")
    try:
        exact_cap = raw_cap if isinstance(raw_cap, Decimal) else Decimal(str(raw_cap))
        parsed_cap = Decimal(str(data.max_budget))
    except InvalidOperation as error:
        raise _bad_request("max_budget must be an exact finite JSON number") from error
    if not exact_cap.is_finite() or parsed_cap != exact_cap:
        raise _bad_request("max_budget lost precision during JSON parsing; supply an exact integral number of credit units")
    return exact_cap


def _lock_id(token: str) -> str:
    return f"kubetee-gamma-credit:{token}"


def _lock_manager() -> Any:
    logging = proxy_server.proxy_logging_obj
    if logging is None:
        return None
    writer = getattr(logging, "db_spend_update_writer", None)
    return getattr(writer, "pod_lock_manager", None)


async def _acquire(token: str) -> tuple[Any, str]:
    manager = _lock_manager()
    if manager is None:
        raise _lock_unavailable()
    lock_id = _lock_id(token)
    # The shared lock stores the pod id, so it cannot separate two requests in
    # one process once its lease expires; this set does.
    if lock_id in _in_flight:
        raise _lock_unavailable()
    _in_flight.add(lock_id)
    try:
        acquired = await manager.acquire_lock(cronjob_id=lock_id, ttl=LOCK_TTL_SECONDS, allow_reentrant=False)
    except BaseException:
        _in_flight.discard(lock_id)
        raise
    if not acquired:
        _in_flight.discard(lock_id)
        raise _lock_unavailable()
    return manager, lock_id


async def _release(manager: Any, lock_id: str) -> None:
    try:
        await manager.release_lock(lock_id)
    finally:
        _in_flight.discard(lock_id)


async def _existing_for_create(key: str) -> Any | None:
    try:
        return await _native._get_and_validate_existing_key(token=key, prisma_client=proxy_server.prisma_client)
    except _native.ProxyException as error:
        if str(error.code) != "404":
            raise
    return await _native._find_deleted_key_info(
        prisma_client=proxy_server.prisma_client,
        hashed_key=_native.hash_token_if_needed(key),
    )


async def _guarded_update(native_update: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    request = kwargs.get("request", args[0] if args else None)
    data = kwargs.get("data", args[1] if len(args) > 1 else None)
    if not isinstance(request, Request):
        raise TypeError("Gamma credit update requires the original Starlette Request")
    native_kwargs = {key: value for key, value in kwargs.items() if key != "response"}
    existing = await _native._get_and_validate_existing_key(
        token=data.key, prisma_client=proxy_server.prisma_client, key_alias=data.key_alias
    )
    if _gamma_state(existing.metadata) is None and _gamma_state(data.metadata) is None:
        team = _configured_team()
        if team is not None and (
            existing.team_id == team
            or ("team_id" in data.model_fields_set and data.team_id == team)
        ):
            raise _forbidden("A key enters or changes in the Gamma team only through the guarded credit contract")
        return await native_update(*args, **native_kwargs)
    expected = _expected_hash(request)
    exact_cap = _exact_cap(await _raw_body(request), data)
    token = existing.token
    if not isinstance(token, str):
        raise _conflict("Gamma key has no stable token; re-read the key")
    manager, lock_id = await _acquire(token)
    try:
        current = await _native._get_and_validate_existing_key(
            token=data.key, prisma_client=proxy_server.prisma_client, key_alias=data.key_alias
        )
        if not hmac.compare_digest(_current_hash(current.metadata), expected):
            raise _conflict("Gamma metadata changed; re-read the key and retry the credit mutation")
        _validate_update(current, data, exact_cap)
        operation = _UpdateOperation(expected_hash=expected, data=data, exact_cap=exact_cap)
        activation = _active_update.set(operation)
        try:
            result = await native_update(*args, **native_kwargs)
        finally:
            _active_update.reset(activation)
        response = kwargs.get("response")
        if isinstance(response, Response):
            response.headers[VERIFIED_METADATA_SHA256_HEADER] = expected
        return result
    finally:
        await _release(manager, lock_id)


async def _checked_update_key_row(*, prisma_client: Any, key: str, update_values: Any) -> Any:
    operation = _active_update.get()
    if operation is None:
        return await _original_row_update(prisma_client=prisma_client, key=key, update_values=update_values)
    current = await _native._get_and_validate_existing_key(token=key, prisma_client=prisma_client)
    if not hmac.compare_digest(_current_hash(current.metadata), operation.expected_hash):
        raise _conflict("Gamma metadata changed during validation; re-read the key and retry")
    _validate_update(current, operation.data, operation.exact_cap)
    allowed_columns = _ALLOWED_UPDATE_FIELDS - {"key"}
    if not set(update_values) <= allowed_columns:
        raise _bad_request("Native preparation produced fields outside the Gamma credit mutation")
    if update_values.get("metadata") != operation.data.metadata:
        raise _bad_request("Native preparation did not preserve the complete compared metadata payload")
    if Decimal(str(update_values.get("max_budget"))) != operation.exact_cap:
        raise _bad_request("Native preparation rounded the exact Gamma credit cap")
    if all(getattr(current, field, None) == value for field, value in update_values.items()):
        return {
            "token": current.token or _native.hash_token_if_needed(operation.data.key),
            "data": current.model_dump(),
        }
    return await _original_row_update(prisma_client=prisma_client, key=key, update_values=update_values)


async def _guarded_create(native_create: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    request = kwargs.get("request")
    data = kwargs.get("data", args[0] if args else None)
    if _gamma_state(data.metadata) is None:
        stripped = {key: value for key, value in kwargs.items() if key not in {"request", "response"}}
        return await native_create(*args, **stripped)
    if not isinstance(request, Request):
        raise TypeError("Gamma credit creation requires the original Starlette Request")
    expected = _expected_hash(request)
    if not hmac.compare_digest(expected, metadata_sha256({})):
        raise _conflict("Gamma creation requires the empty-object metadata hash")
    _validate_requested_fields(data, creating=True)
    exact_cap = _exact_cap(await _raw_body(request, creating=True), data)
    _validate_create(data, exact_cap)
    await _validate_create_team(data)
    token = _native.hash_token_if_needed(data.key)
    manager, lock_id = await _acquire(token)
    try:
        if await _existing_for_create(data.key) is not None:
            raise _conflict("Gamma key already exists; re-read it and use conditional update")
        operation = _CreateOperation(
            data=data,
            exact_cap=exact_cap,
            models=tuple(data.models or ()),
            allowed_routes=tuple(data.allowed_routes or ()),
        )
        activation = _active_create.set(operation)
        try:
            stripped = {key: value for key, value in kwargs.items() if key not in {"request", "response"}}
            result = await native_create(*args, **stripped)
        finally:
            _active_create.reset(activation)
        response = kwargs.get("response")
        if isinstance(response, Response):
            response.headers[VERIFIED_METADATA_SHA256_HEADER] = metadata_sha256({})
        return result
    finally:
        await _release(manager, lock_id)


async def _checked_generate_key_helper(*args: Any, **kwargs: Any) -> Any:
    operation = _active_create.get()
    if operation is None:
        if _is_gamma_token(SimpleNamespace(team_id=kwargs.get("team_id"), metadata=kwargs.get("metadata"))):
            raise _forbidden("A key enters the Gamma team only through the guarded Gamma creation")
        return await _original_generate_helper(*args, **kwargs)
    if await _existing_for_create(operation.data.key) is not None:
        raise _conflict("Gamma key appeared during creation; re-read it and use conditional update")
    for field in ("duration", "key_budget_duration", "budget_duration", "budget_id", "expires", "soft_budget"):
        if kwargs.get(field) is not None:
            raise _bad_request(f"Native creation produced forbidden Gamma time/budget field {field}")
    for field in ("budget_limits", "model_max_budget", "budget_fallbacks"):
        if kwargs.get(field):
            raise _bad_request(f"Native creation produced forbidden Gamma budget-tier field {field}")
    if tuple(kwargs.get("models") or ()) != operation.models:
        raise _bad_request("Native creation would broaden the requested Gamma model scope")
    if kwargs.get("key_type") not in (None, "default"):
        raise _bad_request("Native creation produced a route-broadening Gamma key_type")
    if kwargs.get("team_id") != _required_team() or kwargs.get("user_id") is not None:
        raise _bad_request("Native creation would place the Gamma key outside the Gamma team or under a user")
    if tuple(kwargs.get("allowed_routes") or ()) != operation.allowed_routes:
        raise _bad_request("Native creation would broaden the requested Gamma route scope")
    if kwargs.get("metadata") != operation.data.metadata:
        raise _bad_request("Native creation did not preserve the complete compared metadata payload")
    if Decimal(str(kwargs.get("key_max_budget"))) != operation.exact_cap:
        raise _bad_request("Native creation rounded the exact Gamma credit cap")
    return await _original_generate_helper(*args, **kwargs)


def _is_gamma_token(token: Any) -> bool:
    team_id = _configured_team()
    if team_id is not None and getattr(token, "team_id", None) == team_id:
        return True
    # A key carrying a Gamma proof stays strict even if it left the team.
    metadata = getattr(token, "metadata", None)
    return isinstance(metadata, dict) and "gamma_v1_3" in metadata


def _refuse_gamma_rows(rows: Any, action: str) -> None:
    """Credit and spend of a Gamma key change only through the conditional update."""
    if any(_is_gamma_token(row) for row in rows):
        raise _forbidden(f"A Gamma key cannot be {action}; use the conditional /key/update")


async def _checked_single_key_update(*args: Any, **kwargs: Any) -> Any:
    bound = _single_key_update_signature.bind(*args, **kwargs)
    data = bound.arguments["update_key_request"]
    row = bound.arguments.get("existing_key_row")
    if row is None:
        row = await _native._get_and_validate_existing_key(
            token=data.key, prisma_client=bound.arguments["prisma_client"]
        )
        bound.arguments["existing_key_row"] = row
    _refuse_gamma_rows((row,), "changed in bulk")
    team_id = _configured_team()
    if team_id is not None and getattr(data, "team_id", None) == team_id:
        raise _forbidden("A key enters the Gamma team only through the guarded Gamma creation")
    return await _original_single_key_update(*bound.args, **bound.kwargs)


async def _checked_key_regeneration(**kwargs: Any) -> Any:
    _refuse_gamma_rows((kwargs.get("key_in_db"),), "regenerated")
    return await _original_key_regeneration(**kwargs)


async def _checked_persist_deleted(*args: Any, **kwargs: Any) -> Any:
    bound = _persist_deleted_signature.bind(*args, **kwargs)
    _refuse_gamma_rows(bound.arguments["keys"], "deleted")
    return await _original_persist_deleted(*args, **kwargs)


def _checked_reset_spend_value(*args: Any, **kwargs: Any) -> Any:
    bound = _reset_spend_value_signature.bind(*args, **kwargs)
    _refuse_gamma_rows((bound.arguments["key_in_db"],), "given its spend back")
    return _original_reset_spend_value(*args, **kwargs)


async def _checked_global_spend_reset() -> Any:
    if _configured_team() is not None:
        raise _forbidden("Spend cannot be reset for every key while a Gamma team is configured")
    return await _original_global_spend_reset()


def _validate_runtime_key_contract(token: Any) -> None:
    """Refuse a Gamma key that native writes moved outside the prepaid contract.

    A key can still be altered by an unguarded management route. Checking only
    the row during a top-up would leave that altered key spending under its new
    rules, so every request repeats the check against the authenticated token.
    """

    if getattr(token, "team_id", None) != _required_team():
        raise _bad_request("A Gamma key cannot spend outside the configured Gamma team")
    for field in ("budget_id", "budget_duration", "budget_reset_at", "expires"):
        if getattr(token, field, None) is not None:
            raise _bad_request(f"A Gamma key cannot spend with a time or linked-budget field set: {field}")
    for field in ("budget_limits", "model_max_budget", "budget_fallbacks", "aliases", "config", "permissions"):
        if getattr(token, field, None):
            raise _bad_request(f"A Gamma key cannot spend with {field} set")
    if getattr(token, "object_permission_id", None) is not None or getattr(token, "object_permission", None) is not None:
        raise _bad_request("A Gamma key cannot spend with attached object permissions")
    if getattr(token, "key_type", None) not in (None, "default"):
        raise _bad_request("A Gamma key cannot spend with a route-broadening key_type")
    if getattr(token, "user_id", None) is not None:
        raise _bad_request("A Gamma key cannot spend under a user")
    _validate_model_scope(getattr(token, "models", None))
    _validate_route_scope(getattr(token, "allowed_routes", None))
    metadata = getattr(token, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
    try:
        exact_cap = Decimal(str(getattr(token, "max_budget", None)))
    except InvalidOperation as error:
        raise _bad_request("A Gamma key requires an exact finite max_budget matching its credit proof") from error
    _validate_credit_cap(metadata, exact_cap)
    if metadata.get("temp_budget_increase") is not None:
        raise _bad_request("A Gamma key cannot spend with a temporary budget increase")
    if metadata.get("throttle_on_budget_exceeded") is True or metadata.get("end_user_budget_id"):
        raise _bad_request("A Gamma key cannot spend with throttling or an end-user budget link")
    hold = metadata.get("kubetee_operator_hold", False)
    if type(hold) is not bool:
        raise _bad_request("metadata.kubetee_operator_hold must be a boolean")
    if hold:
        raise HTTPException(
            status_code=423,
            detail={"error": "This Gamma key is held by the operator and cannot be used"},
        )


def _validate_request_shape(arguments: dict[str, Any]) -> None:
    """Keep Gamma inference within one explicitly selected model.

    This is a request-scope check, not a price estimate. Requests that list
    several upstreams or carry provider-side rerouting overrides can spend
    outside the key's exact service scope and are not forwarded by Gamma.
    """
    route = arguments.get("route")
    if not RouteChecks.is_llm_api_route(route=route) or RouteChecks.is_unbilled_route(route):
        return
    body = arguments.get("request_body")
    if body is None:
        body = arguments.get("request_data")
    if not isinstance(body, dict):
        raise _bad_request("A Gamma request must carry a JSON object body")
    refused = sorted(_UNSCOPED_REQUEST_FIELDS.intersection(body))
    if refused:
        raise _bad_request(f"A Gamma request cannot carry {refused[0]}")
    model = body.get("model")
    if not isinstance(model, str) or not model or "," in model:
        raise _bad_request("A Gamma request must name exactly one model")


async def _checked_run_centralized_common_checks(*args: Any, **kwargs: Any) -> Any:
    """Do not let native custom-auth skipping bypass Gamma admission."""

    bound = _run_centralized_common_checks_signature.bind(*args, **kwargs)
    token = bound.arguments["user_api_key_auth_obj"]
    if _is_gamma_token(token) and _custom_auth_enabled(
        force_virtual_key_checks=bound.arguments.get("force_virtual_key_checks", False)
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Gamma credit cannot be enforced while custom auth skips common checks"},
        )
    # Native custom auth returns a direct UserAPIKeyAuth before the ordinary
    # scalar max_budget check. Sub-calls already recheck it natively.
    if (
        _is_gamma_token(token)
        and getattr(token, "authenticated_by_custom_auth", False)
        and not bound.arguments.get("sub_call", False)
    ):
        _validate_runtime_key_contract(token)
        _validate_request_shape(bound.arguments)
        if RouteChecks.is_llm_api_route(route=bound.arguments.get("route", "")):
            await _native_budget_check(
                valid_token=token,
                proxy_logging_obj=proxy_server.proxy_logging_obj,
            )
    return await _original_run_centralized_common_checks(*args, **kwargs)


async def _checked_reserve_after_common_checks(*args: Any, **kwargs: Any) -> Any:
    """Keep the native budget/cost path and add only Gamma contract checks.

    LiteLLM enforces the key's lifetime ``max_budget`` from actual spend and
    rejects when spend reaches it. Gamma deliberately skips its independent
    estimate-based reservation; actual usage is still settled by LiteLLM.
    Request and key-contract checks do not depend on reservation being enabled.
    """

    bound = _reserve_after_common_checks_signature.bind(*args, **kwargs)
    token = bound.arguments["user_api_key_auth_obj"]
    if not _is_gamma_token(token):
        return await _original_reserve_after_common_checks(*args, **kwargs)
    _validate_runtime_key_contract(token)
    _validate_request_shape(bound.arguments)
    bound.arguments["skip_budget_checks"] = True
    return await _original_reserve_after_common_checks(*bound.args, **bound.kwargs)


def _replace_update_endpoint(endpoint: Any) -> Any:
    @wraps(endpoint)
    async def guarded(*args: Any, **kwargs: Any) -> Any:
        return await _guarded_update(endpoint, args, kwargs)

    original_signature = inspect.signature(endpoint)
    response_parameter = inspect.Parameter("response", kind=inspect.Parameter.KEYWORD_ONLY, annotation=Response)
    guarded.__signature__ = original_signature.replace(
        parameters=[*original_signature.parameters.values(), response_parameter]
    )
    return guarded


def _replace_create_endpoint(endpoint: Any) -> Any:
    @wraps(endpoint)
    async def guarded(*args: Any, **kwargs: Any) -> Any:
        return await _guarded_create(endpoint, args, kwargs)

    original_signature = inspect.signature(endpoint)
    request_parameter = inspect.Parameter("request", kind=inspect.Parameter.KEYWORD_ONLY, annotation=Request)
    response_parameter = inspect.Parameter("response", kind=inspect.Parameter.KEYWORD_ONLY, annotation=Response)
    guarded.__signature__ = original_signature.replace(
        parameters=[*original_signature.parameters.values(), request_parameter, response_parameter]
    )
    return guarded


def _rebuild_key_route_dependant(route: Any) -> None:
    route.dependant = get_dependant(path=route.path_format, call=route.endpoint, scope="function")
    for depends in route.dependencies[::-1]:
        route.dependant.dependencies.insert(
            0,
            get_parameterless_sub_dependant(depends=depends, path=route.path_format),
        )
    route.app = request_response(route.get_route_handler())


def _patch_key_route(route: Any) -> None:
    path = getattr(route, "path", None)
    if not isinstance(path, str):
        return
    endpoint = {
        "/global/spend/reset": _checked_global_spend_reset,
        "/key/update": _native.update_key_fn,
        "/key/generate": _native.generate_key_fn,
        GUARD_STATUS_PATH: _status,
    }.get(path)
    if endpoint is None:
        return
    route.endpoint = endpoint
    _rebuild_key_route_dependant(route)
    if path == "/key/generate":
        route.__kubetee_gamma_credit_guard__ = True


def _live_routes_are_installed() -> bool:
    expected = {
        "/global/spend/reset": _checked_global_spend_reset,
        "/key/update": _native.update_key_fn,
        "/key/generate": _native.generate_key_fn,
        GUARD_STATUS_PATH: _status,
    }
    for path, endpoint in expected.items():
        routes = [route for route in proxy_server.app.routes if getattr(route, "path", None) == path]
        if len(routes) != 1:
            return False
        route = routes[0]
        if getattr(route, "endpoint", None) is not endpoint:
            return False
        # FastAPI captured this callable for its actual ASGI request handler.
        if getattr(getattr(route, "dependant", None), "call", None) is not endpoint:
            return False
    return True


def _installed() -> bool:
    return (
        _user_api_key_auth.run_centralized_common_checks is _checked_run_centralized_common_checks
        and _user_api_key_auth._run_centralized_common_checks is _checked_run_centralized_common_checks
        and _user_api_key_auth._reserve_budget_after_common_checks is _checked_reserve_after_common_checks
        and _native._update_key_row is _checked_update_key_row
        and _native.generate_key_helper_fn is checked_generate_helper
        and _native._process_single_key_update is _checked_single_key_update
        and _native._execute_virtual_key_regeneration is _checked_key_regeneration
        and _native.persist_deleted_verification_tokens is _checked_persist_deleted
        and _native._validate_reset_spend_value is _checked_reset_spend_value
        and getattr(_native.update_key_fn, "__kubetee_gamma_credit_guard__", False) is True
        and getattr(_native.generate_key_fn, "__kubetee_gamma_credit_guard__", False) is True
        and getattr(proxy_server.app.router.lifespan_context, "__kubetee_gamma_credit_guard__", False) is True
        and _live_routes_are_installed()
    )


def _custom_auth_enabled(*, force_virtual_key_checks: bool = False) -> bool:
    settings = getattr(proxy_server, "general_settings", {})
    if not isinstance(settings, Mapping):
        settings = {}
    custom_auth = getattr(proxy_server, "user_custom_auth", None) is not None or settings.get("custom_auth") is not None
    return (
        not force_virtual_key_checks
        and custom_auth
        and settings.get("custom_auth_run_common_checks") is not True
    )


def assert_installed() -> None:
    """Stop the entrypoint before serving if prepaid enforcement is absent."""
    if _configured_team() is not None and _custom_auth_enabled():
        raise RuntimeError("Gamma credit guard cannot enforce its auth path with custom auth")
    if not _installed():
        raise RuntimeError("Gamma credit guard is not installed")


def _guarded_lifespan(original_lifespan: Any) -> Any:
    """Check resolved auth settings after native startup, before serving."""

    @asynccontextmanager
    async def lifespan(app: Any):
        async with original_lifespan(app) as state:
            assert_installed()
            yield state

    lifespan.__kubetee_gamma_credit_guard__ = True
    return lifespan


def _install_lifespan_guard() -> None:
    router = proxy_server.app.router
    if not getattr(router.lifespan_context, "__kubetee_gamma_credit_guard__", False):
        router.lifespan_context = _guarded_lifespan(router.lifespan_context)


def _status() -> dict[str, Any]:
    installed = _installed() and (
        _configured_team() is None or not _custom_auth_enabled()
    )
    return {"installed": installed, "version": GUARD_VERSION, "team_configured": _configured_team() is not None}


def _install_status_route() -> None:
    if any(getattr(route, "path", None) == GUARD_STATUS_PATH for route in proxy_server.app.routes):
        return
    # The edge requires this signal. Put the exact route before LiteLLM's
    # catch-all so it never falls through to a 404 or an auth dependency.
    proxy_server.app.router.routes.insert(
        0,
        APIRoute(GUARD_STATUS_PATH, _status, methods=["GET"], include_in_schema=False),
    )


def install() -> None:
    global checked_row_update, checked_generate_helper
    if not getattr(_native.update_key_fn, "__kubetee_gamma_credit_guard__", False):
        checked_update = _replace_update_endpoint(_native.update_key_fn)
        checked_update.__kubetee_gamma_credit_guard__ = True
        _native.update_key_fn = checked_update
        checked_create = _replace_create_endpoint(_native.generate_key_fn)
        checked_create.__kubetee_gamma_credit_guard__ = True
        _native.generate_key_fn = checked_create
        checked_row_update = _checked_update_key_row
        checked_generate_helper = _checked_generate_key_helper
        _native._update_key_row = checked_row_update
        _native.generate_key_helper_fn = checked_generate_helper
        # The public centralized gate is the real request path; its underscore
        # alias remains a compatibility export and must fail closed as well.
        _user_api_key_auth.run_centralized_common_checks = _checked_run_centralized_common_checks
        _user_api_key_auth._run_centralized_common_checks = _checked_run_centralized_common_checks
        # The auth-path wrapper validates Gamma and deliberately skips only
        # its estimate-based reservation. LiteLLM's own budget and spend
        # handling is left untouched.
        _user_api_key_auth._reserve_budget_after_common_checks = _checked_reserve_after_common_checks
        # Looked up on the module at call time by the bulk-update, regenerate,
        # delete and reset-spend routes.
        _native._process_single_key_update = _checked_single_key_update
        _native._execute_virtual_key_regeneration = _checked_key_regeneration
        _native.persist_deleted_verification_tokens = _checked_persist_deleted
        _native._validate_reset_spend_value = _checked_reset_spend_value
    _install_status_route()
    for route in tuple(_native.router.routes) + tuple(proxy_server.app.routes):
        _patch_key_route(route)
    _install_lifespan_guard()
