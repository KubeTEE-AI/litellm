# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Price provider-invoiced MCP tool calls from the cost the provider reports.

A server opts in with ``mcp_info.mcp_server_cost_info.response_cost_field`` (Firecrawl:
``creditsUsed`` times ``credit_rate_usd``; Desearch: ``cost_usd``). The accounting rule:

1. Provider error (the upstream ``CallToolResult`` has ``isError: true``, e.g. Firecrawl's
   400 for a request option the self-hosted API refuses, a blocked or unreachable page):
   the provider's own error reaches the caller unchanged, never replaced by a billing
   error. It costs what the provider reported if that is exactly one valid number,
   otherwise 0. No configured fallback applies and no crawl job is claimed. A 0 is logged.
2. Successful result, where the cost is read:
   - the result's ``_meta.<field>``;
   - in each JSON text block, the top-level ``<field>`` (a request total, e.g. a search's
     ``creditsUsed``), or, only when that is absent, ``metadata.<field>`` (a scrape
     document). Per-item costs nested deeper (search ``data.web[i].metadata``) are
     never read: the top-level total already includes them.
   Identical values found in several places count once. Two different values are refused.
3. Every value read must be a finite, non-negative JSON number (not a string, boolean,
   null, NaN or infinity), or the call is refused, even if a fallback is configured.
4. Successful result without any cost: bill ``fallback_credits_by_tool[<tool>]`` when the
   server configures one (logged as a warning, without response content); a Firecrawl
   crawl creation costs 0 (its job is charged once at the terminal status poll);
   otherwise the call is refused.
5. A refusal replaces the content with ``invalid_provider_cost``, marks the result as an
   MCP error and bills 0. It only happens for a successful, billable provider response
   whose invoice cannot be trusted, so money is never guessed.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
from types import CodeType, FunctionType, ModuleType
from typing import TYPE_CHECKING, Final, Protocol, cast

from mcp.types import CallToolResult, TextContent
from pydantic import JsonValue, TypeAdapter

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.mcp import MCPPostCallResponseObject, MCPServerCostInfo

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

_FLOAT: Final = TypeAdapter(float)
_JSON: Final = TypeAdapter(JsonValue)
_MAPPING: Final = TypeAdapter(Mapping[str, object])
_LOGGER: Final = logging.getLogger("litellm.mcp_provider_costs")
_ERROR: Final = {
    "error": {
        "code": "invalid_provider_cost",
        "message": "MCP provider billing error: expected exactly one finite, non-negative numeric cost in the tool response.",
    }
}


def _mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _MAPPING.validate_python(value)
    except ValueError:
        return None


def _cost_field(kwargs: dict[str, object]) -> str | None:
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
    if metadata is None:
        return None
    cost_info: Final = _mapping(metadata.get("mcp_server_cost_info"))
    if cost_info is None:
        return None
    field: Final = cost_info.get("response_cost_field")
    if field is None:
        return None
    if not isinstance(field, str) or not field.strip():
        raise ValueError("response_cost_field must be a non-empty string")
    return field


def _numeric_cost(payload: object, field: str) -> float:
    if isinstance(payload, bool) or not isinstance(payload, (int, float)):
        raise ValueError(f"MCP response field {field!r} must be numeric")
    try:
        cost: Final = _FLOAT.validate_python(payload)
    except ValueError as error:
        raise ValueError(f"MCP response field {field!r} must be numeric") from error
    if not math.isfinite(cost) or cost < 0:
        raise ValueError(f"MCP response field {field!r} must be finite and non-negative")
    return cost


def _text_costs(content: TextContent, field: str) -> tuple[float, ...] | None:
    try:
        payload: Final = _JSON.validate_json(content.text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    if field in payload:
        return (_numeric_cost(payload[field], field),)
    metadata: Final = _mapping(payload.get("metadata"))
    if metadata is not None and field in metadata:
        return (_numeric_cost(metadata[field], field),)
    return None


def _credit_rate_usd(kwargs: dict[str, object]) -> float | None:
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
    cost_info: Final = _mapping((metadata or {}).get("mcp_server_cost_info"))
    configured: Final = (cost_info or {}).get("credit_rate_usd")
    if configured is None:
        return None
    rate: Final = _numeric_cost(configured, "credit_rate_usd")
    if rate == 0:
        raise ValueError("credit_rate_usd must be positive")
    return rate


def _idempotent_per_job(kwargs: dict[str, object]) -> bool:
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
    cost_info: Final = _mapping((metadata or {}).get("mcp_server_cost_info"))
    enabled: Final = (cost_info or {}).get("idempotent_per_job", False)
    if isinstance(enabled, str):
        return enabled == (metadata or {}).get("name")
    if not isinstance(enabled, bool):
        raise TypeError("idempotent_per_job must be a boolean or a tool name")
    return enabled


def _poller_of_created_job(kwargs: dict[str, object]) -> str | None:
    """A crawl can return its finished job: it then takes the status tool's claim, so the job is charged once."""
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata")) or {}
    cost_info: Final = _mapping(metadata.get("mcp_server_cost_info")) or {}
    poller: Final = cost_info.get("idempotent_per_job")
    if metadata.get("name") == "firecrawl_crawl" and isinstance(poller, str) and poller:
        return poller
    return None


def _usd(quantity: float, rate: float | None) -> float:
    try:
        cost = float(Decimal(str(quantity)) * (Decimal(str(rate)) if rate is not None else Decimal(1)))
    except (InvalidOperation, OverflowError) as error:
        raise ValueError("invalid credit conversion") from error
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("credit conversion must produce finite, non-negative USD")
    return cost


_RAW_RESULT_META: Final = "_kubetee_mcp_raw_result_meta"
_PROVIDER_ERROR: Final = "_kubetee_mcp_provider_error"
_NO_META: Final = object()
_ERROR_TEXT: Final = json.dumps(_ERROR, sort_keys=True)


def _response_cost(
    response: MCPPostCallResponseObject,
    field: str,
    result_meta: object = _NO_META,
    credit_rate_usd: float | None = None,
) -> float | None:
    unique_costs: set[float] = set()
    if result_meta is not _NO_META:
        meta: Final = _mapping(result_meta)
        if meta is None:
            raise ValueError("raw result metadata must be a mapping")
        if field in meta:
            unique_costs.add(_numeric_cost(meta[field], field))
    for content in response.mcp_tool_call_response:
        if not isinstance(content, TextContent):
            continue
        costs = _text_costs(content, field)
        if costs is None:
            # Desearch exposes non-JSON text, list, and object results with the
            # authoritative cost in CallToolResult.meta (serialized as _meta).
            continue
        unique_costs.update(costs)
    if not unique_costs:
        return None
    if len(unique_costs) != 1:
        raise ValueError("conflicting provider cost totals")
    return _usd(next(iter(unique_costs)), credit_rate_usd)


class InvoiceJobStore(Protocol):
    async def claim(self, key: str, cost: float) -> bool: ...


class _RedisCacheCommands(Protocol):
    async def async_set_cache(self, key: str, value: object, *, nx: bool, ttl: int) -> object | None: ...

    async def async_get_cache(self, key: str, *, raise_on_error: bool) -> object: ...


class RedisInvoiceJobStore:
    """Uses the proxy's coordination Redis: a bare RedisCache() ignores Sentinel and never persists a claim."""

    def __init__(self) -> None:
        from litellm.proxy.proxy_server import redis_usage_cache

        if redis_usage_cache is None:
            raise RuntimeError("no coordination Redis is configured for MCP invoice claims")
        self.cache = cast(  # cast-ok: RedisCache exposes these methods through its optional-kwargs aliases
            _RedisCacheCommands,
            redis_usage_cache,
        )

    async def claim(self, key: str, cost: float) -> bool:
        namespaced: Final = f"kubetee-mcp-invoices:{key}"
        claimed: Final = await self.cache.async_set_cache(namespaced, {"cost_usd": cost}, nx=True, ttl=31_536_000)
        if claimed is True:
            return True
        existing: Final = await self.cache.async_get_cache(namespaced, raise_on_error=True)
        record: Final = _mapping(existing)
        if record is not None and record.get("cost_usd") == cost:
            return False
        raise ValueError("invoice claim did not persist or conflicts with an existing claim")


def _json_payload(content: TextContent) -> Mapping[str, object] | None:
    try:
        return _mapping(_JSON.validate_json(content.text))
    except ValueError:
        return None


def _json_payloads(response: MCPPostCallResponseObject) -> tuple[Mapping[str, object], ...] | None:
    payloads: Final = tuple(
        _json_payload(content) if isinstance(content, TextContent) else None
        for content in response.mcp_tool_call_response
    )
    if any(payload is None for payload in payloads):
        return None
    return cast(tuple[Mapping[str, object], ...], payloads)  # cast-ok: preceding None guard narrows every payload


def _reported_job_id(payloads: Sequence[Mapping[str, object]]) -> object:
    ids: Final = [payload.get("id") for payload in payloads]
    return ids[0] if ids and all(job_id == ids[0] for job_id in ids) else None


def _job_key(kwargs: dict[str, object], created: tuple[str, object] | None = None) -> str:
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata")) or {}
    arguments: Final = _mapping(metadata.get("arguments")) or {}
    job_id: Final = created[1] if created is not None else arguments.get("id")
    litellm_params: Final = _mapping(kwargs.get("litellm_params")) or {}
    request_metadata: Final = _mapping(litellm_params.get("metadata")) or {}
    caller: Final = request_metadata.get("user_api_key_hash")
    tool: Final = created[0] if created is not None else metadata.get("name")
    server: Final = metadata.get("mcp_server_name")
    if not all(isinstance(value, str) and value for value in (job_id, caller, tool, server)):
        raise ValueError("a server, caller, tool, and job id are required for one-shot billing")
    identity: Final = [server, caller, tool, job_id]
    digest: Final = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    return f"one-job:{digest}"


def _terminal_job(payloads: Sequence[Mapping[str, object]]) -> bool | None:
    if not payloads:
        return None
    checks: Final = {_job_terminal(payload) for payload in payloads}
    return checks.pop() if len(checks) == 1 else None


def _job_terminal(payload: Mapping[str, object]) -> bool | None:
    status: Final = payload.get("status")
    if payload.get("next") is not None or status == "scraping":
        return False
    if isinstance(status, str) and status in {"completed", "failed", "cancelled"}:
        return True
    return None


def _call_names(kwargs: dict[str, object]) -> tuple[str, str]:
    """Server and tool names for log lines: never arguments or response content."""
    metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata")) or {}
    server: Final = metadata.get("mcp_server_name")
    tool: Final = metadata.get("name")
    return (
        server if isinstance(server, str) and server else "?",
        tool if isinstance(tool, str) and tool else "?",
    )


def _provider_error_cost(kwargs: dict[str, object], response_obj: MCPPostCallResponseObject, field: str) -> float:
    """What a failed provider call costs: the provider's own single valid charge, else nothing.

    The provider's error result reaches the caller unchanged; it is never replaced
    by a billing error. No configured fallback applies and no job is claimed.
    """
    server, tool = _call_names(kwargs)
    try:
        cost: Final = _response_cost(
            response_obj,
            field,
            kwargs.get(_RAW_RESULT_META, _NO_META),
            credit_rate_usd=_credit_rate_usd(kwargs),
        )
    except (TypeError, ValueError) as exc:
        _LOGGER.warning(
            "MCP provider error result from %s/%s carried an unusable %s (%s): billed 0",
            server,
            tool,
            field,
            type(exc).__name__,
        )
        return 0.0
    if cost is None:
        _LOGGER.info("MCP provider error result from %s/%s reported no %s: billed 0", server, tool, field)
        return 0.0
    _LOGGER.info("MCP provider error result from %s/%s: billed the provider's reported %s", server, tool, field)
    return cost


def _invoice_error(response_obj: MCPPostCallResponseObject) -> MCPPostCallResponseObject:
    _LOGGER.error(_ERROR["error"]["message"])
    content: Final = TextContent(type="text", text=_ERROR_TEXT)
    return response_obj.model_copy(
        update={
            "mcp_tool_call_response": [content],
            "hidden_params": response_obj.hidden_params.model_copy(update={"response_cost": 0.0}),
        }
    )


class MCPResponseCostLogger(CustomLogger):
    def __init__(self, job_store: InvoiceJobStore | None = None) -> None:
        self.job_store: Final = job_store

    async def _invoice_cost(self, kwargs: dict[str, object], response_obj: MCPPostCallResponseObject, field: str) -> float | None:
        rate: Final = _credit_rate_usd(kwargs)
        cost = _response_cost(
            response_obj,
            field,
            kwargs.get(_RAW_RESULT_META, _NO_META),
            credit_rate_usd=rate,
        )
        one_shot: Final = _idempotent_per_job(kwargs)
        if one_shot:
            tool_call_metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
            if tool_call_metadata is None or tool_call_metadata.get("name") != "firecrawl_check_crawl_status":
                raise ValueError("idempotent_per_job is only valid for firecrawl_check_crawl_status")
        poller: Final = None if one_shot or cost is None else _poller_of_created_job(kwargs)
        claims: Final = one_shot or poller is not None
        payloads: Final = _json_payloads(response_obj) if claims else None
        if claims:
            terminal: Final = _terminal_job(payloads) if payloads is not None else None
            if terminal is None:
                raise ValueError("a job charged once needs one job status")
            if terminal is False:
                return 0.0
        if cost is None:
            if one_shot:
                return None
            metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
            cost_info: Final = _mapping((metadata or {}).get("mcp_server_cost_info"))
            fallback_by_tool: Final = _mapping((cost_info or {}).get("fallback_credits_by_tool"))
            tool_name: Final = (metadata or {}).get("name")
            if fallback_by_tool is None or not isinstance(tool_name, str) or tool_name not in fallback_by_tool:
                return None
            fallback_quantity: Final = _numeric_cost(fallback_by_tool[tool_name], "fallback_credits_by_tool")
            cost = _usd(fallback_quantity, rate)
            server, tool = _call_names(kwargs)
            _LOGGER.warning(
                "MCP provider reported no %s for %s/%s: billed the configured fallback of %s (USD %s)",
                field,
                server,
                tool,
                fallback_quantity,
                cost,
            )
        if not claims:
            return cost
        created: Final = (poller, _reported_job_id(payloads or ())) if poller is not None else None
        try:
            store: Final = self.job_store or RedisInvoiceJobStore()
            fresh: Final = await store.claim(_job_key(kwargs, created), cost)
        except Exception as exc:  # noqa: BLE001  # no Redis exception may fabricate a customer charge
            _LOGGER.error("MCP invoice claim failed: %s", type(exc).__name__)
            raise ValueError("MCP invoice claim failed") from exc
        return cost if fresh else 0.0

    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: dict[str, object],
        response_obj: MCPPostCallResponseObject,
        start_time: datetime,
        end_time: datetime,
    ) -> MCPPostCallResponseObject:
        try:
            field: Final = _cost_field(kwargs)
        except ValueError:
            return _invoice_error(response_obj)
        if field is None:
            return response_obj
        if kwargs.get(_PROVIDER_ERROR) is True:
            return response_obj.model_copy(
                update={
                    "hidden_params": response_obj.hidden_params.model_copy(
                        update={"response_cost": _provider_error_cost(kwargs, response_obj, field)}
                    )
                }
            )
        try:
            one_shot: Final = _idempotent_per_job(kwargs)
            cost = await self._invoice_cost(kwargs, response_obj, field)
        except (TypeError, ValueError):
            return _invoice_error(response_obj)
        if cost is None:
            metadata: Final = _mapping(kwargs.get("mcp_tool_call_metadata"))
            if field == "creditsUsed" and not one_shot and (metadata or {}).get("name") == "firecrawl_crawl":
                # Crawl creation returns a job id; its pages are charged at the terminal status poll.
                _LOGGER.info("MCP crawl creation reported no %s: billed 0 until the job's terminal poll", field)
                cost = 0.0
            else:
                return _invoice_error(response_obj)
        return response_obj.model_copy(
            update={"hidden_params": response_obj.hidden_params.model_copy(update={"response_cost": cost})}
        )


def _install_metadata_bridge() -> None:
    """Keep the private invoice bridge in this measured overlay.

    LiteLLM converts CallToolResult to MCPPostCallResponseObject using only
    content and structured_content. The MCP SDK exposes JSON-RPC _meta as
    CallToolResult.meta. Forward only the configured invoice value through a
    call-local kwargs copy, leaving client content and non-field-priced servers
    unchanged.
    """
    original: Final[Callable[..., Awaitable[CallToolResult]]] = Logging.async_post_mcp_tool_call_hook
    if getattr(original, "_kubetee_provider_metadata_bridge", False):
        return

    async def hook_with_provider_metadata(
        self: Logging,
        kwargs: dict[str, object],
        response_obj: CallToolResult,
        start_time: datetime,
        end_time: datetime,
    ) -> CallToolResult:
        try:
            field = _cost_field(kwargs)
        except ValueError:
            # The callback below emits the established zero-cost error; retain
            # its MCP error marking for malformed invoice configuration too.
            field = ""
        if field is None:
            return await original(self, kwargs, response_obj, start_time, end_time)

        result_meta = getattr(response_obj, "meta", None)
        if result_meta is None:
            extra = _mapping(getattr(response_obj, "model_extra", None))
            if extra is not None:
                result_meta = extra.get("_meta")
        local_kwargs = kwargs
        if result_meta is not None:
            metadata = _mapping(result_meta)
            invoice: object = result_meta
            if metadata is not None:
                invoice = {field: metadata[field]} if field in metadata else {}
            local_kwargs = {**local_kwargs, _RAW_RESULT_META: invoice}
        if getattr(response_obj, "is_error", None) is True:
            local_kwargs = {**local_kwargs, _PROVIDER_ERROR: True}
        result = await original(self, local_kwargs, response_obj, start_time, end_time)
        if any(isinstance(content, TextContent) and content.text == _ERROR_TEXT for content in result.content):
            result.is_error = True
        return result

    setattr(hook_with_provider_metadata, "_kubetee_provider_metadata_bridge", True)
    Logging.async_post_mcp_tool_call_hook = hook_with_provider_metadata


def _response_priced(cost_info: object) -> bool:
    """A server whose price comes from the provider's invoice charges for every tool call.

    Any ``response_cost_field`` value counts, even a malformed one: billing then fails
    visibly in the post-call hook, and admission must not have waved the call through.
    """
    info: Final = _mapping(cost_info)
    return info is not None and info.get("response_cost_field") is not None


def _install_response_priced_admission() -> None:
    """Keep provider-invoiced MCP servers under the budget check.

    LiteLLM (since 1.112) skips the budget check for an MCP tool call it classifies as free
    (``auth_checks.is_zero_cost_mcp_tool_call``) and only knows static prices. Without
    this, an exhausted key or team could keep calling Firecrawl and Desearch, whose
    cost arrives in the response. Both patched names are resolved at call time:
    ``mcp_server_charges_for_tool_calls`` through a function-local import and
    ``_server_free_price_for`` as a module global of ``auth_checks``.
    """
    from litellm.cost.tools import mcp as cost_calculator
    from litellm.proxy.auth import auth_checks

    original_charges: Final = cost_calculator.mcp_server_charges_for_tool_calls
    if not getattr(original_charges, "_kubetee_response_priced", False):

        @functools.wraps(original_charges)
        def charges_for_tool_calls(cost_info: MCPServerCostInfo | None) -> bool:
            return _response_priced(cost_info) or original_charges(cost_info)

        setattr(charges_for_tool_calls, "_kubetee_response_priced", True)
        cost_calculator.mcp_server_charges_for_tool_calls = charges_for_tool_calls

    original_free: Final = auth_checks._server_free_price_for  # pyright: ignore[reportPrivateUsage]  # the upstream decision point being wrapped
    if not getattr(original_free, "_kubetee_response_priced", False):

        @functools.wraps(original_free)
        def server_free_price_for(tool_name: str, server: MCPServer) -> bool:
            if _response_priced((server.mcp_info or {}).get("mcp_server_cost_info")):
                return False
            return original_free(tool_name, server)

        setattr(server_free_price_for, "_kubetee_response_priced", True)
        auth_checks._server_free_price_for = server_free_price_for  # pyright: ignore[reportPrivateUsage]  # wraps the upstream free-price decision

    _assert_admission_consults_patches(auth_checks, cost_calculator)


def _code_names(code: CodeType) -> frozenset[str]:
    nested: Final = (const for const in code.co_consts if isinstance(const, CodeType))
    return frozenset(code.co_names).union(*(_code_names(inner) for inner in nested))


def _assert_admission_consults_patches(auth_checks: ModuleType, cost_calculator: ModuleType) -> None:
    """Fail gateway startup if a LiteLLM change routes MCP admission around the wrapped helpers."""
    decision: Final = getattr(auth_checks, "is_zero_cost_mcp_tool_call", None)
    names: Final = _code_names(decision.__code__) if isinstance(decision, FunctionType) else frozenset[str]()
    missing: Final = {"mcp_server_charges_for_tool_calls", "_server_free_price_for"} - names
    if missing:
        raise RuntimeError(f"MCP admission no longer consults {sorted(missing)}: response-priced servers would be free")
    shadow: Final = vars(auth_checks).get("mcp_server_charges_for_tool_calls")
    if shadow is not None and shadow is not cost_calculator.mcp_server_charges_for_tool_calls:
        raise RuntimeError("auth_checks binds mcp_server_charges_for_tool_calls at import time: the wrapper is bypassed")


_install_metadata_bridge()
_install_response_priced_admission()
proxy_handler_instance: Final = MCPResponseCostLogger()
