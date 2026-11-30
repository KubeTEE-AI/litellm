from __future__ import annotations

import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Final

from mcp.types import CallToolResult, TextContent
from pydantic import JsonValue, TypeAdapter

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.mcp import MCPPostCallResponseObject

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
    if not isinstance(payload, dict) or field not in payload:
        return None
    return (_numeric_cost(payload[field], field),)


_RAW_RESULT_META: Final = "_kubetee_mcp_raw_result_meta"
_NO_META: Final = object()
_ERROR_TEXT: Final = json.dumps(_ERROR, sort_keys=True)


def _response_cost(response: MCPPostCallResponseObject, field: str, result_meta: object = _NO_META) -> float | None:
    unique_costs: set[float] = set()
    if result_meta is not _NO_META:
        meta: Final = _mapping(result_meta)
        if meta is None or field not in meta:
            return None
        try:
            unique_costs.add(_numeric_cost(meta[field], field))
        except ValueError:
            return None
    for content in response.mcp_tool_call_response:
        if not isinstance(content, TextContent):
            continue
        try:
            costs = _text_costs(content, field)
        except ValueError:
            return None
        if costs is None:
            if result_meta is _NO_META:
                return None
            # Desearch exposes non-JSON text, list, and object results with the
            # authoritative cost in CallToolResult.meta (serialized as _meta).
            continue
        unique_costs.update(costs)
    if len(unique_costs) != 1:
        return None
    return next(iter(unique_costs))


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
        cost: Final = _response_cost(response_obj, field, kwargs.get(_RAW_RESULT_META, _NO_META))
        if cost is None:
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
            local_kwargs = {**kwargs, _RAW_RESULT_META: invoice}
        result = await original(self, local_kwargs, response_obj, start_time, end_time)
        if any(isinstance(content, TextContent) and content.text == _ERROR_TEXT for content in result.content):
            result.is_error = True
        return result

    setattr(hook_with_provider_metadata, "_kubetee_provider_metadata_bridge", True)
    Logging.async_post_mcp_tool_call_hook = hook_with_provider_metadata


_install_metadata_bridge()
proxy_handler_instance: Final = MCPResponseCostLogger()
