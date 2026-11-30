from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from mcp.types import TextContent
from pydantic import JsonValue, TypeAdapter

from litellm.integrations.custom_logger import CustomLogger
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
    try:
        return (_numeric_cost(payload[field], field),)
    except ValueError:
        return None


def _response_cost(response: MCPPostCallResponseObject, field: str) -> float | None:
    unique_costs: set[float] = set()
    for content in response.mcp_tool_call_response:
        if not isinstance(content, TextContent):
            continue
        costs: tuple[float, ...] | None = _text_costs(content, field)
        if costs is None:
            return None
        unique_costs.update(costs)
    if len(unique_costs) != 1:
        return None
    return next(iter(unique_costs))


def _invoice_error(response_obj: MCPPostCallResponseObject) -> MCPPostCallResponseObject:
    _LOGGER.error(_ERROR["error"]["message"])
    content: Final = TextContent(type="text", text=json.dumps(_ERROR, sort_keys=True))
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
        cost: Final = _response_cost(response_obj, field)
        if cost is None:
            return _invoice_error(response_obj)
        return response_obj.model_copy(
            update={"hidden_params": response_obj.hidden_params.model_copy(update={"response_cost": cost})}
        )


proxy_handler_instance: Final = MCPResponseCostLogger()
