from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from mcp.types import TextContent
from pydantic import JsonValue, TypeAdapter

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.mcp_server.cost_calculator import MCPResponseCostError
from litellm.types.mcp import MCPPostCallResponseObject

_FLOAT: Final = TypeAdapter(float)
_JSON: Final = TypeAdapter(JsonValue)
_MAPPING: Final = TypeAdapter(Mapping[str, object])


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
        raise MCPResponseCostError("response_cost_field must be a non-empty string")
    return field


def _valid_cost(payload: object, field: str) -> float:
    if isinstance(payload, bool):
        raise MCPResponseCostError(f"MCP response field {field!r} must be a finite non-negative number")
    try:
        cost: Final = _FLOAT.validate_python(payload)
    except ValueError as error:
        raise MCPResponseCostError(f"MCP response field {field!r} must be a finite non-negative number") from error
    if not math.isfinite(cost) or cost < 0:
        raise MCPResponseCostError(f"MCP response field {field!r} must be a finite non-negative number")
    return cost


def _text_costs(content: TextContent, field: str) -> tuple[float, ...]:
    try:
        payload: Final = _JSON.validate_json(content.text)
    except ValueError:
        return ()
    if not isinstance(payload, dict) or field not in payload:
        return ()
    return (_valid_cost(payload[field], field),)


def _response_cost(response: MCPPostCallResponseObject, field: str) -> float:
    costs: Final = tuple(
        cost
        for content in response.mcp_tool_call_response
        if isinstance(content, TextContent)
        for cost in _text_costs(content, field)
    )
    if len(set(costs)) != 1:
        raise MCPResponseCostError(f"MCP response must contain one unambiguous finite non-negative value for {field!r}")
    return costs[0]


class MCPResponseCostLogger(CustomLogger):
    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: dict[str, object],
        response_obj: MCPPostCallResponseObject,
        start_time: datetime,
        end_time: datetime,
    ) -> MCPPostCallResponseObject:
        field: Final = _cost_field(kwargs)
        if field is None:
            return response_obj
        cost: Final = _response_cost(response_obj, field)
        return response_obj.model_copy(
            update={"hidden_params": response_obj.hidden_params.model_copy(update={"response_cost": cost})}
        )


proxy_handler_instance: Final = MCPResponseCostLogger()
