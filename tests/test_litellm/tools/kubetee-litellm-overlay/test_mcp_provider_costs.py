from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest
from mcp.types import CallToolResult, TextContent

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.mcp_server.cost_calculator import MCPCostCalculator, MCPResponseCostError
from litellm.types.mcp import MCPPostCallResponseObject

_MODULE_PATH: Final = (
    Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/kubetee_mcp_provider_costs.py"
)
_SPEC: Final = importlib.util.spec_from_file_location("kubetee_mcp_provider_costs", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
module: Final = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = module
_SPEC.loader.exec_module(module)

EXAMPLE_COST: Final = 0.003742374
NOW: Final = datetime.now(timezone.utc)
METADATA: Final = {
    "mcp_tool_call_metadata": {
        "mcp_server_cost_info": {
            "default_cost_per_query": 0.01,
            "response_cost_field": "cost_usd",
        }
    }
}


def _kwargs() -> dict[str, object]:
    return dict(METADATA)


def _response(payloads: list[dict[str, object]]) -> MCPPostCallResponseObject:
    return MCPPostCallResponseObject(
        mcp_tool_call_response=[TextContent(type="text", text=json.dumps(payload)) for payload in payloads],
        hidden_params={},
    )


def _logging() -> Logging:
    return Logging(
        model="MCP: web-search",
        messages=[],
        stream=False,
        call_type="call_mcp_tool",
        start_time=NOW,
        litellm_call_id="provider-cost-test",
        function_id="provider-cost-test",
        dynamic_success_callbacks=[module.proxy_handler_instance],
    )


@pytest.mark.asyncio
async def test_declared_cost_replaces_static_fee_without_changing_result():
    original = _response([{"data": [{"title": "Example"}], "cost_usd": EXAMPLE_COST}])
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=original, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == EXAMPLE_COST
    assert returned.mcp_tool_call_response == original.mcp_tool_call_response

    logging = _logging()
    result = CallToolResult(content=original.mcp_tool_call_response)
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == original.mcp_tool_call_response
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == EXAMPLE_COST


@pytest.mark.asyncio
async def test_duplicate_identical_cost_is_not_added_twice():
    payload = {"cost_usd": EXAMPLE_COST, "rows": []}
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=_response([payload, payload]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == EXAMPLE_COST


@pytest.mark.parametrize(
    "payloads",
    [
        [{"data": []}],
        [{"cost_usd": -0.01}],
        [{"cost_usd": True}],
        [{"cost_usd": "NaN"}],
        [{"cost_usd": None}],
        [{"cost_usd": 0.001}, {"cost_usd": 0.002}],
    ],
)
@pytest.mark.asyncio
async def test_missing_invalid_or_conflicting_cost_fails_closed(payloads):
    with pytest.raises(MCPResponseCostError):
        await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
            kwargs=_kwargs(), response_obj=_response(payloads), start_time=NOW, end_time=NOW
        )


@pytest.mark.asyncio
async def test_billing_errors_are_not_logged_and_swallowed():
    response = CallToolResult(content=_response([{"data": []}]).mcp_tool_call_response)
    with pytest.raises(MCPResponseCostError):
        await _logging().async_post_mcp_tool_call_hook(
            kwargs=_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
        )


class FailingLogger(CustomLogger):
    async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
        raise ValueError("unrelated logging failure")


@pytest.mark.asyncio
async def test_unrelated_callbacks_keep_existing_nonblocking_behavior():
    logging = Logging(
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=NOW.timestamp(),
        litellm_call_id="other-hook-test",
        function_id="other-hook-test",
        dynamic_success_callbacks=[FailingLogger()],
    )
    response = CallToolResult(content=[TextContent(type="text", text="unchanged")])
    result = await logging.async_post_mcp_tool_call_hook(kwargs={}, response_obj=response, start_time=NOW, end_time=NOW)
    assert result.content == response.content


@pytest.mark.parametrize("cost_info", [{}, {"default_cost_per_query": 0.01}, {"response_cost_field": None}])
@pytest.mark.asyncio
async def test_servers_without_cost_field_keep_their_existing_contract(cost_info):
    original = _response([{"value": "not an invoice"}])
    result = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs={"mcp_tool_call_metadata": {"mcp_server_cost_info": cost_info}},
        response_obj=original,
        start_time=NOW,
        end_time=NOW,
    )
    assert result is original


@pytest.mark.asyncio
async def test_explicit_zero_cost_is_forwarded():
    response = _response([{"cost_usd": 0, "currency": "USD"}])
    result = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert result.hidden_params.response_cost == 0
