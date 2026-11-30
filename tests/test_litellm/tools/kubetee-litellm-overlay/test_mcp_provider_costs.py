from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest
from mcp.types import CallToolResult, TextContent

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.mcp_server.cost_calculator import MCPCostCalculator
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
        "mcp_server_cost_info": {"default_cost_per_query": 0.01, "response_cost_field": "cost_usd"}
    }
}
EXPECTED_ERROR: Final = {"error": {"code": "invalid_provider_cost", "message": module._ERROR["error"]["message"]}}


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
        [{"cost_usd": float("inf")}],
        [{"cost_usd": 0.001}, {"cost_usd": 0.002}],
    ],
)
@pytest.mark.asyncio
async def test_missing_invalid_or_conflicting_cost_returns_error(payloads: list[dict[str, object]]) -> None:
    result = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=_response(payloads), start_time=NOW, end_time=NOW
    )
    assert result.hidden_params.response_cost == 0.0
    content = result.mcp_tool_call_response[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_invalid_invoice_is_reported_and_not_billed_through_actual_logger():
    response = CallToolResult(content=_response([{"data": []}]).mcp_tool_call_response)
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
    )
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0


@pytest.mark.asyncio
async def test_invalid_configured_cost_field_is_reported() -> None:
    result = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs={"mcp_tool_call_metadata": {"mcp_server_cost_info": {"response_cost_field": ["cost_usd"]}}},
        response_obj=_response([{"cost_usd": 0.001}]),
        start_time=NOW,
        end_time=NOW,
    )
    assert result.hidden_params.response_cost == 0.0
    content = result.mcp_tool_call_response[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_malformed_provider_json_is_reported_without_raising() -> None:
    response = MCPPostCallResponseObject(
        mcp_tool_call_response=[TextContent(type="text", text="not-json")], hidden_params={}
    )
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(),
        response_obj=CallToolResult(content=response.mcp_tool_call_response),
        start_time=NOW,
        end_time=NOW,
    )
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0


@pytest.mark.parametrize("cost_info", [{}, {"default_cost_per_query": 0.01}, {"response_cost_field": None}])
@pytest.mark.asyncio
async def test_servers_without_cost_field_keep_their_existing_contract(cost_info: dict[str, object]) -> None:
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


@pytest.mark.asyncio
async def test_sdk_meta_cost_is_forwarded_without_modifying_prose_result() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="A prose tool result without a JSON invoice")],
        meta={"cost_usd": EXAMPLE_COST, "usage_count": 2},
    )
    logging = _logging()
    kwargs = _kwargs()
    original_kwargs = kwargs.copy()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == result.content
    assert forwarded.meta == result.meta
    assert kwargs == original_kwargs
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == EXAMPLE_COST


@pytest.mark.asyncio
async def test_identical_body_and_meta_costs_are_not_added_twice() -> None:
    payload = {"rows": [], "cost_usd": EXAMPLE_COST}
    result = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        meta={"cost_usd": EXAMPLE_COST},
    )
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == result.content
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == EXAMPLE_COST


@pytest.mark.asyncio
async def test_zero_meta_cost_is_forwarded() -> None:
    result = CallToolResult(content=[TextContent(type="text", text="free result")], meta={"cost_usd": 0})
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == result.content
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0


@pytest.mark.asyncio
async def test_conflicting_body_and_meta_cost_returns_error() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text='{"cost_usd": 0.001}')],
        meta={"cost_usd": 0.002},
    )
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert isinstance(forwarded.content[0], TextContent)
    assert json.loads(forwarded.content[0].text) == EXPECTED_ERROR
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0


@pytest.mark.parametrize("cost", [None, -0.001, "0.001", True, float("nan"), float("inf")])
@pytest.mark.asyncio
async def test_invalid_meta_cost_is_rejected_as_an_mcp_error(cost: object) -> None:
    result = CallToolResult(content=[TextContent(type="text", text="a result")], meta={"cost_usd": cost})
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert isinstance(forwarded.content[0], TextContent)
    assert json.loads(forwarded.content[0].text) == EXPECTED_ERROR
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
