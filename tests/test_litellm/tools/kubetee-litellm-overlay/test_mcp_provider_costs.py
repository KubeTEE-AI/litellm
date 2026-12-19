# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Mapping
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


class FakeJobStore:
    def __init__(self) -> None:
        self.writes: list[tuple[str, object]] = []
        self.stored: dict[str, object] = {}

    async def claim(self, key: str, cost: float) -> bool:
        if key in self.stored:
            if self.stored[key] != cost:
                raise ValueError("conflicting prior invoice")
            return False
        self.writes.append((key, cost))
        self.stored[key] = cost
        return True


class UnavailableJobStore:
    async def claim(self, _key: str, _cost: float) -> bool:
        raise RuntimeError("Redis unavailable")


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


def _credits_kwargs(*, idempotent: bool = False, tool_name: str = "firecrawl_search") -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"user_api_key_hash": "synthetic-key-hash"}},
        "mcp_tool_call_metadata": {
            "name": "firecrawl_check_crawl_status" if idempotent else tool_name,
            "mcp_server_name": "firecrawl",
            "arguments": {"id": "00000000-0000-4000-8000-000000000001"},
            "mcp_server_cost_info": {
                "response_cost_field": "creditsUsed",
                "credit_rate_usd": 0.0003,
                **({"idempotent_per_job": True} if idempotent else {}),
            },
        },
    }


@pytest.mark.parametrize(
    ("payload", "expected_cost"),
    [
        ({"creditsUsed": 2, "data": []}, 0.0006),
        ({"markdown": "ok", "metadata": {"creditsUsed": 1}}, 0.0003),
    ],
)
@pytest.mark.asyncio
async def test_real_credits_convert_to_usd(payload: dict[str, object], expected_cost: float) -> None:
    response = _response([payload])
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == pytest.approx(expected_cost)
    assert returned.mcp_tool_call_response == response.mcp_tool_call_response


@pytest.mark.asyncio
async def test_crawl_creation_without_usage_has_no_statement_cost() -> None:
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(tool_name="firecrawl_crawl"), response_obj=_response([{"id": "job-1", "url": "/v2/crawl/job-1"}]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0


@pytest.mark.asyncio
async def test_map_without_upstream_credits_charges_its_configured_call_unit() -> None:
    kwargs: Final = {**_credits_kwargs(tool_name="firecrawl_map")}
    metadata: Final[Mapping[str, object]] = module._mapping(kwargs.get("mcp_tool_call_metadata")) or {}
    cost_info: Final[dict[str, object]] = dict(module._mapping(metadata.get("mcp_server_cost_info")) or {})
    cost_info["fallback_credits_by_tool"] = {"firecrawl_map": 1}
    kwargs["mcp_tool_call_metadata"] = {**metadata, "mcp_server_cost_info": cost_info}
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=_response([{"links": ["https://kubetee.ai"], "id": "fixture-id"}]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == pytest.approx(0.0003)


async def _map_with_fallback(response: MCPPostCallResponseObject) -> MCPPostCallResponseObject:
    return await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(
            idempotent=False,
            tool_name="firecrawl_map",
            fallback={"firecrawl_map": 1},
        ),
        response_obj=response,
        start_time=NOW,
        end_time=NOW,
    )


@pytest.mark.asyncio
async def test_supplied_total_before_unpriced_content_is_not_replaced_by_fallback() -> None:
    returned = await _map_with_fallback(_response([{"creditsUsed": 2}, {"links": []}]))
    assert returned.hidden_params.response_cost == pytest.approx(0.0006)


@pytest.mark.asyncio
async def test_invalid_supplied_total_after_unpriced_content_is_not_replaced_by_fallback() -> None:
    returned = await _map_with_fallback(_response([{"links": []}, {"creditsUsed": "2"}]))
    _assert_invoice_error(returned)


@pytest.mark.asyncio
async def test_search_missing_usage_fails_instead_of_becoming_free() -> None:
    response = _response([{"success": True, "data": {"web": []}}])
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert isinstance(returned.mcp_tool_call_response[0], TextContent)
    assert json.loads(returned.mcp_tool_call_response[0].text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_job_selector_does_not_reject_normal_search_billing() -> None:
    kwargs = _credits_kwargs()
    metadata: Final[Mapping[str, object]] = module._mapping(kwargs.get("mcp_tool_call_metadata")) or {}
    cost_info: Final[dict[str, object]] = dict(module._mapping(metadata.get("mcp_server_cost_info")) or {})
    cost_info["idempotent_per_job"] = "firecrawl_check_crawl_status"
    kwargs["mcp_tool_call_metadata"] = {**metadata, "mcp_server_cost_info": cost_info}
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=_response([{"creditsUsed": 2}]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == pytest.approx(0.0006)


@pytest.mark.asyncio
async def test_terminal_crawl_is_charged_once_per_caller_and_job() -> None:
    store = FakeJobStore()
    logger = module.MCPResponseCostLogger(job_store=store)
    response = _response([{"status": "completed", "total": 2, "creditsUsed": 2, "data": []}])
    first = await logger.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True), response_obj=response, start_time=NOW, end_time=NOW
    )
    repeated = await logger.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert first.hidden_params.response_cost == pytest.approx(0.0006)
    assert repeated.hidden_params.response_cost == 0.0
    assert repeated.mcp_tool_call_response == response.mcp_tool_call_response
    assert len(store.writes) == 1


@pytest.mark.asyncio
async def test_job_claim_is_scoped_to_the_real_server_name() -> None:
    store = FakeJobStore()
    logger = module.MCPResponseCostLogger(job_store=store)
    response = _response([{"status": "completed", "creditsUsed": 2}])
    for server_name in ("firecrawl-staging", "firecrawl-production"):
        kwargs = _credits_kwargs(idempotent=True)
        metadata = module._mapping(kwargs.get("mcp_tool_call_metadata")) or {}
        kwargs["mcp_tool_call_metadata"] = {**metadata, "mcp_server_name": server_name}
        result = await logger.async_post_mcp_tool_call_hook(kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW)
        assert result.hidden_params.response_cost == pytest.approx(0.0006)
    assert len(store.writes) == 2


@pytest.mark.parametrize("payload", [
    {"status": "scraping", "total": 2, "creditsUsed": 2},
    {"status": "completed", "total": 2, "creditsUsed": 2, "next": "/v2/crawl/job?skip=1"},
])
@pytest.mark.asyncio
async def test_incomplete_crawl_retries_are_not_to_be_charged_yet(payload: dict[str, object]) -> None:
    store = FakeJobStore()
    logger = module.MCPResponseCostLogger(job_store=store)
    returned = await logger.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True), response_obj=_response([payload]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert store.writes == []


@pytest.mark.parametrize("store", [None, UnavailableJobStore()])
@pytest.mark.asyncio
async def test_terminal_invoice_requires_the_caller_and_durable_claim(store: FakeJobStore | UnavailableJobStore | None) -> None:
    logger = module.MCPResponseCostLogger(job_store=store)
    kwargs = _credits_kwargs(idempotent=True)
    if store is None:
        kwargs["litellm_params"] = {"metadata": {"user_api_key_hash": None}}
    response = _response([{"status": "completed", "total": 2, "creditsUsed": 2}])
    returned = await logger.async_post_mcp_tool_call_hook(kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW)
    assert returned.hidden_params.response_cost == 0.0
    assert isinstance(returned.mcp_tool_call_response[0], TextContent)
    assert json.loads(returned.mcp_tool_call_response[0].text) == EXPECTED_ERROR


def _actual_credits_kwargs(
    *,
    caller: object = "synthetic-key-hash",
    server: object = "firecrawl",
    idempotent: bool = True,
    tool_name: str | None = None,
    fallback: object = None,
    credit_rate: float = 0.0003,
) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"user_api_key_hash": caller}},
        "mcp_tool_call_metadata": {
            "name": tool_name or ("firecrawl_check_crawl_status" if idempotent else "firecrawl_search"),
            "mcp_server_name": server,
            "arguments": {"id": "00000000-0000-4000-8000-000000000001"},
            "mcp_server_cost_info": {
                "response_cost_field": "creditsUsed",
                "credit_rate_usd": credit_rate,
                **({"idempotent_per_job": True} if idempotent else {}),
                **({"fallback_credits_by_tool": fallback} if fallback is not None else {}),
            },
        },
    }


def _logging_with_store(job_store: FakeJobStore | UnavailableJobStore | None = None) -> Logging:
    return Logging(
        model="MCP: web-search",
        messages=[],
        stream=False,
        call_type="call_mcp_tool",
        start_time=NOW,
        litellm_call_id="provider-cost-test",
        function_id="provider-cost-test",
        dynamic_success_callbacks=[module.MCPResponseCostLogger(job_store=job_store)],
    )


def _assert_invoice_error(response: MCPPostCallResponseObject) -> None:
    assert response.hidden_params.response_cost == 0.0
    content = response.mcp_tool_call_response[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_actual_logging_scopes_identical_jobs_to_the_nested_caller_identity() -> None:
    store = FakeJobStore()
    response = _response([{"status": "completed", "creditsUsed": 2}])
    for caller in ("caller-one", "caller-two"):
        logging = _logging_with_store(store)
        result = CallToolResult(content=response.mcp_tool_call_response)
        forwarded = await logging.async_post_mcp_tool_call_hook(
            kwargs=_actual_credits_kwargs(caller=caller),
            response_obj=result,
            start_time=NOW,
            end_time=NOW,
        )
        assert forwarded.content == result.content
        assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == pytest.approx(0.0006)
    assert len(store.writes) == 2
    assert store.writes[0][0] != store.writes[1][0]


@pytest.mark.asyncio
async def test_actual_logging_scopes_identical_jobs_to_the_real_server_identity() -> None:
    store = FakeJobStore()
    response = _response([{"status": "completed", "creditsUsed": 2}])
    for server in ("firecrawl-staging", "firecrawl-production"):
        logging = _logging_with_store(store)
        result = CallToolResult(content=response.mcp_tool_call_response)
        forwarded = await logging.async_post_mcp_tool_call_hook(
            kwargs=_actual_credits_kwargs(server=server),
            response_obj=result,
            start_time=NOW,
            end_time=NOW,
        )
        assert forwarded.content == result.content
        assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == pytest.approx(0.0006)
    assert len(store.writes) == 2
    assert store.writes[0][0] != store.writes[1][0]


@pytest.mark.parametrize("server", [None, "", 17])
@pytest.mark.asyncio
async def test_actual_logging_rejects_missing_or_non_string_server(server: object) -> None:
    store = FakeJobStore()
    logging = _logging_with_store(store)
    result = CallToolResult(content=_response([{"status": "completed", "creditsUsed": 2}]).mcp_tool_call_response)
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(server=server),
        response_obj=result,
        start_time=NOW,
        end_time=NOW,
    )
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    assert store.writes == []
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_pending_without_usage_preserves_original_content_and_costs_zero() -> None:
    store = FakeJobStore()
    response = _response([{"status": "scraping", "data": [{"markdown": "partial"}]}])
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert returned.mcp_tool_call_response == response.mcp_tool_call_response
    assert store.writes == []


@pytest.mark.asyncio
async def test_paginated_without_usage_preserves_full_logging_result_and_costs_zero() -> None:
    store = FakeJobStore()
    response = _response([{"status": "completed", "next": "/v2/crawl/job?skip=1", "data": []}])
    logging = _logging_with_store(store)
    result = CallToolResult(content=response.mcp_tool_call_response, structured_content={"data": [1, 2]})
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == response.mcp_tool_call_response
    assert forwarded.structured_content == {"data": [1, 2]}
    assert forwarded.is_error is not True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    assert store.writes == []


@pytest.mark.asyncio
async def test_terminal_without_usage_is_an_invoice_error_without_a_claim() -> None:
    store = FakeJobStore()
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(),
        response_obj=_response([{"status": "completed", "data": []}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)
    assert store.writes == []


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "scraping", "data": []},
        {"status": "completed", "next": "/v2/crawl/job?skip=1", "data": []},
    ],
)
@pytest.mark.asyncio
async def test_pending_with_configured_fallback_never_charges(payload: dict[str, object]) -> None:
    store = FakeJobStore()
    kwargs = _actual_credits_kwargs(
        tool_name="firecrawl_check_crawl_status",
        fallback={"firecrawl_check_crawl_status": 1},
    )
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=_response([payload]), start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert returned.mcp_tool_call_response == _response([payload]).mcp_tool_call_response
    assert store.writes == []


@pytest.mark.asyncio
async def test_terminal_configured_fallback_is_claimed_once_and_preserves_result() -> None:
    store = FakeJobStore()
    logger = module.MCPResponseCostLogger(job_store=store)
    kwargs = _actual_credits_kwargs(
        tool_name="firecrawl_check_crawl_status",
        fallback={"firecrawl_check_crawl_status": 1},
    )
    response = _response([{"status": "completed", "creditsUsed": 1, "data": []}])
    first = await logger.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW
    )
    repeated = await logger.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW
    )
    assert first.hidden_params.response_cost == pytest.approx(0.0003)
    assert repeated.hidden_params.response_cost == 0.0
    assert first.mcp_tool_call_response == response.mcp_tool_call_response
    assert repeated.mcp_tool_call_response == response.mcp_tool_call_response
    assert len(store.writes) == 1


@pytest.mark.asyncio
async def test_terminal_missing_usage_with_configured_fallback_is_an_error() -> None:
    store = FakeJobStore()
    kwargs = _actual_credits_kwargs(
        tool_name="firecrawl_check_crawl_status",
        fallback={"firecrawl_check_crawl_status": 1},
    )
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response([{"status": "completed", "data": []}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)
    assert store.writes == []


@pytest.mark.asyncio
async def test_configured_fallback_does_not_hide_an_invalid_supplied_field() -> None:
    store = FakeJobStore()
    kwargs = _actual_credits_kwargs(
        tool_name="firecrawl_check_crawl_status",
        fallback={"firecrawl_check_crawl_status": 1},
    )
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response([{"status": "completed", "creditsUsed": "2"}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)
    assert store.writes == []


@pytest.mark.asyncio
async def test_configured_fallback_does_not_hide_conflicting_supplied_totals() -> None:
    store = FakeJobStore()
    kwargs = _actual_credits_kwargs(
        tool_name="firecrawl_check_crawl_status",
        fallback={"firecrawl_check_crawl_status": 1},
    )
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response([
            {"status": "completed", "creditsUsed": 1},
            {"status": "completed", "creditsUsed": 2},
        ]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)
    assert store.writes == []


@pytest.mark.asyncio
async def test_meta_total_conflicts_with_content_when_meta_is_read_first() -> None:
    store = FakeJobStore()
    logging = _logging_with_store(store)
    result = CallToolResult(
        content=_response([{"status": "completed", "creditsUsed": 1}]).mcp_tool_call_response,
        meta={"creditsUsed": 2},
    )
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    assert store.writes == []
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_content_total_conflicts_with_meta_when_content_is_read_first() -> None:
    store = FakeJobStore()
    logging = _logging_with_store(store)
    result = CallToolResult(
        content=_response([
            {"status": "completed", "creditsUsed": 1},
            {"status": "completed", "creditsUsed": 1},
        ]).mcp_tool_call_response,
        meta={"creditsUsed": 2},
    )
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    assert store.writes == []
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_changed_repeated_terminal_total_is_an_error_and_never_reclaimed() -> None:
    store = FakeJobStore()
    logger = module.MCPResponseCostLogger(job_store=store)
    kwargs = _actual_credits_kwargs()
    first = await logger.async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response([{"status": "completed", "creditsUsed": 1}]),
        start_time=NOW,
        end_time=NOW,
    )
    changed = await logger.async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response([{"status": "completed", "creditsUsed": 2}]),
        start_time=NOW,
        end_time=NOW,
    )
    assert first.hidden_params.response_cost == pytest.approx(0.0003)
    _assert_invoice_error(changed)
    assert len(store.writes) == 1


@pytest.mark.parametrize("caller", [None, "", 17])
@pytest.mark.asyncio
async def test_actual_logging_rejects_missing_or_non_string_nested_caller(caller: object) -> None:
    store = FakeJobStore()
    returned = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(caller=caller),
        response_obj=_response([{"status": "completed", "creditsUsed": 2}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)
    assert store.writes == []


class FakeCoordinationRedis:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}

    async def async_set_cache(self, key: str, value: object, *, nx: bool, ttl: int) -> object | None:
        if nx and key in self.values:
            return None
        self.values[key] = value
        return True

    async def async_get_cache(self, key: str, *, raise_on_error: bool) -> object:
        return self.values.get(key)


@pytest.mark.asyncio
async def test_default_store_claims_terminal_crawl_once_on_the_proxy_coordination_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    redis = FakeCoordinationRedis()
    monkeypatch.setattr(proxy_server, "redis_usage_cache", redis)
    logger = module.MCPResponseCostLogger()
    response = _response([{"status": "completed", "total": 1, "creditsUsed": 1, "data": []}])
    first = await logger.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True), response_obj=response, start_time=NOW, end_time=NOW
    )
    repeated = await logger.async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert first.hidden_params.response_cost == pytest.approx(0.0003)
    assert first.mcp_tool_call_response == response.mcp_tool_call_response
    assert repeated.hidden_params.response_cost == 0.0
    assert len(redis.values) == 1


@pytest.mark.asyncio
async def test_terminal_crawl_without_coordination_redis_is_a_visible_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    returned = await module.MCPResponseCostLogger().async_post_mcp_tool_call_hook(
        kwargs=_credits_kwargs(idempotent=True),
        response_obj=_response([{"status": "completed", "creditsUsed": 1}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)


CRAWL_JOB_ID: Final = "00000000-0000-4000-8000-000000000001"
FINISHED_CRAWL: Final[dict[str, object]] = {
    "id": CRAWL_JOB_ID,
    "status": "completed",
    "total": 2,
    "completed": 2,
    "creditsUsed": 2,
    "next": None,
    "data": [],
}


def _job_server_kwargs(tool_name: str, *, claims_jobs: bool = True) -> dict[str, object]:
    polls: Final = tool_name == "firecrawl_check_crawl_status"
    return {
        "litellm_params": {"metadata": {"user_api_key_hash": "synthetic-key-hash"}},
        "mcp_tool_call_metadata": {
            "name": tool_name,
            "mcp_server_name": "firecrawl",
            "arguments": {"id": CRAWL_JOB_ID} if polls else {"url": "https://example.com", "limit": 2},
            "mcp_server_cost_info": {
                "response_cost_field": "creditsUsed",
                "credit_rate_usd": 0.0003,
                **({"idempotent_per_job": "firecrawl_check_crawl_status"} if claims_jobs else {}),
            },
        },
    }


async def _logged_cost(store: FakeJobStore, tool_name: str, payload: dict[str, object]) -> float:
    logging: Final = _logging_with_store(store)
    result: Final = CallToolResult(content=_response([payload]).mcp_tool_call_response)
    forwarded: Final = await logging.async_post_mcp_tool_call_hook(
        kwargs=_job_server_kwargs(tool_name), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.content == result.content
    return MCPCostCalculator.calculate_mcp_tool_call_cost(logging)


@pytest.mark.asyncio
async def test_crawl_that_returns_its_finished_job_and_later_polls_charge_the_job_once() -> None:
    store: Final = FakeJobStore()
    costs: Final = [
        await _logged_cost(store, "firecrawl_crawl", FINISHED_CRAWL),
        await _logged_cost(store, "firecrawl_check_crawl_status", FINISHED_CRAWL),
        await _logged_cost(store, "firecrawl_check_crawl_status", FINISHED_CRAWL),
    ]
    assert costs == [pytest.approx(0.0006), 0.0, 0.0]
    assert len(store.writes) == 1


@pytest.mark.asyncio
async def test_crawl_still_running_with_partial_usage_is_charged_at_the_terminal_poll_only() -> None:
    store: Final = FakeJobStore()
    running: Final = {**FINISHED_CRAWL, "status": "scraping", "completed": 1, "creditsUsed": 1}
    created: Final = await _logged_cost(store, "firecrawl_crawl", running)
    assert created == 0.0
    assert store.writes == []
    polled: Final = await _logged_cost(store, "firecrawl_check_crawl_status", FINISHED_CRAWL)
    assert polled == pytest.approx(0.0006)


@pytest.mark.parametrize(
    "payload",
    [
        {key: value for key, value in FINISHED_CRAWL.items() if key != "id"},
        {key: value for key, value in FINISHED_CRAWL.items() if key != "status"},
        {**FINISHED_CRAWL, "id": 17},
    ],
)
@pytest.mark.asyncio
async def test_crawl_usage_that_cannot_be_tied_to_a_job_is_an_invoice_error(payload: dict[str, object]) -> None:
    store: Final = FakeJobStore()
    returned: Final = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_job_server_kwargs("firecrawl_crawl"), response_obj=_response([payload]), start_time=NOW, end_time=NOW
    )
    _assert_invoice_error(returned)
    assert store.writes == []


@pytest.mark.asyncio
async def test_finished_crawl_is_an_invoice_error_when_the_claim_store_is_unavailable() -> None:
    returned: Final = await module.MCPResponseCostLogger(job_store=UnavailableJobStore()).async_post_mcp_tool_call_hook(
        kwargs=_job_server_kwargs("firecrawl_crawl"),
        response_obj=_response([FINISHED_CRAWL]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)


@pytest.mark.asyncio
async def test_crawl_creation_without_usage_on_a_job_server_costs_zero_and_claims_nothing() -> None:
    store: Final = FakeJobStore()
    response: Final = _response([{"success": True, "id": CRAWL_JOB_ID, "url": "/v2/crawl/job"}])
    returned: Final = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_job_server_kwargs("firecrawl_crawl"), response_obj=response, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert returned.mcp_tool_call_response == response.mcp_tool_call_response
    assert store.writes == []


@pytest.mark.asyncio
async def test_crawl_usage_is_charged_as_reported_on_a_server_that_claims_no_jobs() -> None:
    store: Final = FakeJobStore()
    returned: Final = await module.MCPResponseCostLogger(job_store=store).async_post_mcp_tool_call_hook(
        kwargs=_job_server_kwargs("firecrawl_crawl", claims_jobs=False),
        response_obj=_response([FINISHED_CRAWL]),
        start_time=NOW,
        end_time=NOW,
    )
    assert returned.hidden_params.response_cost == pytest.approx(0.0006)
    assert store.writes == []


@pytest.mark.asyncio
async def test_redis_constructor_failure_returns_visible_error_through_actual_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_constructor() -> None:
        raise RuntimeError("Redis client creation failed")

    monkeypatch.setattr(module, "RedisInvoiceJobStore", fail_constructor)
    logging = _logging_with_store()
    result = CallToolResult(content=_response([{"status": "completed", "creditsUsed": 2}]).mcp_tool_call_response)
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(), response_obj=result, start_time=NOW, end_time=NOW
    )
    assert forwarded.is_error is True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_extreme_finite_credit_conversion_cannot_overflow_to_infinite_usd() -> None:
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(idempotent=False, credit_rate=1e308),
        response_obj=_response([{"creditsUsed": 1e308}]),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)


@pytest.mark.asyncio
async def test_large_but_finite_credit_conversion_remains_valid_usd() -> None:
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(idempotent=False),
        response_obj=_response([{"creditsUsed": 1e308}]),
        start_time=NOW,
        end_time=NOW,
    )
    assert returned.hidden_params.response_cost == 3e304


_MATRIX_META_ABSENT: Final = object()
_MATRIX_ERROR: Final = object()


@pytest.mark.parametrize(
    ("meta", "meta_behavior"),
    [
        pytest.param(_MATRIX_META_ABSENT, "body", id="meta-absent"),
        pytest.param({"request_id": "request-1"}, "body", id="meta-unrelated"),
        pytest.param({"creditsUsed": 2}, "declared", id="meta-valid-declared-cost"),
        pytest.param({"creditsUsed": "2"}, "invalid", id="meta-wrong-type-cost"),
    ],
)
@pytest.mark.parametrize(
    ("content", "body_result"),
    [
        pytest.param([{"links": []}, {"links": []}], 0.0003, id="no-usage-fallback-once"),
        pytest.param([{"creditsUsed": 2}, {"links": []}], 0.0006, id="valid-then-no-usage"),
        pytest.param([{"links": []}, {"creditsUsed": "2"}], _MATRIX_ERROR, id="no-usage-then-wrong-type"),
        pytest.param([{"creditsUsed": 1}, {"creditsUsed": 2}], _MATRIX_ERROR, id="conflict-forward"),
        pytest.param([{"creditsUsed": 2}, {"creditsUsed": 1}], _MATRIX_ERROR, id="conflict-reversed"),
        pytest.param([{"markdown": "ok", "metadata": {"creditsUsed": 2}}], 0.0006, id="nested-valid-scrape-usage"),
        pytest.param([{"creditsUsed": 2}, {"creditsUsed": 2}], 0.0006, id="duplicate-identical-usage"),
        pytest.param("plain non-JSON prose", 0.0003, id="prose-with-valid-declared-meta"),
    ],
)
@pytest.mark.asyncio
async def test_metadata_body_fallback_decision_matrix(
    meta: object,
    meta_behavior: str,
    content: object,
    body_result: object,
) -> None:
    if meta_behavior == "body":
        expected = body_result
    elif meta_behavior == "declared" and body_result is not _MATRIX_ERROR:
        expected = 0.0006
    else:
        expected = _MATRIX_ERROR

    original_content = (
        [TextContent(type="text", text=content)]
        if isinstance(content, str)
        else _response(content).mcp_tool_call_response
    )
    result_args = {} if meta is _MATRIX_META_ABSENT else {"meta": meta}
    result = CallToolResult(content=original_content, **result_args)
    logging = _logging()
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(
            idempotent=False,
            tool_name="firecrawl_map",
            fallback={"firecrawl_map": 1},
        ),
        response_obj=result,
        start_time=NOW,
        end_time=NOW,
    )
    if expected is _MATRIX_ERROR:
        assert forwarded.is_error is True
        assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
        error_content = forwarded.content[0]
        assert isinstance(error_content, TextContent)
        assert json.loads(error_content.text) == EXPECTED_ERROR
    else:
        assert isinstance(expected, float)
        assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == pytest.approx(expected)
        assert forwarded.content == original_content
        assert forwarded.is_error is not True


@pytest.mark.parametrize(
    "payloads",
    [
        pytest.param([{"links": []}], id="no-body-usage-does-not-fall-back"),
        pytest.param([{"creditsUsed": 2}], id="valid-body-usage-does-not-outrank-raw-meta"),
    ],
)
@pytest.mark.asyncio
async def test_non_mapping_raw_meta_is_an_invoice_error(payloads: list[dict[str, object]]) -> None:
    kwargs = _actual_credits_kwargs(
        idempotent=False,
        tool_name="firecrawl_map",
        fallback={"firecrawl_map": 1},
    )
    kwargs[module._RAW_RESULT_META] = ["not-a-mapping"]
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=kwargs,
        response_obj=_response(payloads),
        start_time=NOW,
        end_time=NOW,
    )
    _assert_invoice_error(returned)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"status": "scraping", "data": [{"markdown": "partial"}]}, id="pending-scraping"),
        pytest.param({"status": "completed", "next": "/v2/crawl/job?skip=1", "data": []}, id="paginated"),
    ],
)
@pytest.mark.asyncio
async def test_unrelated_meta_preserves_pending_and_paginated_results(payload: dict[str, object]) -> None:
    store = FakeJobStore()
    response = _response([payload])
    logging = _logging_with_store(store)
    result = CallToolResult(
        content=response.mcp_tool_call_response,
        structured_content={"data": [1, 2]},
        meta={"request_id": "request-1"},
    )
    forwarded = await logging.async_post_mcp_tool_call_hook(
        kwargs=_actual_credits_kwargs(
            tool_name="firecrawl_check_crawl_status",
            fallback={"firecrawl_check_crawl_status": 1},
        ),
        response_obj=result,
        start_time=NOW,
        end_time=NOW,
    )
    assert forwarded.content == response.mcp_tool_call_response
    assert forwarded.structured_content == {"data": [1, 2]}
    assert forwarded.is_error is not True
    assert MCPCostCalculator.calculate_mcp_tool_call_cost(logging) == 0.0
    assert store.writes == []


# --- Realistic provider responses -------------------------------------------
# Shapes follow the deployed Firecrawl API (KubeTEE-AI/firecrawl v2.11.900-kubetee.2,
# apps/api/src/controllers/v2/scrape.ts and search.ts) as relayed by
# firecrawl-mcp-server v3.42.0 (src/server.ts scrape tool: structuredText of the
# SDK document; src/core-http-error.ts and the tool wrapper for failed requests).

FIRECRAWL_SCRAPE_DOCUMENT: Final[dict[str, object]] = {
    "markdown": "# Example Domain\n\nThis domain is for use in documentation examples.",
    "metadata": {
        "title": "Example Domain",
        "language": "en",
        "sourceURL": "https://example.com",
        "url": "https://example.com/",
        "statusCode": 200,
        "contentType": "text/html",
        "proxyUsed": "basic",
        "creditsUsed": 1,
        "concurrencyLimited": False,
    },
}
# The self-hosted v2 scrape schema is strict and has no `maxAge` (the index cache
# is SaaS-only), so `maxAge: 0` is a 400 BAD_REQUEST that the MCP server relays as
# an MCP error result.
FIRECRAWL_LIVE_SCRAPE_REFUSED: Final = (
    "Unrecognized key in body -- please review the v2 API documentation for request body changes"
)
FIRECRAWL_SEARCH_WITH_SCRAPE: Final[dict[str, object]] = {
    "web": [
        {
            "url": "https://example.com/a",
            "title": "A",
            "description": "first",
            "markdown": "page a",
            "metadata": {"statusCode": 200, "creditsUsed": 1},
        },
        {
            "url": "https://example.com/b",
            "title": "B",
            "description": "second",
            "markdown": "page b",
            "metadata": {"statusCode": 200, "creditsUsed": 1},
        },
    ],
    "creditsUsed": 4,
}


def _firecrawl_kwargs(tool_name: str, *, fallback: object = None) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"user_api_key_hash": "synthetic-key-hash"}},
        "mcp_tool_call_metadata": {
            "name": tool_name,
            "mcp_server_name": "firecrawl",
            "arguments": {"url": "https://example.com"},
            "mcp_server_cost_info": {
                "response_cost_field": "creditsUsed",
                "credit_rate_usd": 0.0003,
                "idempotent_per_job": "firecrawl_check_crawl_status",
                **({"fallback_credits_by_tool": fallback} if fallback is not None else {}),
            },
        },
    }


def _desearch_kwargs(tool_name: str = "x-search") -> dict[str, object]:
    return {
        "mcp_tool_call_metadata": {
            "name": tool_name,
            "mcp_server_name": "desearch",
            "arguments": {"query": "bittensor"},
            "mcp_server_cost_info": {"response_cost_field": "cost_usd"},
        }
    }


async def _through_logging(
    kwargs: dict[str, object], result: CallToolResult, store: FakeJobStore | None = None
) -> tuple[CallToolResult, float]:
    logging: Final = _logging_with_store(store or FakeJobStore())
    forwarded: Final = await logging.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=result, start_time=NOW, end_time=NOW
    )
    return forwarded, MCPCostCalculator.calculate_mcp_tool_call_cost(logging)


def _structured_result(payload: dict[str, object]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, indent=2))],
        structured_content=payload,
    )


@pytest.mark.asyncio
async def test_scrape_served_without_max_age_is_billed_from_the_document_metadata() -> None:
    result = _structured_result(FIRECRAWL_SCRAPE_DOCUMENT)
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_scrape"), result)
    assert cost == pytest.approx(0.0003)
    assert forwarded.content == result.content
    assert forwarded.structured_content == FIRECRAWL_SCRAPE_DOCUMENT
    assert forwarded.is_error is not True


@pytest.mark.asyncio
async def test_live_scrape_refused_by_the_provider_returns_the_provider_error_and_costs_nothing() -> None:
    text = f"Tool 'firecrawl_scrape' execution failed: {FIRECRAWL_LIVE_SCRAPE_REFUSED}"
    structured = {"success": False, "error": {"code": "BAD_REQUEST", "status": 400, "message": FIRECRAWL_LIVE_SCRAPE_REFUSED}}
    result = CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=structured, is_error=True
    )
    store = FakeJobStore()
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_scrape"), result, store)
    assert cost == 0.0
    assert forwarded.is_error is True
    assert forwarded.content == [TextContent(type="text", text=text)]
    assert forwarded.structured_content == structured
    assert store.writes == []


@pytest.mark.asyncio
async def test_live_scrape_that_succeeds_is_billed_like_a_cached_one() -> None:
    document = {**FIRECRAWL_SCRAPE_DOCUMENT, "metadata": {**FIRECRAWL_SCRAPE_DOCUMENT["metadata"], "cacheState": "miss"}}  # pyright: ignore[reportGeneralTypeIssues]
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_scrape"), _structured_result(document))
    assert cost == pytest.approx(0.0003)
    assert forwarded.is_error is not True


@pytest.mark.asyncio
async def test_search_with_scrape_options_bills_the_top_level_total_not_the_per_result_costs() -> None:
    result = _structured_result(FIRECRAWL_SEARCH_WITH_SCRAPE)
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_search"), result)
    assert cost == pytest.approx(4 * 0.0003)
    assert forwarded.content == result.content
    assert forwarded.is_error is not True


@pytest.mark.asyncio
async def test_top_level_total_takes_precedence_over_document_metadata_in_the_same_payload() -> None:
    payload = {"creditsUsed": 3, "metadata": {"creditsUsed": 1}, "markdown": "x"}
    _, cost = await _through_logging(_firecrawl_kwargs("firecrawl_scrape"), _structured_result(payload))
    assert cost == pytest.approx(3 * 0.0003)


@pytest.mark.asyncio
async def test_search_without_any_total_is_still_refused() -> None:
    payload = {key: value for key, value in FIRECRAWL_SEARCH_WITH_SCRAPE.items() if key != "creditsUsed"}
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_search"), _structured_result(payload))
    assert cost == 0.0
    assert forwarded.is_error is True
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_two_conflicting_totals_are_refused() -> None:
    result = CallToolResult(
        content=[
            TextContent(type="text", text=json.dumps({**FIRECRAWL_SEARCH_WITH_SCRAPE, "creditsUsed": 4})),
            TextContent(type="text", text=json.dumps({**FIRECRAWL_SEARCH_WITH_SCRAPE, "creditsUsed": 6})),
        ]
    )
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_search"), result)
    assert cost == 0.0
    assert forwarded.is_error is True


@pytest.mark.parametrize("credits", [-1, float("nan"), "1", None, True])
@pytest.mark.asyncio
async def test_invalid_cost_on_a_successful_scrape_is_still_refused(credits: object) -> None:
    payload = {**FIRECRAWL_SCRAPE_DOCUMENT, "metadata": {"creditsUsed": credits}}
    result = CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))])
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_scrape"), result)
    assert cost == 0.0
    assert forwarded.is_error is True
    content = forwarded.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == EXPECTED_ERROR


@pytest.mark.asyncio
async def test_missing_cost_with_a_configured_fallback_is_billed_and_logged_without_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_link = "https://example.com/private-path-in-response"
    result = _structured_result({"links": [secret_link], "id": "map-1"})
    with caplog.at_level("WARNING", logger="litellm.mcp_provider_costs"):
        forwarded, cost = await _through_logging(
            _firecrawl_kwargs("firecrawl_map", fallback={"firecrawl_map": 1}), result
        )
    assert cost == pytest.approx(0.0003)
    assert forwarded.content == result.content
    messages = [record.getMessage() for record in caplog.records]
    assert any("fallback" in message and "firecrawl/firecrawl_map" in message for message in messages)
    assert all(secret_link not in message for message in messages)


@pytest.mark.asyncio
async def test_provider_error_never_bills_the_configured_fallback() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="Tool 'firecrawl_map' execution failed: timeout")], is_error=True
    )
    forwarded, cost = await _through_logging(_firecrawl_kwargs("firecrawl_map", fallback={"firecrawl_map": 1}), result)
    assert cost == 0.0
    assert forwarded.content == result.content
    assert forwarded.is_error is True


@pytest.mark.asyncio
async def test_provider_error_on_a_crawl_poll_claims_nothing() -> None:
    store = FakeJobStore()
    kwargs = _firecrawl_kwargs("firecrawl_check_crawl_status")
    metadata = module._mapping(kwargs["mcp_tool_call_metadata"]) or {}
    kwargs["mcp_tool_call_metadata"] = {**metadata, "arguments": {"id": CRAWL_JOB_ID}}
    result = CallToolResult(
        content=[TextContent(type="text", text="Tool 'firecrawl_check_crawl_status' execution failed: Job not found")],
        is_error=True,
    )
    forwarded, cost = await _through_logging(kwargs, result, store)
    assert cost == 0.0
    assert forwarded.content == result.content
    assert store.writes == []


@pytest.mark.asyncio
async def test_provider_error_bills_what_the_provider_itself_reported() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="Error: the page could not be fetched")],
        meta={"cost_usd": 0.0005},
        is_error=True,
    )
    forwarded, cost = await _through_logging(_desearch_kwargs("fetch"), result)
    assert cost == pytest.approx(0.0005)
    assert forwarded.content == result.content
    assert forwarded.is_error is True


@pytest.mark.asyncio
async def test_blocked_page_error_from_desearch_is_returned_unchanged_and_free() -> None:
    text = "Error: Request failed with status code 403 (linkedin.com blocks automated access)"
    result = CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
    forwarded, cost = await _through_logging(_desearch_kwargs("extract"), result)
    assert cost == 0.0
    assert forwarded.content == [TextContent(type="text", text=text)]
    assert forwarded.is_error is True


@pytest.mark.parametrize("reported", [-0.001, "0.001", float("nan"), True])
@pytest.mark.asyncio
async def test_provider_error_with_an_unusable_cost_is_returned_unchanged_and_free(reported: object) -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="Error: upstream failure")], meta={"cost_usd": reported}, is_error=True
    )
    forwarded, cost = await _through_logging(_desearch_kwargs(), result)
    assert cost == 0.0
    assert forwarded.content == result.content
    assert forwarded.is_error is True


@pytest.mark.asyncio
async def test_desearch_success_with_meta_cost_is_billed() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="1. @bittensor: a post")], meta={"cost_usd": EXAMPLE_COST}
    )
    forwarded, cost = await _through_logging(_desearch_kwargs(), result)
    assert cost == EXAMPLE_COST
    assert forwarded.content == result.content


@pytest.mark.asyncio
async def test_provider_error_flag_applies_to_the_callback_directly() -> None:
    kwargs = {**_desearch_kwargs(), module._PROVIDER_ERROR: True}
    response = MCPPostCallResponseObject(
        mcp_tool_call_response=[TextContent(type="text", text="Error: upstream failure")], hidden_params={}
    )
    returned = await module.proxy_handler_instance.async_post_mcp_tool_call_hook(
        kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW
    )
    assert returned.hidden_params.response_cost == 0.0
    assert returned.mcp_tool_call_response == response.mcp_tool_call_response
