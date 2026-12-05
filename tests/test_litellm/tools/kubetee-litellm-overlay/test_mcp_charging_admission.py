"""Budget admission for MCP servers priced by the provider's own invoice.

LiteLLM 1.112 skips the budget check for an MCP tool call it classifies as free
(``is_zero_cost_mcp_tool_call``), and it only knows static prices
(``default_cost_per_query`` / ``tool_name_to_cost_per_query``). Firecrawl and
Desearch are priced from the response (``response_cost_field``), so without the
overlay an exhausted team could keep calling them. These tests load the exact
Fleet ``mcp_info`` shapes through the real config loader and drive the real
admission predicate.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, cast

import pytest

from litellm.proxy.auth import auth_checks
from litellm.proxy.mcp_server import mcp_server_manager as manager_module
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager

_MODULE_PATH: Final = (
    Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/kubetee_mcp_provider_costs.py"
)
_SPEC: Final = importlib.util.spec_from_file_location("kubetee_mcp_provider_costs", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
module: Final = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = module
_SPEC.loader.exec_module(module)

# The mcp_info blocks deployed in fleet-kubetee litellm/{staging,production}/values.yaml.
FIRECRAWL: Final = {
    "url": "http://firecrawl-mcp.firecrawl.svc.cluster.local:3000/v2/mcp",
    "transport": "http",
    "mcp_info": {
        "mcp_server_cost_info": {
            "response_cost_field": "creditsUsed",
            "credit_rate_usd": 0.0003,
            "fallback_credits_by_tool": {"firecrawl_map": 1},
        }
    },
}
DESEARCH: Final = {
    "url": "https://mcp.desearch.ai/mcp",
    "transport": "http",
    "mcp_info": {"mcp_server_cost_info": {"response_cost_field": "cost_usd"}},
}
TAOSTATS: Final = {
    "url": "https://mcp.taostats.io",
    "transport": "http",
    "mcp_info": {"mcp_server_cost_info": {"default_cost_per_query": 0.01}},
}
FREE: Final = {"url": "https://free.example.com/mcp", "transport": "http"}


# The config loader leaves a background task that does not end on cancellation, so a per-test loop
# (pytest-asyncio) never finishes its teardown. One private loop, never closed, keeps the tests synchronous.
_LOOP: Final = asyncio.new_event_loop()


def _install(monkeypatch: pytest.MonkeyPatch, servers: Mapping[str, Mapping[str, object]]) -> None:
    # OAuth metadata discovery and DCR hydration only do network/DB I/O for auth; they do not touch pricing.
    monkeypatch.setattr(MCPServerManager, "prime_oauth_metadata_discovery_for_servers", lambda self, servers: None)

    async def _no_dcr(self: MCPServerManager, servers: object = None) -> None:
        return None

    monkeypatch.setattr(MCPServerManager, "hydrate_config_servers_dcr_clients", _no_dcr)
    manager: Final = MCPServerManager()
    _LOOP.run_until_complete(
        manager.load_servers_from_config(
            {name: cast(MCPServerConfig, dict(config)) for name, config in servers.items()}  # cast-ok: Fleet YAML
        )
    )
    monkeypatch.setattr(manager_module, "global_mcp_server_manager", manager)


def _rest(name: str) -> tuple[str, dict[str, object]]:
    return "/mcp-rest/tools/call", {"name": name, "arguments": {}}


def _jsonrpc(name: str) -> tuple[str, dict[str, object]]:
    return "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}}}


def _server_id(manager_name: str) -> str:
    server = manager_module.global_mcp_server_manager.get_mcp_server_by_identifier(manager_name)
    assert server is not None, manager_name
    return server.server_id


@pytest.mark.parametrize("shape", [_rest, _jsonrpc])
@pytest.mark.parametrize("tool", ["firecrawl-firecrawl_search", "firecrawl-firecrawl_map", "desearch-web_search"])
def test_response_priced_tools_stay_budget_checked_next_to_static_prices(
    monkeypatch: pytest.MonkeyPatch, shape: Callable[[str], tuple[str, dict[str, object]]], tool: str
) -> None:
    _install(monkeypatch, {"firecrawl": FIRECRAWL, "desearch": DESEARCH, "taostats": TAOSTATS})
    route, body = shape(tool)
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is False


@pytest.mark.parametrize("tool", ["firecrawl-firecrawl_search", "desearch-web_search"])
def test_response_priced_tools_stay_budget_checked_without_any_static_price(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    # Upstream's shortcut: when no server has a static price, every call is free.
    _install(monkeypatch, {"firecrawl": FIRECRAWL, "desearch": DESEARCH, "free": FREE})
    route, body = _rest(tool)
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is False


def test_response_priced_server_addressed_by_rest_server_id_stays_budget_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, {"firecrawl": FIRECRAWL, "free": FREE})
    body: Final = {"name": "firecrawl_search", "server_id": _server_id("firecrawl"), "arguments": {}}
    assert auth_checks.is_zero_cost_mcp_tool_call(route="/mcp-rest/tools/call", request_body=body) is False


def test_statically_priced_tool_stays_budget_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, {"firecrawl": FIRECRAWL, "taostats": TAOSTATS})
    route, body = _rest("taostats-get_price")
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is False


def test_free_server_stays_free_next_to_response_priced_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Positive control: the overlay must not make an unpriced server billable.
    _install(monkeypatch, {"firecrawl": FIRECRAWL, "desearch": DESEARCH, "free": FREE})
    route, body = _rest("free-lookup")
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is True


def test_only_free_servers_keep_upstream_zero_cost_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, {"free": FREE})
    route, body = _rest("free-lookup")
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is True


@pytest.mark.parametrize("field", ["", "   ", 7, ["cost_usd"]])
def test_malformed_response_cost_field_is_charging(monkeypatch: pytest.MonkeyPatch, field: object) -> None:
    # A malformed invoice configuration fails visibly at billing time; admission must not treat it as free.
    broken: Final = {**DESEARCH, "mcp_info": {"mcp_server_cost_info": {"response_cost_field": field}}}
    _install(monkeypatch, {"desearch": broken, "free": FREE})
    route, body = _rest("desearch-web_search")
    assert auth_checks.is_zero_cost_mcp_tool_call(route=route, request_body=body) is False


def test_classification_patch_is_installed_once() -> None:
    from litellm.proxy.mcp_server import cost_calculator

    assert getattr(cost_calculator.mcp_server_charges_for_tool_calls, "_kubetee_response_priced", False)
    assert getattr(auth_checks._server_free_price_for, "_kubetee_response_priced", False)
    module._install_response_priced_admission()
    assert not getattr(cost_calculator.mcp_server_charges_for_tool_calls.__wrapped__, "_kubetee_response_priced", False)
    assert not getattr(auth_checks._server_free_price_for.__wrapped__, "_kubetee_response_priced", False)
