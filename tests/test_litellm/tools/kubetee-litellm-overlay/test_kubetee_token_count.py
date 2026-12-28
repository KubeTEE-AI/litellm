# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Token counts are computed on the gateway: every count route answers with the local estimate.

The real proxy app and router, with the overlay's sitecustomize hooks, and a local TLS server that records
every connection.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # test-quality-ok: the support modules beside this file

import backend_pin_support as support  # noqa: E402
from content_filter_support import MASTER_KEY, call, load_overlay  # noqa: E402
from tls_provider_support import Provider  # noqa: E402

load_overlay()

import kubetee_token_count  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.custom_httpx import http_handler  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

TEXT = "a lighthouse at dusk"
KEY = "unit-test-" + "key"
ROWS = {
    "openai": {"model": "openai/served-model", "api_base": "{url}/v1"},
    "anthropic": {"model": "anthropic/served-model", "api_base": "{url}"},
    "mistral": {"model": "mistral/served-model", "api_base": "{url}/v1"},
    "xai": {"model": "xai/served-model", "api_base": "{url}/v1"},
    "gemini": {"model": "gemini/served-model", "api_base": "{url}"},
    "azure_ai": {"model": "azure_ai/claude-served", "api_base": "{url}/anthropic"},
    "bedrock": {"model": "bedrock/anthropic.claude-served-v1:0", "aws_bedrock_runtime_endpoint": "{url}",
                "aws_region_name": "us-east-1", "aws_access_key_id": KEY, "aws_secret_access_key": KEY},
}
# The token counter modules of the pinned LiteLLM.
KNOWN_COUNTERS = {
    "anthropic.count_tokens.token_counter", "azure_ai.anthropic.count_tokens.token_counter",
    "bedrock.count_tokens.bedrock_token_counter", "deepseek.count_tokens.token_counter", "gemini.common_utils",
    "mistral.count_tokens.token_counter", "openai.responses.count_tokens.token_counter", "vertex_ai.common_utils",
    "xai.count_tokens.token_counter",
}
MESSAGES = {"messages": [{"role": "user", "content": TEXT}]}
ROUTES = {
    "messages": ("/v1/messages/count_tokens", MESSAGES),
    "responses": ("/v1/responses/input_tokens", {"input": TEXT}),
    "utils": ("/utils/token_counter?call_endpoint=true", MESSAGES),
    "utils-prompt": ("/utils/token_counter?call_endpoint=true", {"prompt": TEXT}),
    "google": ("/v1beta/models/{row}:countTokens", {"contents": [{"role": "user", "parts": [{"text": TEXT}]}]}),
}


def model_row(name: str, url: str) -> dict:
    params = {key: value.format(url=url) for key, value in ROWS[name].items()}
    if name != "bedrock":
        params["api_key"] = KEY
    return {"model_name": name, "litellm_params": params, "model_info": {"id": f"row-{name}", "token_count_framing": 0}}


@pytest.fixture
def provider(monkeypatch, tmp_path):
    authority = support.Authority(tmp_path)
    server = Provider(authority, "provider.example.test")
    monkeypatch.setattr(litellm, "ssl_verify", str(authority.ca_file))
    monkeypatch.setattr(http_handler, "_ssl_context_cache", {})
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[model_row(name, server.url) for name in ROWS]))
    yield server
    server.close()
    litellm.in_memory_llm_clients_cache.flush_cache()


async def count(route: str, row: str) -> httpx.Response:
    path, body = ROUTES[route]
    return await call("POST", path.format(row=row), json={"model": row, **body})


@on_module_loop
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("row", ROWS)
async def test_a_count_is_answered_without_a_connection(provider, row, route):
    response = await count(route, row)
    assert (provider.connections, provider.requests) == (0, [])
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer.get("litellm_count_source", answer.get("count_source")) == "local_estimate", answer
    counted = answer.get("input_tokens", answer.get("totalTokens", answer.get("total_tokens")))
    assert 0 < counted < 100, answer


# ---------------------------------------------------------------- each layer on its own


def without_the_routes_layer(monkeypatch) -> None:
    monkeypatch.setattr(proxy_server, "_count_request_tokens", proxy_server._count_request_tokens.__wrapped__)


def without_the_clients_layer(monkeypatch) -> None:
    for client in (httpx.Client, httpx.AsyncClient):
        monkeypatch.setattr(client, "send", client.send.__wrapped__)


@on_module_loop
@pytest.mark.parametrize("row", ["openai", "anthropic", "mistral", "azure_ai", "bedrock"])
async def test_the_client_layer_answers_on_its_own(provider, monkeypatch, row):
    without_the_routes_layer(monkeypatch)
    response = await count("messages", row)
    assert provider.connections == 0
    assert response.json()["litellm_count_source"] == "local_estimate", response.text


# ---------------------------------------------------------------- pass-through routes and SDK functions


@pytest.fixture
def pass_through(provider, monkeypatch):
    for name, value in {
        "ANTHROPIC_API_BASE": provider.url, "GEMINI_API_BASE": provider.url, "MISTRAL_API_BASE": provider.url,
        "OPENAI_API_BASE": provider.url, "ANTHROPIC_API_KEY": KEY, "GEMINI_API_KEY": KEY, "MISTRAL_API_KEY": KEY,
        "OPENAI_API_KEY": KEY,
    }.items():
        monkeypatch.setenv(name, value)
    return provider


@on_module_loop
@pytest.mark.parametrize("path", [
    "/anthropic/v1/messages/count_tokens",
    "/gemini/v1beta/models/served-model:countTokens",
    "/mistral/v1/responses/input_tokens",
    "/openai_passthrough/v1/responses/input_tokens",
    "/bedrock/v1/messages/count_tokens",
    "/bedrock/model/bedrock/count-tokens",
])
async def test_a_count_on_a_pass_through_route_names_the_count_routes(pass_through, path):
    # The gateway key, in each header these routes read.
    response = await call("POST", path, headers={"x-goog-api-key": MASTER_KEY},
                          json={"model": "bedrock", "max_tokens": 1, **MESSAGES})
    assert pass_through.connections == 0
    assert response.status_code == 400 and "/v1/messages/count_tokens" in response.text, response.text


@on_module_loop
async def test_a_pass_through_route_relays_a_chat_call(pass_through):
    response = await call("POST", "/mistral/v1/chat/completions", json={"model": "served-model", **MESSAGES})
    assert response.status_code == 200, response.text
    assert [path for path, _ in pass_through.requests] == ["/v1/chat/completions"]


@on_module_loop
async def test_the_sdk_count_functions_are_local(provider):
    from litellm.llms.anthropic.prompt_cache_prediction import count_prompt_tokens

    counted = await litellm.acount_tokens(model="openai/served-model", api_base=f"{provider.url}/v1", api_key=KEY, **MESSAGES)
    assert counted.tokenizer_type == "local_tokenizer" and 0 < counted.total_tokens < 100
    body = {"max_tokens": 1, **MESSAGES}
    assert await count_prompt_tokens("served-model", KEY, body, api_base=provider.url) is None  # "not available"
    assert provider.connections == 0


@pytest.mark.parametrize(("path", "counts"), [
    ("/v1/messages/count_tokens", True), ("/v1/messages/count_tokens/", True), ("/v1/messages/count-tokens", True),
    ("/v1beta/models/m:countTokens", True), ("/v1/projects/p/models/count-tokens:rawPredict", True),
    ("/model/m/count-tokens", True), ("/v1/responses/input_tokens", True), ("/v1/tokenize-text", True),
    ("/v1/messages", False), ("/v1/responses", False), ("/v1/responses/r-1/input_items", False),
    ("/v1/chat/completions", False), ("/v1beta/models/m:generateContent", False), ("/", False), ("", False),
])
def test_which_paths_are_a_count(path, counts):
    assert kubetee_token_count.is_count_path(path) is counts


# ---------------------------------------------------------------- the check before the start


def test_the_start_check_passes_and_leaves_the_router_alone(monkeypatch):
    router = object()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    kubetee_token_count.assert_installed()
    assert proxy_server.llm_router is router


@pytest.mark.parametrize(("remove", "named"), [
    (without_the_routes_layer, "_count_request_tokens"), (without_the_clients_layer, "httpx.Client.send"),
])
def test_the_start_check_refuses_a_missing_layer(monkeypatch, remove, named):
    remove(monkeypatch)
    with pytest.raises(RuntimeError, match=f"not installed on .*{named}"):
        kubetee_token_count.assert_installed()


def replace_count(monkeypatch, count) -> None:
    setattr(count, "_kubetee_token_count", True)
    monkeypatch.setattr(proxy_server, "_count_request_tokens", count)


def test_the_start_check_refuses_another_count_function(monkeypatch):
    original = proxy_server._count_request_tokens.__wrapped__

    async def other_value(*, call_endpoint, **kwargs):
        return await original(**kwargs, call_endpoint=True)

    replace_count(monkeypatch, other_value)
    with pytest.raises(RuntimeError, match=r"the count of the probe row fails: .*computed on this gateway"):
        kubetee_token_count.assert_installed()

    async def renamed(*, other_name, **kwargs):
        raise AssertionError("not called")

    replace_count(monkeypatch, renamed)
    with pytest.raises(RuntimeError, match="no longer takes call_endpoint"):
        kubetee_token_count.assert_installed()


def test_the_start_check_refuses_another_count_source(monkeypatch):
    original = proxy_server._count_request_tokens.__wrapped__

    async def other_source(*, call_endpoint, **kwargs):
        counted = await original(**kwargs, call_endpoint=False)
        return counted.model_copy(update={"count_source": "provider"})

    replace_count(monkeypatch, other_source)
    with pytest.raises(RuntimeError, match="comes from provider"):
        kubetee_token_count.assert_installed()


def test_the_token_counters_of_the_pinned_litellm_are_known():
    """A counter that a new LiteLLM release adds is reviewed before the pin moves."""
    from litellm.llms.base_llm.base_utils import BaseTokenCounter

    root = Path(inspect.getfile(litellm)).parent
    for source in (root / "llms").rglob("*.py"):
        if "(BaseTokenCounter)" in source.read_text(encoding="utf-8"):
            importlib.import_module(".".join(("litellm", *source.relative_to(root).with_suffix("").parts)))
    counters = {counter.__module__.removeprefix("litellm.llms.") for counter in BaseTokenCounter.__subclasses__()}
    assert {name for name in counters if not name.startswith("test")} == KNOWN_COUNTERS
