# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Trust boundary shared by all models on RedPill's TEE-only endpoint."""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import ssl
import sys
from pathlib import Path
from unittest.mock import Mock

import certifi
import httpx
import openai
import pytest

# redpill_tee imports its sibling kubetee_redpill_receipts.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"))
SPEC = importlib.util.spec_from_file_location(
    "redpill_tee",
    Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/redpill_tee.py",
)
assert SPEC and SPEC.loader
sys.path.insert(0, str(Path(SPEC.origin).parent))  # redpill_tee imports sibling overlay modules by name
redpill_tee = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = redpill_tee
SPEC.loader.exec_module(redpill_tee)


def context(client: openai.OpenAI | openai.AsyncOpenAI) -> ssl.SSLContext:
    return client._client._transport._pool._ssl_context


def params():
    return {"model_info": {
        "id": "db-id", "tags": ["origin=redpill", "tee"],
        "allow_fail_open": False, "access_groups": ["origin-redpill-models"],
        "upstream_tracking": "receipt-forwarded-unverified",
    }}


def redpill_deployment_model_info(**overrides):
    return {**params()["model_info"], **overrides}


def redpill_deployment_values(**overrides):
    return {
        "model": "openai/qwen/qwen3.8-27b",
        "api_base": redpill_tee.TEE_API_BASE,
        "api_key": "os.environ/REDPILL_API_KEY",
        "num_retries": 0, **params(), **overrides,
    }


def redpill_deployment(**overrides):
    from litellm.types.router import Deployment
    return Deployment(model_name="qwen/qwen3.8-27b",
        litellm_params=redpill_deployment_values(**overrides),
        model_info=overrides.pop("model_info", None) or params()["model_info"],
    )


def close(client):
    if isinstance(client, openai.AsyncOpenAI):
        asyncio.run(client.close())
    else:
        client.close()


@pytest.fixture
def encrypt(monkeypatch):
    module = importlib.import_module("litellm.proxy.common_utils.encrypt_decrypt_utils")
    monkeypatch.setattr(module, "get_salt_key", lambda: "unit-key")
    monkeypatch.setattr(module, "_get_encryption_algorithm", lambda: "aes-256-gcm")
    return module


def test_qwen_client_has_certifi_web_pki_without_eastwest_mtls():
    client = redpill_tee.build_redpill_tee_client(
        is_async=True, api_base=redpill_tee.TEE_API_BASE,
        model="qwen/qwen3.8-27b", api_key="unit-key", litellm_params=params(),
    )
    # RedPill rows get the receipt-capturing subclass of the plain httpx transport (kubetee_redpill_receipts).
    assert type(client._client._transport).__name__ == "ReceiptCapturingTransport"
    assert isinstance(client._client._transport, httpx.AsyncHTTPTransport)
    tls = context(client)
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    expected = ssl.create_default_context(cafile=certifi.where())
    assert tls.cert_store_stats()["x509_ca"] == expected.cert_store_stats()["x509_ca"]
    assert not tls.cert_store_stats().get("x509_client", 0)
    assert client.api_key == "unit-key"
    close(client)


@pytest.mark.parametrize("model_name", ["qwen/qwen3.8-27b", "z-ai/glm-5.3", "future/tee-2"])
def test_endpoint_supports_future_tee_models_without_name_switch(model_name):
    assert redpill_tee.resolve_redpill_api_base(params(), redpill_tee.TEE_API_BASE, model=model_name)


@pytest.mark.parametrize("url", [
    "https://api.redpill.ai/v1", "https://redpill.ai/v1",
    "https://tee.redpill.ai.evil.example/v1", "https://tee.redpill.ai@evil.example/v1",
    "https://tee.redpill.ai:444/v1", "http://tee.redpill.ai/v1",
    "https://tee.redpill.ai/v1?next=internal", "https://tee.redpill.ai/v1#next=internal",
    "https://tee.redpill.ai:bad/v1", "https://tee.redpill.ai//v1", "https://tee.redpill.ai/",
])
def test_no_unverified_tee_fallback(url):
    with pytest.raises(ValueError, match="TEE-only"):
        redpill_tee.resolve_redpill_api_base(params(), url)


@pytest.mark.parametrize("url", [redpill_tee.TEE_API_BASE, redpill_tee.TEE_API_BASE + "/", "https://tee.redpill.ai:443/v1"])
def test_endpoint_accepts_only_safe_equivalent_url(url):
    assert redpill_tee.resolve_redpill_api_base(params(), url) == url


def test_real_adapter_builds_isolated_client_only_for_valid_tags():
    redpill_tee.apply_redpill_tee_trust()
    from litellm.llms.openai.openai import OpenAIChatCompletion
    provider = OpenAIChatCompletion()
    client = provider._get_openai_client(
        is_async=True, api_base=redpill_tee.TEE_API_BASE,
        litellm_params=params(), api_key="unit-key", model="qwen/qwen3.8-27b",
    )
    # RedPill rows get the receipt-capturing subclass of the plain httpx transport (kubetee_redpill_receipts).
    assert type(client._client._transport).__name__ == "ReceiptCapturingTransport"
    assert isinstance(client._client._transport, httpx.AsyncHTTPTransport)
    assert not client._client._transport._pool._ssl_context.cert_store_stats().get("x509_client", 0)
    close(client)
    for litellm_params in (None, {}, {"litellm_metadata": {"model_info": {"tags": ["default"]}}}):
        with pytest.raises(ValueError, match="TEE-only"):
            provider._get_openai_client(
                is_async=True, api_base=redpill_tee.TEE_API_BASE,
                litellm_params=litellm_params, api_key="unit-key", model="qwen/qwen3.8-27b",
            )


def test_async_and_sync_transport_methods_use_independent_clients():
    clients = [redpill_tee.build_redpill_tee_client(
        is_async=is_async, api_base="https://tee.redpill.ai:443/v1/",
        api_key="unit-key", litellm_params=params(),
    ) for is_async in (True, False)]
    assert type(clients[0]._client._transport).__name__ == "ReceiptCapturingTransport"
    assert type(clients[1]._client._transport).__name__ == "UncoveredSyncTransport"
    assert isinstance(clients[0]._client._transport, httpx.AsyncHTTPTransport)
    assert isinstance(clients[1]._client._transport, httpx.HTTPTransport)
    for client in clients:
        assert client._base_url.host == "tee.redpill.ai"
        assert client._base_url.path == "/v1/"
        assert client._base_url.port in (None, 443) if hasattr(client._base_url, "port") else True
        close(client)


@pytest.mark.parametrize("changes", [
    {"model_info": redpill_deployment_model_info(tags=["origin=redpill"])},
        {"model": "openai/"},
        {"model": "kimi-k3/qwen3.8-27b"},
    {"api_key": "leaked-literal"}, {"api_key": "resolved-secret"},
    {"num_retries": 3}, {"num_retries": None},
    {"model_info": redpill_deployment_model_info(access_groups=[])},
    {"model_info": redpill_deployment_model_info(allow_fail_open=True)},
    {"model_info": redpill_deployment_model_info(tags=["origin=redpill", "tee", "default"])},
    {"fallbacks": ["internal-model"]}, {"context_window_fallbacks": ["internal-model"]},
    {"content_policy_fallbacks": ["internal-model"]},
    {"model_info": redpill_deployment_model_info(upstream_tracking="verified")},
])
def test_registration_rejects_insecure_deployment_metadata(changes):
    with pytest.raises(ValueError, match="TEE-only"):
        redpill_tee.validate_redpill_deployment(redpill_deployment_values(**changes))


def test_registration_accepts_explicit_tee_admin_metadata():
    for model in ["qwen/qwen3.8-27b", "future/model-with-any-name"]:
        redpill_tee.validate_redpill_deployment(redpill_deployment_values(model="openai/" + model))
    redpill_tee.validate_redpill_deployment({"model": "openai/local", "api_base": "https://internal/v1"})


def test_router_upsert_uses_real_deployment_metadata(monkeypatch):
    from litellm.router import Router
    redpill_tee.apply_redpill_tee_trust()
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    router = Router(model_list=[])
    assert router.upsert_deployment(redpill_deployment(api_key="resolved-secret")) is not None
    assert router.model_list[0]["model_name"] == "qwen/qwen3.8-27b"
    assert dict(router.model_list[0]["model_info"])["tags"] == ["origin=redpill", "tee"]


def test_router_get_params_retains_receipt_audit_metadata():
    redpill_tee.apply_redpill_tee_trust()
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    arguments = redpill_deployment_values(api_key="resolved-secret")
    assert get_litellm_params._redpill_original(**arguments)["model_info"] == arguments["model_info"]
    result = get_litellm_params(**arguments)
    assert result["model_info"]["upstream_tracking"] == "receipt-forwarded-unverified"


def test_get_params_without_model_info_preserves_an_untouched_router_result():
    redpill_tee.apply_redpill_tee_trust()
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    result = get_litellm_params(model="openai/other", api_key="unit-key")
    assert result["model_info"] is None


def test_router_upsert_rejects_non_tee_row_before_replacing_live_row(monkeypatch):
    from litellm.router import Router
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    router = Router(model_list=[])
    router.upsert_deployment(redpill_deployment())
    with pytest.raises(ValueError, match="TEE-only"):
        router.upsert_deployment(redpill_deployment(api_base="https://api.redpill.ai/v1"))
    assert len(router.model_list) == 1
    assert router.model_list[0]["litellm_params"]["api_base"] == redpill_tee.TEE_API_BASE


def test_proxy_config_guard_applies_to_future_tee_models():
    redpill_tee.apply_redpill_tee_trust()
    for model in ["qwen/qwen3.8-27b", "future-vendor/future-model", "another-future-vendor/model"]:
        redpill_tee.validate_redpill_config({"model_list": [{
            "model_name": model,
            "litellm_params": redpill_deployment_values(model="openai/" + model),
        }]})


def write_config(tmp_path: Path, **overrides: object) -> str:
    import yaml
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model_list": [{
        "model_name": "qwen/qwen3.8-27b",
        "litellm_params": redpill_deployment_values(**overrides),
    }]}))
    return str(path)


@pytest.mark.asyncio
async def test_config_reload_after_startup_accepts_the_resolved_environment_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    config = await ProxyConfig().get_config(config_file_path=write_config(tmp_path))
    assert config["model_list"][0]["litellm_params"]["api_key"] == "resolved-secret"


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key, environment_key", [
    ("leaked-literal", "resolved-secret"),
    ("os.environ/REDPILL_API_KEY", None),
])
async def test_config_reload_rejects_a_key_not_from_the_pod_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key: str, environment_key: str | None,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig
    if environment_key is None:
        monkeypatch.delenv("REDPILL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("REDPILL_API_KEY", environment_key)
    redpill_tee.apply_redpill_tee_trust()
    with pytest.raises(ValueError, match="TEE-only"):
        await ProxyConfig().get_config(config_file_path=write_config(tmp_path, api_key=api_key))


@pytest.mark.asyncio
async def test_admin_api_create_rejects_resolved_secret_before_persistence():
    from litellm.proxy.management_endpoints.model_management_endpoints import add_model_to_db
    runtime = Mock()
    runtime.litellm_proxy_model_table.create = Mock()
    with pytest.raises(ValueError, match="TEE-only"):
        await add_model_to_db(redpill_deployment(api_key="resolved-secret"), Mock(user_id="admin"), runtime)
    runtime.litellm_proxy_model_table.create.assert_not_called()


@pytest.mark.parametrize("params_change, applied_info", [
    ({"api_key": "resolved-secret"}, None),
    ({"api_key": "v2:gcm:encrypted-ciphertext"}, None),
    ({"api_base": "https://api.redpill.ai/v1"}, None),
    ({}, {"allow_fail_open": True}), ({}, {"access_groups": []}),
    ({"model": "not-openai/qwen3.8-27b"}, None),
])
def test_patch_uses_effective_merged_row_before_encryption(params_change, applied_info):
    from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
    from litellm.types.router import updateDeployment
    patch = updateDeployment.model_validate({"litellm_params": params_change, "model_info": applied_info or {}})
    with pytest.raises(ValueError, match="TEE-only"):
        update_db_model(redpill_deployment(), patch)


@pytest.mark.parametrize("params_change, applied_info", [
    ({}, {"description": "Updated label"}),
    ({"model": "openai/qwen/qwen3.8-27b", "api_base": redpill_tee.TEE_API_BASE,
      "api_key": "os.environ/REDPILL_API_KEY", "num_retries": 0}, {}),
])
def test_patch_preserving_policy_stays_valid(params_change, applied_info, encrypt):
    from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
    from litellm.types.router import updateDeployment
    patch = updateDeployment.model_validate({"litellm_params": params_change, "model_info": applied_info or {}})
    assert update_db_model(redpill_deployment(), patch)["model_name"] == "qwen/qwen3.8-27b"


def test_put_encrypts_pointer_not_secret(encrypt):
    from litellm.proxy.management_endpoints import model_management_endpoints as endpoint
    from litellm.types.router import updateDeployment
    result = endpoint.update_db_model(redpill_deployment(), updateDeployment(
        model_info={"description": "Put round trip"}, litellm_params=redpill_deployment_values(),
    ))
    params_result = json.loads(result["litellm_params"])
    assert encrypt.decrypt_value_helper(params_result["api_key"], "api_key") == "os.environ/REDPILL_API_KEY"
    assert encrypt.decrypt_value_helper(params_result["model"], "model") == "openai/qwen/qwen3.8-27b"


def test_second_put_accepts_decrypted_pointer_from_stored_row(encrypt):
    from litellm.proxy.management_endpoints import model_management_endpoints as endpoint
    from litellm.types.router import GenericLiteLLMParams, updateDeployment
    model = encrypt.encrypt_value_helper("openai/qwen/qwen3.8-27b")
    existing = redpill_deployment()
    object.__setattr__(existing, "model_name", "qwen/qwen3.8-27b")
    object.__setattr__(existing, "litellm_params", GenericLiteLLMParams.model_validate(
        redpill_deployment_values(model=model),
    ))
    encrypted = encrypt.encrypt_value_helper("os.environ/REDPILL_API_KEY")
    result = endpoint.update_db_model(existing, updateDeployment(
        model_info={"description": "Second put"}, litellm_params={"api_key": encrypted},
    ))
    stored_key = json.loads(result["litellm_params"])["api_key"]
    assert encrypt.decrypt_value_helper(stored_key, "api_key") == "os.environ/REDPILL_API_KEY"


@pytest.mark.asyncio
async def test_router_qwen_request_uses_public_name_and_web_pki(monkeypatch):
    import httpx
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")

    from litellm.router import Router
    redpill_tee.apply_redpill_tee_trust()
    router = Router(model_list=[], enable_pre_call_checks=True)
    router.upsert_deployment(redpill_deployment())
    from litellm.llms.openai.openai import OpenAIChatCompletion
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    captured = []
    seen_clients = []

    async def handler(request):
        captured.append(request)
        return httpx.Response(200, headers={"x-receipt-id": "unit-receipt"}, json={
            "id": "chatcmpl-unit", "object": "chat.completion", "created": 1,
            "model": "qwen/qwen3.8-27b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    original_build = redpill_tee.build_redpill_tee_client
    def verify_before_request(**kwargs):
        if not seen_clients:
            seen_clients.append(type(httpx.AsyncHTTPTransport()._pool._ssl_context))
        client = original_build(**kwargs)
        transport = httpx.MockTransport(handler)
        client._client = httpx.AsyncClient(transport=transport, base_url=redpill_tee.TEE_API_BASE)
        return client

    assert OpenAIChatCompletion._get_openai_client._redpill_guard
    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", verify_before_request)
    response = await router.acompletion(model="qwen/qwen3.8-27b", messages=[{"role": "user", "content": "Reply OK"}], num_retries=0)
    assert response.choices[0].message.content == "OK"
    assert len(captured) == 1
    request = captured[0]
    assert request.url == httpx.URL(redpill_tee.TEE_API_BASE + "/chat/completions")
    assert json.loads(request.content)["model"] == "qwen/qwen3.8-27b"
    assert not captured[0].headers.get("kubetee-client-cert")
    assert seen_clients and seen_clients[0] is not None


@pytest.mark.asyncio
async def test_router_preserves_native_qwen_streaming(monkeypatch):
    from litellm.router import Router
    redpill_tee.apply_redpill_tee_trust()
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    router = Router(model_list=[], enable_pre_call_checks=True)
    router.upsert_deployment(redpill_deployment(api_key="resolved-secret"))

    async def handler(request):
        assert json.loads(request.content)["model"] == "qwen/qwen3.8-27b"
        assert "SSLKEYLOGFILE" not in request.headers
        return httpx.Response(200, text=(
            'data: {"id":"s","object":"chat.completion.chunk","created":1,'
            '"model":"qwen/qwen3.8-27b","choices":[{"index":0,"delta":{"role":"assistant","content":"TEE"}}]}\n\n'
            'data: {"id":"s","object":"chat.completion.chunk","created":1,'
            '"model":"qwen/qwen3.8-27b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        ))

    original_build = redpill_tee.build_redpill_tee_client
    def transport_factory(**kwargs):
        client = original_build(**kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client
    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", transport_factory)
    stream = await router.acompletion(model="qwen/qwen3.8-27b", messages=[{"role": "user", "content": "Stream"}], stream=True, num_retries=0)
    contents = []
    async for chunk in stream:
        contents.append(chunk.choices[0].delta.content)
    assert "TEE" in contents


def test_non_redpill_client_is_not_replaced(monkeypatch):
    from litellm.llms.openai.openai import OpenAIChatCompletion
    cached = Mock()
    monkeypatch.setattr(OpenAIChatCompletion, "get_cached_openai_client", cached)
    cached.return_value = openai.AsyncOpenAI(api_key="unit-key", base_url="http://unit/v1")
    redpill_tee.apply_redpill_tee_trust()
    result = OpenAIChatCompletion()._get_openai_client(
        is_async=True, api_base="http://kimi-k3-sglang.nemo.svc:8000/v1",
        api_key="dummy",
    )
    assert result is cached.return_value
    cached.assert_called_once()


def test_dotted_callback_loader_instantiates_redpill_policy():
    from litellm.proxy.types_utils.utils import get_instance_fn
    assert get_instance_fn("redpill_tee.redpill_tee_logger") is redpill_tee.redpill_tee_logger


def upstream_row(upstream, upstream_model, *, tee, **overrides):
    tags = [upstream.origin_tag, "tee"] if tee else [upstream.origin_tag]
    info = {"id": "db-id", "tags": tags, "allow_fail_open": False,
            "upstream_tracking": "receipt-forwarded-unverified"}
    return {"model": f"openai/{upstream_model}", "api_base": upstream.api_base,
            "api_key": f"os.environ/{upstream.key_env}", "num_retries": 0,
            "model_info": {**info, **overrides.pop("model_info", {})}, **overrides}


# Model ids from the providers' own catalogs, where the suffix matches their confidential flag
# (llm.chutes.ai/v1/models confidential_compute, api.saygm.com/v1/models confidential; 2026-12-10).
LABELLED_MODELS = [
    (redpill_tee.CHUTES, "Amazon-FMR/Ergo-TEE", True),
    (redpill_tee.CHUTES, "deepseek-ai/DeepSeek-V4-Pro-0813", False),
    (redpill_tee.SAYGM, "ergo-1.0-tee", True),
    (redpill_tee.SAYGM, "claude-opus-5-5", False),
]


@pytest.mark.parametrize(("upstream", "model", "tee"), LABELLED_MODELS)
def test_mixed_upstreams_accept_rows_labelled_as_their_upstream_model(upstream, model, tee):
    redpill_tee.validate_public_upstream_deployment(upstream_row(upstream, model, tee=tee))


@pytest.mark.parametrize(("upstream", "model", "tee"), LABELLED_MODELS)
def test_mixed_upstreams_refuse_a_tee_label_that_contradicts_the_upstream_model(upstream, model, tee):
    with pytest.raises(ValueError, match="tag 'tee' exactly when"):
        redpill_tee.validate_public_upstream_deployment(upstream_row(upstream, model, tee=not tee))


@pytest.mark.parametrize("changes", [
    {"api_base": redpill_tee.TEE_API_BASE},
    {"api_base": "https://llm.chutes.ai.evil.example/v1"},
    {"api_base": "http://llm.chutes.ai/v1"},
    {"api_base": "https://llm.chutes.ai/v2"},
    {"api_key": "os.environ/REDPILL_API_KEY"},
    {"api_key": "cpk_leaked-literal"},
    {"num_retries": 1},
    {"fallbacks": ["internal-model"]},
    {"model": "hosted_vllm/Amazon-FMR/Ergo-TEE"},
    {"model_info": {"upstream_tracking": "verified"}},
    {"model_info": {"allow_fail_open": True}},
    {"model_info": {"tags": ["origin=chutes", "tee", "default"]}},
])
def test_chutes_rows_keep_the_forwarded_row_contract(changes):
    with pytest.raises(ValueError, match="Chutes deployments require"):
        redpill_tee.validate_public_upstream_deployment(upstream_row(redpill_tee.CHUTES, "Amazon-FMR/Ergo-TEE", tee=True, **changes))


@pytest.mark.parametrize(("row", "message"), [
    ({"model": "openai/glm-5.3", "api_base": "https://api.saygm.com/v1", "api_key": "os.environ/SAYGM_API_KEY"},
     "sayGM deployments require"),
    ({"model": "openai/x", "api_base": "https://llm.chutes.ai/v1", "model_info": {"tags": ["origin=chutes", "origin=saygm"]}},
     "one upstream origin"),
    ({"model": "openai/x", "api_base": redpill_tee.TEE_API_BASE, "model_info": {"tags": ["origin=saygm"]}},
     "sayGM deployments require"),
])
def test_rows_aimed_at_an_upstream_must_name_exactly_that_upstream(row, message):
    with pytest.raises(ValueError, match=message):
        redpill_tee.validate_public_upstream_deployment(row)


def test_mixed_upstream_rows_need_no_redpill_access_group():
    row = upstream_row(redpill_tee.SAYGM, "claude-opus-5-5", tee=False)
    assert "access_groups" not in row["model_info"]
    redpill_tee.validate_public_upstream_deployment(row)
    with pytest.raises(ValueError, match="access_groups"):
        redpill_tee.validate_public_upstream_deployment(redpill_deployment_values(model_info=redpill_deployment_model_info(access_groups=None)))


@pytest.mark.parametrize(("upstream", "model", "tee"), LABELLED_MODELS)
def test_real_adapter_builds_web_pki_client_for_each_upstream(upstream, model, tee):
    redpill_tee.apply_redpill_tee_trust()
    from litellm.llms.openai.openai import OpenAIChatCompletion
    row = upstream_row(upstream, model, tee=tee)
    client = OpenAIChatCompletion()._get_openai_client(
        is_async=True, api_base=upstream.api_base, litellm_params={"model_info": row["model_info"]},
        api_key="unit-key", model=model,
    )
    assert client._base_url.host == upstream.host
    tls = context(client)
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    assert tls.cert_store_stats()["x509_ca"] == ssl.create_default_context(cafile=certifi.where()).cert_store_stats()["x509_ca"]
    assert not tls.cert_store_stats().get("x509_client", 0)
    close(client)
    for litellm_params in (None, {}, {"model_info": {"tags": ["origin=redpill", "tee"]}}):
        with pytest.raises(ValueError, match=upstream.name):
            OpenAIChatCompletion()._get_openai_client(
                is_async=True, api_base=upstream.api_base, litellm_params=litellm_params,
                api_key="unit-key", model=model,
            )
    with pytest.raises(ValueError, match="tag 'tee' exactly when"):
        OpenAIChatCompletion()._get_openai_client(
            is_async=True, api_base=upstream.api_base,
            litellm_params={"model_info": upstream_row(upstream, model, tee=not tee)["model_info"]},
            api_key="unit-key", model=model,
        )


def _priced_chat_response(upstream_cost, charge):
    from litellm.types.utils import ModelResponse, Usage

    response = ModelResponse(model="qwen/qwen3.8-27b", choices=[{"message": {"role": "assistant", "content": "OK"}}])
    usage = Usage(prompt_tokens=54, completion_tokens=22, total_tokens=76)
    if upstream_cost is not None:
        usage.cost = upstream_cost
    response.usage = usage
    response._hidden_params["response_cost"] = charge
    return response


def _priced_responses_response(upstream_cost, charge):
    from litellm.types.llms.openai import ResponsesAPIResponse

    response = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1,
            "model": "qwen/qwen3.8-27b",
            "object": "response",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 54, "output_tokens": 22, "total_tokens": 76, "cost": upstream_cost},
        }
    )
    response._hidden_params["response_cost"] = charge
    return response


@pytest.mark.parametrize("build", [_priced_chat_response, _priced_responses_response])
def test_response_usage_cost_is_the_charge_not_the_upstream_price(build):
    response = build(6.58e-05, 2.9606e-05)

    returned = asyncio.run(redpill_tee.redpill_tee_logger.async_post_call_success_hook({}, None, response))

    assert returned is response
    assert response.usage.cost == 2.9606e-05
    assert response._hidden_params["response_cost"] == 2.9606e-05
    assert response._hidden_params["upstream_usage_cost"] == 6.58e-05


@pytest.mark.parametrize("charge", [None, "2e-05", True])
def test_response_without_a_numeric_charge_keeps_its_usage(charge):
    response = _priced_chat_response(6.58e-05, charge)

    asyncio.run(redpill_tee.redpill_tee_logger.async_post_call_success_hook({}, None, response))

    assert response.usage.cost == 6.58e-05
    assert "upstream_usage_cost" not in response._hidden_params


def test_response_without_an_upstream_cost_gets_none_added():
    response = _priced_chat_response(None, 2.9606e-05)

    asyncio.run(redpill_tee.redpill_tee_logger.async_post_call_success_hook({}, None, response))

    assert getattr(response.usage, "cost", None) is None


# A provider row as /model/delete reads it from the DB: every litellm_params string is encrypted,
# so the stored row alone never satisfies the registration policy.
PROVIDER_ROWS = [
    pytest.param(lambda: redpill_deployment_values(), id="redpill"),
    pytest.param(lambda: upstream_row(redpill_tee.CHUTES, "Amazon-FMR/Ergo-TEE", tee=True), id="chutes"),
]


def stored_provider_row(encrypt, values):
    from litellm.proxy._types import LiteLLM_ProxyModelTable
    values = dict(values)
    info = values.pop("model_info")
    return LiteLLM_ProxyModelTable(
        model_id=info["id"], model_name="provider-model-tee",
        litellm_params={key: encrypt.encrypt_value_helper(value) if isinstance(value, str) else value
                        for key, value in values.items()},
        model_info=info, created_by="admin", updated_by="admin", blocked=True,
    )


def stored_deployment(encrypt, values):
    from litellm.proxy.management_endpoints.model_management_endpoints import _dump_model_row
    return _dump_model_row(stored_provider_row(encrypt, values)).deployment


def user(role):
    from litellm.proxy._types import UserAPIKeyAuth
    return UserAPIKeyAuth(user_id="caller", user_role=role)


@pytest.mark.asyncio
@pytest.mark.parametrize("values", PROVIDER_ROWS)
async def test_admin_delete_of_a_stored_provider_row_passes_the_write_guard(encrypt, values):
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints.model_management_endpoints import ModelManagementAuthChecks
    redpill_tee.apply_redpill_tee_trust()
    assert await ModelManagementAuthChecks.can_user_make_model_call(
        model_params=stored_deployment(encrypt, values()), user_api_key_dict=user(LitellmUserRoles.PROXY_ADMIN),
        prisma_client=Mock(), premium_user=False, incoming_params=None, allow_missing_team=True,
    ) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("values", PROVIDER_ROWS)
async def test_delete_endpoint_removes_a_blocked_provider_row(encrypt, monkeypatch, values):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints import model_management_endpoints as endpoint
    from litellm.router import Router
    redpill_tee.apply_redpill_tee_trust()
    row = stored_provider_row(encrypt, values())
    table = SimpleNamespace(find_unique=AsyncMock(return_value=row), delete=AsyncMock(return_value=row))
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=table)))
    monkeypatch.setattr(proxy_server, "store_model_in_db", True)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(proxy_server, "DB_RECONCILE_LOCK", asyncio.Lock())
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
    monkeypatch.setattr(endpoint, "sync_access_groups_for_deleted_model", AsyncMock())
    monkeypatch.setattr(endpoint, "create_object_audit_log", AsyncMock())

    result = await endpoint.delete_model(endpoint.ModelInfoDelete(id=row.model_id), user(LitellmUserRoles.PROXY_ADMIN))

    assert result == {"message": f"Model: {row.model_id} deleted successfully"}
    table.delete.assert_awaited_once_with(where={"model_id": row.model_id})


@pytest.mark.asyncio
@pytest.mark.parametrize("values", PROVIDER_ROWS)
async def test_delete_of_a_provider_row_still_needs_a_proxy_admin(encrypt, values):
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints.model_management_endpoints import ModelManagementAuthChecks
    redpill_tee.apply_redpill_tee_trust()
    for role in (LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        with pytest.raises(HTTPException) as refused:
            await ModelManagementAuthChecks.can_user_make_model_call(
                model_params=stored_deployment(encrypt, values()), user_api_key_dict=user(role),
                prisma_client=Mock(), premium_user=False, incoming_params=None, allow_missing_team=True,
            )
        assert refused.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("values", PROVIDER_ROWS)
@pytest.mark.parametrize("write", [
    # PATCH /model/{id}/update that only retags the row: no litellm_params, so incoming_params is None.
    pytest.param({"incoming_params": None, "member_operation": "update",
                  "incoming_model_params": {"model_info": {"tags": ["ORIGIN", "default"]}}}, id="patch-retag"),
    pytest.param({"incoming_params": {"api_base": "https://internal.example/v1"}, "member_operation": "update",
                  "incoming_model_params": {"litellm_params": {"api_base": "https://internal.example/v1"}}},
                 id="update-api-base"),
    pytest.param({"incoming_params": {}, "member_operation": "create"}, id="create"),
    # The delete-only flag never exempts a call that carries a write.
    pytest.param({"incoming_params": {"api_key": "leaked-literal"}, "allow_missing_team": True}, id="flagged-write"),
    pytest.param({"incoming_params": None, "allow_missing_team": True,
                  "incoming_model_params": {"model_info": {"tags": ["ORIGIN", "default"]}}}, id="flagged-retag"),
])
async def test_creates_and_updates_of_a_stored_provider_row_are_still_refused(encrypt, values, write):
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints.model_management_endpoints import ModelManagementAuthChecks
    from litellm.types.router import updateDeployment
    redpill_tee.apply_redpill_tee_trust()
    write = dict(write)
    origin = values()["model_info"]["tags"][0]
    if "incoming_model_params" in write:
        row = json.loads(json.dumps(write["incoming_model_params"]).replace("ORIGIN", origin))
        write["incoming_model_params"] = updateDeployment.model_validate(row)
    with pytest.raises(ValueError, match="deployments require"):
        await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=stored_deployment(encrypt, values()), user_api_key_dict=user(LitellmUserRoles.PROXY_ADMIN),
            prisma_client=Mock(), premium_user=False, **write,
        )


@pytest.mark.parametrize("values", PROVIDER_ROWS)
def test_stripping_the_provider_tags_from_a_stored_row_is_still_refused(encrypt, values):
    from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
    from litellm.types.router import updateDeployment
    redpill_tee.apply_redpill_tee_trust()
    with pytest.raises(ValueError, match="deployments require"):
        update_db_model(stored_deployment(encrypt, values()), updateDeployment(model_info={"tags": ["internal"]}))
