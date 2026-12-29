# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Phala's Private AI API as the fourth governed outside provider (redpill_tee.PHALA).

Every model Phala lists is TEE-only and carries no TEE suffix, so every row needs 'origin=phala' and 'tee', like
RedPill, with the row contract all public upstreams share. Its receipt headers are forwarded to the client, not
verified. RedPill, Chutes and sayGM keep exactly their previous behaviour.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import ssl
import sys
from pathlib import Path
from types import SimpleNamespace

import certifi
import httpx
import openai
import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))  # redpill_tee imports sibling overlay modules by name
SPEC = importlib.util.spec_from_file_location("redpill_tee", OVERLAY / "redpill_tee.py")
assert SPEC and SPEC.loader
redpill_tee = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = redpill_tee
SPEC.loader.exec_module(redpill_tee)

PHALA = redpill_tee.PHALA
MODEL = "deepseek/deepseek-v4.1-flash-1214"
RECEIPT = {"x-receipt-id": "rcpt-0123456789abcdef", "x-aci-keyset-digest": "sha256:" + "ab" * 32, "x-aci-version": "1"}


def phala_row(**overrides):
    info = {"id": "phala-row-id", "tags": ["origin=phala", "tee"], "allow_fail_open": False,
            "upstream_tracking": "receipt-forwarded-unverified", **overrides.pop("model_info", {})}
    return {"model": f"openai/{MODEL}", "api_base": "https://inference.phala.com/v1",
            "api_key": "os.environ/PHALA_AI_API_KEY", "num_retries": 0, "model_info": info, **overrides}


def close(client):
    if isinstance(client, openai.AsyncOpenAI):
        asyncio.run(client.close())
    else:
        client.close()


# --- the entry and the other three -----------------------------------------------------------------------------

def test_phala_entry_is_tee_only_with_its_own_host_and_key():
    assert PHALA == redpill_tee.PublicUpstream("Phala", "phala", "inference.phala.com", "PHALA_AI_API_KEY", None, None)
    assert PHALA.api_base == "https://inference.phala.com/v1"
    assert PHALA.origin_tag == "origin=phala"
    assert PHALA.error.startswith("TEE-only Phala deployments require tags ['origin=phala', 'tee']")
    assert redpill_tee.UPSTREAMS[-1] is PHALA and len(redpill_tee.UPSTREAMS) == 4


def test_redpill_chutes_and_saygm_entries_are_unchanged():
    assert redpill_tee.UPSTREAMS[:3] == (
        redpill_tee.PublicUpstream("RedPill", "redpill", "tee.redpill.ai", "REDPILL_API_KEY", None, "origin-redpill-models"),
        redpill_tee.PublicUpstream("Chutes", "chutes", "llm.chutes.ai", "CHUTES_API_KEY", "-TEE", None),
        redpill_tee.PublicUpstream("sayGM", "saygm", "api.saygm.com", "SAYGM_API_KEY", "-tee", None),
    )
    assert redpill_tee.TEE_API_BASE == "https://tee.redpill.ai/v1"
    assert redpill_tee.ERROR == redpill_tee.REDPILL.error


# --- registration policy ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("model", [MODEL, "moonshotai/kimi-k3.1", "any/future-model"])
def test_a_valid_phala_row_passes(model):
    redpill_tee.validate_public_upstream_deployment(phala_row(model=f"openai/{model}"))


def test_a_phala_row_needs_no_access_group():
    row = phala_row()
    assert "access_groups" not in row["model_info"]
    redpill_tee.validate_public_upstream_deployment(row)


def test_the_resolved_pod_key_passes_only_at_runtime(monkeypatch):
    monkeypatch.setenv("PHALA_AI_API_KEY", "resolved-phala-key")
    redpill_tee.validate_public_upstream_deployment({**phala_row(api_key="resolved-phala-key"),
                                                     "_redpill_credential_source": "runtime"})
    with pytest.raises(ValueError, match="TEE-only Phala"):
        redpill_tee.validate_public_upstream_deployment(phala_row(api_key="resolved-phala-key"))


def test_runtime_rows_need_the_key_in_the_pod_env(monkeypatch):
    monkeypatch.delenv("PHALA_AI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PHALA_AI_API_KEY must come from pod Secret env"):
        redpill_tee.validate_public_upstream_deployment({**phala_row(), "_redpill_credential_source": "runtime"})


@pytest.mark.parametrize("api_base", [
    "https://phala.com/v1", "https://api.phala.com/v1", "https://inference.phala.network/v1",
    "https://inference.phala.com.evil.example/v1", "https://inference.phala.com@evil.example/v1",
    "http://inference.phala.com/v1", "https://inference.phala.com:444/v1", "https://inference.phala.com/v2",
    "https://inference.phala.com/", "https://inference.phala.com/v1?next=x", "https://inference.phala.com/v1#x",
    "https://tee.redpill.ai/v1", "https://llm.chutes.ai/v1",
])
def test_a_phala_row_at_any_other_host_or_path_is_refused(api_base):
    with pytest.raises(ValueError, match="TEE-only Phala"):
        redpill_tee.validate_public_upstream_deployment(phala_row(api_base=api_base))


@pytest.mark.parametrize("changes", [
    {"model_info": {"tags": ["origin=phala"]}},                       # missing tee
    {"model_info": {"tags": ["origin=phala", "tee", "default"]}},
    {"api_key": "phala-leaked-literal"},
    {"api_key": "os.environ/REDPILL_API_KEY"},
    {"api_key": None},
    {"num_retries": 2}, {"num_retries": None},
    {"fallbacks": ["internal-model"]}, {"context_window_fallbacks": ["internal-model"]},
    {"content_policy_fallbacks": ["internal-model"]}, {"allow_fallbacks": True},
    {"model_info": {"upstream_tracking": "verified"}},
    {"model_info": {"allow_fail_open": True}},
    {"model": f"hosted_vllm/{MODEL}"}, {"model": "openai/"},
])
def test_a_phala_row_breaking_the_contract_is_refused(changes):
    with pytest.raises(ValueError, match="TEE-only Phala"):
        redpill_tee.validate_public_upstream_deployment(phala_row(**changes))


def test_a_row_aimed_at_phala_must_name_phala_and_only_phala():
    untagged = phala_row(model_info={"tags": []})
    assert redpill_tee.upstream_for(untagged, untagged["api_base"]) is PHALA
    with pytest.raises(ValueError, match="TEE-only Phala"):
        redpill_tee.validate_public_upstream_deployment(untagged)
    with pytest.raises(ValueError, match="one upstream origin"):
        redpill_tee.validate_public_upstream_deployment(phala_row(model_info={"tags": ["origin=phala", "origin=redpill", "tee"]}))
    with pytest.raises(ValueError, match="TEE-only Phala"):  # tagged phala, aimed at RedPill's host
        redpill_tee.validate_public_upstream_deployment(phala_row(api_base=redpill_tee.TEE_API_BASE,
                                                                  api_key="os.environ/REDPILL_API_KEY"))
    with pytest.raises(ValueError, match="TEE-only RedPill"):  # tagged redpill, aimed at Phala's host
        redpill_tee.validate_public_upstream_deployment(phala_row(model_info={"tags": ["origin=redpill", "tee"]}))


def test_router_registration_refuses_a_phala_row_without_tee(monkeypatch):
    from litellm.router import Router

    monkeypatch.setenv("PHALA_AI_API_KEY", "resolved-phala-key")
    redpill_tee.apply_redpill_tee_trust()
    bad = phala_row(model_info={"tags": ["origin=phala"]})
    good = phala_row()
    router = Router(model_list=[
        {"model_name": "bad-phala", "litellm_params": {k: v for k, v in bad.items() if k != "model_info"},
         "model_info": {**bad["model_info"], "id": "bad-phala"}},
        {"model_name": MODEL, "litellm_params": {k: v for k, v in good.items() if k != "model_info"},
         "model_info": good["model_info"]},
    ], ignore_invalid_deployments=True)
    ids = router.registry().names(kind="ids")
    assert "phala-row-id" in ids and "bad-phala" not in ids


# --- transport: plain Web-PKI, no RedPill receipt capture, no Chutes encryption ------------------------------------

@pytest.mark.parametrize("is_async", [True, False])
def test_phala_client_is_plain_web_pki(is_async):
    client = redpill_tee.build_public_upstream_client(
        is_async=is_async, api_base=PHALA.api_base, api_key="unit-key",
        litellm_params={"model_info": phala_row()["model_info"]}, model=MODEL,
    )
    transport = client._client._transport
    assert type(transport) is (httpx.AsyncHTTPTransport if is_async else httpx.HTTPTransport)
    tls = transport._pool._ssl_context
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    assert tls.cert_store_stats()["x509_ca"] == ssl.create_default_context(cafile=certifi.where()).cert_store_stats()["x509_ca"]
    assert not tls.cert_store_stats().get("x509_client", 0)
    assert client._base_url.host == "inference.phala.com"
    close(client)


def test_receipt_and_e2ee_hooks_never_see_a_phala_client(monkeypatch):
    calls = []
    monkeypatch.setattr(redpill_tee.kubetee_redpill_receipts, "mode", lambda: calls.append("receipts") or "enforce")
    monkeypatch.setattr(redpill_tee.kubetee_chutes_e2ee, "http_client", lambda **_: calls.append("e2ee"))
    client = redpill_tee.build_public_upstream_client(
        is_async=True, api_base=PHALA.api_base, api_key="unit-key",
        litellm_params={"model_info": phala_row()["model_info"]}, model=MODEL,
    )
    assert calls == [] and type(client._client._transport) is httpx.AsyncHTTPTransport
    close(client)


def test_real_adapter_builds_the_phala_client_only_for_a_valid_row():
    redpill_tee.apply_redpill_tee_trust()
    from litellm.llms.openai.openai import OpenAIChatCompletion

    client = OpenAIChatCompletion()._get_openai_client(
        is_async=True, api_base=PHALA.api_base, litellm_params={"model_info": phala_row()["model_info"]},
        api_key="unit-key", model=MODEL,
    )
    assert client._base_url.host == PHALA.host
    close(client)
    for litellm_params in (None, {}, {"model_info": {"tags": ["origin=phala"]}}, {"model_info": {"tags": ["origin=redpill", "tee"]}}):
        with pytest.raises(ValueError, match="Phala"):
            OpenAIChatCompletion()._get_openai_client(
                is_async=True, api_base=PHALA.api_base, litellm_params=litellm_params, api_key="unit-key", model=MODEL,
            )


# --- receipt headers: forwarded, not verified ------------------------------------------------------------------------

def response_with(headers, *, api_base=PHALA.api_base, model_id=None):
    hidden = {"additional_headers": {f"llm_provider-{name}": value for name, value in headers.items()},
              "api_base": api_base, "model_id": model_id}
    return SimpleNamespace(_hidden_params=hidden)


@pytest.fixture
def no_router(monkeypatch):
    from litellm.proxy import proxy_server
    monkeypatch.setattr(proxy_server, "llm_router", None)


def test_a_phala_response_forwards_exactly_the_three_receipt_headers(no_router):
    response = response_with({**RECEIPT, "server": "nginx", "x-request-id": "req-1", "x-ratelimit-remaining-requests": "9"})
    assert redpill_tee.phala_receipt_headers(response) == RECEIPT


@pytest.mark.parametrize("api_base", [redpill_tee.TEE_API_BASE, "https://llm.chutes.ai/v1", "https://api.saygm.com/v1",
                                      "https://kimi.cluster-a.inference.kubetee.ai/v1", None])
def test_other_providers_receipt_headers_are_not_forwarded(no_router, api_base):
    assert redpill_tee.phala_receipt_headers(response_with(RECEIPT, api_base=api_base)) == {}


@pytest.mark.parametrize("value", ["", "a" * 257, "rcpt-1\r\nset-cookie: x", "rcpt 1", "rcpt-1;x", "rcpt-é", 7])
def test_an_unsafe_receipt_header_value_is_dropped(no_router, value):
    response = response_with({**RECEIPT, "x-receipt-id": value})
    assert redpill_tee.phala_receipt_headers(response) == {k: v for k, v in RECEIPT.items() if k != "x-receipt-id"}


def test_responses_without_provider_headers_forward_nothing(no_router):
    assert redpill_tee.phala_receipt_headers(SimpleNamespace(_hidden_params={"api_base": PHALA.api_base})) == {}
    assert redpill_tee.phala_receipt_headers(object()) == {}
    assert redpill_tee.phala_receipt_headers({"x-receipt-id": "rcpt-1"}) == {}


class _Registry:
    def __init__(self, rows):
        self.rows = rows

    def deployment_dict(self, row_id):
        return self.rows.get(row_id)


def _router_with(rows):
    return SimpleNamespace(registry=lambda: _Registry(rows))


def test_the_served_row_decides_not_the_reported_api_base(monkeypatch):
    from litellm.proxy import proxy_server

    rows = {
        "phala-row-id": {"litellm_params": {"api_base": PHALA.api_base, "tags": ["origin=phala", "tee"]},
                         "model_info": {"id": "phala-row-id", "tags": ["origin=phala", "tee"]}},
        "redpill-row-id": {"litellm_params": {"api_base": redpill_tee.TEE_API_BASE},
                           "model_info": {"id": "redpill-row-id", "tags": ["origin=redpill", "tee"]}},
    }
    monkeypatch.setattr(proxy_server, "llm_router", _router_with(rows))
    served_by_phala = response_with(RECEIPT, api_base=None, model_id="phala-row-id")
    assert redpill_tee.phala_receipt_headers(served_by_phala) == RECEIPT
    assert redpill_tee.phala_receipt_headers(response_with(RECEIPT, api_base=None),
                                             {"model_id": "phala-row-id", "api_base": None, "model_info": {}}) == RECEIPT
    # A RedPill row's response never carries forwarded receipt headers, whatever it names.
    assert redpill_tee.phala_receipt_headers(response_with(RECEIPT, api_base=None, model_id="redpill-row-id")) == {}


def test_a_row_naming_two_origins_forwards_nothing(monkeypatch):
    from litellm.proxy import proxy_server

    rows = {"two": {"litellm_params": {"api_base": PHALA.api_base},
                    "model_info": {"id": "two", "tags": ["origin=phala", "origin=chutes", "tee"]}}}
    monkeypatch.setattr(proxy_server, "llm_router", _router_with(rows))
    assert redpill_tee.phala_receipt_headers(response_with(RECEIPT, model_id="two")) == {}


def test_the_response_headers_hook_merges_phala_and_chutes_headers(no_router, monkeypatch):
    logger = redpill_tee.redpill_tee_logger
    hook = logger.async_post_call_response_headers_hook
    assert asyncio.run(hook({}, None, response_with(RECEIPT))) == RECEIPT
    assert asyncio.run(hook({}, None, response_with(RECEIPT, api_base=redpill_tee.TEE_API_BASE))) is None
    monkeypatch.setattr(redpill_tee.kubetee_chutes_e2ee, "response_headers", lambda response, data: {"X-KubeTEE-Upstream-E2EE": "enforce"})
    assert asyncio.run(hook({}, None, response_with({}, api_base="https://llm.chutes.ai/v1"))) == {"X-KubeTEE-Upstream-E2EE": "enforce"}


def test_the_hook_never_fails_a_response(no_router, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("unit")
    monkeypatch.setattr(redpill_tee, "phala_receipt_headers", broken)
    assert asyncio.run(redpill_tee.redpill_tee_logger.async_post_call_response_headers_hook({}, None, response_with(RECEIPT))) is None


# --- the base's own path: Phala's headers reach the response only as llm_provider-*, for both modes --------------------

def _router_and_client(monkeypatch, handler):
    from litellm.proxy import proxy_server
    from litellm.router import Router

    monkeypatch.setenv("PHALA_AI_API_KEY", "resolved-phala-key")
    redpill_tee.apply_redpill_tee_trust()
    row = phala_row()
    router = Router(model_list=[{"model_name": MODEL, "litellm_params": {k: v for k, v in row.items() if k != "model_info"},
                                 "model_info": row["model_info"]}])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    original_build = redpill_tee.build_redpill_tee_client
    built = []

    def with_mock_transport(**kwargs):
        client = original_build(**kwargs)
        built.append(type(client._client._transport))
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client
    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", with_mock_transport)
    return router, built


@pytest.mark.asyncio
async def test_non_streamed_phala_answer_carries_the_receipt_headers_to_the_hook(monkeypatch):
    sent = []

    async def handler(request):
        sent.append(request)
        return httpx.Response(200, headers={**RECEIPT, "server": "phala"}, json={
            "id": "chatcmpl-unit", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    router, built = _router_and_client(monkeypatch, handler)
    response = await router.acompletion(model=MODEL, messages=[{"role": "user", "content": "Reply OK"}])
    assert response.choices[0].message.content == "OK"
    assert sent[0].url == httpx.URL("https://inference.phala.com/v1/chat/completions")
    assert json.loads(sent[0].content)["model"] == MODEL
    assert built == [httpx.AsyncHTTPTransport]
    upstream = response._hidden_params["additional_headers"]
    assert {name: upstream[f"llm_provider-{name}"] for name in RECEIPT} == RECEIPT
    assert not any(name in upstream for name in RECEIPT)  # the base forwards them only under its prefix
    assert redpill_tee.phala_receipt_headers(response) == RECEIPT


@pytest.mark.asyncio
async def test_streamed_phala_answer_carries_the_receipt_headers_to_the_hook(monkeypatch):
    async def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, headers={**RECEIPT, "content-type": "text/event-stream"}, text=(
            f'data: {{"id":"s","object":"chat.completion.chunk","created":1,"model":"{MODEL}",'
            '"choices":[{"index":0,"delta":{"role":"assistant","content":"TEE"}}]}\n\n'
            f'data: {{"id":"s","object":"chat.completion.chunk","created":1,"model":"{MODEL}",'
            '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        ))

    router, _ = _router_and_client(monkeypatch, handler)
    stream = await router.acompletion(model=MODEL, messages=[{"role": "user", "content": "Stream"}], stream=True)
    # The proxy calls the response headers hook with the stream before its first chunk is read.
    assert redpill_tee.phala_receipt_headers(stream) == RECEIPT
    contents = [chunk.choices[0].delta.content async for chunk in stream]
    assert "TEE" in contents


# --- client error text ---------------------------------------------------------------------------------------------

def test_client_error_text_hides_phala_hosts():
    spec = importlib.util.spec_from_file_location("kubetee_error_text", OVERLAY / "kubetee_error_text.py")
    assert spec and spec.loader
    error_text = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(error_text)
    cleaned, _ = error_text.clean_message(
        "litellm.InternalServerError: OpenAIException - upstream https://inference.phala.com/v1/chat/completions returned 502"
        " (inference.phala.com:443)"
    )
    assert "phala" not in cleaned and "returned 502" in cleaned
    kept, _ = error_text.clean_message("upstream notphala.com returned 502")
    assert "notphala.com" in kept
