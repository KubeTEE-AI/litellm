# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Background and on-demand health probes of RedPill TEE rows, through upstream's real probe code.

Upstream's ``_run_model_health_check`` sends the deployment's ``litellm_params`` and, when the row
sets ``model_info.mode``, replaces the row's ``model_info`` with ``{"mode": ...}``. The RedPill
transport guard reads the row's tags from ``model_info``, so before this fix every valid RedPill row
was reported unhealthy with the guard's own error while real requests to it succeeded.

These tests drive ``litellm.proxy.health_check.perform_health_check`` (the function the background
loop, the shared health-check manager and ``GET /health`` all call) with deployments taken from a
real ``Router``, and replace only the network: the probe still has to pass the guard in
``build_redpill_tee_client`` before any request is sent.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))  # redpill_tee imports its sibling kubetee_redpill_receipts


def _load(name: str):
    if str(OVERLAY) not in sys.path:  # overlay modules import their siblings by name
        sys.path.insert(0, str(OVERLAY))
    spec = importlib.util.spec_from_file_location(name, OVERLAY / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


redpill_tee = _load("redpill_tee")

TAGS = ["origin=redpill", "tee"]


def model_info(**overrides):
    return {
        "id": "native-openai-qwen3-8-27b-redpill-sole", "tags": TAGS, "mode": "chat",
        "allow_fail_open": False, "access_groups": ["origin-redpill-models"],
        "upstream_tracking": "receipt-forwarded-unverified", **overrides,
    }


def litellm_params(**overrides):
    # The live rows carry the tags in both litellm_params and model_info.
    return {
        "model": "openai/qwen/qwen3.8-27b", "api_base": redpill_tee.TEE_API_BASE,
        "api_key": "os.environ/REDPILL_API_KEY", "num_retries": 0, "tags": TAGS, **overrides,
    }


def router_model_list(*deployments):
    """The deployments as the proxy's background loop reads them (``llm_router`` registry dicts).

    The proxy adds a DB row after ``ProxyConfig._resolve_db_litellm_param``, which resolves an
    ``os.environ/`` pointer to the pod's value; the rows here are resolved the same way.
    """
    from litellm.router import Router
    from litellm.secret_managers.main import get_secret
    from litellm.types.router import Deployment

    router = Router(model_list=[], enable_pre_call_checks=True)
    for name, params, info in deployments:
        resolved = {key: get_secret(value) if isinstance(value, str) and value.startswith("os.environ/") else value
                    for key, value in params.items()}
        router.upsert_deployment(Deployment(model_name=name, litellm_params=resolved, model_info=info))
    rows = router.get_model_list()
    assert rows and len(rows) == len(deployments)
    return [dict(row) for row in rows]


def chat_response():
    return httpx.Response(200, json={
        "id": "chatcmpl-probe", "object": "chat.completion", "created": 1, "model": "qwen/qwen3.8-27b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def embedding_response():
    return httpx.Response(200, json={
        "object": "list", "model": "sentence-transformers/all-minilm-l6-v2",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.0, 1.0]}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    })


@pytest.fixture
def redpill_network(monkeypatch):
    """Every request the guard lets through, answered by a mock of tee.redpill.ai.

    The guard (``resolve_redpill_api_base`` inside ``build_redpill_tee_client``) runs unchanged;
    only the HTTP client it returns is pointed at a mock transport.
    """
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    sent: list[httpx.Request] = []
    real = refuse_real_network(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return embedding_response() if request.url.path.endswith("/embeddings") else chat_response()

    original_build = redpill_tee.build_redpill_tee_client

    def build(**kwargs):
        client = original_build(**kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=kwargs["api_base"])
        return client

    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", build)
    yield sent
    # Nothing left the process through a real transport: every request met the mock above.
    assert real == []


def refuse_real_network(monkeypatch):
    """Record and refuse any request that would leave through a real httpx transport."""
    attempts: list[str] = []

    async def refuse(self, request):
        attempts.append(str(request.url))
        raise httpx.ConnectError("real network refused in this test", request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)
    return attempts


async def probe(model_list, max_concurrency=None):
    from litellm.proxy.health_check import perform_health_check

    return await perform_health_check(model_list=model_list, details=True, max_concurrency=max_concurrency)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_concurrency", [None, 2], ids=["unbounded", "bounded"])
async def test_valid_redpill_chat_row_probe_reaches_tee_endpoint_and_is_healthy(redpill_network, max_concurrency):
    rows = router_model_list(("qwen/qwen3.8-27b-tee", litellm_params(), model_info()))
    healthy, unhealthy, exceptions = await probe(rows, max_concurrency)
    assert unhealthy == [] and exceptions == {}, unhealthy
    assert [row["model_id"] for row in healthy] == ["native-openai-qwen3-8-27b-redpill-sole"]
    assert len(redpill_network) == 1
    request = redpill_network[0]
    assert request.url == httpx.URL(redpill_tee.TEE_API_BASE + "/chat/completions")
    body = json.loads(request.content)
    assert body["model"] == "qwen/qwen3.8-27b"
    # The row's tags reach the guard; they are never sent upstream.
    assert "tags" not in body and "model_info" not in body
    assert request.headers["authorization"] == "Bearer resolved-secret"


@pytest.mark.asyncio
async def test_health_probes_are_marked_so_no_receipt_is_fetched(monkeypatch):
    """The receipt transport passes a probe through untouched (no capture, no receipt fetch), in every mode."""
    receipts = sys.modules["kubetee_redpill_receipts"]
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    refuse_real_network(monkeypatch)
    marks: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        marks.append(receipts.PROBE.get())
        return chat_response()

    original_build = redpill_tee.build_redpill_tee_client

    def build(**kwargs):
        client = original_build(**kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=kwargs["api_base"])
        return client

    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", build)
    healthy, unhealthy, _ = await probe(router_model_list(("qwen/qwen3.8-27b-tee", litellm_params(), model_info())))
    assert unhealthy == [] and len(healthy) == 1
    assert marks == [receipts.SERVER_PROBE] and receipts.PROBE.get() is None


@pytest.mark.asyncio
async def test_row_without_mode_is_probed_with_its_tags_too(redpill_network):
    info = {key: value for key, value in model_info().items() if key != "mode"}
    rows = router_model_list(("qwen/qwen3.8-27b-tee", litellm_params(), info))
    healthy, unhealthy, _ = await probe(rows)
    assert unhealthy == [] and len(healthy) == 1
    assert len(redpill_network) == 1


@pytest.mark.asyncio
async def test_valid_redpill_embedding_row_probe_is_healthy(redpill_network):
    rows = router_model_list((
        "sentence-transformers/all-minilm-l6-v2-tee",
        litellm_params(model="openai/sentence-transformers/all-minilm-l6-v2"),
        model_info(id="native-openai-all-minilm-l6-v2-redpill-sole", mode="embedding"),
    ))
    healthy, unhealthy, _ = await probe(rows)
    assert unhealthy == [] and len(healthy) == 1, unhealthy
    assert [r.url for r in redpill_network] == [httpx.URL(redpill_tee.TEE_API_BASE + "/embeddings")]


@pytest.mark.asyncio
async def test_non_redpill_rows_are_probed_unchanged(redpill_network, monkeypatch):
    """A row with no RedPill tags gets no tags injected and never meets the RedPill client."""
    import litellm

    seen = []

    async def spy(**kwargs):
        seen.append(dict(kwargs.get("model_info") or {}))
        return litellm.ModelResponse()

    monkeypatch.setattr(litellm, "acompletion", spy)
    rows = router_model_list((
        "xiaomi/mimo-v2.6-pro-tee",
        {"model": "openai/XiaomiMiMo/MiMo-V2.6-Pro-MOPD", "api_base": "https://mimo.example.invalid/v1", "api_key": "k"},
        {"id": "49fcbf06", "mode": "chat"},
    ))
    healthy, unhealthy, _ = await probe(rows)
    assert len(healthy) == 1 and unhealthy == [], unhealthy
    assert seen == [{"mode": "chat"}]
    assert redpill_network == []


@pytest.mark.asyncio
async def test_test_connection_calls_are_marked_as_probes_too(redpill_network, monkeypatch):
    """/health/test_connection calls litellm.ahealth_check directly, outside the background probe."""
    import litellm

    receipts = sys.modules["kubetee_redpill_receipts"]
    marks: list[bool] = []

    async def spy(**kwargs):
        marks.append(receipts.PROBE.get())
        return litellm.ModelResponse()

    monkeypatch.setattr(litellm, "acompletion", spy)
    await litellm.ahealth_check(
        model_params={"model": "openai/qwen/qwen3.8-27b", "api_base": redpill_tee.TEE_API_BASE, "api_key": "k"},
        mode="chat",
    )
    assert marks == [receipts.CALLER_PROBE] and receipts.PROBE.get() is None


def probe_rows_bypassing_registration(*deployments):
    """Rows the registration guard would refuse, handed straight to the probe.

    The registration guard keeps such rows out of the router; the probe must still fail closed
    if one ever reaches it (for example a config path that bypasses ``upsert_deployment``).
    """
    return [{"model_name": name, "litellm_params": params, "model_info": info} for name, params, info in deployments]


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", [
    "https://api.redpill.ai/v1", "http://tee.redpill.ai/v1", "https://tee.redpill.ai.evil.example/v1",
    "https://tee.redpill.ai:444/v1", "https://tee.redpill.ai/v1?next=internal",
])
async def test_tagged_row_with_non_tee_endpoint_stays_unhealthy_with_guard_error(redpill_network, api_base):
    rows = probe_rows_bypassing_registration(
        ("qwen/qwen3.8-27b-tee", litellm_params(api_base=api_base), model_info()),
    )
    healthy, unhealthy, exceptions = await probe(rows)
    assert healthy == []
    assert len(unhealthy) == 1 and redpill_tee.ERROR in unhealthy[0]["error"]
    # Refused before any client is built: no request through the RedPill client or any other
    # (the fixture also fails the test on a real-transport attempt).
    assert redpill_network == []
    assert isinstance(exceptions["native-openai-qwen3-8-27b-redpill-sole"], Exception)
    assert unhealthy[0]["exception_status"] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", [[], ["origin=redpill"], ["tee"], ["default"]])
async def test_tee_endpoint_row_without_both_tags_stays_unhealthy_with_guard_error(redpill_network, tags):
    rows = probe_rows_bypassing_registration((
        "qwen/qwen3.8-27b-tee",
        litellm_params(tags=tags),
        model_info(tags=tags),
    ))
    healthy, unhealthy, _ = await probe(rows)
    assert healthy == []
    assert len(unhealthy) == 1 and redpill_tee.ERROR in unhealthy[0]["error"]
    assert redpill_network == []


@pytest.mark.asyncio
async def test_tags_only_in_litellm_params_are_not_trusted_by_the_probe(redpill_network):
    """The probe reads the row's tags where routed requests read them: model_info, not the request."""
    info = {key: value for key, value in model_info().items() if key != "tags"}
    rows = probe_rows_bypassing_registration(("qwen/qwen3.8-27b-tee", litellm_params(), info))
    healthy, unhealthy, _ = await probe(rows)
    assert healthy == []
    assert len(unhealthy) == 1 and redpill_tee.ERROR in unhealthy[0]["error"]
    assert redpill_network == []


@pytest.mark.asyncio
async def test_failed_upstream_probe_is_reported_unhealthy_without_retry(monkeypatch):
    """A valid row whose upstream answers 500 is unhealthy after one request: no retry, no fallback."""
    monkeypatch.setenv("REDPILL_API_KEY", "resolved-secret")
    redpill_tee.apply_redpill_tee_trust()
    real = refuse_real_network(monkeypatch)
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(500, json={"error": {"message": "upstream down"}})

    original_build = redpill_tee.build_redpill_tee_client

    def build(**kwargs):
        client = original_build(**kwargs)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=kwargs["api_base"])
        return client

    monkeypatch.setattr(redpill_tee, "build_redpill_tee_client", build)
    rows = router_model_list(("qwen/qwen3.8-27b-tee", litellm_params(), model_info()))
    healthy, unhealthy, _ = await probe(rows)
    assert healthy == [] and len(unhealthy) == 1
    assert redpill_tee.ERROR not in unhealthy[0]["error"]
    assert sent and {r.url.host for r in sent} == {"tee.redpill.ai"}
    assert real == []


def test_apply_is_idempotent_and_marks_the_wrappers():
    import litellm
    from litellm.proxy import health_check

    assert redpill_tee.apply_redpill_tee_trust() is True
    first = (health_check._run_model_health_check, litellm.ahealth_check)
    assert redpill_tee.apply_redpill_probe_tags() is True
    assert redpill_tee.apply_redpill_tee_trust() is True
    assert (health_check._run_model_health_check, litellm.ahealth_check) == first
    assert getattr(first[0], "_kubetee_probe_tags", False) and getattr(first[1], "_kubetee_probe_tags", False)
