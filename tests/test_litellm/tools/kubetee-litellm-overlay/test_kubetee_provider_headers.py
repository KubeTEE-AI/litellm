# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Who served a response: X-KubeTEE-Provider and the backend labels, through the real router.

Each case sends a request through upstream's ``Router`` (the Rust router core), builds the
hook's routing metadata with the proxy's own ``ProxyLogging._build_litellm_call_info`` from the
response the router returned, and runs ``kubetee_attestation``'s response-headers hook as the
proxy does. The KubeTEE-hosted group is a local HTTP backend; the RedPill row is answered by
``mock_response``, so no request leaves the test. Backend evidence fetching is replaced by a
recorder: a KubeTEE row keeps its existing path, an outside row must never reach it.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_attestation as att  # noqa: E402
import kubetee_proof  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.utils import ProxyLogging  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

KT = "moonshotai/kimi-k3.1-pro-tee"
RP = "native-openai/kimi-k3.1-pro-redpill-tee"
CH = "zai-org/glm-5.3-chutes-tee"
UNK = "someone/else-tee"
RP_REPLY = "served-by-redpill"
KT_REPLY = "served-by-kubetee"
NONCE = "ab" * 32
BOOT_LABEL = "boot-time (Trustee EAR; east-west mTLS)"


class Backend:
    """A local OpenAI-compatible backend answering every POST with one configured status."""

    def __init__(self) -> None:
        self.status = 200
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802  # http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if backend.status != 200:
                    payload = json.dumps({"error": {"message": f"backend answered {backend.status}"}}).encode()
                    self.send_response(backend.status)
                    self.send_header("Content-Type", "application/json")
                elif body.get("stream"):
                    chunk = {
                        "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "kimi",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": KT_REPLY}, "finish_reason": "stop"}],
                    }
                    payload = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    payload = json.dumps({
                        "id": "c", "object": "chat.completion", "created": 0, "model": "kimi",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": KT_REPLY}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def kubetee_row(backend: Backend) -> dict:
    tags = ["origin=kubetee", "tee"]
    return {
        "model_name": KT,
        "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_base": backend.api_base,
                           "api_key": "sk-unit-test-backend", "tags": tags, "num_retries": 0},
        "model_info": {"id": "kubetee-row", "tags": tags},
    }


# Once redpill_tee is loaded (kubetee_attestation imports it to name the provider), every router
# build refuses a public-upstream row that breaks its registration policy, as the gateway does.
# These rows therefore carry the policy a live row carries: the key as the pod environment
# pointer, no retries, the upstream tracking label, fail-closed tags, and for RedPill its group.
_UPSTREAM_KEY_ENV = {"tee.redpill.ai": "REDPILL_API_KEY", "llm.chutes.ai": "CHUTES_API_KEY"}


@pytest.fixture(autouse=True)
def upstream_keys(monkeypatch):
    for key_env in _UPSTREAM_KEY_ENV.values():
        monkeypatch.setenv(key_env, "sk-unit-test-upstream")


def upstream_policy(api_base: str, tags: list[str]) -> tuple[str, str, dict]:
    """The upstream model, key and model_info fields of a row that keeps the policy."""
    host = urlsplit(api_base).hostname or ""
    key_env = _UPSTREAM_KEY_ENV.get(host)
    if key_env is None:
        return "openai/upstream-model", "sk-unit-test-upstream", {}
    # Chutes labels a TEE model with a "-TEE" suffix, and a row tagged "tee" must name one.
    model = "openai/upstream-model-TEE" if host == "llm.chutes.ai" and "tee" in tags else "openai/upstream-model"
    info: dict = {"allow_fail_open": False, "upstream_tracking": "receipt-forwarded-unverified"}
    if host == "tee.redpill.ai":
        info["access_groups"] = ["origin-redpill-models"]
    return model, f"os.environ/{key_env}", info


def upstream_row(name: str, row_id: str, api_base: str, tags: list[str], reply: str = RP_REPLY) -> dict:
    model, api_key, policy = upstream_policy(api_base, tags)
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": api_base, "api_key": api_key,
                           "tags": tags, "num_retries": 0, "mock_response": reply},
        "model_info": {"id": row_id, "tags": tags, **policy},
    }


@pytest.fixture
def setup(monkeypatch):
    backend = Backend()
    router = Router(
        model_list=[
            kubetee_row(backend),
            upstream_row(RP, "redpill-row", "https://tee.redpill.ai/v1", ["origin=redpill", "tee"]),
            upstream_row(CH, "chutes-row", "https://llm.chutes.ai/v1", ["origin=chutes", "tee"]),
            upstream_row(UNK, "unknown-row", "https://api.example.invalid/v1", ["tee"]),
        ],
        fallbacks=[{KT: [RP]}],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "num_retries", 0)
    # The local backend stands in for a host on KubeTEE's inference domain.
    on_domain = att._on_kubetee_inference_domain
    monkeypatch.setattr(att, "_on_kubetee_inference_domain", lambda host: host == "127.0.0.1" or on_domain(host))

    fetched: list[str] = []

    async def no_evidence(api_base, nonce=None):
        fetched.append(str(api_base))
        return None

    async def payload(nonce):
        return {"stub": True}

    async def no_observe(*args, **kwargs):
        return None

    monkeypatch.setattr(att, "_backend_evidence", no_evidence)
    monkeypatch.setattr(att, "_observe_backend_evidence", no_observe)
    monkeypatch.setattr(att, "get_attestation_payload", payload)
    monkeypatch.setattr(att, "_attestation_headers", lambda *a, **k: {"X-KubeTEE-Attestation-Spec": "gateway-stub"})
    yield router, backend, fetched
    backend.close()


async def served_headers(router: Router, model: str, *, stream: bool, request_headers: dict | None):
    data = {"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": stream}
    response = await router.acompletion(**data)
    if stream:
        chunks = [chunk async for chunk in response]
        content = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
    else:
        content = response.choices[0].message.content
    call_info = ProxyLogging._build_litellm_call_info(data=data, response=response)
    headers = await att.kubetee_attestation_logger.async_post_call_response_headers_hook(
        data=data, user_api_key_dict=None, response=response,
        request_headers=request_headers or {}, litellm_call_info=call_info,
    )
    return headers or {}, content


PROOF = {"x-kubetee-proof": "1"}
NONCE_HDR = {"x-kubetee-nonce": NONCE}


@pytest.mark.parametrize("stream", [False, True])
async def test_direct_outside_provider_without_proof_names_the_provider(setup, stream):
    router, _, fetched = setup
    headers, content = await served_headers(router, RP, stream=stream, request_headers=None)
    assert content == RP_REPLY
    assert headers == {"X-KubeTEE-Provider": "redpill"}
    assert fetched == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ask", [PROOF, NONCE_HDR, {**PROOF, **NONCE_HDR}])
async def test_direct_outside_provider_with_proof_is_not_available(setup, stream, ask):
    router, _, fetched = setup
    headers, _ = await served_headers(router, RP, stream=stream, request_headers=ask)
    assert headers["X-KubeTEE-Provider"] == "redpill"
    assert headers["X-KubeTEE-Backend"] == RP
    assert headers["X-KubeTEE-Backend-Endpoint"] == "https://tee.redpill.ai/v1"
    assert headers["X-KubeTEE-Backend-Attested"] == "not available (provider: redpill)"
    assert not any(k.startswith("X-KubeTEE-Backend-Evidence") for k in headers)
    assert fetched == [], "an outside provider is never asked for KubeTEE evidence"
    if "x-kubetee-nonce" in ask:
        assert headers["X-KubeTEE-Attestation-Spec"] == "gateway-stub"  # the gateway's own evidence stays
    if "x-kubetee-proof" in ask:
        statement = json.loads(headers["X-KubeTEE-Proof-Statement"])
        assert statement["backend_evidence_digest"] == ""
        assert statement["backend_endpoint"] == "https://tee.redpill.ai/v1"
        assert headers["X-KubeTEE-Proof-Backend-Evidence-Digest"] == ""
        assert statement["version"] == kubetee_proof.PROOF_VERSION


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ask", [None, PROOF])
async def test_fallback_served_by_redpill_names_redpill_not_the_requested_model(setup, stream, ask):
    router, backend, fetched = setup
    backend.status = 503
    headers, content = await served_headers(router, KT, stream=stream, request_headers=ask)
    assert content == RP_REPLY
    assert headers["X-KubeTEE-Provider"] == "redpill"
    if ask:
        assert headers["X-KubeTEE-Backend"] == RP
        assert headers["X-KubeTEE-Backend-Attested"] == "not available (provider: redpill)"
        assert BOOT_LABEL not in headers.values()
        assert json.loads(headers["X-KubeTEE-Proof-Statement"])["backend_evidence_digest"] == ""
    assert fetched == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ask", [None, PROOF])
async def test_kubetee_hosted_row_is_unchanged_apart_from_the_provider(setup, stream, ask):
    router, backend, fetched = setup
    headers, content = await served_headers(router, KT, stream=stream, request_headers=ask)
    assert content == KT_REPLY
    assert headers["X-KubeTEE-Provider"] == "kubetee"
    if ask:
        assert headers["X-KubeTEE-Backend"] == KT
        assert headers["X-KubeTEE-Backend-Endpoint"] == backend.api_base
        # No evidence came back from the (fake) pod: the existing boot-time boundary label.
        assert headers["X-KubeTEE-Backend-Attested"] == BOOT_LABEL
        assert fetched == [backend.api_base]
    else:
        assert fetched == []


@pytest.mark.parametrize(("model", "provider"), [(CH, "chutes"), (UNK, "unknown")])
async def test_other_outside_rows_and_unknown_origin_are_never_kubetee(setup, model, provider):
    router, _, fetched = setup
    headers, _ = await served_headers(router, model, stream=False, request_headers=PROOF)
    assert headers["X-KubeTEE-Provider"] == provider
    assert headers["X-KubeTEE-Backend-Attested"] == f"not available (provider: {provider})"
    assert fetched == []


async def test_a_response_no_deployment_served_gets_no_provider():
    headers = await att.kubetee_attestation_logger.async_post_call_response_headers_hook(
        data={"model": KT}, user_api_key_dict=None, response=None,
        request_headers=PROOF, litellm_call_info={"model_info": {}, "api_base": None, "model_id": None},
    )
    assert "X-KubeTEE-Provider" not in headers
    assert headers["X-KubeTEE-Backend-Attested"] == "not available (no served backend)"


@pytest.mark.parametrize(
    ("params", "info", "api_base", "provider"),
    [
        # The tag alone is row metadata, not where the request went.
        ({"tags": ["origin=kubetee", "tee"]}, {}, "http://10.0.0.1/v1", "unknown"),
        ({"tags": ["origin=kubetee", "tee"]}, {}, "https://kimi.eu-lu-luxembourg-133.inference.kubetee.ai/v1", "kubetee"),
        ({}, {}, "https://glm.na-us-dallas-132.inference.kubetee.ai:443/v1", "kubetee"),
        ({}, {}, "https://GLM.Na-Us-Dallas-132.Inference.KubeTEE.ai/v1", "kubetee"),
        ({"tags": ["origin=kubetee"]}, {}, "https://tee.redpill.ai/v1", "redpill"),
        ({"tags": ["origin=other"]}, {}, "https://x.inference.kubetee.ai/v1", "unknown"),
        ({}, {}, "https://inference.kubetee.ai.evil.example/v1", "unknown"),
        ({}, {}, "https://api.saygm.com/v1", "saygm"),
    ],
)
async def test_provider_decision_from_the_row(monkeypatch, params, info, api_base, provider):
    monkeypatch.setattr(att, "_served_row", lambda _id: {"model_name": "m", "litellm_params": {**params, "api_base": api_base}, "model_info": info})
    backend = att.served_backend({"model_id": "row", "api_base": None, "model_info": {}})
    assert backend["provider"] == provider


async def test_endpoint_is_where_the_request_went_before_the_rows_own_value(monkeypatch):
    row = {"model_name": "m", "litellm_params": {"api_base": "https://row.inference.kubetee.ai/v1"}, "model_info": {}}
    monkeypatch.setattr(att, "_served_row", lambda _id: row)
    reported = att.served_backend({"model_id": "row", "api_base": "https://served.inference.kubetee.ai/v1", "model_info": {}})
    assert reported["api_base"] == "https://served.inference.kubetee.ai/v1"
    fallback_to_row = att.served_backend({"model_id": "row", "api_base": None, "model_info": {}})
    assert fallback_to_row["api_base"] == "https://row.inference.kubetee.ai/v1"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ask", [None, PROOF, NONCE_HDR])
async def test_an_error_after_every_fallback_failed_names_no_backend(monkeypatch, stream, ask):
    """The proxy's error path: the KubeTEE row and its RedPill fallback both fail.

    The request metadata still names the KubeTEE row (the one tried first); the
    hook gets response=None. No provider, no backend, and the KubeTEE pod is not
    asked for evidence.
    """
    backend = Backend()
    backend.status = 503
    router = Router(
        model_list=[
            kubetee_row(backend),
            upstream_row(RP, "redpill-row", "https://tee.redpill.ai/v1", ["origin=redpill", "tee"],
                         reply="litellm.RateLimitError"),
        ],
        fallbacks=[{KT: [RP]}], num_retries=0, allowed_fails=1000, cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(att, "_on_kubetee_inference_domain", lambda host: host == "127.0.0.1")
    fetched: list[str] = []

    async def record(api_base, nonce=None):
        fetched.append(str(api_base))
        return None

    async def payload(nonce):
        return {"stub": True}

    async def no_observe(*args, **kwargs):
        return None

    monkeypatch.setattr(att, "_backend_evidence", record)
    monkeypatch.setattr(att, "_observe_backend_evidence", no_observe)
    monkeypatch.setattr(att, "get_attestation_payload", payload)
    monkeypatch.setattr(att, "_attestation_headers", lambda *a, **k: {"X-KubeTEE-Attestation-Spec": "gateway-stub"})
    data = {"model": KT, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": stream,
            "metadata": {}}
    try:
        with pytest.raises(Exception):
            response = await router.acompletion(**data)
            if stream:
                [chunk async for chunk in response]
        # The routing metadata the proxy reads on its error path names the KubeTEE row.
        assert (data["metadata"].get("model_info") or {}).get("id") == "kubetee-row"
        call_info = ProxyLogging._build_litellm_call_info(data=data, response=None)
        headers = await att.kubetee_attestation_logger.async_post_call_response_headers_hook(
            data=data, user_api_key_dict=None, response=None,
            request_headers=ask or {}, litellm_call_info=call_info,
        ) or {}
    finally:
        backend.close()
    assert "X-KubeTEE-Provider" not in headers
    assert "X-KubeTEE-Backend" not in headers
    assert "X-KubeTEE-Backend-Endpoint" not in headers
    assert fetched == [], "a failed request never asks the first attempted pod for evidence"
    if ask:
        assert headers["X-KubeTEE-Backend-Attested"] == "not available (no served backend)"
        assert BOOT_LABEL not in headers.values()
    if ask is NONCE_HDR:
        assert headers["X-KubeTEE-Attestation-Spec"] == "gateway-stub"  # the gateway's own evidence stays
    if ask is PROOF:
        statement = json.loads(headers["X-KubeTEE-Proof-Statement"])
        assert statement["backend_endpoint"] == ""
        assert statement["backend_evidence_digest"] == ""
