"""A verification stream never switches provider mid-stream, through the real router.

Each case streams through upstream's ``Router`` (the Rust router core). The KubeTEE-hosted rows
are a local HTTP backend that sends a role-only first chunk and then an error, so the failure
happens after the router has handed the stream over and the mid-stream fallback walk runs
(``StreamAttempt.fallback``). The RedPill row is answered by ``mock_response``. A request with
X-KubeTEE-Proof or X-KubeTEE-Nonce must end in an error with no RedPill content; a request with
neither keeps today's fallback; a fallback to another row of the same provider is still allowed.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_attestation as att  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.router_rust.invoke import streaming  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

KT = "moonshotai/kimi-k3.1-pro-tee"
KT2 = "other/kubetee-hosted-tee"
RP = "native-openai/kimi-k3.1-pro-redpill-tee"
UNK = "someone/else-tee"
RP_REPLY = "served-by-redpill"
KT_REPLY = "served-by-kubetee"
NONCE = "ab" * 32


class Backend:
    """A local OpenAI-compatible streaming backend. ``mode`` is ``ok`` or ``role_then_error``."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.posts = 0
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802  # http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                backend.posts += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if backend.mode == "role_then_error":
                    role = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "kimi",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(role)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.2)
                    self.wfile.write(b'data: {"error":{"message":"kt stream died","code":503}}\n\n')
                else:
                    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "kimi",
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": KT_REPLY}, "finish_reason": "stop"}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
                self.close_connection = True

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


def kubetee_row(name: str, row_id: str, backend: Backend) -> dict:
    tags = ["origin=kubetee", "tee"]
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_base": backend.api_base,
                           "api_key": "sk-unit-test-backend", "tags": tags, "num_retries": 0},
        "model_info": {"id": row_id, "tags": tags},
    }


def upstream_row(name: str, row_id: str, api_base: str, tags: list[str]) -> dict:
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/upstream-model", "api_base": api_base, "api_key": "sk-unit-test-upstream",
                           "tags": tags, "num_retries": 0, "mock_response": RP_REPLY},
        "model_info": {"id": row_id, "tags": tags},
    }


@pytest.fixture
def rows(monkeypatch):
    failing = Backend("role_then_error")
    healthy = Backend("ok")
    router = Router(
        model_list=[
            kubetee_row(KT, "kubetee-row", failing),
            kubetee_row(KT2, "kubetee-row-2", healthy),
            upstream_row(RP, "redpill-row", "https://tee.redpill.ai/v1", ["origin=redpill", "tee"]),
            upstream_row(UNK, "unknown-row", "https://api.example.invalid/v1", ["tee"]),
        ],
        fallbacks=[{KT: [RP]}, {UNK: [RP]}],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    yield router, failing, healthy
    failing.close()
    healthy.close()


async def stream(router: Router, model: str, headers: dict | None):
    """Stream `model`; return (content, error) with the error the stream raised, if any."""
    request = {"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True}
    if headers is not None:
        request["proxy_server_request"] = {"headers": headers}
    response = await router.acompletion(**request)
    content = ""
    try:
        async for chunk in response:
            if chunk.choices:
                content += chunk.choices[0].delta.content or ""
    except Exception as error:  # noqa: BLE001  # the stream's own end
        return content, error
    return content, None


def test_the_guard_is_installed_on_the_router():
    assert getattr(streaming.StreamAttempt.fallback, att._STREAM_PATCH_MARK, False)
    assert getattr(streaming.StreamAttempt.fallback_sync, att._STREAM_PATCH_MARK, False)
    assert getattr(streaming.StreamAttempt.retry, att._STREAM_PATCH_MARK, False)


@pytest.mark.parametrize(
    "headers",
    [{"x-kubetee-proof": "1"}, {"X-KubeTEE-Proof": NONCE}, {"x-kubetee-nonce": NONCE}],
)
async def test_a_verification_stream_ends_in_an_error_instead_of_switching_provider(rows, headers):
    router, failing, _ = rows
    content, error = await stream(router, KT, headers)
    assert failing.posts == 1
    assert error is not None, "the stream must end with an error"
    assert RP_REPLY not in content, "no content from the other provider"


@pytest.mark.parametrize("headers", [None, {}, {"x-kubetee-proof": "  "}, {"authorization": "Bearer x"}])
async def test_a_stream_without_verification_keeps_the_fallback(rows, headers):
    router, _, _ = rows
    content, error = await stream(router, KT, headers)
    assert error is None
    assert content == RP_REPLY


async def test_a_fallback_to_the_same_provider_continues(rows, monkeypatch):
    router, _, healthy = rows
    router_fallbacks = Router(
        model_list=router.model_list, fallbacks=[{KT: [KT2]}], num_retries=0, allowed_fails=1000, cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router_fallbacks)
    content, error = await stream(router_fallbacks, KT, {"x-kubetee-proof": "1"})
    assert error is None
    assert content == KT_REPLY
    assert healthy.posts == 1


def test_unknown_is_never_the_same_provider(monkeypatch):
    monkeypatch.setattr(att, "_served_row", lambda _id: {"model_name": UNK, "litellm_params": {"api_base": "https://api.example.invalid/v1"}, "model_info": {}})
    token = att._VERIFIED_STREAM_PROVIDER.set("unknown")
    try:
        with pytest.raises(att.VerifiedStreamProviderSwitchRefused):
            att.refuse_provider_switch({"litellm_params": {"api_base": "https://api.example.invalid/v1"}, "model_info": {"id": "unknown-row"}})
    finally:
        att._VERIFIED_STREAM_PROVIDER.reset(token)


def test_outside_a_mid_stream_recovery_every_hop_is_allowed():
    assert att._VERIFIED_STREAM_PROVIDER.get() is None
    att.refuse_provider_switch({"litellm_params": {"api_base": "https://tee.redpill.ai/v1"}, "model_info": {"id": "redpill-row"}})


def _rows(monkeypatch):
    table = {
        "kubetee-row": {"model_name": KT, "litellm_params": {"api_base": "https://k.inference.kubetee.ai/v1", "tags": ["origin=kubetee"]}, "model_info": {}},
        "redpill-row": {"model_name": RP, "litellm_params": {"api_base": "https://tee.redpill.ai/v1", "tags": ["origin=redpill", "tee"]}, "model_info": {}},
    }
    monkeypatch.setattr(att, "_served_row", lambda model_id: table.get(model_id))


def test_the_stream_header_rebuild_names_the_provider_that_served(monkeypatch):
    _rows(monkeypatch)

    class Processing:
        def _stream_response_headers(self, *, hidden_params, callback_headers, **_):
            return MappingProxyType({"x-litellm-model-id": hidden_params.get("model_id"), **callback_headers})

    assert att.install_stream_provider_refresh(Processing)
    assert att.install_stream_provider_refresh(Processing)  # idempotent
    stale = {att.PROVIDER_HEADER: "kubetee"}
    rebuilt = Processing()._stream_response_headers(hidden_params={"model_id": "redpill-row"}, callback_headers=stale)
    assert rebuilt[att.PROVIDER_HEADER] == "redpill"
    assert rebuilt["x-litellm-model-id"] == "redpill-row"
    same = Processing()._stream_response_headers(hidden_params={"model_id": "kubetee-row"}, callback_headers=stale)
    assert same[att.PROVIDER_HEADER] == "kubetee"
    untouched = Processing()._stream_response_headers(hidden_params={"model_id": "redpill-row"}, callback_headers={})
    assert att.PROVIDER_HEADER not in untouched


def test_the_proxy_rebuild_is_patched():
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    assert getattr(ProxyBaseLLMRequestProcessing._stream_response_headers, att._STREAM_PATCH_MARK, False)
