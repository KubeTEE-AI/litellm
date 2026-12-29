# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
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
from urllib.parse import urlsplit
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


def _event(name: str, payload: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()


def _response(status: str, output: list, usage: dict | None = None) -> dict:
    return {"id": "resp_kt", "object": "response", "created_at": 0, "status": status, "model": "kimi",
            "output": output, "parallel_tool_calls": False, "tool_choice": "auto", "tools": [], "usage": usage}


def responses_stream(out, mode: str) -> None:
    """An OpenAI Responses stream: the lifecycle preamble, then text, or an error event."""
    out.write(_event("response.created", {"type": "response.created", "sequence_number": 0, "response": _response("in_progress", [])}))
    item = {"id": "msg_kt", "type": "message", "status": "in_progress", "role": "assistant", "content": []}
    out.write(_event("response.output_item.added", {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": item}))
    out.write(_event("response.content_part.added", {"type": "response.content_part.added", "sequence_number": 2, "item_id": "msg_kt",
                                                     "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}))
    out.flush()
    if mode == "role_then_error":
        time.sleep(0.2)
        out.write(_event("error", {"type": "error", "sequence_number": 3, "code": "server_error", "message": "kt stream died", "param": None}))
        out.flush()
        return
    done = {"id": "msg_kt", "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": KT_REPLY, "annotations": []}]}
    out.write(_event("response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": 3, "item_id": "msg_kt",
                                                    "output_index": 0, "content_index": 0, "delta": KT_REPLY}))
    out.write(_event("response.output_item.done", {"type": "response.output_item.done", "sequence_number": 4, "output_index": 0, "item": done}))
    out.write(_event("response.completed", {"type": "response.completed", "sequence_number": 5,
                                            "response": _response("completed", [done], {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11})}))
    out.flush()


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
                if self.path.endswith("/responses"):
                    responses_stream(self.wfile, backend.mode)
                elif backend.mode == "role_then_error":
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


def upstream_row(name: str, row_id: str, api_base: str, tags: list[str]) -> dict:
    model, api_key, policy = upstream_policy(api_base, tags)
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": api_base, "api_key": api_key,
                           "tags": tags, "num_retries": 0, "mock_response": RP_REPLY},
        "model_info": {"id": row_id, "tags": tags, **policy},
    }


def _router(failing: Backend, healthy: Backend, fallbacks: list, num_retries: int = 0) -> Router:
    return Router(
        model_list=[
            kubetee_row(KT, "kubetee-row", failing),
            kubetee_row(KT2, "kubetee-row-2", healthy),
            upstream_row(RP, "redpill-row", "https://tee.redpill.ai/v1", ["origin=redpill", "tee"]),
            upstream_row(UNK, "unknown-row", "https://api.example.invalid/v1", ["tee"]),
        ],
        fallbacks=fallbacks,
        num_retries=num_retries,
        allowed_fails=1000,
        cooldown_time=0,
    )


@pytest.fixture
def rows(monkeypatch):
    # The local backends stand in for hosts on KubeTEE's inference domain.
    on_domain = att._on_kubetee_inference_domain
    monkeypatch.setattr(att, "_on_kubetee_inference_domain", lambda host: host == "127.0.0.1" or on_domain(host))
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
    for name in ("fallback", "fallback_sync", "retry"):
        assert getattr(getattr(streaming.StreamAttempt, name), att._STREAM_PATCH_MARK, False), name


def _assert_refused(error: BaseException | None) -> None:
    assert error is not None, "the stream must end with an error"
    assert att.VERIFIED_STREAM_ERROR_CODE in str(error)
    assert getattr(error, "provider_specific_fields", {}) == {"kubetee_error_code": att.VERIFIED_STREAM_ERROR_CODE}
    assert getattr(error, "status_code", None) == 503


@pytest.mark.parametrize(
    "headers",
    [{"x-kubetee-proof": "1"}, {"X-KubeTEE-Proof": NONCE}, {"x-kubetee-nonce": NONCE},
     {"x-kubetee-nonce": NONCE.upper(), "x-kubetee-proof": "1"}],
)
async def test_a_verification_stream_ends_in_an_error_instead_of_switching_provider(rows, headers):
    router, failing, _ = rows
    content, error = await stream(router, KT, headers)
    assert failing.posts == 1
    _assert_refused(error)
    assert RP_REPLY not in content, "no content from the other provider"


async def test_the_refused_hop_is_not_retried(rows, monkeypatch):
    _, failing, healthy = rows
    router = _router(failing, healthy, [{KT: [RP]}], num_retries=3)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    started = time.monotonic()
    content, error = await stream(router, KT, {"x-kubetee-proof": "1"})
    elapsed = time.monotonic() - started
    _assert_refused(error)
    assert RP_REPLY not in content
    assert elapsed < 3, f"no backoff retries of a refused hop ({elapsed:.1f}s)"


@pytest.mark.parametrize(
    "headers",
    [None, {}, {"x-kubetee-proof": "  "}, {"authorization": "Bearer x"},
     # A malformed nonce gets only an error header from the response hook: not a verification request.
     {"x-kubetee-nonce": ""}, {"x-kubetee-nonce": "not-hex"}, {"x-kubetee-nonce": "zz", "x-kubetee-proof": "1"}],
)
async def test_a_stream_without_verification_keeps_the_fallback(rows, headers):
    router, _, _ = rows
    content, error = await stream(router, KT, headers)
    assert error is None
    assert content == RP_REPLY


async def test_a_fallback_between_two_kubetee_rows_continues(rows, monkeypatch):
    _, failing, healthy = rows
    router = _router(failing, healthy, [{KT: [KT2]}])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    content, error = await stream(router, KT, {"x-kubetee-proof": "1"})
    assert error is None
    assert content == KT_REPLY
    assert healthy.posts == 1


async def test_a_bug_in_the_check_never_breaks_a_normal_stream(rows, monkeypatch):
    router, _, _ = rows

    def broken(_request):
        raise RuntimeError("bug")

    monkeypatch.setattr(att, "_is_verification_request", broken)
    content, error = await stream(router, KT, None)
    assert error is None
    assert content == RP_REPLY


ROW_TABLE = {
    "kubetee-row": {"api_base": "https://a.inference.kubetee.ai/v1", "tags": ["origin=kubetee"]},
    "kubetee-row-2": {"api_base": "https://b.inference.kubetee.ai/v1", "tags": ["origin=kubetee"]},
    "redpill-row": {"api_base": "https://tee.redpill.ai/v1", "tags": ["origin=redpill", "tee"]},
    "chutes-row": {"api_base": "https://llm.chutes.ai/v1", "tags": ["origin=chutes", "tee"]},
    "unknown-row": {"api_base": "https://api.example.invalid/v1", "tags": []},
    "unknown-row-2": {"api_base": "https://api2.example.invalid/v1", "tags": []},
}


@pytest.mark.parametrize(
    ("served", "target", "refused"),
    [
        ("kubetee-row", "redpill-row", True),
        ("kubetee-row", "unknown-row", True),
        ("kubetee-row", "kubetee-row-2", False),
        ("kubetee-row", "kubetee-row", False),
        ("redpill-row", "chutes-row", True),
        ("redpill-row", "redpill-row", False),
        ("redpill-row", "unknown-row", False),
        ("unknown-row", "redpill-row", False),
        ("unknown-row", "unknown-row-2", False),
        ("unknown-row", "unknown-row", False),
    ],
)
def test_which_switches_are_refused(monkeypatch, served, target, refused):
    monkeypatch.setattr(att, "_served_row", lambda model_id: {"model_name": model_id, "litellm_params": ROW_TABLE[model_id], "model_info": {}} if model_id in ROW_TABLE else None)
    origin = att._StreamOrigin(att._deployment_provider(served), served)
    token = att._VERIFIED_STREAM.set(origin)
    try:
        hop = {"litellm_params": ROW_TABLE[target], "model_info": {"id": target}}
        if refused:
            with pytest.raises(att.VerifiedStreamProviderSwitchRefused) as raised:
                att.refuse_provider_switch(hop)
            assert raised.value.status_code == 412
            assert origin.refused
        else:
            att.refuse_provider_switch(hop)
            assert not origin.refused
    finally:
        att._VERIFIED_STREAM.reset(token)


def test_an_unclassified_verification_row_lets_only_itself_continue(monkeypatch):
    monkeypatch.setattr(att, "_served_row", lambda model_id: None)
    origin = att._StreamOrigin(att.PROVIDER_UNKNOWN, "row-a", strict=True)
    token = att._VERIFIED_STREAM.set(origin)
    try:
        att.refuse_provider_switch({"litellm_params": {}, "model_info": {"id": "row-a"}})
        with pytest.raises(att.VerifiedStreamProviderSwitchRefused):
            att.refuse_provider_switch({"litellm_params": {}, "model_info": {"id": "row-b"}})
    finally:
        att._VERIFIED_STREAM.reset(token)


def test_outside_a_mid_stream_recovery_every_hop_is_allowed():
    assert att._VERIFIED_STREAM.get() is None
    att.refuse_provider_switch({"litellm_params": {"api_base": "https://tee.redpill.ai/v1"}, "model_info": {"id": "redpill-row"}})


# --- end to end through the proxy app: the HTTP status and the SSE bytes a client reads ---------

MASTER_KEY = "sk-unit-test-master"


@pytest.fixture
def gateway(rows, monkeypatch):
    router, failing, healthy = rows
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    return router, failing, healthy


async def _post(path: str, body: dict, headers: dict) -> tuple[int, dict, str]:
    import httpx

    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        async with client.stream("POST", path, json=body,
                                 headers={"Authorization": f"Bearer {MASTER_KEY}", **headers}) as response:
            text = (await response.aread()).decode()
            return response.status_code, {k.lower(): v for k, v in response.headers.items()}, text


CHAT = {"model": KT, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True}
MESSAGES = {"model": KT, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True}


async def test_proxy_chat_stream_with_proof_ends_in_the_coded_error_frame(gateway):
    status, headers, body = await _post("/v1/chat/completions", CHAT, {"X-KubeTEE-Proof": "1"})
    assert status == 200
    frames = [f for f in body.split("\n\n") if f]
    assert frames[0].startswith("data: ") and '"role": "assistant"' in frames[0].replace('":"', '": "')
    error = json.loads(frames[-2][len("data: "):])["error"]
    assert frames[-1] == "data: [DONE]"
    assert att.VERIFIED_STREAM_ERROR_CODE in error["message"]
    assert error["provider_specific_fields"]["kubetee_error_code"] == att.VERIFIED_STREAM_ERROR_CODE
    assert error["code"] == "503"
    assert RP_REPLY not in body and "served-" not in body.replace(KT_REPLY, "")
    assert headers["x-kubetee-provider"] == "kubetee"


async def test_proxy_chat_stream_without_verification_still_falls_back(gateway):
    status, _, body = await _post("/v1/chat/completions", CHAT, {})
    assert status == 200
    content = "".join(
        (json.loads(f[len("data: "):])["choices"][0]["delta"].get("content") or "")
        for f in body.split("\n\n") if f.startswith("data: {") and '"choices"' in f
    )
    assert content == RP_REPLY


async def test_proxy_messages_stream_with_proof_ends_in_the_coded_anthropic_error(gateway):
    status, headers, body = await _post("/v1/messages", MESSAGES, {"X-KubeTEE-Proof": "1"})
    assert status == 503, body
    error = json.loads(body)
    assert error["type"] == "error"
    assert att.VERIFIED_STREAM_ERROR_CODE in error["error"]["message"]
    assert RP_REPLY not in body


async def test_proxy_messages_stream_without_verification_falls_back_and_names_redpill(gateway):
    status, headers, body = await _post("/v1/messages", MESSAGES, {})
    assert status == 200
    assert "event: message_start" in body
    assert headers["x-kubetee-provider"] == "redpill"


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


@pytest.mark.parametrize("missing", ["class", "module"])
def test_a_base_without_the_stream_recovery_class_stops_the_import(monkeypatch, missing):
    """Without StreamAttempt the guard has nothing to wrap; the module must not load as if it had."""
    from litellm.router_rust import invoke
    from litellm.router_rust.invoke import streaming

    if missing == "class":
        monkeypatch.delattr(streaming, "StreamAttempt")
    else:
        monkeypatch.delattr(invoke, "streaming")
        monkeypatch.setitem(sys.modules, "litellm.router_rust.invoke.streaming", None)
    with pytest.raises(RuntimeError, match="verified-stream guard not installed"):
        att._require_verified_stream_guard()


def test_the_start_check_requires_every_recovery_entry_to_be_guarded(monkeypatch):
    from litellm.router_rust.invoke.streaming import StreamAttempt

    att.assert_installed()
    for name in ("fallback", "fallback_sync", "retry"):
        with monkeypatch.context() as patch:
            patch.setattr(StreamAttempt, name, getattr(StreamAttempt, name).__wrapped__)
            with pytest.raises(RuntimeError, match=f"StreamAttempt.{name} is not guarded"):
                att.assert_installed()
