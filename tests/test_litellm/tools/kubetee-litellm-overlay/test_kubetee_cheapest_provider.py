# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Cheapest provider first, and a failed call retried on the next provider of the same model.

Decision 2026-12-20: every model is served through every provider we have a row for, cheapest
provider first, with one client price per model (the cheapest provider's), and a failed call moves
on to another provider of the same model. The gateway does this with LiteLLM's own per-row
``litellm_params.order`` (1 = the provider that costs us least) and its order fallback, which walks
the order levels of the request's own group. Each case runs through upstream's ``Router`` (the Rust
router core) with the router settings both gateways run (``num_retries: 3``, ``cooldown_time: 5``,
``enable_pre_call_checks``, ``session_affinity``) and rows shaped like the live ones: outside rows
with ``num_retries: 0`` and the guard's contract, answered by ``mock_response`` so no request leaves
the test; KubeTEE-hosted rows as a local HTTP backend.

Covered: the cheapest row serves; a failure is tried once and moves to the next order level, never
to another group; the headers and the proof name the row that served; the client pays the row price
whichever row served; a verification stream is not continued on the next level after it started;
sessions go back to the cheapest row after a failover; ``order`` never reaches the upstream; a
"-tee" model is never served by a row that is not TEE (``kubetee_attestation.refuse_non_tee_row``);
and why ``cost-based-routing`` is not used (it ranks by the client price, the same on every row).
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_attestation as att  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.utils import ProxyLogging  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

DS = "deepseek/deepseek-v4.1-flash-1214-tee"
OTHER = "other/model-tee"
PHALA_REPLY = "served-by-phala"
CHUTES_REPLY = "served-by-chutes"
OTHER_REPLY = "served-by-another-group"
REDPILL_REPLY = "served-by-redpill"
KT_REPLY = "served-by-kubetee"
NONCE = "ab" * 32
PROOF = {"x-kubetee-proof": "1"}
NONCE_HDR = {"x-kubetee-nonce": NONCE}
FAIL = "litellm.InternalServerError"
# The client price both live DeepSeek V4.1 Flash 1214 rows bill (Phala's price), per token.
PRICE_IN, PRICE_OUT = 3e-7, 1.2e-6
# Both gateways' router settings as GET /router/settings reported them (2026-12-21 00:25 EET): num_retries,
# cooldown_time and the pre-call checks from the config file (fleet-kubetee litellm/{staging,production}/
# values.yaml), routing_strategy and allowed_fails from the database (LiteLLM_Config router_settings, written
# with POST /config/update). The saved fallbacks are tested on their own below.
GATEWAY_SETTINGS = {"num_retries": 3, "cooldown_time": 5, "allowed_fails": 3, "enable_pre_call_checks": True,
                    "optional_pre_call_checks": ["session_affinity"], "routing_strategy": "least-busy"}
# The order filter runs before the strategy (router-core select.rs), so every strategy gives the same walk.
STRATEGIES = ["least-busy", "simple-shuffle", "cost-based-routing"]


@pytest.fixture(autouse=True)
def upstream_keys(monkeypatch):
    for key_env in ("PHALA_AI_API_KEY", "CHUTES_API_KEY", "REDPILL_API_KEY"):
        monkeypatch.setenv(key_env, "sk-unit-test-upstream")


def phala_row(order: int | None, reply: str = PHALA_REPLY, name: str = DS, row_id: str = "phala-row") -> dict:
    tags = ["origin=phala", "tee"]
    params = {"model": "openai/deepseek/deepseek-v4.1-flash-1214", "api_base": "https://inference.phala.com/v1",
              "api_key": "os.environ/PHALA_AI_API_KEY", "tags": tags, "num_retries": 0, "mock_response": reply,
              "input_cost_per_token": PRICE_IN, "output_cost_per_token": PRICE_OUT}
    if order is not None:
        params["order"] = order
    info = {"id": row_id, "tags": tags, "allow_fail_open": False, "upstream_tracking": "receipt-forwarded-unverified"}
    return {"model_name": name, "litellm_params": params, "model_info": info}


def chutes_row(order: int | None, reply: str = CHUTES_REPLY, name: str = DS, row_id: str = "chutes-row",
               tee: bool = True) -> dict:
    tags = ["origin=chutes", "tee"] if tee else ["origin=chutes"]
    model = "openai/deepseek-ai/DeepSeek-V4.1-Flash-1214" + ("-TEE" if tee else "")
    params = {"model": model, "api_base": "https://llm.chutes.ai/v1", "api_key": "os.environ/CHUTES_API_KEY",
              "tags": tags, "num_retries": 0, "mock_response": reply,
              "input_cost_per_token": PRICE_IN, "output_cost_per_token": PRICE_OUT}
    if order is not None:
        params["order"] = order
    info = {"id": row_id, "tags": tags, "allow_fail_open": False, "upstream_tracking": "receipt-forwarded-unverified"}
    return {"model_name": name, "litellm_params": params, "model_info": info}


def redpill_row(order: int, name: str) -> dict:
    tags = ["origin=redpill", "tee"]
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/moonshotai/kimi-k3.1-pro", "api_base": "https://tee.redpill.ai/v1",
                           "api_key": "os.environ/REDPILL_API_KEY", "tags": tags, "num_retries": 0,
                           "mock_response": REDPILL_REPLY, "order": order},
        "model_info": {"id": "redpill-row", "tags": tags, "allow_fail_open": False,
                       "upstream_tracking": "receipt-forwarded-unverified", "access_groups": ["origin-redpill-models"]},
    }


class Backend:
    """A local OpenAI-compatible backend: ``ok``, ``error`` (one status for every POST) or
    ``role_then_error`` (a stream that sends a role-only chunk and then fails)."""

    def __init__(self, reply: str = KT_REPLY) -> None:
        self.mode = "ok"
        self.status = 503
        self.reply = reply
        self.bodies: list[dict] = []
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802  # http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                backend.bodies.append(body)
                if backend.mode == "error":
                    payload = json.dumps({"error": {"message": f"backend answered {backend.status}"}}).encode()
                    self._send(backend.status, "application/json", payload)
                elif body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if backend.mode == "role_then_error":
                        role = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(role)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.2)
                        self.wfile.write(b'data: {"error":{"message":"stream died","code":503}}\n\n')
                    else:
                        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": backend.reply}, "finish_reason": "stop"}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    payload = json.dumps({
                        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": backend.reply}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }).encode()
                    self._send(200, "application/json", payload)

            def _send(self, status: int, content_type: str, payload: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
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


def kubetee_row(row_id: str, backend: Backend, order: int | None, name: str = DS) -> dict:
    tags = ["origin=kubetee", "tee"]
    params = {"model": "openai/deepseek-ai/DeepSeek-V4.1-Flash-1214", "api_base": backend.api_base,
              "api_key": "sk-unit-test-backend", "tags": tags, "num_retries": 0,
              "input_cost_per_token": PRICE_IN, "output_cost_per_token": PRICE_OUT}
    if order is not None:
        params["order"] = order
    return {"model_name": name, "litellm_params": params, "model_info": {"id": row_id, "tags": tags}}


@pytest.fixture
def gateway(monkeypatch):
    """Install a router the way the proxy holds it, with the attestation logger's hop check, and
    record every row an attempt was about to call (the hop check runs before each attempt)."""
    attempts: list[str] = []
    original = att.refuse_non_tee_row

    def recorded(deployment):
        attempts.append(str(((deployment or {}).get("model_info") or {}).get("id")))
        return original(deployment)

    monkeypatch.setattr(att, "refuse_non_tee_row", recorded)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    # A local backend stands in for a host on KubeTEE's inference domain.
    on_domain = att._on_kubetee_inference_domain
    monkeypatch.setattr(att, "_on_kubetee_inference_domain", lambda host: host == "127.0.0.1" or on_domain(host))

    def install(model_list: list[dict], **settings) -> Router:
        router = Router(model_list=model_list, **{**GATEWAY_SETTINGS, **settings})
        monkeypatch.setattr(proxy_server, "llm_router", router)
        attempts.clear()
        return router

    return install, attempts


async def ask(router: Router, model: str = DS, *, stream: bool = False, session: str | None = None,
              headers: dict | None = None, **extra):
    request = {"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": stream, **extra}
    if session is not None:
        request["metadata"] = {"session_id": session}
    if headers is not None:
        request["proxy_server_request"] = {"headers": headers}
    response = await router.acompletion(**request)
    if not stream:
        return response, response.choices[0].message.content, None
    content, error = "", None
    try:
        async for chunk in response:
            if chunk.choices:
                content += chunk.choices[0].delta.content or ""
    except Exception as raised:  # noqa: BLE001  # the stream's own end
        error = raised
    return response, content, error


def served_id(response) -> str | None:
    return response._hidden_params.get("model_id")


# --- the guard accepts the rows -------------------------------------------------------------------


@pytest.mark.parametrize("row", [phala_row(1), chutes_row(2)])
def test_the_row_guard_accepts_an_outside_row_with_an_order(row):
    redpill_tee.validate_public_upstream_deployment(row["litellm_params"], row["model_info"])


@pytest.mark.parametrize("retries", [1, 3])
def test_an_outside_row_still_asks_for_no_retry(retries):
    row = phala_row(1)
    with pytest.raises(ValueError, match="num_retries must be 0"):
        redpill_tee.validate_public_upstream_deployment({**row["litellm_params"], "num_retries": retries}, row["model_info"])


@pytest.mark.parametrize("field", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
def test_an_outside_row_still_names_no_other_group(field):
    row = phala_row(1)
    with pytest.raises(ValueError, match="no automatic fallback to another model group"):
        redpill_tee.validate_public_upstream_deployment({**row["litellm_params"], field: [OTHER]}, row["model_info"])


# --- cheapest first, then the next provider of the same model ---------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_the_cheapest_row_serves_every_new_request(gateway, strategy):
    install, attempts = gateway
    router = install([chutes_row(2), phala_row(1)], routing_strategy=strategy)
    for session in (None, "session-0001", "session-0002", "session-0003"):
        response, content, _ = await ask(router, session=session)
        assert (served_id(response), content) == ("phala-row", PHALA_REPLY)
    assert attempts == ["phala-row"] * 4


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_a_failed_call_is_tried_once_and_moves_to_the_next_provider(gateway, strategy):
    install, attempts = gateway
    router = install([phala_row(1, reply=FAIL), chutes_row(2)], routing_strategy=strategy)
    response, content, _ = await ask(router)
    assert (served_id(response), content) == ("chutes-row", CHUTES_REPLY)
    assert attempts == ["phala-row", "chutes-row"], "the failed row is not retried (row num_retries 0 beats router num_retries 3)"
    walk = response._hidden_params["additional_headers"]
    assert (walk["x-litellm-attempted-retries"], walk["x-litellm-attempted-fallbacks"]) == (0, 1)


async def test_the_walk_never_leaves_the_group(gateway):
    """No saved fallbacks (production today): the order walk ends with the group's last order level."""
    install, attempts = gateway
    router = install([phala_row(1, reply=FAIL), chutes_row(2, reply=FAIL),
                      phala_row(1, reply=OTHER_REPLY, name=OTHER, row_id="other-group-row")])
    with pytest.raises(Exception) as raised:
        await ask(router)
    assert OTHER_REPLY not in str(raised.value)
    assert attempts == ["phala-row", "chutes-row"]


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_a_failed_chutes_call_moves_to_the_phala_row_in_the_same_call(gateway, strategy):
    """The live shape since 2026-12-21 (Pierre, 00:06): Chutes order 1, Phala order 2 as its fallback. A Chutes
    failure inside one call is answered by Phala in that call. The outside rows' num_retries 0 and the guard's
    no-fallbacks rule do not stop it: the order walk is the router's own, not a row fallback."""
    install, attempts = gateway
    router = install([phala_row(2), chutes_row(1, reply=FAIL)], routing_strategy=strategy)
    response, content, _ = await ask(router)
    assert (served_id(response), content) == ("phala-row", PHALA_REPLY)
    assert attempts == ["chutes-row", "phala-row"]


@pytest.mark.parametrize("order", [None, 1])
async def test_peer_rows_get_no_in_call_failover(gateway, order):
    """Rows of one order, or without any (Kimi K3.1 Pro and GLM 5.3: RedPill beside Phala), are peers: the
    strategy picks one, and with the rows' num_retries 0 a failure ends that call, though a healthy peer is
    there. Only a higher order level is walked to."""
    install, attempts = gateway
    router = install([phala_row(order, reply=FAIL), chutes_row(order)])
    outcomes = []
    for _ in range(6):
        before = len(attempts)
        try:
            response, _, _ = await ask(router)
            outcomes.append(("served", served_id(response)))
        except Exception:
            outcomes.append(("failed", attempts[-1]))
        assert len(attempts) - before == 1, "one attempt per call: the healthy peer is not tried after a failure"
    assert ("failed", "phala-row") in outcomes
    assert set(outcomes) <= {("served", "chutes-row"), ("failed", "phala-row")}


async def test_saved_fallbacks_run_after_the_last_order_level(gateway):
    """router_settings.fallbacks (database-owned) hop to another group only after every order level of the
    request's group has failed."""
    install, attempts = gateway
    router = install([chutes_row(1, reply=FAIL), phala_row(2, reply=FAIL),
                      phala_row(None, reply=OTHER_REPLY, name=OTHER, row_id="other-group-row")],
                     fallbacks=[{DS: [OTHER]}])
    response, content, _ = await ask(router)
    assert (served_id(response), content) == ("other-group-row", OTHER_REPLY)
    assert attempts == ["chutes-row", "phala-row", "other-group-row"]


async def test_a_saved_fallback_for_groups_that_are_gone_changes_nothing(gateway):
    """Staging still saves deepseek/deepseek-v4.1-flash-1017 -> native-openai/deepseek-v4.1-flash-1017-redpill-tee,
    and neither group exists: a request to a live group never matches the entry."""
    install, attempts = gateway
    router = install([chutes_row(1, reply=FAIL), phala_row(2)],
                     fallbacks=[{"deepseek/deepseek-v4.1-flash-1017": ["native-openai/deepseek-v4.1-flash-1017-redpill-tee"]}])
    response, content, _ = await ask(router)
    assert (served_id(response), content) == ("phala-row", PHALA_REPLY)
    assert attempts == ["chutes-row", "phala-row"]


async def test_an_unordered_group_is_unchanged(gateway):
    """A group whose rows carry no order keeps the plain pick: no order walk (today's rows)."""
    install, attempts = gateway
    router = install([phala_row(None, reply=FAIL), chutes_row(None, reply=FAIL)])
    with pytest.raises(Exception):
        await ask(router)
    assert len(attempts) == 1


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("fallback_on_unsupported_params", [True, False])
async def test_a_bad_request_moves_on_unless_the_router_says_otherwise(gateway, status, fallback_on_unsupported_params):
    """A provider's 400/413/422 ends the walk only with fallback_on_unsupported_params false. Its default,
    true, is what both gateways run (router_settings does not set it): a request one provider rejects is
    tried on the next."""
    install, attempts = gateway
    cheap, dear = Backend(), Backend(reply="served-by-the-next-provider")
    cheap.mode, cheap.status = "error", status
    try:
        router = install([kubetee_row("cheap-row", cheap, 1), kubetee_row("dear-row", dear, 2)],
                         fallback_on_unsupported_params=fallback_on_unsupported_params)
        if fallback_on_unsupported_params:
            response, content, _ = await ask(router)
            assert (served_id(response), content) == ("dear-row", "served-by-the-next-provider")
            assert attempts == ["cheap-row", "dear-row"]
        else:
            with pytest.raises(Exception) as raised:
                await ask(router)
            assert getattr(raised.value, "status_code", None) == status
            assert attempts == ["cheap-row"] and not dear.bodies
    finally:
        cheap.close()
        dear.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("headers", [None, PROOF, NONCE_HDR])
async def test_the_headers_and_the_proof_name_the_row_that_served(gateway, monkeypatch, stream, headers):
    install, _ = gateway
    fetched: list[str] = []

    async def no_evidence(api_base, nonce=None):
        fetched.append(str(api_base))

    async def nothing(*args, **kwargs):
        return None

    async def payload(nonce):
        return {"stub": True}

    monkeypatch.setattr(att, "_backend_evidence", no_evidence)
    monkeypatch.setattr(att, "_observe_backend_evidence", nothing)
    monkeypatch.setattr(att, "get_attestation_payload", payload)
    monkeypatch.setattr(att, "_attestation_headers", lambda *a, **k: {"X-KubeTEE-Attestation-Spec": "gateway-stub"})
    router = install([phala_row(1, reply=FAIL), chutes_row(2)])
    data = {"model": DS, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": stream}
    response, content, error = await ask(router, stream=stream)
    assert error is None and content == CHUTES_REPLY
    call_info = ProxyLogging._build_litellm_call_info(data=data, response=response)
    out = await att.kubetee_attestation_logger.async_post_call_response_headers_hook(
        data=data, user_api_key_dict=None, response=response, request_headers=headers or {}, litellm_call_info=call_info,
    )
    assert out["X-KubeTEE-Provider"] == "chutes"
    if headers:
        assert out["X-KubeTEE-Backend-Endpoint"] == "https://llm.chutes.ai/v1"
        assert out["X-KubeTEE-Backend-Attested"] == "not available (provider: chutes)"
        assert "inference.phala.com" not in json.dumps(out)
    if headers is PROOF:
        statement = json.loads(out["X-KubeTEE-Proof-Statement"])
        assert statement["backend_endpoint"] == "https://llm.chutes.ai/v1"
        assert statement["backend_evidence_digest"] == ""
    assert fetched == [], "an outside provider is never asked for KubeTEE evidence"


@pytest.mark.parametrize("failing_first", [False, True])
async def test_the_client_pays_the_row_price_whichever_provider_served(gateway, failing_first):
    install, _ = gateway
    router = install([phala_row(1, reply=FAIL if failing_first else PHALA_REPLY), chutes_row(2)])
    response, _, _ = await ask(router)
    assert served_id(response) == ("chutes-row" if failing_first else "phala-row")
    usage = response.usage
    expected = usage.prompt_tokens * PRICE_IN + usage.completion_tokens * PRICE_OUT
    assert response._hidden_params["response_cost"] == pytest.approx(expected)


async def test_order_is_not_sent_upstream(gateway):
    install, _ = gateway
    backend = Backend()
    try:
        router = install([kubetee_row("kubetee-row", backend, 1)])
        await ask(router)
        assert backend.bodies and all("order" not in body for body in backend.bodies)
    finally:
        backend.close()


# --- a verification stream is not continued on the next level after it started ---------------------


@pytest.mark.parametrize("headers", [PROOF, NONCE_HDR])
async def test_a_verification_stream_is_not_continued_on_the_next_order_level(gateway, headers):
    install, _ = gateway
    backend = Backend()
    backend.mode = "role_then_error"
    try:
        router = install([kubetee_row("kubetee-row", backend, 1), redpill_row(2, DS)], num_retries=0, cooldown_time=0)
        _, content, error = await ask(router, stream=True, headers=headers)
        assert error is not None and att.VERIFIED_STREAM_ERROR_CODE in str(error)
        assert REDPILL_REPLY not in content, "no content from the other provider"
    finally:
        backend.close()


async def test_a_plain_stream_continues_on_the_next_order_level(gateway):
    install, _ = gateway
    backend = Backend()
    backend.mode = "role_then_error"
    try:
        router = install([kubetee_row("kubetee-row", backend, 1), redpill_row(2, DS)], num_retries=0, cooldown_time=0)
        _, content, error = await ask(router, stream=True, headers={})
        assert error is None
        assert content == REDPILL_REPLY
    finally:
        backend.close()


# --- session affinity ----------------------------------------------------------------------------


async def test_a_session_goes_back_to_the_cheapest_row_after_a_failover(gateway):
    install, _ = gateway
    cheap, dear = Backend("cheap"), Backend("dear")
    try:
        router = install([kubetee_row("dear-row", dear, 2), kubetee_row("cheap-row", cheap, 1)])
        assert served_id((await ask(router, session="session-0001"))[0]) == "cheap-row"
        cheap.mode = "error"
        assert served_id((await ask(router, session="session-0001"))[0]) == "dear-row"
        cheap.mode = "ok"
        assert served_id((await ask(router, session="session-0001"))[0]) == "cheap-row"
    finally:
        cheap.close()
        dear.close()


async def test_a_session_started_while_the_cheapest_row_cools_down_stays_on_its_row(gateway):
    """Known gap, documented: the pin wins over the order until it expires (1 h after the last turn)."""
    install, _ = gateway
    cheap, dear = Backend("cheap"), Backend("dear")
    try:
        router = install([kubetee_row("dear-row", dear, 2), kubetee_row("cheap-row", cheap, 1)],
                         allowed_fails=0, cooldown_time=1)
        cheap.mode = "error"
        assert served_id((await ask(router))[0]) == "dear-row"  # the cheap row now cools down
        posts = len(cheap.bodies)
        assert served_id((await ask(router, session="session-started-in-cooldown"))[0]) == "dear-row"
        assert len(cheap.bodies) == posts, "a cooling row is not tried"
        cheap.mode = "ok"
        await asyncio.sleep(1.5)
        assert served_id((await ask(router, session="session-started-later"))[0]) == "cheap-row"
        assert served_id((await ask(router, session="session-started-in-cooldown"))[0]) == "dear-row"
    finally:
        cheap.close()
        dear.close()


# --- a "-tee" model is never served by a row that is not TEE ----------------------------------------


async def test_a_non_tee_row_of_a_tee_model_is_never_called(gateway):
    install, attempts = gateway
    router = install([chutes_row(1, reply="served-by-a-non-tee-row", row_id="non-tee-row", tee=False), chutes_row(2)])
    response, content, _ = await ask(router)
    assert (served_id(response), content) == ("chutes-row", CHUTES_REPLY)
    assert attempts == ["non-tee-row", "chutes-row"]


async def test_a_tee_model_with_no_tee_row_left_fails(gateway):
    install, _ = gateway
    router = install([chutes_row(1, reply="served-by-a-non-tee-row", row_id="non-tee-row", tee=False)])
    with pytest.raises(Exception) as raised:
        await ask(router)
    assert "served-by-a-non-tee-row" not in str(raised.value)
    assert "is a TEE model" in str(raised.value)


async def test_a_model_without_the_suffix_is_not_checked(gateway):
    install, attempts = gateway
    router = install([chutes_row(None, reply="served-plain", name="vendor/plain-model", row_id="plain-row", tee=False)])
    _, content, _ = await ask(router, model="vendor/plain-model")
    assert content == "served-plain"
    assert attempts == ["plain-row"]


@pytest.mark.parametrize(
    ("name", "params", "info", "refused"),
    [
        (DS, {"api_base": "https://llm.chutes.ai/v1", "tags": ["origin=chutes", "tee"]}, {}, False),
        (DS, {"api_base": "https://inference.phala.com/v1"}, {"tags": ["origin=phala", "tee"]}, False),
        (DS, {"api_base": "https://dsv41-flash.na-us-dallas-132.inference.kubetee.ai:443/v1", "tags": ["origin=kubetee"]}, {}, False),
        # The staging reax rows: KubeTEE-hosted with no tags at all.
        (DS, {"api_base": "https://reax-1-5.na-us-dallas-132.inference.kubetee.ai:443"}, {}, False),
        (DS, {"api_base": "https://llm.chutes.ai/v1", "tags": ["origin=chutes"]}, {}, True),
        (DS, {"api_base": "https://api.saygm.com/v1", "tags": ["origin=saygm"]}, {}, True),
        (DS, {"api_base": "https://x.inference.kubetee.ai/v1", "tags": ["origin=chutes"]}, {}, True),
        (DS, {}, {}, True),
        ("VENDOR/Model-TEE", {"api_base": "https://llm.chutes.ai/v1", "tags": ["origin=chutes"]}, {}, True),
        ("anthropic/claude-opus-5-5", {"api_base": "https://api.saygm.com/v1", "tags": ["origin=saygm"]}, {}, False),
        (None, {"api_base": "https://api.saygm.com/v1"}, {}, False),
    ],
)
def test_which_rows_a_tee_model_may_use(name, params, info, refused):
    deployment = {"model_name": name, "litellm_params": params, "model_info": {"id": "row", **info}}
    if refused:
        with pytest.raises(att.NonTeeRowRefused) as raised:
            att.refuse_non_tee_row(deployment)
        assert raised.value.status_code == 412
    else:
        att.refuse_non_tee_row(deployment)


def test_a_value_that_is_no_deployment_is_left_to_the_router():
    for deployment in (None, "row", ["row"]):
        att.refuse_non_tee_row(deployment)


def test_a_tee_model_row_with_malformed_fields_is_refused():
    with pytest.raises(att.NonTeeRowRefused):
        att.refuse_non_tee_row({"model_name": DS, "litellm_params": "x", "model_info": None})


# --- why cost-based-routing is not used -------------------------------------------------------------


@pytest.mark.parametrize("first", ["chutes", "phala"])
async def test_cost_based_routing_cannot_tell_providers_billed_at_one_price(gateway, first):
    """It ranks rows by their litellm_params prices: the client price, the same on every row of a
    group, so the rows tie and the first one listed always wins, whatever the provider costs us."""
    install, _ = gateway
    rows = [chutes_row(None), phala_row(None)] if first == "chutes" else [phala_row(None), chutes_row(None)]
    router = install(rows, routing_strategy="cost-based-routing")
    served = {served_id((await ask(router))[0]) for _ in range(4)}
    assert served == {f"{first}-row"}



# --- rows without an order, blocked rows and rows in cooldown ---------------------------------------
# The base's order walk starts its first level at the group's lowest order, counting blocked rows and
# rows in cooldown (router-core call.rs fallback_targets: ``unwrap_or(orders[0])``). These cases pin
# that behaviour and the row rule it gives: a blocked row carries no order until it is unblocked.


async def test_a_blocked_row_with_the_lowest_order_makes_the_walk_repeat_the_failed_row(gateway):
    install, attempts = gateway
    backend = Backend()
    try:
        own = kubetee_row("own-row", backend, 1)
        own["model_info"]["blocked"] = True
        router = install([own, phala_row(2, reply=FAIL), chutes_row(3)])
        response, _, _ = await ask(router)
        assert served_id(response) == "chutes-row"
        assert attempts == ["phala-row", "phala-row", "chutes-row"]
        assert backend.bodies == []
    finally:
        backend.close()


async def test_a_blocked_row_without_an_order_leaves_the_walk_alone(gateway):
    install, attempts = gateway
    backend = Backend()
    try:
        own = kubetee_row("own-row", backend, None)
        own["model_info"]["blocked"] = True
        router = install([own, phala_row(1, reply=FAIL), chutes_row(2)])
        response, _, _ = await ask(router)
        assert served_id(response) == "chutes-row"
        assert attempts == ["phala-row", "chutes-row"]
    finally:
        backend.close()


async def test_a_live_row_without_an_order_in_an_ordered_group_is_never_used(gateway):
    """Why a row that is unblocked gets its order in the same change."""
    install, attempts = gateway
    backend = Backend()
    try:
        router = install([kubetee_row("own-row", backend, None), phala_row(1, reply=FAIL), chutes_row(2, reply=FAIL)])
        with pytest.raises(Exception):
            await ask(router)
        assert attempts == ["phala-row", "chutes-row"]
        assert backend.bodies == []
    finally:
        backend.close()


async def test_a_failure_while_the_cheapest_row_cools_down_repeats_the_next_row(gateway):
    """Known base behaviour: with the cheapest row in cooldown the next row serves directly, and when
    it fails, and is not cooling down itself, the walk sends the request to it once more."""
    install, _ = gateway
    cheap, dear = Backend("cheap"), Backend("dear")
    try:
        router = install([kubetee_row("dear-row", dear, 2), kubetee_row("cheap-row", cheap, 1)],
                         allowed_fails=1, cooldown_time=30)
        cheap.mode = "error"
        for _ in range(2):  # the second failure in the minute puts the cheap row in cooldown
            assert served_id((await ask(router))[0]) == "dear-row"
        cheap_posts, dear_posts = len(cheap.bodies), len(dear.bodies)
        assert served_id((await ask(router))[0]) == "dear-row"
        assert len(cheap.bodies) == cheap_posts, "a cooling row is not tried"
        dear.mode = "error"
        with pytest.raises(Exception):
            await ask(router)
        assert len(cheap.bodies) == cheap_posts
        assert len(dear.bodies) - dear_posts == 1 + 2
    finally:
        cheap.close()
        dear.close()
