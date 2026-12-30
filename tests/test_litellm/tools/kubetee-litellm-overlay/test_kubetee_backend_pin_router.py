# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The backend pin on the real request path: upstream's ``Router`` and HTTP clients, only the network replaced.

Each case sends a request through ``Router`` (the Rust router core, LiteLLM's own handlers and HTTP clients,
the TLS context ``sitecustomize`` hooks) to local HTTPS backends that stand in for hosts on KubeTEE's
inference domain: name resolution is replaced, and the backends hold certificates of a throwaway CA placed
where the east-west CA and client identity live. Nothing else is stubbed on the way to the backend.

What is replaced beside the network is the evidence verdict for those hosts (``_fetch_and_verify``): the key
of a local server cannot appear in a hardware-signed keyset. Evidence verification itself is covered on
captured documents in test_kubetee_backend_pin.py and test_kubetee_tdx_quote.py.
"""

from __future__ import annotations

import asyncio
import importlib.util
import ssl
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backend_pin_support as support  # noqa: E402
import kubetee_attestation as att  # noqa: E402
import kubetee_backend_pin as pin  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.custom_httpx import http_handler  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="function")

KIMI = "moonshotai/kimi-k3.1-pro-tee"
IMAGE = "minimaxai/minimax-h3-image-tee"
DECISIONS = "decisionmodels/reax-1.5-tee"
HOST_A = "kimi-a.pin-test.inference.kubetee.ai"
HOST_B = "kimi-b.pin-test.inference.kubetee.ai"


def row(name: str, row_id: str, backend: support.Backend, model: str = "openai/served-model") -> dict:
    tags = ["origin=kubetee", "tee"]
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": backend.api_base, "api_key": "sk-unit-test-backend", "tags": tags},
        "model_info": {"id": row_id, "tags": tags},
    }


def verdict(key_hashes: set[str]) -> pin.Verified:
    now = time.time()
    return pin.Verified(
        pins=frozenset(key_hashes), epoch_id="unit", issued_at=now - 10, valid_until=now + 290, fresh=False,
        keyset_digest="sha256:" + "00" * 32,
    )


class Gateway:
    """Two local backends, the east-west material, the hooked TLS context and the evidence verdicts."""

    def __init__(self, a: support.Backend, b: support.Backend, events: list) -> None:
        self.a = a
        self.b = b
        self.events = events
        self.verdicts: dict[str, pin.Verified | pin.Rejected | None] = {}
        self.verifications = 0

    def router(self, *rows: dict, num_retries: int = 3, **settings: object) -> Router:
        router = Router(model_list=list(rows), num_retries=num_retries, allowed_fails=1000, cooldown_time=0, **settings)
        proxy_server.llm_router = router
        return router

    def position(self, kind: str, label: str, contains: str = "") -> int:
        for index, event in enumerate(self.events):
            if event[0] == kind and event[1] == label and contains in str(event[2]):
                return index
        raise AssertionError(f"no {kind} event for {label} in {self.events}")


def counts(check: str, host: str) -> dict[str, int]:
    return {outcome: n for (c, h, outcome), n in pin.outcome_counts().items() if c == check and h == host}


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    authority = support.Authority(tmp_path)
    # The east-west directory as the gateway holds it: CA, client certificate and key.
    client_cert, client_key, _ = authority.issue("gateway-client", client=True)
    client_cert.rename(tmp_path / "tls.crt")
    client_key.rename(tmp_path / "tls.key")
    monkeypatch.setenv("KUBETEE_EASTWEST_DIR", str(tmp_path))
    monkeypatch.setenv("KUBETEE_BACKEND_PIN", "report")
    pin.reset()
    pin.set_mode("report")

    # sitecustomize, as the image runs it, with the other overlays' import hooks left out.
    for name in ("kubetee_code_guard", "kubetee_metrics_auth", "kubetee_mcp_decision_guard", "kubetee_mcp_started_calls", "kubetee_videos",
                 "kubetee_privacy", "kubetee_token_count", "kubetee_redaction", "kubetee_skill_download_gate", "kubetee_error_text"):
        stub = ModuleType(name)
        stub.install_on_import = lambda: None
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setitem(sys.modules, "kubetee_firecrawl_self_hosted", ModuleType("kubetee_firecrawl_self_hosted"))
    monkeypatch.setattr(ssl, "create_default_context", ssl.create_default_context)  # restored after the test
    spec = importlib.util.spec_from_file_location("sitecustomize", OVERLAY / "sitecustomize.py")
    assert spec and spec.loader
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    assert ssl.create_default_context is site._create_default_context

    # The gateway's own settings: the east-west CA is the process-wide trust anchor, and the attestation
    # logger is the router callback. Clients and TLS contexts built before this test are dropped.
    monkeypatch.setattr(litellm, "ssl_verify", str(authority.ca_file))
    monkeypatch.setattr(http_handler, "_ssl_context_cache", {})
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    monkeypatch.setattr(att, "_BACKEND_PIN", pin)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    support.resolve_locally(monkeypatch)

    events: list = []
    record = pin.record

    def recording(check: str, backend: str, outcome: str, reason: str = "") -> None:
        events.append((check, backend, outcome))
        record(check, backend, outcome, reason)

    monkeypatch.setattr(pin, "record", recording)

    a = support.Backend("a", HOST_A, authority, events)
    b = support.Backend("b", HOST_B, authority, events)
    world = Gateway(a, b, events)

    async def fetch_and_verify(api_base: str) -> pin.Verified:
        world.verifications += 1
        result = world.verdicts.get(att._backend_host(api_base))
        if result is None:
            await asyncio.sleep(3600)
        if isinstance(result, pin.Rejected):
            raise result
        return result

    monkeypatch.setattr(pin, "_fetch_and_verify", fetch_and_verify)
    world.verdicts = {HOST_A: verdict({a.key_hash}), HOST_B: verdict({b.key_hash})}
    yield world
    a.close()
    b.close()
    litellm.in_memory_llm_clients_cache.flush_cache()
    pin.reset()
    pin.set_mode("off")


async def chat(router: Router, model: str = KIMI) -> str:
    response = await router.acompletion(model=model, messages=[{"role": "user", "content": "hello"}], max_tokens=8)
    return response.choices[0].message.content


async def warm(world: Gateway, *hosts: str) -> None:
    """Let the first verification of each backend finish, as it has on a gateway that has served a request."""
    for host in hosts:
        backend = world.a if host == HOST_A else world.b
        await pin.check_deployment({"litellm_params": {"api_base": backend.api_base}})
    for host in hosts:
        task = pin._BACKENDS[host].task
        if task is not None:
            await asyncio.wait({task}, timeout=5)
    world.events.clear()


# ------------------------------------------------------------------------------- where the checks sit: report


@pytest.mark.parametrize("model", ["openai/served-model", "hosted_vllm/served-model"])
async def test_chat_reaches_the_backend_on_a_connection_whose_key_was_checked_first(gateway, model):
    router = gateway.router(row(KIMI, "kimi-a", gateway.a, model))
    await warm(gateway, HOST_A)

    assert await chat(router) == support.REPLY + "a"

    assert gateway.a.posts == 1 and gateway.a.client_certificates == 1, "the east-west context carried the request"
    assert gateway.position("request", HOST_A) < gateway.position("connection", HOST_A) < gateway.position("request", "a")
    assert counts("request", HOST_A)["verified"] >= 1
    assert counts("connection", HOST_A) == {"key_pinned": 1}
    assert pin.peer_keys(HOST_A) in ({gateway.a.key_hash: "key_pinned"}, {})


async def test_a_stream_reaches_the_backend_on_a_checked_connection(gateway):
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    await warm(gateway, HOST_A)

    response = await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}], stream=True)
    content = "".join([chunk.choices[0].delta.content or "" async for chunk in response if chunk.choices])

    assert content == support.REPLY + "a"
    assert gateway.position("connection", HOST_A) < gateway.position("request", "a")
    assert counts("connection", HOST_A) == {"key_pinned": 1}


async def test_an_image_request_reaches_the_backend_on_a_checked_connection(gateway):
    router = gateway.router(row(IMAGE, "image-a", gateway.a))
    await warm(gateway, HOST_A)

    response = await router.aimage_generation(model=IMAGE, prompt="a lighthouse")

    assert response.data and gateway.a.paths == ["/v1/images/generations"]
    assert gateway.position("request", HOST_A) < gateway.position("connection", HOST_A) < gateway.position("request", "a")
    assert counts("connection", HOST_A) == {"key_pinned": 1}


async def test_a_systemone_request_reaches_the_backend_on_a_checked_connection(gateway):
    router = gateway.router(row(DECISIONS, "decisions-a", gateway.a), num_retries=0)
    await warm(gateway, HOST_A)

    try:
        await router.asystemone(
            model=DECISIONS,
            state="Customer wrote: I was charged twice and want one charge refunded today.",
            questions={"is_refund_request": {"type": "noul", "instructions": "Is the customer asking for a refund?"}},
        )
    except Exception:  # noqa: BLE001 -- the local backend does not model a decisions answer; the path is what is shown
        pass

    assert gateway.a.posts == 1 and gateway.a.paths[0].endswith("/decisions")
    assert gateway.position("request", HOST_A) < gateway.position("connection", HOST_A) < gateway.position("request", "a")
    assert counts("connection", HOST_A) == {"key_pinned": 1}


async def test_a_reused_connection_is_not_checked_again_and_every_request_is_counted(gateway):
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    await warm(gateway, HOST_A)
    for _ in range(5):
        assert await chat(router) == support.REPLY + "a"
    # The warm-up check found the first verification still running; then one check per request.
    assert counts("request", HOST_A) == {"pending": 1, "verified": 5}
    assert counts("connection", HOST_A) == {"key_pinned": 1}
    assert gateway.verifications == 1, "one evidence verification for the epoch"


async def test_only_the_east_west_context_carries_the_check(gateway, tmp_path):
    import certifi

    east_west = ssl.create_default_context(cafile=str(tmp_path / "ca.pem"))
    assert pin.attached(east_west)
    for other in (ssl.create_default_context(cafile=certifi.where()), ssl.create_default_context(),
                  ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=None)):
        assert not pin.attached(other)


# ------------------------------------------------------------------------------------ report changes nothing


async def test_report_serves_a_request_while_the_first_verification_is_still_running(gateway):
    gateway.verdicts[HOST_A] = None  # the evidence fetch hangs
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))

    started = time.perf_counter()
    assert await chat(router) == support.REPLY + "a"
    elapsed = time.perf_counter() - started

    assert elapsed < 5, f"the request was held {elapsed:.1f}s"
    assert counts("request", HOST_A) == {"pending": 1}
    assert counts("connection", HOST_A) == {"key_unverified": 1}
    assert pin.timing()["request_check_max_s"] < 0.05


async def test_report_serves_a_request_to_a_backend_whose_evidence_does_not_verify(gateway):
    gateway.verdicts[HOST_A] = pin.Rejected("quote_invalid", "unit")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    await warm(gateway, HOST_A)

    assert await chat(router) == support.REPLY + "a"
    assert counts("request", HOST_A) == {"pending": 1, "quote_invalid": 1}
    assert counts("connection", HOST_A) == {"key_unverified": 1}


async def test_report_serves_a_request_on_a_connection_whose_key_is_outside_the_keyset(gateway):
    gateway.verdicts[HOST_A] = verdict({"ff" * 32})
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    await warm(gateway, HOST_A)

    assert await chat(router) == support.REPLY + "a"
    assert await chat(router) == support.REPLY + "a"
    assert counts("connection", HOST_A) == {"key_mismatch": 1}
    assert counts("request", HOST_A)["key_mismatch"] == 1, "the next request check reports the mismatch"
    assert gateway.a.posts == 2


async def test_off_leaves_the_request_path_untouched(gateway):
    pin.set_mode("off")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    assert await chat(router) == support.REPLY + "a"
    assert pin.outcome_counts() == {} and gateway.verifications == 0
    assert all(not pin.attached(context) for context in http_handler._ssl_context_cache.values())


# --------------------------------------------------------------------------------------------------- enforce


async def _served_by_b_with_a_drawn(router: Router, at_least: int) -> int:
    """Call until the router has also drawn row A, and return the number of calls; B answers every one.

    The router draws at random between equal rows, so a fixed number of calls can miss row A
    (8 calls: 1 run in 256), and a test that then looks for A's refusal fails by chance."""
    for calls in range(1, 81):
        assert await chat(router) == support.REPLY + "b"
        if calls >= at_least and counts("request", HOST_A):
            return calls
    raise AssertionError("80 calls and the router never drew row A")


async def test_enforce_takes_the_other_row_when_one_backend_is_not_verified(gateway):
    gateway.verdicts[HOST_A] = pin.Rejected("report_data_mismatch", "unit")
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a), row(KIMI, "kimi-b", gateway.b))

    calls = await _served_by_b_with_a_drawn(router, at_least=12)

    assert gateway.a.posts == 0 and gateway.b.posts == calls
    assert counts("connection", HOST_A) == {}, "no connection is opened to a backend that is not verified"
    assert set(counts("request", HOST_A)) == {"report_data_mismatch"}


async def test_enforce_writes_no_request_to_a_backend_whose_key_is_outside_the_keyset(gateway):
    gateway.verdicts[HOST_A] = verdict({"ff" * 32})
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a), num_retries=0)

    with pytest.raises(Exception):  # noqa: B017, PT011 -- the router's own connection error
        await chat(router)

    assert gateway.a.posts == 0, "the TLS handshake completed and no request followed it"
    assert counts("request", HOST_A) == {"verified": 1}
    assert counts("connection", HOST_A) == {"key_mismatch": 1}

    # The mismatch is now known: the deployment is refused before a connection is tried.
    with pytest.raises(Exception) as refused:  # noqa: B017, PT011
        await chat(router)
    assert "key_mismatch" in str(refused.value) or getattr(refused.value, "status_code", None) == 403
    assert gateway.a.posts == 0 and counts("connection", HOST_A) == {"key_mismatch": 1}


async def test_enforce_with_no_verified_backend_ends_in_an_error_and_reaches_none(gateway):
    gateway.verdicts[HOST_A] = pin.Rejected("tcb_policy", "unit")
    gateway.verdicts[HOST_B] = pin.Rejected("epoch_stale", "unit")
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a), row(KIMI, "kimi-b", gateway.b))

    with pytest.raises(Exception) as refused:  # noqa: B017, PT011
        await chat(router)

    assert gateway.a.posts == 0 and gateway.b.posts == 0
    assert getattr(refused.value, "status_code", None) == pin.REFUSED_STATUS


async def test_enforce_holds_the_first_request_only_for_the_verification(gateway):
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    started = time.perf_counter()
    assert await chat(router) == support.REPLY + "a"
    assert time.perf_counter() - started < 5
    assert counts("request", HOST_A) == {"verified": 1} and counts("connection", HOST_A) == {"key_pinned": 1}


async def test_enforce_does_not_use_a_row_that_sets_its_own_ssl_verify(gateway):
    """Such a row would connect on another TLS context than the checked one: the router takes the other row."""
    pin.set_mode("enforce")
    own_trust = row(KIMI, "kimi-a", gateway.a, "hosted_vllm/served-model")
    own_trust["litellm_params"]["ssl_verify"] = False
    router = gateway.router(own_trust, row(KIMI, "kimi-b", gateway.b, "hosted_vllm/served-model"))

    await _served_by_b_with_a_drawn(router, at_least=8)

    assert gateway.a.posts == 0 and counts("connection", HOST_A) == {}
    assert set(counts("request", HOST_A)) == {"ssl_verify_override"}


@pytest.mark.parametrize("model", ["hosted_vllm/served-model", "openai/served-model"])
async def test_enforce_refuses_a_call_whose_parameters_carry_their_own_ssl_verify(gateway, model):
    """The value arrives with the request and is merged over the row's: the call is refused before a
    connection is opened, and it is not moved to the other row, which would get the same parameters."""
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a, model), row(KIMI, "kimi-b", gateway.b, model))
    await warm(gateway, HOST_A, HOST_B)
    assert await chat(router) in (support.REPLY + "a", support.REPLY + "b")
    served = (gateway.a.posts, gateway.b.posts)

    with pytest.raises(Exception) as refused:  # noqa: PT011 -- the router wraps it; the text is asserted
        await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}], ssl_verify=False)
    assert "ssl_verify_override" in str(refused.value)
    assert getattr(refused.value, "status_code", None) == 400
    assert (gateway.a.posts, gateway.b.posts) == served, "no request reached a backend"
    refusals = counts("request", HOST_A).get("ssl_verify_override", 0) + counts("request", HOST_B).get("ssl_verify_override", 0)
    assert refusals == 1, "one refusal: the request is not retried on the other row"

    # Neither row was put aside: both keep serving.
    for _ in range(80):
        await chat(router)
        if gateway.a.posts > served[0] and gateway.b.posts > served[1]:
            break
    assert gateway.a.posts > served[0] and gateway.b.posts > served[1], (served, gateway.a.posts, gateway.b.posts)


FALLBACK_GROUP = "another-model"
FALLBACK_ROW = {
    "model_name": FALLBACK_GROUP,
    "litellm_params": {"model": "openai/another", "api_key": "unit-test", "mock_response": "served by the fallback group"},
    "model_info": {"id": "fallback-row"},
}


@pytest.mark.parametrize(
    "settings",
    [{"fallbacks": [{KIMI: [FALLBACK_GROUP]}]}, {"default_fallbacks": [FALLBACK_GROUP]}],
    ids=["fallbacks", "default_fallbacks"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
async def test_the_refusal_of_a_call_is_final_where_the_model_group_has_fallbacks(gateway, settings, stream):
    """The parameters travel with the request to whatever serves it: the refusal ends the request. It is not
    retried, and no fallback group gets it."""
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a, "hosted_vllm/served-model"), FALLBACK_ROW, **settings)
    await warm(gateway, HOST_A)

    with pytest.raises(pin.CallNotChecked) as refused:
        answer = await router.acompletion(
            model=KIMI, messages=[{"role": "user", "content": "hello"}], stream=stream, ssl_verify=False
        )
        served = [chunk async for chunk in answer] if stream else answer
        pytest.fail(f"the request was served: {served}")
    assert (refused.value.status_code, refused.value.outcome) == (400, "ssl_verify_override")
    assert counts("request", HOST_A).get("ssl_verify_override") == 1, "one attempt, no retry"
    assert gateway.a.posts == 0

    # The fallback is wired: a request without the parameter, whose backend stops verifying, is handed on.
    gateway.verdicts[HOST_A] = pin.Rejected("quote_invalid", "unit")
    pin._BACKENDS.pop(HOST_A)
    reply = await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}])
    assert reply.choices[0].message.content == "served by the fallback group"
    assert counts("request", HOST_A)["quote_invalid"] >= 1 and gateway.a.posts == 0


async def test_enforce_refuses_a_stream_whose_parameters_carry_their_own_ssl_verify(gateway):
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a, "hosted_vllm/served-model"))
    await warm(gateway, HOST_A)
    with pytest.raises(Exception) as refused:  # noqa: PT011 -- the router wraps it; the text is asserted
        stream = await router.acompletion(
            model=KIMI, messages=[{"role": "user", "content": "hello"}], stream=True, ssl_verify="/etc/ssl/cert.pem"
        )
        async for _ in stream:
            pass
    assert "ssl_verify_override" in str(refused.value) and getattr(refused.value, "status_code", None) == 400
    assert gateway.a.posts == 0 and counts("connection", HOST_A) == {}, "nothing was sent and no connection opened"


async def test_report_records_a_call_whose_parameters_carry_their_own_ssl_verify(gateway):
    router = gateway.router(row(KIMI, "kimi-a", gateway.a, "hosted_vllm/served-model"), num_retries=0)
    await warm(gateway, HOST_A)
    with pytest.raises(Exception) as failed:  # noqa: PT011 -- the provider call fails as it does without the setting
        await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}], ssl_verify=False)
    assert "ssl_verify_override" not in str(failed.value), "report refuses nothing"
    assert counts("request", HOST_A).get("ssl_verify_override") == 1
    assert gateway.a.posts == 0 and counts("connection", HOST_A) == {}, "that call ran on another TLS context"


# ------------------------------------------------ a backend reached without the router pre-call step (health check)


def health_check_of(backend: support.Backend) -> dict:
    return {"model": "openai/served-model", "api_base": backend.api_base, "api_key": "sk-unit-test-backend"}


def gated_verification(gateway, monkeypatch) -> asyncio.Event:
    """The verification of HOST_A finishes when the returned event is set, as a real one takes its time."""
    release = asyncio.Event()

    async def fetch_and_verify(api_base: str) -> pin.Verified:
        gateway.verifications += 1
        await release.wait()
        return verdict({gateway.a.key_hash})

    monkeypatch.setattr(pin, "_fetch_and_verify", fetch_and_verify)
    return release


async def test_report_a_health_check_of_a_backend_nothing_verified_yet_starts_the_verification(gateway, monkeypatch):
    """The proxy's health checks call the provider directly, with no router pre-call step. The connection
    check starts the verification for the backend the connection reaches, from the deployment list."""
    release = gated_verification(gateway, monkeypatch)
    gateway.router(row(KIMI, "kimi-a", gateway.a))

    first = await litellm.ahealth_check(health_check_of(gateway.a), mode="chat", prompt="ping")
    assert "error" not in first and gateway.a.posts == 1, "report changes nothing for the health check"
    assert counts("connection", HOST_A) == {"key_unverified": 1} and counts("request", HOST_A) == {}
    assert gateway.verifications == 1

    release.set()
    await asyncio.wait({pin._BACKENDS[HOST_A].task}, timeout=5)
    assert counts("evidence", HOST_A) == {"verified": 1}
    litellm.in_memory_llm_clients_cache.flush_cache()  # a new connection for the next check
    await litellm.ahealth_check(health_check_of(gateway.a), mode="chat", prompt="ping")
    assert counts("connection", HOST_A).get("key_pinned") == 1 and gateway.a.posts == 2


async def test_enforce_a_health_check_of_a_backend_nothing_verified_yet_fails_until_it_is_verified(gateway, monkeypatch):
    release = gated_verification(gateway, monkeypatch)
    pin.set_mode("enforce")
    gateway.router(row(KIMI, "kimi-a", gateway.a))

    first = await litellm.ahealth_check(health_check_of(gateway.a), mode="chat", prompt="ping")
    assert "error" in first and gateway.a.posts == 0, "no request is written to a backend that is not verified"
    assert gateway.verifications == 1, "the refused connection started the verification, once"

    release.set()
    await asyncio.wait({pin._BACKENDS[HOST_A].task}, timeout=5)
    second = await litellm.ahealth_check(health_check_of(gateway.a), mode="chat", prompt="ping")
    assert "error" not in second and gateway.a.posts == 1
    assert counts("connection", HOST_A).get("key_pinned") == 1


# --------------------------------------------------------------------- two rows of one model, a running stream


@pytest.mark.parametrize("mode", ["report", "enforce"])
@pytest.mark.parametrize("failing", ["serving", "other", "both"])
async def test_a_running_stream_stays_on_its_backend_when_a_row_stops_verifying(gateway, mode, failing):
    """Two rows share one model name. A stream is being answered by one of them when evidence for the serving
    row, the other row, or both stops verifying: the answer is read to its end from the backend that started
    it, and the other backend receives nothing."""
    for backend in (gateway.a, gateway.b):
        backend.hold = True
    pin.set_mode(mode)
    router = gateway.router(row(KIMI, "kimi-a", gateway.a), row(KIMI, "kimi-b", gateway.b))
    await warm(gateway, HOST_A, HOST_B)

    response = await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}], stream=True)
    serving, other = (gateway.a, gateway.b) if gateway.a.posts else (gateway.b, gateway.a)
    assert (serving.posts, other.posts) == (1, 0)
    await support.until(serving.first_chunk_sent.is_set)

    for backend in {"serving": (serving,), "other": (other,), "both": (serving, other)}[failing]:
        pin.set_rejected(backend.host, "measurement_mismatch", "unit")
    serving.release.set()
    other.release.set()
    content = "".join([chunk.choices[0].delta.content or "" async for chunk in response if chunk.choices])

    assert content == support.REPLY + serving.label, "one backend answered the whole stream"
    assert (serving.posts, other.posts) == (1, 0)


async def test_enforce_starts_the_next_stream_on_the_row_that_still_verifies(gateway):
    pin.set_mode("enforce")
    router = gateway.router(row(KIMI, "kimi-a", gateway.a), row(KIMI, "kimi-b", gateway.b))
    await warm(gateway, HOST_A, HOST_B)
    pin.set_rejected(HOST_A, "measurement_mismatch", "unit")

    for _ in range(6):
        response = await router.acompletion(model=KIMI, messages=[{"role": "user", "content": "hello"}], stream=True)
        content = "".join([chunk.choices[0].delta.content or "" async for chunk in response if chunk.choices])
        assert content == support.REPLY + "b"
    assert gateway.a.posts == 0


# ------------------------------------------------------------------------------------------- added latency


async def test_the_request_check_adds_microseconds_in_report_mode(gateway):
    router = gateway.router(row(KIMI, "kimi-a", gateway.a))
    await warm(gateway, HOST_A)
    for _ in range(50):
        await chat(router)
    spent = pin.timing()
    mean = spent["request_check_s"] / spent["request_checks"]
    print(f"request check: n={int(spent['request_checks'])} mean={mean * 1e6:.1f}us max={spent['request_check_max_s'] * 1e6:.1f}us")
    assert mean < 0.001 and spent["request_check_max_s"] < 0.02
