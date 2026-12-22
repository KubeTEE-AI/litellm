# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Decision models on Phala (redpill_tee, "Decisions on Phala").

Phala serves its decision models (``jaredpalmer/kev-4b``) only at ``POST https://inference.phala.com/v1/systemone``,
with the System One body, never ``/v1/decisions`` (docs.phala.com, API reference "System One"). A Phala row keeps
the row contract of every public upstream (``openai/<Phala id>``), so LiteLLM would prepare its decisions calls with
``OpenAIDecisionsConfig`` (the OpenAI shape at ``/v1/decisions``) and send them through its shared HTTP client on the
gateway's private trust anchor: staging got ``CERTIFICATE_VERIFY_FAILED`` (2026-12-22). For a Phala row the call now
goes as System One to ``/v1/systemone`` through a public Web-PKI client (TLS 1.3 at least), after the row's tags,
``api_base`` and key are checked. A decisions call to another governed outside host is refused before any request.

The end-to-end cases go through the real proxy app, router and decisions handler; Phala is a mock transport.
"""
from __future__ import annotations

import json
import ssl
import sys
from pathlib import Path

import certifi
import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_attestation as att  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig  # noqa: E402
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler  # noqa: E402
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler  # noqa: E402
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

PHALA = redpill_tee.PHALA
MASTER_KEY = "sk-unit-test-master"
PHALA_KEY = "sk-unit-test-phala"
KEV = "jaredpalmer/kev-4b-tee"
KEV_UPSTREAM = "jaredpalmer/kev-4b"
INPUT_PRICE = 4.2e-08  # Phala's catalog price per input token; output is free
TAGS = ["origin=phala", "tee"]
RECEIPT = {"x-receipt-id": "rcpt-0123456789abcdef", "x-aci-keyset-digest": "sha256:" + "ab" * 32, "x-aci-version": "1"}
STATE = "I was charged twice this month. Please fix it today."
QUESTIONS = {
    "billing": {"type": "noul", "instructions": "Is this about billing?"},
    "tone": {"type": "choice", "instructions": "What is the tone?", "criteria": {"calm": None, "upset": None}},
}
# Phala's documented answer, with a usage.cost that differs from our price: Phala's charge to KubeTEE is never
# what the client is charged, and never shown to the client.
UPSTREAM_COST = 0.5
PHALA_ANSWER = {
    "model": KEV_UPSTREAM,
    "answers": {
        "billing": {"type": "noul", "noul": 0.8828},
        "tone": {"type": "choice", "choice": "upset", "confidence": 0.4882,
                 "probabilities": {"calm": 0.2559, "upset": 0.7441}},
    },
    "usage": {"input_tokens": 57, "output_tokens": 167, "cost": UPSTREAM_COST},
}


def phala_params(**overrides) -> dict:
    return {"model": f"openai/{KEV_UPSTREAM}", "api_base": PHALA.api_base, "api_key": "os.environ/PHALA_AI_API_KEY",
            "num_retries": 0, "tags": list(TAGS), "input_cost_per_token": INPUT_PRICE, "output_cost_per_token": 0.0,
            **overrides}


def phala_info(**overrides) -> dict:
    return {"id": "kev-4b-phala", "mode": "decisions", "tags": list(TAGS),
            "upstream_tracking": "receipt-forwarded-unverified", "allow_fail_open": False, **overrides}


def call_kwargs(tags=TAGS) -> dict:
    """The kwargs a routed decisions call carries: the row's model_info in its metadata."""
    return {"litellm_metadata": {"model_info": {"id": "kev-4b-phala", "tags": list(tags)}}}


# --- which config prepares the call ----------------------------------------------------------------------------------

def test_a_phala_row_is_prepared_as_system_one_at_its_own_route():
    config = redpill_tee.select_decisions_config(OpenAIDecisionsConfig(), PHALA.api_base, call_kwargs())
    assert type(config) is redpill_tee.PublicSystemOneConfig
    assert isinstance(config, BaseDecisionsConfig) and not isinstance(config, OpenAIDecisionsConfig)
    assert config.path == "/v1/systemone"
    assert config.get_complete_url(PHALA.api_base, KEV_UPSTREAM) == "https://inference.phala.com/v1/systemone"
    assert config.systemone_config() is config  # both request shapes leave as System One
    # Phala forwards model, state and questions only: no images, safety identifier, prompt cache or system messages.
    assert not config.supports_images and not config.supports_safety_identifier
    assert not config.supports_prompt_cache and not config.supports_developer_and_system_messages
    assert config.api_key_required


def test_the_system_one_body_carries_only_what_phala_reads():
    from litellm.llms.base_llm.decisions.transformation import systemone_request_to_ir
    from litellm.types.decisions import DecisionsRequestBody

    request = systemone_request_to_ir(DecisionsRequestBody.model_validate(
        {"model": KEV, "state": STATE, "questions": QUESTIONS}))
    body = redpill_tee.PublicSystemOneConfig().transform_decisions_request(KEV_UPSTREAM, request, "openai")
    assert body == {"model": KEV_UPSTREAM, "state": STATE, "questions": {
        "billing": {"type": "noul", "instructions": "Is this about billing?"},
        "tone": {"type": "choice", "instructions": "What is the tone?", "criteria": {"calm": None, "upset": None}},
    }}


@pytest.mark.parametrize("api_base", ["http://kev.cluster-a.inference.kubetee.ai/v1", "http://127.0.0.1:8000",
                                      "https://decisions.example.com/v1", None])
def test_a_call_to_no_governed_upstream_keeps_litellms_config(api_base):
    config = OpenAIDecisionsConfig()
    assert redpill_tee.select_decisions_config(config, api_base, {}) is config


@pytest.mark.parametrize("upstream", [redpill_tee.REDPILL, redpill_tee.CHUTES, redpill_tee.SAYGM])
def test_a_decisions_call_to_another_outside_provider_is_refused(upstream):
    with pytest.raises(ValueError, match=f"{upstream.name} serves no decisions models through this gateway"):
        redpill_tee.select_decisions_config(OpenAIDecisionsConfig(), upstream.api_base, call_kwargs([upstream.origin_tag]))
    # Named by its origin tag alone, whatever host it names.
    with pytest.raises(ValueError, match=f"{upstream.name} serves no decisions"):
        redpill_tee.select_decisions_config(OpenAIDecisionsConfig(), "http://127.0.0.1:8000",
                                            call_kwargs([upstream.origin_tag, "tee"]))


def test_a_phala_decisions_call_on_another_provider_config_is_refused():
    from litellm.llms.hosted_vllm.decisions.transformation import HostedVLLMDecisionsConfig

    with pytest.raises(ValueError, match="native openai/"):
        redpill_tee.select_decisions_config(HostedVLLMDecisionsConfig(), PHALA.api_base, call_kwargs())


# --- the answer: Phala's charge stays out, its receipt is kept -------------------------------------------------------

def _ir_request():
    from litellm.llms.base_llm.decisions.transformation import systemone_request_to_ir
    from litellm.types.decisions import DecisionsRequestBody

    return systemone_request_to_ir(DecisionsRequestBody.model_validate(
        {"model": KEV, "state": STATE, "questions": QUESTIONS}))


def test_phalas_documented_answer_parses_without_its_charge():
    config = redpill_tee.PublicSystemOneConfig()
    raw = httpx.Response(200, json=PHALA_ANSWER, headers={**RECEIPT, "x-typesafe-request-id": "ts-1", "server": "x"})
    response = config.transform_decisions_response(KEV_UPSTREAM, "openai", raw, _ir_request())
    assert response.model == KEV_UPSTREAM
    assert response.usage.input_tokens == 57 and response.usage.output_tokens == 167
    assert "cost" not in response.usage.extra
    assert response.extra[redpill_tee.UPSTREAM_HEADERS_KEY] == RECEIPT  # only the three receipt headers


def test_the_charge_stamp_never_fails_a_decisions_answer():
    from litellm.types.decisions import DecisionsResponse, DecisionsUsage

    # A decisions usage block is frozen: writing the charge into it raised and made the answer an HTTP 500.
    response = DecisionsResponse(model=KEV_UPSTREAM, answers={"billing": {"type": "noul", "noul": 0.5}},
                                 usage=DecisionsUsage(input_tokens=57, output_tokens=167, cost=UPSTREAM_COST))
    response.set_hidden_params({"response_cost": 57 * INPUT_PRICE})
    redpill_tee.stamp_charged_usage_cost(response)
    assert response.usage.cost == UPSTREAM_COST


def test_a_score_answer_with_its_legend_parses():
    from litellm.llms.base_llm.decisions.transformation import systemone_request_to_ir
    from litellm.types.decisions import DecisionsRequestBody

    request = systemone_request_to_ir(DecisionsRequestBody.model_validate({"model": KEV, "state": STATE, "questions": {
        "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["low", "medium", "high"]}}}))
    raw = httpx.Response(200, json={"model": KEV_UPSTREAM, "answers": {"urgency": {
        "type": "score", "score": 1.4055, "legend": {"0": "low", "1": "medium", "2": "high"},
        "probabilities": {"0": 0.1268, "1": 0.3408, "2": 0.5323}, "confidence": 0.1083}},
        "usage": {"input_tokens": 9, "output_tokens": 3, "cost": 1e-9}})
    response = redpill_tee.PublicSystemOneConfig().transform_decisions_response(KEV_UPSTREAM, "openai", raw, request)
    assert response.answers[0].score == 1.4055
    assert redpill_tee.UPSTREAM_HEADERS_KEY not in response.extra  # no receipt header, nothing kept


# --- the transport: public Web-PKI, TLS 1.3, the row checked before each send ----------------------------------------

@pytest.mark.parametrize("is_async", [True, False])
def test_the_public_decisions_client_is_web_pki_tls13_without_redirects(is_async):
    handler = redpill_tee.public_decisions_client(is_async=is_async)
    assert isinstance(handler, AsyncHTTPHandler if is_async else HTTPHandler)
    client = handler.client
    assert client.follow_redirects is False
    transport = client._transport
    assert type(transport) is (httpx.AsyncHTTPTransport if is_async else httpx.HTTPTransport)
    tls = transport._pool._ssl_context
    assert tls.minimum_version == ssl.TLSVersion.TLSv1_3
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    assert tls.cert_store_stats()["x509_ca"] == ssl.create_default_context(cafile=certifi.where()).cert_store_stats()["x509_ca"]
    assert not tls.cert_store_stats().get("x509_client", 0)  # never the east-west client certificate


def test_a_valid_phala_send_is_admitted(monkeypatch):
    monkeypatch.setenv("PHALA_AI_API_KEY", PHALA_KEY)
    config = redpill_tee.PublicSystemOneConfig()
    assert redpill_tee.check_decisions_send(config, PHALA.api_base, PHALA_KEY, call_kwargs()) is PHALA


@pytest.mark.parametrize(("api_base", "api_key", "tags", "why"), [
    (PHALA.api_base, PHALA_KEY, ["origin=phala"], "TEE-only Phala"),                    # no tee tag
    (PHALA.api_base, PHALA_KEY, [], "TEE-only Phala"),                                  # untagged, aimed at Phala
    ("https://inference.phala.com/v2", PHALA_KEY, TAGS, "TEE-only Phala"),
    ("http://inference.phala.com/v1", PHALA_KEY, TAGS, "TEE-only Phala"),
    ("https://inference.phala.com.evil.example/v1", PHALA_KEY, TAGS, "TEE-only Phala"),
    (PHALA.api_base, "sk-caller-supplied", TAGS, "PHALA_AI_API_KEY"),                   # not the pod's key
    (PHALA.api_base, None, TAGS, "PHALA_AI_API_KEY"),
    ("http://127.0.0.1:8000/v1", PHALA_KEY, [], "only to an allow-listed outside provider"),  # our config, ungoverned host
])
def test_a_phala_send_breaking_the_contract_is_refused(monkeypatch, api_base, api_key, tags, why):
    monkeypatch.setenv("PHALA_AI_API_KEY", PHALA_KEY)
    with pytest.raises(ValueError, match=why):
        redpill_tee.check_decisions_send(redpill_tee.PublicSystemOneConfig(), api_base, api_key, call_kwargs(tags))


def test_a_phala_send_without_the_key_in_the_pod_env_is_refused(monkeypatch):
    monkeypatch.delenv("PHALA_AI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="PHALA_AI_API_KEY"):
        redpill_tee.check_decisions_send(redpill_tee.PublicSystemOneConfig(), PHALA.api_base, "", call_kwargs())


@pytest.mark.parametrize("upstream", redpill_tee.UPSTREAMS)
def test_litellms_own_config_never_reaches_an_outside_host(monkeypatch, upstream):
    monkeypatch.setenv(upstream.key_env, PHALA_KEY)
    with pytest.raises(ValueError):
        redpill_tee.check_decisions_send(OpenAIDecisionsConfig(), upstream.api_base, PHALA_KEY,
                                         call_kwargs([upstream.origin_tag, "tee"]))


@pytest.mark.parametrize("api_base", ["http://kev.cluster-a.inference.kubetee.ai/v1", "https://decisions.example.com/v1"])
def test_a_send_to_no_governed_upstream_keeps_litellms_client(api_base):
    # No public trust for a host the gateway does not govern: LiteLLM's own client and trust stay.
    assert redpill_tee.check_decisions_send(OpenAIDecisionsConfig(), api_base, "k", {}) is None


async def test_the_handler_refuses_before_any_request(monkeypatch):
    redpill_tee.apply_redpill_tee_trust()
    built = []
    monkeypatch.setattr(redpill_tee, "public_decisions_client", lambda **kw: built.append(kw))
    monkeypatch.setenv("REDPILL_API_KEY", PHALA_KEY)
    with pytest.raises(ValueError, match="RedPill serves no decisions"):
        await BaseLLMHTTPHandler().adecisions(
            model=KEV_UPSTREAM, custom_llm_provider="openai", logging_obj=None, provider_config=OpenAIDecisionsConfig(),
            request=_ir_request(), body={}, logged_body={}, api_base=redpill_tee.REDPILL.api_base, api_key=PHALA_KEY,
            headers={}, timeout=5, litellm_params=call_kwargs(["origin=redpill", "tee"]),
        )
    assert built == []


# --- end to end: the real proxy app, router and decisions handler ----------------------------------------------------

class Phala:
    """A mock Phala answering System One, recording each request and each client the gateway built."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.clients: list[ssl.SSLContext] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=PHALA_ANSWER, headers={**RECEIPT, "x-typesafe-request-id": "ts-1"})

    def client(self, *, is_async: bool):
        real = ORIGINAL_PUBLIC_CLIENT(is_async=is_async)
        self.clients.append(real.client._transport._pool._ssl_context)
        if is_async:
            return AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)))
        return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(self.handler)))


ORIGINAL_PUBLIC_CLIENT = redpill_tee.public_decisions_client


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setenv("PHALA_AI_API_KEY", PHALA_KEY)
    monkeypatch.setenv("REDPILL_API_KEY", "sk-unit-test-redpill")
    redpill_tee.apply_redpill_tee_trust()
    phala = Phala()
    monkeypatch.setattr(redpill_tee, "public_decisions_client", phala.client)
    router = Router(
        model_list=[
            {"model_name": KEV, "litellm_params": phala_params(), "model_info": phala_info()},
            {"model_name": "redpill/decisions-tee",
             "litellm_params": {"model": "openai/some-decisions-model", "api_base": redpill_tee.REDPILL.api_base,
                                "api_key": "os.environ/REDPILL_API_KEY", "num_retries": 0,
                                "tags": ["origin=redpill", "tee"]},
             "model_info": {"id": "redpill-decisions", "mode": "decisions", "tags": ["origin=redpill", "tee"],
                            "access_groups": ["origin-redpill-models"],
                            "upstream_tracking": "receipt-forwarded-unverified", "allow_fail_open": False}},
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    assert set(router.registry().names(kind="ids")) >= {"kev-4b-phala", "redpill-decisions"}
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [redpill_tee.redpill_tee_logger, att.kubetee_attestation_logger])

    async def no_evidence(*args, **kwargs):
        raise AssertionError("an outside row never reaches KubeTEE backend evidence")

    monkeypatch.setattr(att, "_backend_evidence", no_evidence)
    return phala


async def _post(path: str, body: dict, headers: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}", **(headers or {})})


def _sent_to_phala(phala: Phala) -> dict:
    assert len(phala.requests) == 1, phala.requests
    sent = phala.requests[0]
    assert sent.method == "POST"
    assert sent.url == httpx.URL("https://inference.phala.com/v1/systemone")
    assert sent.headers["authorization"] == f"Bearer {PHALA_KEY}"
    assert len(phala.clients) == 1 and phala.clients[0].minimum_version == ssl.TLSVersion.TLSv1_3
    return json.loads(sent.content)


async def test_systemone_reaches_phalas_route_with_its_body_and_charges_our_price(gateway):
    response = await _post("/v1/systemone", {"model": KEV, "state": STATE, "questions": QUESTIONS})

    assert response.status_code == 200, response.text
    assert _sent_to_phala(gateway) == {"model": KEV_UPSTREAM, "state": STATE, "questions": QUESTIONS}
    body = response.json()
    assert body["answers"]["billing"]["noul"] == 0.8828
    assert body["answers"]["tone"]["choice"] == "upset"
    assert body["usage"]["input_tokens"] == 57 and body["usage"]["output_tokens"] == 167
    assert "cost" not in body["usage"]  # Phala's charge to KubeTEE never reaches the client
    # Charged: input tokens x the row's price; output is free.
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(57 * INPUT_PRICE, rel=1e-9)
    # Who served, and Phala's receipt forwarded (not verified), as on Phala chat rows.
    assert response.headers["x-kubetee-provider"] == "phala"
    assert {name: response.headers.get(name) for name in RECEIPT} == RECEIPT


async def test_the_openai_decisions_shape_is_sent_to_phala_as_system_one(gateway):
    response = await _post("/v1/decisions", {
        "model": KEV, "input": STATE,
        "questions": [{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"},
                      {"type": "choice", "name": "tone", "instructions": "What is the tone?",
                       "choices": [{"value": "calm"}, {"value": "upset"}]}],
    })

    assert response.status_code == 200, response.text
    sent = _sent_to_phala(gateway)
    assert sent["model"] == KEV_UPSTREAM and sent["state"] == STATE
    assert [question["type"] for question in sent["questions"].values()] == ["noul", "choice"]
    answers = {answer["name"]: answer for answer in response.json()["answers"]}
    assert answers["billing"]["probability"] == 0.8828 and answers["tone"]["choice"] == "upset"
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(57 * INPUT_PRICE, rel=1e-9)
    assert response.headers["x-kubetee-provider"] == "phala"
    assert response.headers.get("x-receipt-id") == RECEIPT["x-receipt-id"]


async def test_a_proof_request_names_phala_and_never_asks_for_kubetee_evidence(gateway):
    response = await _post("/v1/systemone", {"model": KEV, "state": STATE, "questions": QUESTIONS},
                           headers={"X-KubeTEE-Proof": "cd" * 32})

    assert response.status_code == 200, response.text
    assert response.headers["x-kubetee-provider"] == "phala"
    assert response.headers["x-kubetee-backend-attested"] == "not available (provider: phala)"


async def test_a_decisions_row_at_another_outside_provider_is_refused_before_any_request(gateway):
    response = await _post("/v1/systemone", {"model": "redpill/decisions-tee", "state": STATE, "questions": QUESTIONS})

    assert response.status_code == 400, response.text
    assert "RedPill serves no decisions models through this gateway" in response.text
    assert gateway.requests == [] and gateway.clients == []


# --- the seams the guards stand in ----------------------------------------------------------------------------------

def test_every_seam_is_guarded_after_install():
    import importlib

    redpill_tee.apply_redpill_tee_trust()
    decisions_call = importlib.import_module("litellm.decisions.call")
    decisions_main = importlib.import_module("litellm.decisions.main")
    systemone_main = importlib.import_module("litellm.systemone.main")

    for patched in (decisions_call.prepare_call, decisions_main.prepare_call, systemone_main.prepare_call,
                    decisions_call.get_decisions_provider_config, decisions_call._format_response,
                    BaseLLMHTTPHandler.adecisions, BaseLLMHTTPHandler.decisions):
        assert getattr(patched, "_redpill_guard", False), patched
    assert decisions_main.prepare_call is decisions_call.prepare_call is systemone_main.prepare_call
    redpill_tee.assert_decisions_installed()


def test_install_is_idempotent():
    redpill_tee.apply_redpill_tee_trust()
    first = BaseLLMHTTPHandler.adecisions
    redpill_tee.apply_redpill_tee_trust()
    assert BaseLLMHTTPHandler.adecisions is first
