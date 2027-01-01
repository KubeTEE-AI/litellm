# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence of a provider's TEE handed to the client with the answer (kubetee_provider_evidence).

The proxy tests send a request through the real proxy app and router to a stand-in for Chutes
(chutes_e2ee_support.FakeChutes) and read the response headers as a client does. What the envelope states is
compared with what the stand-in saw: which instance opened the request, and which evidence it signed.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextvars
import copy
import gc
import datetime
import functools
import hashlib
import ipaddress
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import API_KEY, CHUTE_ID, MODEL, REGISTERS, REGISTERS_16, FakeChutes  # noqa: E402

sys.path.insert(0, str(support.OVERLAY / "client_checks"))

import check_provider_evidence as client  # noqa: E402
import kubetee_attestation as att  # noqa: E402
import kubetee_binding  # noqa: E402
import kubetee_chutes_e2ee as e2ee  # noqa: E402
import kubetee_proof  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402

evidence = support.evidence
MASTER_KEY = "sk-unit-test-master"
PROMPT = "SECRET-PROMPT"
MESSAGES = [{"role": "user", "content": PROMPT}]
NOT_LISTED = {"registers": ("00" * 48, *REGISTERS[1:])}
UNAVAILABLE = "not available (provider: chutes)"
PREFIX = "x-kubetee-backend-evidence"
REAL_NETWORK = httpx.AsyncHTTPTransport.handle_async_request
CAPACITY = "Instance is at maximum capacity, try again later"

CHAT, TEXT, RESPONSES, ANTHROPIC = "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"
BODIES = {CHAT: {"messages": MESSAGES}, TEXT: {"prompt": PROMPT}, RESPONSES: {"input": PROMPT},
          ANTHROPIC: {"messages": MESSAGES, "max_tokens": 16}}


# --- the setting ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("value", "mode"), [(None, "off"), ("off", "off"), ("on", "on")])
def test_the_setting_is_off_or_on(monkeypatch, value, mode):
    monkeypatch.delenv(provider.MODE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(provider.MODE_ENV, value)
    assert provider.mode_from_env() == mode


@pytest.mark.parametrize("value", ["", "ON", "true", "1", "record", " on", "on "])
def test_any_other_value_stops_the_start(monkeypatch, value):
    monkeypatch.setenv(provider.MODE_ENV, value)
    with pytest.raises(ValueError, match=provider.MODE_ENV):
        provider.mode_from_env()
    with pytest.raises(ValueError, match=provider.MODE_ENV):
        provider.assert_from_env()


def entrypoint_check(value: str | None) -> subprocess.CompletedProcess:
    """The entrypoint's own line for the setting, in a fresh interpreter."""
    lines = (support.OVERLAY / "kubetee-entrypoint.sh").read_text().splitlines()
    (at,) = [index for index, line in enumerate(lines) if "kubetee_provider_evidence.assert_from_env()" in line]
    assert lines[at - 1] == 'if [ -n "${KUBETEE_PROVIDER_EVIDENCE+set}" ]; then' and lines[at + 1] == "fi"
    code = lines[at].split(" -c ", 1)[1].strip("'")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(support.OVERLAY), os.environ.get("PYTHONPATH", "")])}
    env.pop(provider.MODE_ENV, None)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                          env=env if value is None else {**env, provider.MODE_ENV: value})


@pytest.mark.parametrize("value", ["off", "on"])
def test_the_entrypoint_starts_with_either_value(value):
    done = entrypoint_check(value)
    assert done.returncode == 0 and f"kubetee: provider evidence {value}" in done.stdout, done.stderr[-2000:]


@pytest.mark.parametrize("value", ["", "yes", "record"])
def test_the_entrypoint_refuses_any_other_value(value):
    done = entrypoint_check(value)
    assert done.returncode != 0 and "KUBETEE_PROVIDER_EVIDENCE must be off or on" in done.stderr


@pytest.mark.parametrize("source", sorted(set(provider.SOURCES.values())))
def test_the_start_check_wants_every_source_to_keep_a_call_of_the_gateway_apart(monkeypatch, source):
    monkeypatch.setenv(provider.MODE_ENV, "on")
    provider.assert_from_env()
    monkeypatch.delattr(f"{source}.apart")
    with pytest.raises(RuntimeError, match=f"{source} has no apart"):
        provider.assert_from_env()


# --- the envelope ---------------------------------------------------------------------------------------------

ACI = provider.ProviderEvidence(
    provider="phala", kind="aci/1", tee="tdx", verified=True, label="receipt verified by this gateway",
    facts={"host": "inference.phala.com", "receipt_id": "rcpt-1"})


def opened(headers: dict[str, str]) -> dict[str, Any]:
    """The envelope as a client reads it, once its bytes hash to the digest header."""
    lower = {name.lower(): value for name, value in headers.items()}
    text = lower[PREFIX]
    raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    assert hashlib.sha256(raw).hexdigest() == lower[f"{PREFIX}-digest"]
    return json.loads(raw)


def test_one_builder_serves_every_provider():
    headers = provider.headers(ACI, 24_000)
    assert opened(headers) == {"schema": "kubetee.provider-evidence.v1", "kind": "aci/1", "provider": "phala",
                               "host": "inference.phala.com", "receipt_id": "rcpt-1"}
    del headers["X-KubeTEE-Backend-Evidence"], headers["X-KubeTEE-Backend-Evidence-Digest"]
    assert headers == {
        "X-KubeTEE-Backend-Attested": "provider-evidence (provider: phala; receipt verified by this gateway)",
        "X-KubeTEE-Backend-Evidence-Schema": "kubetee.provider-evidence.v1",
        "X-KubeTEE-Backend-Evidence-Subject": "provider:phala",
        "X-KubeTEE-Backend-Evidence-Tee": "tdx",
        "X-KubeTEE-Backend-Evidence-Source": "gateway-check",
    }


def test_evidence_that_did_not_verify_never_reads_as_attested():
    failed = provider.ProviderEvidence(provider="phala", kind="aci/1", tee="tdx", verified=False,
                                       label="receipt_invalid", facts={})
    assert provider.headers(failed, 24_000)["X-KubeTEE-Backend-Attested"] == "not available (provider: phala; receipt_invalid)"


@pytest.mark.parametrize("name", ["schema", "kind", "provider"])
def test_facts_cannot_replace_the_envelopes_own_fields(name):
    with pytest.raises(ValueError, match="reserved"):
        provider.headers(provider.ProviderEvidence("phala", "aci/1", "tdx", True, "x", {name: "mine"}), 24_000)


def test_an_envelope_over_a_smaller_budget_is_left_out_not_cut():
    assert provider.headers(ACI, 100) == {"X-KubeTEE-Backend-Attested": (
        "not available (provider: phala; evidence left out, too large for a response header)")}


# --- the gateway ----------------------------------------------------------------------------------------------

class Gateway:
    """The real proxy app over the stand-in for Chutes."""

    def __init__(self, chutes: FakeChutes) -> None:
        self.chutes = chutes

    async def ask(self, path: str = CHAT, *, stream: bool = False, headers: dict[str, str] | None = None,
                  model: str = "unit-tee", **body: Any) -> tuple[httpx.Response, str]:
        from litellm.proxy import proxy_server
        transport = httpx.ASGITransport(app=proxy_server.app)
        asked = {"X-KubeTEE-Proof": "1"} if headers is None else headers
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
            async with client.stream("POST", path, json={"model": model, "stream": stream, **BODIES[path], **body},
                                     headers={"Authorization": f"Bearer {MASTER_KEY}", **asked}) as response:
                text = (await response.aread()).decode()
        return response, text

    async def admitted(self) -> None:
        """Ask once, so that every instance's evidence check starts, and wait for the checks to end."""
        await self.ask(headers={})
        tasks = {state.task for state in evidence.ADMISSIONS._states.values() if state.task is not None}
        await asyncio.wait(tasks)
        self.chutes.invoked.clear()


def row(row_id: str = "unit-row", **changes: Any) -> dict[str, Any]:
    params = {"model": f"openai/{MODEL}", "api_base": "https://llm.chutes.ai/v1", "api_key": "os.environ/CHUTES_API_KEY",
              "num_retries": 0, "use_chat_completions_api": True, **changes.pop("params", {})}
    info = {"id": row_id, "tags": ["origin=chutes", "tee"], "allow_fail_open": False,
            "upstream_tracking": "receipt-forwarded-unverified", **changes.pop("info", {})}
    return {"model_name": "unit-tee", "litellm_params": params, "model_info": info, **changes}


SERVING_KEY = ec.generate_private_key(ec.SECP256R1())


def serve(monkeypatch: pytest.MonkeyPatch, *rows: dict[str, Any]) -> None:
    from litellm.proxy import proxy_server
    from litellm.router import Router
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=list(rows), num_retries=0))


@pytest.fixture
def gateway(monkeypatch):
    import kubetee_chutes_evidence
    import redpill_tee

    import litellm
    import litellm.utils as utils
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.llms.openai.completion import handler as text
    from litellm.proxy import proxy_server

    fake = FakeChutes()

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        return await fake(request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    support.without_quote_module(monkeypatch)
    monkeypatch.setattr(kubetee_chutes_evidence, "ADMISSIONS",
                        evidence.Admissions(verify_quote=support.shell_quote_verifier))
    monkeypatch.setattr(e2ee, "CHUTE_IDS", e2ee.ChuteIds())
    monkeypatch.setattr(e2ee, "DISCOVERY", e2ee.Discovery())
    monkeypatch.setenv("CHUTES_API_KEY", API_KEY)
    redpill_tee.apply_redpill_tee_trust()
    for module, name in ((utils, "async_pre_call_deployment_hook"), (text, "build_async_openai_client"),
                         (text, "build_openai_client")):
        monkeypatch.setattr(module, name, getattr(module, name))  # LiteLLM's own functions come back afterwards
    monkeypatch.setattr(e2ee, "MODE", "record")
    monkeypatch.setattr(provider, "MODE", "on")
    assert e2ee.install_guards(lambda **kwargs: redpill_tee.build_redpill_tee_client(**kwargs))
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    monkeypatch.setattr(att, "_load_serving_key", lambda: SERVING_KEY)
    serve(monkeypatch, row())
    return Gateway(fake)


ROUTES = [(CHAT, False), (CHAT, True), (RESPONSES, False), (RESPONSES, True), (ANTHROPIC, False),
          (ANTHROPIC, True)]


@pytest.mark.parametrize(("path", "stream"), ROUTES)
async def test_the_envelope_names_the_instance_that_opened_the_request(gateway, path, stream):
    await gateway.admitted()
    response, text = await gateway.ask(path, stream=stream)
    assert response.status_code == 200 and "SECRET" in text
    envelope = opened(response.headers)
    (instance_id,) = gateway.chutes.invoked
    instance = gateway.chutes.by_id(instance_id)
    (exchange,) = envelope.pop("exchanges")
    assert envelope == {"schema": "kubetee.provider-evidence.v1", "kind": "chutes-e2ee/1", "provider": "chutes",
                        "host": "api.chutes.ai", "state": "record"}
    check = exchange.pop("check")
    assert exchange == {
        "chute_id": CHUTE_ID, "chute_version": gateway.chutes.chute_version,
        "config_id": gateway.chutes.config_ids[instance_id], "instance_id": instance_id, "e2e_pubkey": instance.e2e_pubkey,
        "e2e_pubkey_sha256": hashlib.sha256(instance.e2e_pubkey.encode()).hexdigest(),
        "admitted": True, "outcome": "admitted", "answered": True}
    # What was checked is the evidence this instance signed over the gateway's own nonce.
    (nonce,) = gateway.chutes.evidence_nonces
    assert check["nonce"] == nonce and check["vm_version"] == "1.6.0"
    assert check["measurement"] == {"mrtd": REGISTERS_16[0].lower(), "rtmrs": [item.lower() for item in REGISTERS_16[1:]]}
    assert check["checked_at"].endswith("Z") and len(check["quote_sha256"]) == 64
    assert response.headers["x-kubetee-backend-attested"] == (
        "provider-evidence (provider: chutes; tdx instance verified by this gateway: admitted)")
    assert response.headers[f"{PREFIX}-subject"] == "provider:chutes" and response.headers[f"{PREFIX}-tee"] == "tdx"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, ANTHROPIC, RESPONSES])
async def test_the_proof_signs_the_envelopes_digest(gateway, path, stream):
    await gateway.admitted()
    response, _ = await gateway.ask(path, stream=stream)
    opened(response.headers)
    statement = response.headers["x-kubetee-proof-statement"]
    assert json.loads(statement)["backend_evidence_digest"] == response.headers[f"{PREFIX}-digest"]
    assert kubetee_proof.verify_statement(statement, response.headers["x-kubetee-proof-signature-alg"],
                                          response.headers["x-kubetee-proof-signature"], SERVING_KEY.public_key())


async def test_nothing_of_the_prompt_or_the_answer_is_in_the_envelope(gateway):
    await gateway.admitted()
    response, _ = await gateway.ask()
    text = json.dumps(opened(response.headers))
    assert "SECRET" not in text and API_KEY not in text
    for nonce in gateway.chutes.used:  # the single-use nonce of the encrypted call is nobody else's business
        assert nonce not in text


async def test_an_instance_that_was_not_admitted_is_named_with_its_outcome_and_never_reads_as_attested(gateway):
    gateway.chutes.evidence_rows = {item.instance_id: NOT_LISTED for item in gateway.chutes.instances}
    first, _ = await gateway.ask()  # served while the checks still run
    assert first.headers["x-kubetee-backend-attested"] == (
        "not available (provider: chutes; instance not admitted: evidence_pending)")
    (exchange,) = opened(first.headers)["exchanges"]
    assert (exchange["admitted"], exchange["outcome"], exchange["check"]) == (False, "evidence_pending", None)
    await gateway.admitted()
    response, text = await gateway.ask()
    assert response.status_code == 200 and "SECRET-ANSWER" in text
    assert response.headers["x-kubetee-backend-attested"] == (
        "not available (provider: chutes; instance not admitted: measurement_not_listed)")
    (exchange,) = opened(response.headers)["exchanges"]
    assert (exchange["admitted"], exchange["outcome"]) == (False, "measurement_not_listed")
    assert exchange["instance_id"] == gateway.chutes.invoked[0]
    # The gateway's nonce and time are stated; nothing that was not verified is.
    assert set(exchange["check"]) == {"nonce", "checked_at"}
    assert exchange["check"]["nonce"] in gateway.chutes.evidence_nonces


async def test_an_older_vm_image_is_named_as_platform_only(gateway, monkeypatch):
    support.allow_platform_only(monkeypatch)
    gateway.chutes.vm_16 = False
    await gateway.admitted()
    response, _ = await gateway.ask()
    assert response.headers["x-kubetee-backend-attested"] == (
        "provider-evidence (provider: chutes; tdx platform verified by this gateway, its quote names no chute: "
        "admitted_platform_only)")
    (exchange,) = opened(response.headers)["exchanges"]
    assert exchange["outcome"] == "admitted_platform_only" and exchange["check"]["vm_version"] == "1.5.0"


async def test_every_instance_the_prompt_was_encrypted_to_is_listed(gateway):
    """The relay turns the first instance away: the prompt was sealed to it all the same."""
    await gateway.admitted()
    gateway.chutes.invoke_any = [(429, CAPACITY)]
    response, _ = await gateway.ask()
    assert response.status_code == 200
    first, second = opened(response.headers)["exchanges"]
    assert [first["instance_id"], second["instance_id"]] == gateway.chutes.invoked and first != second
    assert (first["answered"], second["answered"]) == (False, True)


async def test_one_instance_that_was_not_admitted_is_enough_to_lose_the_attested_label(gateway):
    gateway.chutes.evidence_rows = {"instance-0": NOT_LISTED}
    await gateway.admitted()

    async def choose_the_refused_one_first(chute_id, api_key, turned_away, *args):
        wanted = "instance-1" if turned_away else "instance-0"
        instances = await e2ee.DISCOVERY.instances(chute_id, api_key)
        checks = await evidence.ADMISSIONS.check_many(list(instances.values()), wait=False)
        return (e2ee.DISCOVERY.take(chute_id, api_key, wanted, instances[wanted].e2e_pubkey),
                e2ee.Exchange(instances[wanted], checks[wanted]))
    original = e2ee.E2EETransport._choose
    e2ee.E2EETransport._choose = lambda _self, *args: choose_the_refused_one_first(*args)
    gateway.chutes.invoke_errors = {"instance-0": [(429, CAPACITY)]}
    try:
        response, _ = await gateway.ask()
    finally:
        e2ee.E2EETransport._choose = original
    assert gateway.chutes.invoked == ["instance-0", "instance-1"]
    assert response.headers["x-kubetee-backend-attested"] == (
        "not available (provider: chutes; instance not admitted: measurement_not_listed)")


# --- where there is none --------------------------------------------------------------------------------------

def evidence_headers(response: httpx.Response) -> list[str]:
    return [name for name in response.headers if name.startswith(PREFIX)]


@pytest.mark.parametrize("stream", [False, True])
async def test_a_text_completion_has_none(gateway, stream):
    """LiteLLM keeps no upstream header of it, and streamed it sends its headers before it asks the provider."""
    await gateway.admitted()
    response, text = await gateway.ask(TEXT, stream=stream)
    assert "SECRET" in text and len(gateway.chutes.invoked) == 1
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []


@pytest.mark.parametrize("path", [CHAT, ANTHROPIC, RESPONSES, TEXT])
async def test_a_client_that_does_not_ask_gets_none(gateway, path):
    await gateway.admitted()
    response, _ = await gateway.ask(path, headers={})
    assert response.status_code == 200 and evidence_headers(response) == []
    assert "x-kubetee-backend-attested" not in response.headers


@pytest.mark.parametrize("stream", [False, True])
async def test_the_plain_route_has_none(gateway, monkeypatch, stream):
    monkeypatch.setattr(e2ee, "MODE", "off")
    response, _ = await gateway.ask(stream=stream)
    assert gateway.chutes.calls["plain"] == 1 and response.status_code == 200
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []


def shape(response: httpx.Response) -> dict[str, str]:
    """The response headers without what changes from one request to the next."""
    changing = ("x-litellm-call-id", "x-litellm-response-duration", "x-litellm-overhead", "x-litellm-timing", "date",
                "x-kubetee-proof-issued-at", "x-kubetee-proof-statement", "x-kubetee-proof-signature",
                f"llm_provider-{e2ee.STATE_HEADER}", "x-litellm-callback-duration")
    return {name: value for name, value in response.headers.items()
            if not name.startswith(changing) or name == "x-kubetee-proof-signature-alg"}


TODAY = {"x-kubetee-provider": "chutes", "x-kubetee-backend": "unit-tee",
         "x-kubetee-backend-endpoint": "https://llm.chutes.ai/v1", "x-kubetee-backend-attested": UNAVAILABLE}


@pytest.mark.parametrize(("path", "stream"), ROUTES)
async def test_off_changes_no_response_and_keeps_no_record(gateway, monkeypatch, path, stream):
    await gateway.admitted()
    monkeypatch.setattr(provider, "MODE", "off")
    e2ee.reset()
    response, _ = await gateway.ask(path, stream=stream)
    named = {name: value for name, value in shape(response).items()
             if name.startswith("x-kubetee-") and not name.startswith("x-kubetee-proof")}
    assert named == TODAY and e2ee._calls == {}
    if path in (CHAT, ANTHROPIC):
        assert json.loads(response.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == ""
    monkeypatch.setattr(provider, "MODE", "on")
    on, _ = await gateway.ask(path, stream=stream)
    # On: the evidence headers, the label and the proof that signs the digest. Nothing else.
    differs = {name for name in {*shape(on), *shape(response)} if shape(on).get(name) != shape(response).get(name)}
    changed = {"x-kubetee-proof-backend-evidence-digest"}
    if path == RESPONSES:  # a route without a recipe for its answer: signed only where there is evidence to sign
        assert response.headers["x-kubetee-proof-error"] == kubetee_proof.PROOF_ERROR_NO_RECIPE
        assert "x-kubetee-proof-statement" not in response.headers
        changed = {name for name in shape(on) if name.startswith("x-kubetee-proof")} | {"x-kubetee-proof-error"}
    assert differs == {"x-kubetee-backend-attested", *evidence_headers(on)} | changed
    assert json.loads(on.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == on.headers[f"{PREFIX}-digest"]


async def test_an_upstream_cannot_write_the_evidence(gateway, monkeypatch):
    """Headers of the evidence's names on Chutes' own answer reach nobody as the gateway's statement."""
    monkeypatch.setattr(e2ee, "MODE", "off")
    gateway.chutes.plain_headers = {"X-KubeTEE-Backend-Attested": "provider-evidence (forged)",
                                    "X-KubeTEE-Backend-Evidence": "forged", "X-KubeTEE-Backend-Evidence-Digest": "00" * 32,
                                    e2ee.STATE_HEADER: "record"}
    response, _ = await gateway.ask()
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []
    assert json.loads(response.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == ""


async def test_a_client_cannot_claim_another_requests_evidence_by_its_call_id(gateway, monkeypatch):
    await gateway.admitted()
    asked_for: list[str] = []
    real = e2ee.provider_evidence
    monkeypatch.setattr(e2ee, "provider_evidence", lambda call_id, answer: asked_for.append(call_id) or real(call_id, answer))
    first, _ = await gateway.ask()
    call_id = asked_for[-1]
    monkeypatch.setattr(e2ee, "MODE", "off")
    response, _ = await gateway.ask(headers={"X-KubeTEE-Proof": "1", "x-litellm-call-id": call_id}, litellm_call_id=call_id)
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []


async def test_an_answer_of_the_plain_route_after_a_failed_encrypted_try_has_none(gateway, monkeypatch):
    """The first row's instance answers and the answer does not decrypt; a row the setting does not govern serves."""
    from litellm.proxy import proxy_server
    from litellm.router import Router
    await gateway.admitted()
    monkeypatch.setattr(proxy_server, "llm_router", Router(num_retries=0, enable_pre_call_checks=True, model_list=[
        {**row("encrypted", params={"order": 1}), "model_name": "unit"},
        {**row("plain", params={"order": 2, "model": "openai/unit/Model"}, info={"tags": ["origin=chutes"]}),
         "model_name": "unit"}]))
    gateway.chutes.tamper = lambda data: data[:-3] + bytes(3)
    response, _ = await gateway.ask(model="unit")
    assert response.status_code == 200 and gateway.chutes.calls["plain"] == 1 and len(gateway.chutes.invoked) == 1
    assert response.headers["x-kubetee-provider"] == "chutes"
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []


async def test_a_failure_to_build_the_envelope_leaves_the_answer_and_says_not_available(gateway, monkeypatch):
    await gateway.admitted()
    monkeypatch.setattr(e2ee, "provider_evidence", lambda *_args, **_more: 1 / 0)
    response, text = await gateway.ask()
    assert response.status_code == 200 and "SECRET-ANSWER" in text
    assert response.headers["x-kubetee-backend-attested"] == UNAVAILABLE and evidence_headers(response) == []


# --- the record of one call -----------------------------------------------------------------------------------

def exchange(index: int = 0, ok: bool = True) -> e2ee.Exchange:
    return e2ee.Exchange(evidence.Instance(CHUTE_ID, f"instance-{index}", f"key-{index}"),
                         evidence.Admission(ok, "admitted" if ok else "evidence_pending", ""))


def token(at: int = 0) -> dict[str, str]:
    """The upstream headers of an answer of this instance, as the transport writes them."""
    return {e2ee.STATE_HEADER: e2ee._mark("record", exchange(at))}


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "record")
    monkeypatch.setattr(provider, "MODE", "on")
    REQUESTS.clear()
    before = e2ee._call_ids.set(())
    yield e2ee
    e2ee._call_ids.reset(before)


ROW = {"api_base": "https://llm.chutes.ai/v1", "model_info": {"tags": ["origin=chutes", "tee"]}}


class Request:
    """The logging object LiteLLM holds for one request."""


REQUESTS: dict[str, Request] = {}


def call(call_id: str) -> dict[str, Any]:
    """The arguments of a provider call on a Chutes TEE row, of a request that has not ended."""
    return {**ROW, "litellm_call_id": call_id, "litellm_logging_obj": REQUESTS.setdefault(call_id, Request())}


def outcome(call_id: str, answered_by: int = 0) -> list[str] | None:
    found = e2ee.provider_evidence(call_id, token(answered_by))
    return None if found is None else [item["instance_id"] for item in found.facts["exchanges"]]


def headers_now(call_id: str, answer: Any) -> dict[str, str]:
    """The evidence headers of a stream, in this context: what Chutes' module knows needs no waiting."""
    with pytest.raises(StopIteration) as done:
        provider.headers_for("chutes", call_id, answer, stream=True, budget=24_000).send(None)
    return done.value.value


def streamed(call_id: str, answered_by: int) -> dict[str, str]:
    """The evidence headers of a stream: with them out, the call is held to them."""
    return headers_now(call_id, token(answered_by))


def test_a_call_made_inside_another_counts_for_both(calls):
    """A tool loop or an emulated search makes its own model calls, some with an id of their own."""
    calls.note_call(call("outer"))
    calls.note_exchange(exchange(0), answered=True)
    calls.note_call(call("inner"))
    calls.note_exchange(exchange(1), answered=True)
    assert outcome("outer") == ["instance-0", "instance-1"] and outcome("inner", 1) == ["instance-1"]
    assert outcome("other") is None


def test_the_same_instance_twice_is_one_entry_and_none_is_left_out(calls):
    calls.note_call(call("a"))
    calls.note_exchange(exchange(0), answered=False)
    calls.note_exchange(exchange(0), answered=True)
    assert outcome("a") == ["instance-0"]
    for index in range(1, 20):
        calls.note_exchange(exchange(index), answered=True)
    assert outcome("a") == [f"instance-{index}" for index in range(20)]  # whether that fits is the header's question


def test_an_answer_of_another_row_has_none_whatever_the_call_did(calls):
    """LiteLLM can race two rows under one call id: the encrypted one answered, and the other one is served."""
    calls.note_call(call("a"))
    calls.note_exchange(exchange(0), answered=True)
    for answer in ({}, {e2ee.STATE_HEADER: "record"}, {e2ee.STATE_HEADER: "forged"}, token(1)):
        assert e2ee.provider_evidence("a", answer) is None
        assert headers_now("a", answer) == {}
    assert calls.pinned() is None and outcome("a") == ["instance-0"]


def test_a_record_lives_as_long_as_its_request(calls, monkeypatch):
    """However long that is, and however many others come and go."""
    now = [1000.0]
    monkeypatch.setattr(e2ee.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(e2ee, "MAX_MARKERS", 3)
    calls.note_call(call("long"))
    calls.note_exchange(exchange(0, ok=False), answered=True)
    now[0] += 100 * e2ee.MARKER_TTL
    for index in range(50):
        calls._call_ids.set(())
        calls.note_call(call(f"call-{index}"))
        calls.note_exchange(exchange(1), answered=True)
        del REQUESTS[f"call-{index}"]
    calls._call_ids.set(())  # another task of the same request, without the first one's context
    gc.collect()
    assert list(e2ee._calls) == ["long"]
    calls.note_call(call("long"))
    calls.note_exchange(exchange(1), answered=True)
    found = e2ee.provider_evidence("long", token(1))
    assert not found.verified and [item["admitted"] for item in found.facts["exchanges"]] == [False, True]
    calls._call_ids.set(())
    REQUESTS.clear()
    gc.collect()
    assert outcome("long", 1) is None and dict(e2ee._calls) == {}


def test_a_call_without_its_requests_logging_object_has_no_record(calls):
    calls.note_call({**ROW, "litellm_call_id": "a"})
    calls.note_exchange(exchange(0), answered=True)
    assert outcome("a") is None


def test_what_a_streams_headers_named_holds_as_long_as_its_request(calls):
    calls.note_call(call("stream"))
    calls.note_exchange(exchange(0), answered=True)
    assert streamed("stream", 0)
    calls._call_ids.set(())
    calls.note_call(call("other"))
    assert calls.pinned() is None
    calls._call_ids.set(())  # another task of the same request, without this one's context
    gc.collect()
    calls.note_call(call("stream"))
    assert calls.pinned() == {exchange(0)}
    for index in range(2 * e2ee.MAX_CALL_DEPTH):  # and however deep the calls inside it go
        calls.note_call(call(f"deep-{index}"))
    assert calls.pinned() == {exchange(0)}


@pytest.mark.parametrize("call_id", ["stream", "inner"])
def test_no_call_inside_such_a_stream_goes_to_another_kind_of_row(calls, call_id):
    """A tool loop's next turn is part of the stream, whatever id it runs under."""
    calls.note_call(call("stream"))
    calls.note_exchange(exchange(0), answered=True)
    elsewhere = {"litellm_call_id": call_id, "api_base": "https://inference.phala.com/v1", "model_info": {"tags": ["tee"]}}
    plain = {**ROW, "litellm_call_id": call_id, "model_info": {"tags": ["origin=chutes"]}}
    assert not calls.leaves_named_instances(elsewhere) and not calls.leaves_named_instances(plain)
    assert streamed("stream", 0)
    assert calls.leaves_named_instances(elsewhere) and calls.leaves_named_instances(plain)
    assert not calls.leaves_named_instances({**ROW, "litellm_call_id": call_id})
    calls._call_ids.set(())
    assert not calls.leaves_named_instances({**elsewhere, "litellm_call_id": "another request"})


async def test_a_request_started_in_the_context_of_an_earlier_one_is_not_held_to_it(calls):
    """A server can run a connection's next request in a copy of the previous one's context."""
    import contextvars
    left: list[contextvars.Context] = []

    async def first() -> None:
        calls.note_call(call("earlier"))
        calls.note_exchange(exchange(0), answered=True)
        assert streamed("earlier", 0)

        async def inside() -> None:  # a task of the same call, while it runs
            calls.note_call(call("nested"))
            assert calls.pinned() == {exchange(0)}
        await asyncio.create_task(inside())
        left.append(contextvars.copy_context())
    await asyncio.create_task(first())

    async def second() -> None:
        calls.note_call(call("later"))
        assert calls.pinned() is None
        calls.note_exchange(exchange(1), answered=True)
    await asyncio.create_task(second(), context=left[0])
    assert outcome("later", 1) == ["instance-1"]


def test_a_long_chain_of_calls_drops_the_oldest_and_says_nothing_for_it(calls):
    calls.note_call(call("first"))
    calls.note_exchange(exchange(0), answered=True)
    for index in range(e2ee.MAX_CALL_DEPTH):
        calls.note_call(call(f"next-{index}"))
    calls.note_exchange(exchange(1), answered=True)
    assert outcome("first") is None and outcome("next-0", 1) == ["instance-1"]


@pytest.mark.parametrize(("instances", "sent"), [(1, True), (2, True), (3, False)])
def test_a_list_goes_out_whole_or_not_at_all(calls, instances, sent):
    """With ids, keys and registers of the real lengths."""
    calls.note_call(call("a"))
    check = evidence.Check("ab" * 32, 1_800_000_000.0, "cd" * 32, ("ef" * 48, ("ef" * 48,) * 4), "1.6.0")
    uuid = "8c1f0a52-0d0b-5c34-9d4e-2b1c7a3e9f10"
    for index in range(instances):
        served = e2ee.Exchange(evidence.Instance(uuid, uuid, support.FakeInstance(f"size-{index}").e2e_pubkey, uuid, uuid),
                               evidence.Admission(True, "admitted", "", check))
        calls.note_exchange(served, answered=True)
    answer = {e2ee.STATE_HEADER: e2ee._mark("record", served)}
    headers = headers_now("a", answer)
    if sent:
        assert len(opened(headers)["exchanges"]) == instances and calls.pinned() is not None
    else:
        assert headers == {"X-KubeTEE-Backend-Attested": (
            "not available (provider: chutes; evidence left out, too large for a response header)")}
        assert calls.pinned() is None  # its client was told of no instance


# --- a stream whose headers are out ---------------------------------------------------------------------------

async def test_after_a_streams_headers_only_the_named_instances_serve_the_same_call(gateway):
    """The headers cannot be changed any more: a later exchange of the call stays on what they name."""
    await gateway.admitted()
    link = e2ee.E2EETransport(api_key=API_KEY, mode="record")

    def request() -> httpx.Request:
        return httpx.Request("POST", f"https://llm.chutes.ai{CHAT}", json={"model": MODEL, "messages": MESSAGES},
                             headers={"authorization": f"Bearer {API_KEY}"})
    before_all = e2ee._call_ids.set(())
    try:
        e2ee.note_call(call("stream"))
        answer = await link.handle_async_request(request())
        named = gateway.chutes.invoked[0]
        assert await provider.headers_for("chutes", "stream", answer.headers, stream=True, budget=24_000)
        for _ in range(6):
            assert (await link.handle_async_request(request())).status_code == 200
        assert set(gateway.chutes.invoked) == {named}
        # The named instance is gone: the call fails, and no other instance gets the prompt.
        before = len(gateway.chutes.invoked)
        gateway.chutes.invoke_errors = {named: [(429, CAPACITY)] * 9}
        refused = await link.handle_async_request(request())
        assert refused.status_code == 429 and set(gateway.chutes.invoked[before:]) == {named}
        # Another call is not held to it.
        e2ee._call_ids.set(())
        e2ee.note_call(call("another"))
        assert (await link.handle_async_request(request())).status_code == 200
        assert gateway.chutes.invoked[-1] != named or len(gateway.chutes.instances) == 1
    finally:
        e2ee._call_ids.reset(before_all)


@pytest.mark.parametrize("path", [CHAT, ANTHROPIC])
@pytest.mark.parametrize("other", ["plain chutes row", "unknown provider"])
async def test_a_stream_whose_headers_name_its_instances_is_not_continued_elsewhere(gateway, monkeypatch, path, other):
    """The stream breaks after its first text; the group's next row is one the encrypted route does not cover."""
    from litellm.proxy import proxy_server
    from litellm.router import Router
    await gateway.admitted()
    second = {"params": {"order": 2, "model": "openai/unit/Model"}, "info": {"tags": ["origin=chutes"]}}
    if other == "unknown provider":
        second = {"params": {"order": 2, "model": "openai/unit/Model", "api_base": "https://other.example/v1",
                             "api_key": "unit"}, "info": {"tags": []}}
    monkeypatch.setattr(proxy_server, "llm_router", Router(num_retries=0, enable_pre_call_checks=True, model_list=[
        {**row("encrypted", params={"order": 1}), "model_name": "unit"},
        {**row("second", **second), "model_name": "unit"}]))
    asked_elsewhere: list[str] = []
    to_chutes = httpx.AsyncHTTPTransport.handle_async_request

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        if request.url.host in ("other.example", "llm.chutes.ai") and request.method == "POST":
            asked_elsewhere.append(request.url.host)
        return await to_chutes(transport, request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    gateway.chutes.cut_stream_after = 4
    response, text = await gateway.ask(path, model="unit", stream=True)
    assert response.headers["x-kubetee-backend-attested"].startswith("provider-evidence (provider: chutes")
    assert asked_elsewhere == [] and "error" in text


# --- a call that goes on for long, among many others ------------------------------------------------------------

LOOKUP = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
MCP_TOOLS = [{"type": "mcp", "server_label": "unit", "server_url": "litellm_proxy", "require_approval": "never"}]


def tool_answer() -> dict[str, Any]:
    answer = copy.deepcopy(support.ANSWER)
    answer["choices"][0] |= {"message": {"role": "assistant", "content": None, "tool_calls": [LOOKUP]},
                             "finish_reason": "tool_calls"}
    return answer


def tool_events() -> list[str]:
    chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "unit"}
    first = {"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": [{**LOOKUP, "index": 0}]},
             "finish_reason": None}
    return [f"data: {json.dumps({**chunk, 'choices': [choice]})}\n\n" for choice in (
        first, {"index": 0, "delta": {}, "finish_reason": "tool_calls"})] + ["data: [DONE]\n\n"]


@pytest.fixture
def tool_loop(gateway, monkeypatch):
    """A model call with an MCP tool the gateway runs itself. Round 1 can only go to ``instance-0``, whose check
    fails; round 2 only to ``instance-1``, which is admitted. ``meanwhile`` runs in between, where the tool runs."""
    from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
    from mcp.types import Tool
    chutes = gateway.chutes
    first, second = chutes.instances[:2]
    normal = (chutes.answer, chutes.events)
    chutes.evidence_rows = {first.instance_id: NOT_LISTED}

    async def tools(*_args: Any, **_more: Any) -> Any:
        return [Tool(name="lookup", inputSchema={"type": "object", "properties": {}})], {"lookup": "unit"}

    async def other_requests() -> None:
        chutes.answer, chutes.events = normal
        e2ee.DISCOVERY.clear()
        chutes.discovery_sample = [second]
        await gateway.admitted()
        await gateway.meanwhile()
        gc.collect()
        gateway.round_2 = len(chutes.invoked)

    async def run_tool(*_args: Any, **_more: Any) -> Any:
        await asyncio.get_running_loop().create_task(other_requests(), context=contextvars.Context())
        return [{"tool_call_id": "call_1", "result": "found", "name": "lookup"}]
    monkeypatch.setattr(LiteLLM_Proxy_MCP_Handler, "process_mcp_tools_without_openai_transform", staticmethod(tools))
    monkeypatch.setattr(LiteLLM_Proxy_MCP_Handler, "execute_tool_calls", staticmethod(run_tool))

    async def nothing() -> None: ...

    async def ask(path: str, stream: bool) -> tuple[httpx.Response, str]:
        chutes.discovery_sample = [first]
        await gateway.admitted()
        chutes.answer, chutes.events = tool_answer(), tool_events()
        gateway.round_2 = None
        return await gateway.ask(path, stream=stream, tools=MCP_TOOLS)
    gateway.meanwhile, gateway.ask_with_tool = nothing, ask
    return gateway


def for_long(gateway: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The tool takes longer than anything is kept for by time, and other requests come in."""
    monkeypatch.setattr(e2ee, "MARKER_TTL", 2.0)

    async def meanwhile() -> None:
        await asyncio.sleep(2.1)
        await gateway.ask()
    return meanwhile


def among_many(gateway: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """More requests come in while the tool runs than are kept by number."""
    monkeypatch.setattr(e2ee, "MAX_MARKERS", 3)

    async def meanwhile() -> None:
        for _ in range(5):
            await gateway.ask()
    return meanwhile


@pytest.mark.parametrize("path", [CHAT, ANTHROPIC])
@pytest.mark.parametrize("meanwhile", [None, for_long, among_many])
async def test_an_instance_that_was_not_admitted_stays_on_the_list_however_long_the_call_runs(
        tool_loop, monkeypatch, path, meanwhile):
    if meanwhile is not None:
        tool_loop.meanwhile = meanwhile(tool_loop, monkeypatch)
    response, text = await tool_loop.ask_with_tool(path, stream=False)
    assert response.status_code == 200 and "SECRET-ANSWER" in text
    assert tool_loop.chutes.invoked[tool_loop.round_2:] == ["instance-1"]
    assert [(item["instance_id"], item["admitted"]) for item in opened(response.headers)["exchanges"]] == [
        ("instance-0", False), ("instance-1", True)]
    assert response.headers["x-kubetee-backend-attested"] == (
        "not available (provider: chutes; instance not admitted: measurement_not_listed)")


@pytest.mark.parametrize("meanwhile", [None, for_long, among_many])
async def test_a_streams_tool_loop_stays_on_the_named_instance_however_long_it_runs(tool_loop, monkeypatch, meanwhile):
    if meanwhile is not None:
        tool_loop.meanwhile = meanwhile(tool_loop, monkeypatch)
    response, _ = await tool_loop.ask_with_tool(CHAT, stream=True)
    assert [item["instance_id"] for item in opened(response.headers)["exchanges"]] == ["instance-0"]
    assert tool_loop.round_2 is not None and tool_loop.chutes.invoked[tool_loop.round_2:] == []  # it is gone: no other


async def test_the_record_of_a_request_ends_with_it(gateway):
    """Nothing bounds the records by number or time, so none may stay. LiteLLM's logging worker holds the last job it
    ran until the next one: that request's record stays until then."""
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    await gateway.admitted()
    before = set(e2ee._calls)
    for _ in range(3):
        for path, stream in ROUTES:
            await gateway.ask(path, stream=stream)
    for _ in range(100):
        await GLOBAL_LOGGING_WORKER.clear_queue()
        gc.collect()
        left = set(e2ee._calls) - before
        if len(left) <= 1:
            break
        await asyncio.sleep(0.05)
    assert len(left) <= 1


# --- the size of the header -----------------------------------------------------------------------------------

async def aiohttp_reads(headers: dict[str, str]) -> str:
    """What a client on aiohttp, with its defaults, gets from a real server that sends these headers."""
    import aiohttp
    import uvicorn

    async def app(_scope: Any, _receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()]})
        await send({"type": "http.response.body", "body": b"ANSWER"})
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="error"))
    running = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/"
    try:
        async with aiohttp.ClientSession() as session, session.get(url) as response:
            return await response.text()
    finally:
        server.should_exit = server.force_exit = True
        await asyncio.wait([running], timeout=5)


def evidence_of(size: int, verified: bool = True) -> provider.ProviderEvidence:
    """Evidence whose envelope takes ``size`` characters in its header."""
    def made(fill: int) -> provider.ProviderEvidence:
        return provider.ProviderEvidence("unit", "unit/1", "tdx", verified, "admitted" if verified else "not_listed",
                                         {"fill": "a" * fill})
    empty = provider.headers(made(0), 24_000)["X-KubeTEE-Backend-Evidence"]
    return made(size * 3 // 4 - len(empty) * 3 // 4)  # base64url without padding: four characters for three bytes


async def test_an_aiohttp_client_reads_the_largest_envelope_and_not_one_byte_more():
    import aiohttp
    largest = provider.headers(evidence_of(provider.MAX_HEADER_CHARS), 24_000)
    assert len(largest["X-KubeTEE-Backend-Evidence"]) == provider.MAX_HEADER_CHARS
    assert await aiohttp_reads(largest) == "ANSWER"
    with pytest.raises(aiohttp.ClientError):  # the limit is the client's, not a number of ours
        await aiohttp_reads({**largest, "X-KubeTEE-Backend-Evidence": "a" * (provider.MAX_HEADER_CHARS + 1)})


@pytest.mark.parametrize(("verified", "label"), [
    (True, "not available (provider: unit; evidence left out, too large for a response header)"),
    (False, "not available (provider: unit; not_listed; evidence left out, too large for a response header)")])
async def test_an_envelope_one_byte_over_the_limit_is_left_out_and_the_client_is_told(verified, label):
    made = provider.headers(evidence_of(provider.MAX_HEADER_CHARS + 1, verified), 24_000)
    assert made == {"X-KubeTEE-Backend-Attested": label}
    assert await aiohttp_reads(made) == "ANSWER"


@pytest.mark.parametrize("turned_away", [0, 1, 2])
async def test_an_aiohttp_client_gets_the_answer_however_many_instances_there_were(gateway, turned_away):
    """Two instances fit a header, three do not: the answer comes with the reason and without a shorter list."""
    await gateway.admitted()
    busy = [(429, "Instance is at maximum capacity, try again later")]
    gateway.chutes.invoke_any = busy * turned_away
    before = len(gateway.chutes.invoked)
    response, _ = await gateway.ask()
    used = gateway.chutes.invoked[before:]
    assert response.status_code == 200 and len(set(used)) == turned_away + 1
    assert await aiohttp_reads({name: value for name, value in response.headers.items() if name.startswith("x-")}) == "ANSWER"
    if turned_away < 2:
        assert [item["instance_id"] for item in opened(response.headers)["exchanges"]] == used
        return
    assert evidence_headers(response) == []
    assert response.headers["x-kubetee-backend-attested"] == (
        "not available (provider: chutes; evidence left out, too large for a response header)")
    assert json.loads(response.headers["x-kubetee-proof-statement"])["backend_evidence_digest"] == ""


async def test_the_client_says_when_the_evidence_was_left_out(gateway, asked):
    await gateway.admitted()
    gateway.chutes.invoke_any = [(429, "Instance is at maximum capacity, try again later")] * 2
    with pytest.raises(client.Unverified) as raised:
        client.check_gateway(await asked())
    assert raised.value.outcome == "envelope_left_out"


# --- the check a client makes (client_checks/check_provider_evidence.py) --------------------------------------

def certificate(key: Any = SERVING_KEY) -> x509.Certificate:
    """Self-signed, for the loopback address."""
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "gateway.test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))


CERTIFICATE = certificate()
NONCE = "ab" * 32


def bundle(nonce: str = NONCE) -> dict[str, Any]:
    """What GET /v1/attestation answers, as far as the client check reads it."""
    keyset = kubetee_binding.keyset_with_pkix(kubetee_binding.keyset_from_cert_pem(
        CERTIFICATE.public_bytes(serialization.Encoding.PEM), "gateway.test"), "gateway.test", b"\x01" * 64)
    return json.loads(json.dumps({"nonce": nonce, "keyset": keyset, "bindings": {
        "keyset_digest": kubetee_binding.keyset_digest(keyset)}}))


@pytest.fixture
def asked(gateway, monkeypatch):
    """A response as the client keeps it: the headers, the body, the certificate of the connection, the bundle."""
    keyset = kubetee_binding.keyset_from_cert_pem(CERTIFICATE.public_bytes(serialization.Encoding.PEM), "gateway.test")
    monkeypatch.setattr(att, "_served_keyset_digest", lambda: kubetee_binding.keyset_digest(keyset))

    async def ask(path: str = CHAT, *, stream: bool = False) -> client.Asked:
        body = {"model": "unit-tee", "stream": stream, **BODIES[path]}
        response, text = await gateway.ask(path, stream=stream, headers={"X-KubeTEE-Proof": NONCE})
        return client.Asked(path=path, request=body, headers=dict(response.headers), body=text, nonce=NONCE,
                            certificate=CERTIFICATE.public_bytes(serialization.Encoding.DER), bundle=bundle())
    return ask


def outside() -> client.Outside:
    return client.Outside(verify_quote=support.shell_quote_verifier)


@pytest.mark.parametrize(("path", "stream"), ROUTES)
async def test_the_client_check_passes_on_a_real_response_with_its_own_nonce(gateway, asked, path, stream):
    await gateway.admitted()
    kept = await asked(path, stream=stream)
    before = len(gateway.chutes.evidence_nonces)
    envelope = client.check_gateway(kept)
    (result,) = await client.check_provider(envelope, outside())
    assert result.outcome == "admitted" and result.instance.instance_id == gateway.chutes.invoked[-1]
    (own,) = gateway.chutes.evidence_nonces[before:]  # one evidence call, with a nonce the gateway never saw
    assert own != envelope["exchanges"][0]["check"]["nonce"]
    assert gateway.chutes.calls["discovery"] <= 2  # which needs an account; the client calls public routes only


async def test_the_negative_runs_are_all_refused(gateway, asked):
    await gateway.admitted()
    kept, source = await asked(), outside()
    await client.check_provider(client.check_gateway(kept), source)
    before = gateway.chutes.calls["evidence"]
    refused = await client.negative_runs(kept, source)
    assert {name: outcome for name, outcome in refused} == {
        "one byte of the envelope changed": "envelope_digest_mismatch",
        "one byte of the signed statement changed": "proof_signature_invalid",
        "another hash of the instance key": "key_hash_mismatch",
        "another instance key with its own hash": "report_data_binding_mismatch",
        "another chute": "workload_chute_mismatch"}
    assert gateway.chutes.calls["evidence"] == before  # on the answer it already has


async def test_on_an_older_vm_image_the_client_is_told_that_the_quote_names_no_chute(gateway, asked, monkeypatch):
    support.allow_platform_only(monkeypatch)
    gateway.chutes.vm_16 = False
    await gateway.admitted()
    kept, source = await asked(), outside()
    (result,) = await client.check_provider(client.check_gateway(kept), source)
    assert result.outcome == "admitted_platform_only"
    assert dict(await client.negative_runs(kept, source))["another chute"] == "not_applicable"


async def test_a_chute_id_is_always_changed_in_the_negative_run(gateway, asked):
    await gateway.admitted()
    kept, source = await asked(), outside()
    await client.check_provider(client.check_gateway(kept), source)
    for first in "0123456789abcdef":
        assert client.changed_id(first + "c1f0a52")[0] in "0123456789abcdef".replace(first, "")


async def test_a_negative_run_that_could_not_be_made_is_no_refusal(gateway, asked, monkeypatch):
    await gateway.admitted()
    kept, source = await asked(), outside()
    await client.check_provider(client.check_gateway(kept), source)

    async def rate_limited(*_args: Any, **_more: Any) -> Any:
        raise evidence.Rejected("evidence_rate_limited", "asked too often")
    monkeypatch.setattr(evidence, "check_row", rate_limited)
    with pytest.raises(client.Unverified):
        await client.negative_runs(kept, source)


async def test_the_client_refuses_a_signature_over_another_request(gateway, asked):
    """Streamed, the statement covers the request and not the answer: the client compares its own."""
    await gateway.admitted()
    kept = await asked(stream=True)
    signed = client.check_statement(kept)
    assert signed["response_mode"] == kubetee_proof.MODE_REQUEST_BOUND
    assert client.covered(signed) == "the request (not the answer)"
    for change in ({"model": "another"}, {"messages": [{"role": "user", "content": "another"}]}):
        with pytest.raises(client.Refused) as raised:
            client.check_statement(altered(kept, request={**kept.request, **change}))
        assert raised.value.outcome == "request_digest_mismatch"
    whole = await asked()
    assert client.covered(client.check_statement(whole)) == "the answer"


async def test_an_answer_without_text_is_said_to_be_covered_by_its_request_only(gateway, asked):
    """A reasoning model may spend the whole limit before its first word: the gateway signs the request then."""
    await gateway.admitted()
    gateway.chutes.answer = json.loads(json.dumps(support.ANSWER))
    gateway.chutes.answer["choices"][0]["message"] = {"role": "assistant", "content": "", "reasoning_content": "SECRET"}
    signed = client.check_statement(await asked())
    assert client.covered(signed) == "the request (not the answer)"


async def test_a_gateway_that_does_not_answer_is_not_checked_and_not_refused(monkeypatch, capsys):
    async def ask(*_args: Any) -> Any:
        raise httpx.ConnectError("no route")
    monkeypatch.setattr(client, "ask", ask)
    monkeypatch.setenv("KUBETEE_API_KEY", MASTER_KEY)
    arguments = argparse.Namespace(gateway="https://gateway.test", model="unit-tee", stream=False, negative=False)
    assert await client.run(arguments) == 2 and "COULD NOT BE CHECKED" in capsys.readouterr().out


def altered(kept: client.Asked, **changes: Any) -> client.Asked:
    return client.Asked(**{**{name: getattr(kept, name) for name in client.Asked.__dataclass_fields__}, **changes})


async def test_the_client_refuses_a_gateway_it_cannot_tie_to_the_signature(gateway, asked):
    await gateway.admitted()
    kept = await asked()
    other = ec.generate_private_key(ec.SECP256R1())
    another_keyset = copy.deepcopy(kept.bundle)
    another_keyset["keyset"]["subject"] = "kubetee.attestation.v2/other.test"
    another_key = copy.deepcopy(kept.bundle)
    another_key["keyset"]["tls_public_keys"][0]["spki_sha256"] = "00" * 32
    unsigned = {name: value for name, value in kept.headers.items() if name != "x-kubetee-proof-signature"}
    without = {name: value for name, value in kept.headers.items() if not name.startswith(PREFIX)}
    answer = json.loads(kept.body)
    answer["choices"][0]["message"]["content"] = "another answer"
    for changed, outcome in (
            (altered(kept, certificate=certificate(other).public_bytes(serialization.Encoding.DER)), "proof_signature_invalid"),
            (altered(kept, bundle=another_keyset), "keyset_digest_mismatch"),
            (altered(kept, bundle={**kept.bundle, "nonce": "cd" * 32}), "nonce_mismatch"),
            (altered(kept, nonce="cd" * 32, bundle=bundle("cd" * 32)), "nonce_mismatch"),
            (altered(kept, headers=unsigned), "proof_missing"),
            (altered(kept, headers=without), "envelope_missing"),
            (altered(kept, body=json.dumps(answer)), "response_digest_mismatch")):
        with pytest.raises(client.Refused) as raised:
            client.check_gateway(changed)
        assert raised.value.outcome == outcome
    with pytest.raises(client.Unverified) as unsure:  # another replica may have given the attestation
        client.check_gateway(altered(kept, bundle=another_key))
    assert unsure.value.outcome == "gateway_key_mismatch"


async def test_the_client_does_not_accept_an_instance_the_gateway_did_not_admit(gateway, asked):
    """Its own check says what is wrong; the gateway's word alone is never the reason to accept."""
    gateway.chutes.evidence_rows = {item.instance_id: NOT_LISTED for item in gateway.chutes.instances}
    await gateway.admitted()
    envelope = client.check_gateway(await asked())
    with pytest.raises(client.Refused) as raised:
        await client.check_provider(envelope, outside())
    assert raised.value.outcome == "measurement_not_listed"


async def test_an_instance_that_is_gone_is_unverified_not_refused(gateway, asked):
    await gateway.admitted()
    envelope = client.check_gateway(await asked())
    gateway.chutes.evidence_missing = {item.instance_id for item in gateway.chutes.instances}
    with pytest.raises(client.Unverified) as raised:
        await client.check_provider(envelope, outside())
    assert raised.value.outcome == "evidence_missing"
    gateway.chutes.evidence_status = (429, {"retry-after": "30"})
    with pytest.raises(client.Unverified) as raised:
        await client.check_provider(envelope, outside())
    assert raised.value.outcome == "evidence_rate_limited"


async def test_a_measurement_the_gateway_misstated_is_refused(gateway, asked):
    await gateway.admitted()
    envelope = client.check_gateway(await asked())
    envelope["exchanges"][0]["check"]["measurement"]["mrtd"] = "00" * 48
    with pytest.raises(client.Refused) as raised:
        await client.check_provider(envelope, outside())
    assert raised.value.outcome == "measurement_mismatch"


@pytest.mark.parametrize("stream", [False, True])
async def test_the_script_runs_from_the_request_to_the_verdict_over_tls(gateway, asked, monkeypatch, tmp_path, capsys, stream):
    """The whole script against the real proxy app on a TLS port of the loopback address."""
    import uvicorn

    from litellm.proxy import proxy_server
    await gateway.admitted()

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["path"] != "/v1/attestation":
            return await proxy_server.app(scope, receive, send)
        nonce = dict(httpx.QueryParams(scope["query_string"].decode()))["nonce"]
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps(bundle(nonce)).encode()})
    chain, key = tmp_path / "tls.pem", tmp_path / "tls-serving"
    chain.write_bytes(CERTIFICATE.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(SERVING_KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption()))
    to_chutes = httpx.AsyncHTTPTransport.handle_async_request

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        local = request.url.host == "127.0.0.1"
        return await (REAL_NETWORK if local else to_chutes)(transport, request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setenv("SSL_CERT_FILE", str(chain))
    monkeypatch.setenv("KUBETEE_API_KEY", MASTER_KEY)
    monkeypatch.setattr(client, "Outside", functools.partial(client.Outside, verify_quote=support.shell_quote_verifier))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="error",
                                           ssl_certfile=str(chain), ssl_keyfile=str(key)))
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        status = await client.run(argparse.Namespace(gateway=f"https://127.0.0.1:{port}", model="unit-tee",
                                                     stream=stream, negative=True))
    finally:
        server.should_exit = True
        await serving
    said = capsys.readouterr().out
    assert status == 0, said
    assert "gateway signature: verified" in said and "verified with our own nonce: admitted, VM image 1.6.0" in said
    assert said.count("negative: ") == 5 and "accepted" not in said and "SECRET" not in said
