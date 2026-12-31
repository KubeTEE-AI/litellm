# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""NEAR AI as the fifth governed outside provider (redpill_tee.NEAR).

NEAR AI's catalog also holds models of other providers, and aliases, under ids that carry no TEE mark. So a row
names one of a fixed list of ids, exactly; every request carries the header that keeps NEAR AI from resolving an
alias; and a request LiteLLM would send with another client than the gateway's is refused.

The requests go through the real proxy app and router. Both providers are stand-ins at the HTTP transport, so what
was sent is what the test saw.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import openai
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402

import kubetee_attestation as att  # noqa: E402
import kubetee_error_text as error_text  # noqa: E402
import kubetee_provider_evidence  # noqa: E402
import redpill_tee  # noqa: E402

NEAR = redpill_tee.NEAR
DEEPSEEK, KIMI, GLM = "deepseek-ai/DeepSeek-V4.1-Flash-1214", "moonshotai/kimi-k3.1-pro", "z-ai/glm-5.3-flash"
MODELS = (DEEPSEEK, KIMI, GLM)
NEAR_BASE, PHALA_BASE = "https://cloud-api.near.ai/v1", "https://inference.phala.com/v1"
KEYS = {"near": "near-row-key", "phala": "phala-row-key"}
MASTER_KEY = "sk-unit-test-master"
SERVING_KEY = ec.generate_private_key(ec.SECP256R1())
NONCE = "ab" * 32

# Not on the list: ids NEAR AI resolves or serves otherwise, other spellings, and an id with something added.
OTHER_MODELS = [
    "z-ai/glm-5.2", "z-ai/glm-5.3", "deepseek/deepseek-v4.1-flash-1017", "deepseek/deepseek-v4.1-flash-1214",
    "any/future-model", "*", "z-ai/*", "auto",
    DEEPSEEK.lower(), KIMI.upper(), "Z-AI/GLM-5.3-Flash", "moonshotai/Kimi-K3.1-Pro",
    f"{DEEPSEEK}-TEE", f"{KIMI}-tee", f"{GLM}:free", f"{GLM}:nitro", f"{GLM}?provider=other", f"{GLM}@latest",
    f"{GLM}/", f"/{GLM}", f"{GLM} ", f" {GLM}", f"{GLM}\n", f"near/{GLM}", f"openai/{GLM}", "glm-5.3-flash",
]


def near_row(model: str = GLM, **overrides: Any) -> dict[str, Any]:
    info = {"id": "near-row", "tags": ["origin=near", "tee"], "allow_fail_open": False,
            "upstream_tracking": "receipt-forwarded-unverified", **overrides.pop("model_info", {})}
    return {"model": f"openai/{model}", "api_base": NEAR_BASE, "api_key": "os.environ/NEAR_API_KEY",
            "num_retries": 0, "model_info": info, **overrides}


def deployment(params: dict[str, Any], name: str = "unit-tee") -> dict[str, Any]:
    return {"model_name": name, "litellm_params": {k: v for k, v in params.items() if k != "model_info"},
            "model_info": params["model_info"]}


def phala_row(**overrides: Any) -> dict[str, Any]:
    return near_row("z-ai/glm-5.3-flash", api_base=PHALA_BASE, api_key="os.environ/PHALA_AI_API_KEY",
                    model_info={"id": "phala-row", "tags": ["origin=phala", "tee"]}, **overrides)


# --- the entry --------------------------------------------------------------------------------------------------

def test_near_entry_is_tee_only_with_its_own_host_key_and_models():
    assert NEAR == redpill_tee.PublicUpstream(
        "NEAR AI", "near", "cloud-api.near.ai", "NEAR_API_KEY", None, None, MODELS)
    assert (NEAR.api_base, NEAR.origin_tag) == (NEAR_BASE, "origin=near")
    assert NEAR.error.startswith("TEE-only NEAR AI deployments require tags ['origin=near', 'tee']")
    assert redpill_tee.UPSTREAMS[-1] is NEAR and len(redpill_tee.UPSTREAMS) == 5


def test_only_near_has_a_list_of_models():
    assert [upstream.origin for upstream in redpill_tee.UPSTREAMS if upstream.models is not None] == ["near"]


# --- the row contract -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("model", MODELS)
def test_a_row_for_each_listed_model_passes(model):
    redpill_tee.validate_public_upstream_deployment(near_row(model))


@pytest.mark.parametrize("model", OTHER_MODELS)
def test_a_row_for_any_other_model_is_refused_and_says_why(model):
    with pytest.raises(ValueError) as refused:
        redpill_tee.validate_public_upstream_deployment(near_row(model))
    said = str(refused.value)
    assert all(listed in said for listed in MODELS) and "exactly one of" in said
    assert "do not run in its own TEE" in said and "aliases" in said


@pytest.mark.parametrize("changes", [
    {"model_info": {"tags": ["origin=near"]}}, {"model_info": {"tags": ["tee"]}},
    {"model_info": {"tags": ["origin=near", "tee", "default"]}}, {"model_info": {"tags": ["origin=near", "origin=phala", "tee"]}},
    {"api_base": "https://near.ai/v1"}, {"api_base": "https://api.near.ai/v1"}, {"api_base": "http://cloud-api.near.ai/v1"},
    {"api_base": "https://cloud-api.near.ai.evil.example/v1"}, {"api_base": "https://cloud-api.near.ai@evil.example/v1"},
    {"api_base": "https://cloud-api.near.ai:444/v1"}, {"api_base": "https://cloud-api.near.ai/v2"},
    {"api_base": f"{NEAR_BASE}?provider=other"}, {"api_base": PHALA_BASE},
    {"api_key": "a-literal-key"}, {"api_key": "os.environ/PHALA_AI_API_KEY"}, {"api_key": None},
    {"model": f"hosted_vllm/{GLM}"}, {"model": GLM}, {"num_retries": 1}, {"fallbacks": ["other-group"]},
    {"model_info": {"upstream_tracking": "verified"}}, {"model_info": {"allow_fail_open": True}},
])
def test_near_rows_keep_the_contract_of_every_outside_row(changes):
    params = near_row(model_info=changes.get("model_info", {}))
    with pytest.raises(ValueError, match="NEAR AI deployments require|one upstream origin"):
        redpill_tee.validate_public_upstream_deployment({**params, **{k: v for k, v in changes.items() if k != "model_info"}})


def test_the_example_rows_of_the_readme_pass():
    text = (Path(redpill_tee.__file__).parent / "README.md").read_text()
    rows = yaml.safe_load(text.split("## Rows on NEAR AI", 1)[1].split("```yaml\n", 1)[1].split("```", 1)[0])
    for row in rows:
        redpill_tee.validate_public_upstream_deployment(row["litellm_params"], row["model_info"])
    assert [row["litellm_params"]["model"] for row in rows] == [f"openai/{model}" for model in MODELS]


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setenv("NEAR_API_KEY", KEYS["near"])
    monkeypatch.setenv("PHALA_AI_API_KEY", KEYS["phala"])
    redpill_tee.apply_redpill_tee_trust()


async def test_every_way_a_row_is_written_refuses_another_model(runtime):
    """The admin API's create and update, the config file, and the router's own two ways to build a row."""
    from litellm.proxy.management_endpoints import model_management_endpoints as management
    from litellm.router import Router
    from litellm.router_api import ChangeSet
    from litellm.types.router import Deployment, updateDeployment

    good, bad = deployment(near_row()), deployment(near_row("z-ai/glm-5.3"))
    table = Mock()
    with pytest.raises(ValueError, match="exactly one of"):
        await management.add_model_to_db(Deployment(**bad), Mock(user_id="admin"), table)
    assert table.mock_calls == []
    with pytest.raises(ValueError, match="exactly one of"):
        management.update_db_model(Deployment(**good), updateDeployment.model_validate(
            {"litellm_params": {"model": "openai/z-ai/glm-5.3"}, "model_info": {}}))
    with pytest.raises(ValueError, match="exactly one of"):
        redpill_tee.validate_redpill_config({"model_list": [good, bad]}, resolved=True)
    with pytest.raises(ValueError, match="exactly one of"):
        Router(model_list=[bad])
    router = Router(model_list=[good])
    with pytest.raises(ValueError, match="exactly one of"):
        router.apply(ChangeSet(upsert=[Deployment(**bad)]))
    assert len(router.model_list) == 1


# --- the client, below LiteLLM ----------------------------------------------------------------------------------

def client_params(model: str | None = GLM) -> dict[str, Any]:
    """What LiteLLM hands the client builder: the router notes the row's model under ``deployment``."""
    params: dict[str, Any] = {"model_info": near_row()["model_info"]}
    return params if model is None else {**params, "metadata": {"deployment": f"openai/{model}"}}


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("named", [{"model": "z-ai/glm-5.3"}, {"litellm_params": client_params("z-ai/glm-5.3")}])
def test_no_client_is_built_for_another_model(is_async, named):
    with pytest.raises(ValueError, match="exactly one of"):
        redpill_tee.build_public_upstream_client(**{
            "is_async": is_async, "api_base": NEAR_BASE, "litellm_params": client_params(), **named})


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize(("row_model", "asked", "leaves"), [
    (GLM, GLM, True), (None, KIMI, True),  # None: a health probe, which has no router metadata
    (GLM, KIMI, False), (GLM, "z-ai/glm-5.3", False), (None, "z-ai/glm-5.3", False), (None, GLM.upper(), False)])
def test_a_request_for_another_model_never_leaves_the_client(monkeypatch, is_async, row_model, asked, leaves):
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=support.ANSWER, request=request)

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        return answer(request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _transport, request: answer(request))
    client = redpill_tee.build_public_upstream_client(
        is_async=is_async, api_base=NEAR_BASE, api_key="unit", litellm_params=client_params(row_model))

    def ask() -> Any:
        call = client.chat.completions.create(model=asked, messages=[{"role": "user", "content": "x"}],
                                              extra_headers={"X-No-Aliasing": "false"})
        return asyncio.run(call) if is_async else call
    if leaves:
        ask()
        assert [value for name, value in sent[0].headers.multi_items() if name == "x-no-aliasing"] == ["true"]
        assert json.loads(sent[0].content)["model"] == asked
    else:
        with pytest.raises(openai.BadRequestError, match="another model"):
            ask()
        assert sent == []


@pytest.mark.parametrize("content", [b"", b"no json", b"[]", b'{"messages": []}', b'{"model": ["z-ai/glm-5.3-flash"]}'])
def test_a_request_whose_model_cannot_be_read_never_leaves_the_client(monkeypatch, content):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *_: pytest.fail("the request left"))
    client = redpill_tee.build_public_upstream_client(is_async=False, api_base=NEAR_BASE, litellm_params=client_params())
    assert client._client.post(f"{NEAR_BASE}/chat/completions", content=content).status_code == 400
    assert client._client.post(f"{NEAR_BASE}/files", files={"file": b"x"}).status_code == 400
    assert client._client.get(f"{NEAR_BASE}/models").status_code == 400


# --- through the proxy ------------------------------------------------------------------------------------------

CHAT, TEXT, RESPONSES, ANTHROPIC = "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"
MESSAGES = [{"role": "user", "content": "hello"}]
BODIES: dict[str, dict[str, Any]] = {
    CHAT: {"messages": MESSAGES}, TEXT: {"prompt": "hello"}, RESPONSES: {"input": "hello"},
    ANTHROPIC: {"messages": MESSAGES, "max_tokens": 16}}


class CutStream(httpx.AsyncByteStream):
    """A connection that breaks after these events."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def __aiter__(self) -> Any:
        for event in self.events:
            yield event.encode()
        raise httpx.ReadError("connection lost")


class Network:
    """NEAR AI and Phala; ``down`` answers for a provider instead, ``cut`` breaks NEAR AI's stream after so many events."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, httpx.Request, dict[str, Any]]] = []
        self.down: dict[str, tuple[int, dict[str, Any]]] = {}
        self.cut: int | None = None

    async def __call__(self, _transport: Any, request: httpx.Request) -> httpx.Response:
        name = {"cloud-api.near.ai": "near", "inference.phala.com": "phala"}[request.url.host]
        body = json.loads(await request.aread())
        self.sent.append((name, request, body))
        if name in self.down:
            status, error = self.down[name]
            return httpx.Response(status, json={"error": error}, request=request)
        text = request.url.path == TEXT
        if not body.get("stream"):
            return httpx.Response(200, json=support.TEXT_ANSWER if text else support.ANSWER, request=request)
        events = support.TEXT_EVENTS if text else support.EVENTS
        headers = {"content-type": "text/event-stream"}
        if name == "near" and self.cut is not None:
            return httpx.Response(200, stream=CutStream(events[:self.cut]), headers=headers, request=request)
        return httpx.Response(200, content="".join(events).encode(), headers=headers, request=request)

    @property
    def asked(self) -> list[str]:
        return [name for name, _, _ in self.sent]

    async def ask(self, path: str = CHAT, *, stream: bool = False, headers: dict[str, str] | None = None,
                  **body: Any) -> httpx.Response:
        from litellm.proxy import proxy_server
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://gateway.test",
                                     timeout=30) as client:
            return await client.post(path, json={"model": "unit-tee", "stream": stream, **BODIES[path], **body},
                                     headers={"Authorization": f"Bearer {MASTER_KEY}", **(headers or {})})


def serve(monkeypatch: pytest.MonkeyPatch, *rows: dict[str, Any]) -> None:
    from litellm.proxy import proxy_server
    from litellm.router import Router
    monkeypatch.setattr(proxy_server, "llm_router", Router(
        num_retries=0, enable_pre_call_checks=True, model_list=[deployment(params) for params in rows]))


@pytest.fixture
def network(monkeypatch, runtime):
    import litellm
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.proxy import proxy_server

    fake = Network()

    async def handle(transport: Any, request: httpx.Request) -> httpx.Response:
        return await fake(transport, request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", handle)
    error_text.install(proxy_server.app)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, redpill_tee.redpill_tee_logger])
    monkeypatch.setattr(att, "_load_serving_key", lambda: SERVING_KEY)
    serve(monkeypatch, near_row(use_chat_completions_api=True))
    return fake


OVERRIDES = [
    {}, {"headers": {"x-no-aliasing": "false"}}, {"extra_headers": {"X-No-Aliasing": "false"}},
    {"extra_body": {"model": "z-ai/glm-5.3"}}, {"extra_body": {"x-no-aliasing": False}},
    {"metadata": {"deployment": "openai/z-ai/glm-5.3"}}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, TEXT, RESPONSES, ANTHROPIC])
@pytest.mark.parametrize("override", OVERRIDES)
async def test_no_caller_can_change_the_model_or_the_header(network, path, stream, override):
    response = await network.ask(path, stream=stream, **override)
    assert response.status_code == 200 and "SECRET" in response.text, response.text
    ((name, request, body),) = network.sent
    assert (name, str(request.url)) == ("near", NEAR_BASE + (TEXT if path == TEXT else CHAT).removeprefix("/v1"))
    assert [value for key, value in request.headers.multi_items() if key == "x-no-aliasing"] == ["true"]
    assert body["model"] == GLM and request.headers["authorization"] == f"Bearer {KEYS['near']}"
    assert response.headers["x-kubetee-provider"] == "near"


@pytest.mark.parametrize("model", MODELS)
async def test_each_listed_model_is_asked_for_under_its_own_id(network, monkeypatch, model):
    serve(monkeypatch, near_row(model))
    assert (await network.ask()).status_code == 200
    assert network.sent[0][2]["model"] == model


@pytest.mark.parametrize("more", [{"extra_headers": {"x-no-aliasing": "false"}}, {"extra_headers": {"X-No-Aliasing": ""}},
                                  {"extra_body": {"model": "z-ai/glm-5.3"}}])
async def test_no_row_setting_can_change_the_model_or_the_header(network, monkeypatch, more):
    serve(monkeypatch, near_row(**more))
    assert (await network.ask()).status_code == 200
    _, request, body = network.sent[0]
    assert [value for key, value in request.headers.multi_items() if key == "x-no-aliasing"] == ["true"]
    assert body["model"] == GLM


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [RESPONSES, ANTHROPIC])
async def test_a_call_that_would_go_around_the_client_never_reaches_near(network, monkeypatch, path, stream):
    """Without ``use_chat_completions_api`` on the row LiteLLM sends these with an HTTP client of its own."""
    serve(monkeypatch, near_row())
    response = await network.ask(path, stream=stream)
    assert response.status_code == 400 and "This endpoint is not available for this model" in response.text
    assert network.sent == []
    serve(monkeypatch, near_row(order=1), phala_row(order=2, use_chat_completions_api=True))
    response = await network.ask(path, stream=stream)
    assert (response.status_code, network.asked) == (200, ["phala"])
    assert response.headers["x-kubetee-provider"] == "phala"


async def test_other_routes_never_reach_near(network):
    from litellm.proxy import proxy_server
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://gateway.test") as client:
        for path, body in (("/v1/embeddings", {"input": "x"}), ("/v1/images/generations", {"prompt": "x"}),
                           ("/v1/rerank", {"query": "x", "documents": ["y"]}), ("/v1/moderations", {"input": "x"}),
                           ("/v1/audio/speech", {"input": "x", "voice": "a"})):
            response = await client.post(path, json={"model": "unit-tee", **body},
                                         headers={"Authorization": f"Bearer {MASTER_KEY}"})
            assert response.status_code >= 400, path
    assert network.sent == []


# --- order fallback inside one group ----------------------------------------------------------------------------

DOWN = [(429, {"message": "slow down", "type": "rate_limit"}), (500, {"message": "engine down"}),
        (503, {"message": "no capacity"}), (402, {"message": "Insufficient credits"}),
        (400, {"message": "Model is an alias and the request set x-no-aliasing.", "type": "model_alias_rejected"})]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, RESPONSES, ANTHROPIC])
@pytest.mark.parametrize("down", DOWN, ids=[str(status) for status, _ in DOWN])
@pytest.mark.parametrize("first", ["near", "phala"])
async def test_a_failed_first_provider_is_followed_by_the_next(network, monkeypatch, path, stream, down, first):
    bridged = {"use_chat_completions_api": True}
    serve(monkeypatch, near_row(order=1 if first == "near" else 2, **bridged),
          phala_row(order=2 if first == "near" else 1, **bridged))
    network.down = {first: down}
    second = "phala" if first == "near" else "near"
    response = await network.ask(path, stream=stream, headers={"X-KubeTEE-Proof": NONCE})
    assert response.status_code == 200 and "SECRET" in response.text and network.asked == [first, second]
    assert response.headers["x-litellm-model-id"] == f"{second}-row"
    assert response.headers["x-kubetee-provider"] == second
    assert response.headers["x-kubetee-backend-attested"] == f"not available (provider: {second})"


async def test_a_stream_near_breaks_before_its_first_event_is_taken_over_by_the_next_provider(network, monkeypatch):
    serve(monkeypatch, near_row(order=1), phala_row(order=2))
    network.cut = 0
    response = await network.ask(stream=True)
    assert network.asked == ["near", "phala"] and "-ANSWER" in response.text
    assert response.headers["x-kubetee-provider"] == "phala"


# --- evidence: none is claimed ----------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, TEXT, RESPONSES, ANTHROPIC])
@pytest.mark.parametrize("mode", ["off", "on"])
async def test_an_answer_says_that_no_evidence_is_available_for_this_provider(network, monkeypatch, path, stream, mode):
    monkeypatch.setattr(kubetee_provider_evidence, "MODE", mode)
    response = await network.ask(path, stream=stream, headers={"X-KubeTEE-Proof": NONCE, "X-KubeTEE-Stream-Evidence": "1"})
    assert response.status_code == 200 and network.asked == ["near"]
    assert response.headers["x-kubetee-provider"] == "near"
    assert response.headers["x-kubetee-backend-attested"] == "not available (provider: near)"
    assert not [name for name in response.headers if name.startswith("x-kubetee-backend-evidence")]
    assert "near" not in kubetee_provider_evidence.SOURCES


# --- error text -------------------------------------------------------------------------------------------------

def test_client_error_text_hides_near_hosts():
    cleaned, _ = error_text.clean_message(
        "litellm.InternalServerError: OpenAIException - upstream https://cloud-api.near.ai/v1/chat/completions returned 502"
        " (cloud-api.near.ai:443)")
    assert "near.ai" not in cleaned and "returned 502" in cleaned
    kept, _ = error_text.clean_message("upstream notnear.ai returned 502, linear.air is near")
    assert "notnear.ai" in kept and "linear.air is near" in kept


@pytest.mark.parametrize(("status", "message"), [
    (400, f"Model '{GLM}' is an alias of 'other/model' and the request set x-no-aliasing. Use the canonical model name."),
    (402, "Insufficient credits. Add credits at https://cloud-platform.near.ai to continue."),
    (403, "This model is not allowed by your account settings."),
    (502, "upstream cloud-api.near.ai:443 closed the connection"),
])
async def test_a_client_never_reads_nears_address_or_its_words_about_our_account(network, status, message):
    network.down = {"near": (status, {"message": message, "type": "unit"})}
    response = await network.ask()
    assert response.status_code >= 400
    said = response.text.lower()
    for word in ("near.ai", "x-no-aliasing", "alias", "credits", "account settings", "other/model", "openaiexception"):
        assert word not in said, response.text


# --- decisions --------------------------------------------------------------------------------------------------

def test_a_decisions_call_to_near_is_refused():
    from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
    with pytest.raises(ValueError, match="NEAR AI serves no decisions models"):
        redpill_tee.select_decisions_config(OpenAIDecisionsConfig(), NEAR_BASE, {"model_info": {"tags": ["origin=near", "tee"]}})
