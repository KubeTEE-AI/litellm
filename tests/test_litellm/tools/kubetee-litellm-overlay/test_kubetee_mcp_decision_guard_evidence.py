# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The check of a tool call (kubetee_mcp_decision_guard) beside the evidence of the answer that makes the call.

The overlay loads as the image loads it, with KUBETEE_CHUTES_E2EE=enforce and KUBETEE_PROVIDER_EVIDENCE=on. A client
asks the real proxy app; the gateway runs the model's tool calls itself, against a loopback MCP server. The model and the
model of the check are two chutes of a stand-in for Chutes, each with instances, keys and signed evidence of its own, and
a stand-in for Phala is the check's second row. All data is made up.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parent))

# As the pod spec gives them: before the overlay loads.
os.environ["KUBETEE_CHUTES_E2EE"] = "enforce"
os.environ["KUBETEE_PROVIDER_EVIDENCE"] = "on"

from content_filter_support import load_overlay  # noqa: E402

load_overlay()

import aci_support  # noqa: E402
import chutes_e2ee_support as support  # noqa: E402
import kubetee_attestation as att  # noqa: E402
import kubetee_chutes_e2ee as e2ee  # noqa: E402
import redpill_tee  # noqa: E402
from mcp_guard_support import ToolServer  # noqa: E402

import litellm  # noqa: E402
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.guardrails import guardrail_registry  # noqa: E402
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2  # noqa: E402
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager  # noqa: E402
from litellm.router import Router  # noqa: E402
from litellm.types.mcp_server.mcp_server_manager import MCPServer  # noqa: E402

MASTER_KEY = "sk-unit-test-master"
CHAT, ANTHROPIC = "/v1/chat/completions", "/v1/messages"
ASKED = [{"role": "user", "content": "go"}]
BODIES = {CHAT: {"messages": ASKED}, ANTHROPIC: {"messages": ASKED, "max_tokens": 64}}
TOOLS = [{"type": "mcp", "server_label": "litellm", "server_url": "litellm_proxy", "require_approval": "never"}]
CHECKS = ("secret", "personal", "business")
JUDGE_MODEL, JUDGE_CHUTE = "unit/Judge-TEE", "99999999-2222-5333-8444-555555555555"
HARMLESS, PRIVATE = "tide tables", "refund for Marie Tremblay, insured under 187 0575 116 005 42"
NOT_LISTED = {"registers": ("00" * 48, *support.REGISTERS[1:])}
EVIDENCE = "x-kubetee-backend-evidence"
ROUTES = [(path, stream) for path in (CHAT, ANTHROPIC) for stream in (False, True)]


class Chute(support.FakeChutes):
    """A chute that answers each request with ``says(payload)``: the message of a chat completion."""

    def __init__(self, says: Callable[[dict[str, Any]], dict[str, Any]], **chute: Any) -> None:
        self.says = says
        super().__init__(1, **chute)

    def _message(self) -> dict[str, Any]:
        return {"role": "assistant", "content": None, **self.says(self.opened[-1])}

    @property
    def answer(self) -> dict[str, Any]:
        message = self._message()
        return {**support.ANSWER, "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}]}

    @property
    def events(self) -> list[str]:
        message = self._message()
        calls = [{**each, "index": at} for at, each in enumerate(message.get("tool_calls", ()))]
        delta = {**message, "tool_calls": calls} if calls else message
        return [support.chunk(delta, support.usage(1)), support.chunk({}, support.usage(2), "tool_calls" if calls else "stop"),
                "data: [DONE]", "\n\n"]

    @answer.setter
    def answer(self, _: Any) -> None: ...

    @events.setter
    def events(self, _: Any) -> None: ...


def scores(payload: dict[str, Any]) -> dict[str, Any]:
    score = 97 if "Tremblay" in payload["messages"][-1]["content"] else 1
    return {"content": json.dumps(dict.fromkeys(CHECKS, score))}


class Phala(aci_support.FakeAci):
    """The second row of the check. ``asked``: the model of each request."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def _answer(self, path: str, asked: dict[str, Any]) -> tuple[str, list[bytes]]:
        self.asked.append(asked["model"])
        kind, (body,) = super()._answer(path, asked)
        document = json.loads(body)
        document["choices"][0]["message"] = {"role": "assistant", **scores(asked)}
        return kind, [json.dumps(document).encode()]


def chutes_row(name: str, model: str, **params: Any) -> dict[str, Any]:
    return {"model_name": name, "litellm_params": {
        "model": f"openai/{model}", "api_base": "https://llm.chutes.ai/v1", "api_key": "os.environ/CHUTES_API_KEY", "num_retries": 0,
        "use_chat_completions_api": True, **params},
        "model_info": {"id": f"row-{name}-{params.get('order', 0)}", "mode": "chat", "tags": ["origin=chutes", "tee"],
                       "allow_fail_open": False, "upstream_tracking": "receipt-forwarded-unverified"}}


PHALA_ROW = {"model_name": "judge-tee", "litellm_params": {
    "model": f"openai/{JUDGE_MODEL}", "api_base": "https://inference.phala.com/v1", "num_retries": 0, "order": 2,
    "api_key": "os.environ/PHALA_AI_API_KEY"},
    "model_info": {"id": "row-judge-tee-phala", "mode": "chat", "tags": ["origin=phala", "tee"], "allow_fail_open": False,
                   "upstream_tracking": "receipt-forwarded-unverified"}}


class Gateway:
    """The real proxy app. ``query`` is what the model calls its tool with."""

    def __init__(self) -> None:
        self.query = HARMLESS
        self.model, self.judge = Chute(self._calls_once), Chute(scores, model=JUDGE_MODEL, chute_id=JUDGE_CHUTE, name="judge")
        self.phala, self.tools = Phala(), ToolServer()

    def _calls_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload["messages"][-1]["role"] == "tool":
            return {"content": "SECRET-ANSWER"}
        (name,) = [tool["function"]["name"] for tool in payload["tools"]]
        return {"tool_calls": [{"id": "call_1", "type": "function",
                                "function": {"name": name, "arguments": json.dumps({"query": self.query})}}]}

    async def network(self, request: httpx.Request) -> httpx.Response | None:
        """The answer of a provider; None for the loopback servers."""
        host, path = request.url.host, request.url.path
        if host == "127.0.0.1":
            return None
        if host in (aci_support.PHALA, aci_support.REDPILL):
            response = await self.phala(request)
            response.request = request
            return response
        if path in ("/v1/models", "/chutes/image_digests"):  # the lists name both chutes
            both = (self.model, self.judge)
            listed = support.FakeChutes(0)
            listed.models = {name: chute for each in both for name, chute in each.models.items()}
            listed.published_digests = {name: digests for each in both for name, digests in each.published_digests.items()}
            return await listed(request)
        judges = JUDGE_CHUTE in (request.headers.get("x-chute-id"), *path.split("/"))
        return await (self.judge if judges else self.model)(request)

    async def ask(self, path: str, query: str, *, stream: bool) -> httpx.Response:
        self.query = query
        for each in (self.tools.calls, self.model.opened, self.model.invoked, self.judge.opened, self.judge.invoked,
                     self.phala.asked):
            each.clear()
        return await self.post(path, {"model": "chat-tee", "stream": stream, "tools": TOOLS, **BODIES[path]})

    async def post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://gateway.test",
                                     timeout=60) as client:
            return await client.post(path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}", "X-KubeTEE-Proof": "1"})

    @property
    def told(self) -> str:
        """What the model reads as the result of its tool call."""
        return json.dumps(self.model.opened[-1]["messages"][-1])


def load_check(**settings: Any) -> None:
    init_guardrails_v2([{"guardrail_name": "check", "litellm_params": {
        "guardrail": "decision_model", "mode": "pre_mcp_call", "default_on": True, "decision_model": "judge-tee", "timeout": 20,
        "checks": [{"name": name, "threshold": 0.5, "action": "block", "instructions": f"Is it {name}?"} for name in CHECKS],
        **settings}}])


@pytest.fixture
def gateway(monkeypatch):
    aci_support.without_hardware(monkeypatch)
    aci_support.forget()
    made = Gateway()
    for transport in (httpx.AsyncHTTPTransport, LiteLLMAiohttpTransport):
        real = transport.handle_async_request

        async def network(self: Any, request: httpx.Request, _real: Any = real) -> httpx.Response:
            answer = await made.network(request)
            return await _real(self, request) if answer is None else answer
        monkeypatch.setattr(transport, "handle_async_request", network)
    monkeypatch.setenv("CHUTES_API_KEY", support.API_KEY)
    monkeypatch.setenv("PHALA_AI_API_KEY", aci_support.KEYS[aci_support.PHALA])
    support.without_quote_module(monkeypatch)
    monkeypatch.setattr(support.evidence, "ADMISSIONS", support.evidence.Admissions(verify_quote=support.shell_quote_verifier))
    monkeypatch.setattr(e2ee, "CHUTE_IDS", e2ee.ChuteIds())
    monkeypatch.setattr(e2ee, "DISCOVERY", e2ee.Discovery())
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    key = ec.generate_private_key(ec.SECP256R1())
    monkeypatch.setattr(att, "_load_serving_key", lambda: key)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, redpill_tee.redpill_tee_logger])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", guardrail_registry.InMemoryGuardrailHandler())
    monkeypatch.setattr(proxy_server, "llm_router", Router(num_retries=0, model_list=[
        chutes_row("chat-tee", support.MODEL), chutes_row("judge-tee", JUDGE_MODEL, order=1), PHALA_ROW]))
    server = MCPServer(server_id="outside-id", name="outside", server_name="outside", alias="outside",
                       url=f"{made.tools.url}/mcp", transport="http", allow_all_keys=True)
    monkeypatch.setitem(global_mcp_server_manager.config_mcp_servers, "outside-id", server)
    yield made
    made.tools.server.shutdown()
    made.tools.server.server_close()


def envelope(response: httpx.Response) -> dict[str, Any]:
    text = response.headers[EVIDENCE]
    return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))


def listed(response: httpx.Response) -> list[tuple[str, bool]]:
    """The machines the evidence of the answer names, and whether each had passed its check."""
    evidence = envelope(response)
    assert evidence["state"] == "enforce"
    return [(item["instance_id"], item["admitted"]) for item in evidence["exchanges"]]


def stated(response: httpx.Response) -> dict[str, str]:
    """The headers of an answer without what is new in each request (its length: the body has the tool's result)."""
    changing = ("x-litellm-call-id", "content-length", "x-litellm-response-duration", "x-litellm-overhead", "x-litellm-timing", "date",
                "x-litellm-callback-duration", "x-kubetee-proof-issued-at", "x-kubetee-proof-statement",
                "x-kubetee-proof-signature", f"llm_provider-{e2ee.STATE_HEADER}")
    return {name: value for name, value in response.headers.items() if not name.startswith(changing)}


@pytest.mark.parametrize(("path", "stream"), ROUTES)
async def test_a_tool_call_inside_an_answer_is_checked_and_the_answer_stays_as_it_is(gateway, path, stream):
    unchecked = await gateway.ask(path, HARMLESS, stream=stream)
    assert gateway.tools.calls == [{"query": HARMLESS}] and gateway.judge.invoked == []
    load_check()
    for query, sent in ((HARMLESS, [{"query": HARMLESS}]), (PRIVATE, [])):
        response = await gateway.ask(path, query, stream=stream)
        assert response.status_code == 200 and "SECRET-ANSWER" in response.text, response.text
        assert gateway.tools.calls == sent, gateway.told
        assert gateway.model.invoked == ["instance-0"] * 2 and gateway.judge.invoked == ["judge-0"]
        # The evidence, the provider, the model and every other header are those of the answer without a check.
        assert listed(response) == [("instance-0", True)]
        assert stated(response) == stated(unchecked)
    assert f"nothing was sent. The arguments failed these checks: {', '.join(CHECKS)}." in gateway.told


@pytest.mark.parametrize(("path", "stream"), ROUTES)
async def test_without_evidence_of_the_checks_own_provider_the_call_stops(gateway, path, stream):
    """No machine of the check's model passes: nothing is encrypted to one, and nothing leaves."""
    load_check()
    gateway.judge.evidence_rows = {"judge-0": NOT_LISTED}
    gateway.phala.fail[aci_support.PHALA] = [500] * 9
    response = await gateway.ask(path, HARMLESS, stream=stream)
    assert response.status_code == 200 and "SECRET-ANSWER" in response.text
    assert gateway.judge.invoked == gateway.judge.opened == [] and gateway.tools.calls == []
    assert "nothing was sent. The check before it gave no answer." in gateway.told
    assert listed(response) == [("instance-0", True)]


@pytest.mark.parametrize(("path", "stream"), ROUTES)
@pytest.mark.parametrize(("query", "sent"), [(HARMLESS, [{"query": HARMLESS}]), (PRIVATE, [])])
async def test_the_checks_next_row_at_another_provider_answers_too(gateway, path, stream, query, sent):
    """Where the headers of a stream name machines, the answer stays on them; its check can go to the next provider."""
    load_check()
    gateway.judge.evidence_rows = {"judge-0": NOT_LISTED}
    response = await gateway.ask(path, query, stream=stream)
    assert gateway.judge.invoked == [] and gateway.phala.asked == [JUDGE_MODEL]
    assert gateway.tools.calls == sent and listed(response) == [("instance-0", True)]


@pytest.mark.parametrize("second_row", [False, True])
@pytest.mark.parametrize(("query", "sent"), [(HARMLESS, [{"query": HARMLESS}]), (PRIVATE, [])])
async def test_machines_named_in_a_streams_headers_do_not_hold_the_check(gateway, second_row, query, sent):
    """A tool call made inside a call whose headers have gone out: its check is free to ask its own model, and what the
    call itself still sends stays on the machines it named."""
    load_check()
    if second_row:
        gateway.judge.evidence_rows = {"judge-0": NOT_LISTED}

    class Request: ...
    request = Request()
    e2ee.note_call({"litellm_call_id": "the-answer", "litellm_logging_obj": request})
    assert e2ee.hold_stream("the-answer")
    response = await gateway.post("/mcp-rest/tools/call", {"server_id": "outside-id", "name": "x-search",
                                                           "arguments": {"query": query}})
    assert gateway.tools.calls == sent, response.text
    assert sent or "The arguments failed these checks" in response.text
    assert (gateway.judge.invoked, gateway.phala.asked) == (([], [JUDGE_MODEL]) if second_row else (["judge-0"], []))
    assert e2ee.pinned() == set() and e2ee.leaves_named_instances({"api_base": "https://inference.phala.com/v1"})
    assert not e2ee._calls["the-answer"].exchanges
