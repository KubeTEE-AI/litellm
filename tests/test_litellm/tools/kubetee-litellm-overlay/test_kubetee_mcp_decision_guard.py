# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A decision model checks every MCP tool call, once, on everything the call sends out.

The cases go through LiteLLM's own code: the guardrail built from a config entry, the MCP
server manager, the proxy's pre-call hooks and a real router. The decision model is a local
HTTP server that records what it is asked; the tool server is a recorder. All data is made up.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_mcp_decision_guard as mcp_guard  # noqa: E402
import kubetee_privacy as privacy  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.caching.caching import DualCache  # noqa: E402
from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler  # noqa: E402
from litellm.integrations.custom_guardrail import CustomGuardrail  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.guardrails import guardrail_registry  # noqa: E402
from litellm.proxy.guardrails.guardrail_endpoints import _run_guardrail  # noqa: E402
from litellm.proxy.guardrails.guardrail_hooks.decision_model import decision_model  # noqa: E402
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2  # noqa: E402
from litellm.proxy.mcp_server.guardrail_translation import handler  # noqa: E402
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager  # noqa: E402
from litellm.proxy.mcp_server.tool_catalog_guard import scan_tool_descriptions  # noqa: E402
from litellm.proxy.policy_engine.pipeline_executor import PipelineExecutor  # noqa: E402
from litellm.proxy.utils import ProxyLogging  # noqa: E402
from litellm.types.guardrails import ApplyGuardrailRequest, GuardrailEventHooks, LitellmParams  # noqa: E402
from litellm.types.mcp_server.mcp_server_manager import MCPServer  # noqa: E402
from litellm.types.proxy.policy_engine.pipeline_types import PipelineStep  # noqa: E402
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices  # noqa: E402
from mcp.types import Tool as MCPTool  # noqa: E402

KEV = "jaredpalmer/kev-4b-tee"
NAME = "mcp-private-data-guard"
CHECKS = ("secret", "personal", "business")
FIELDS = (
    "blue_verified count cursor end_date is_image is_quote is_video lang min_likes min_replies min_retweets query "
    "sort start_date user verified compact until"
).split()
X_SEARCH = MCPTool(
    name="x-search",
    description="Search X posts",
    input_schema={"type": "object", "properties": {f: {"type": "string", "description": f"The {f}"} for f in FIELDS}},
)
CARD = "4111 1111 1111 1111"
PRIVATE = f"refund for Marie Tremblay, card {CARD}"


class DecisionBackend:
    """A System One server. ``answer`` maps the text it is asked about to (status, body)."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.delay = 0.0
        self.answer = self.scores(lambda text: 0.02)
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                text = body["state"]
                backend.texts.append(text)
                time.sleep(backend.delay)
                status, answer = backend.answer(text, list(body["questions"]))
                raw = json.dumps(answer).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass  # the caller gave up: the timeout case

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def scores(score, leave_out: tuple[str, ...] = ()):
        def answer(text: str, names: list[str]):
            answers = {n: {"type": "noul", "noul": score(text)} for n in names if n not in leave_out}
            return 200, {"model": "kev", "answers": answers, "usage": {"input_tokens": 5, "output_tokens": 1}}

        return answer


def flags_the_card(text: str) -> float:
    return 0.97 if CARD in text or CARD.replace(" ", "") in text else 0.02


@pytest.fixture
def backend():
    server = DecisionBackend()
    yield server
    server.server.shutdown()
    server.server.server_close()


def _patched_names():
    guardrail = decision_model.DecisionModelGuardrail
    translation = handler.MCPGuardrailTranslationHandler
    return (
        (guardrail, "__init__"),
        (guardrail, "get_supported_event_hooks"),
        (guardrail, "_handle_call_failure"),
        (guardrail, "apply_guardrail"),
        (guardrail, "_call_decisions"),
        (translation, "process_input_messages"),
        (guardrail_registry.InMemoryGuardrailHandler, "initialize_guardrail"),
    )


@pytest.fixture
def upstream(monkeypatch):
    """LiteLLM as it ships: no guardrail loaded, and every patch undone afterwards."""
    before = {(owner, name): owner.__dict__[name] for owner, name in _patched_names()}
    extra = {owner: set(vars(owner)) for owner, _ in before}
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", guardrail_registry.InMemoryGuardrailHandler())
    yield
    for (owner, name), value in before.items():
        setattr(owner, name, value)
    for owner, names in extra.items():
        for name in set(vars(owner)) - names:
            delattr(owner, name)


@pytest.fixture
def installed(upstream):
    mcp_guard.install_on_import()
    mcp_guard.assert_installed()


def load_guardrail(backend, monkeypatch, *, model=KEV, mode="pre_mcp_call", action="block", timeout=5, **params):
    """The guardrail as the proxy loads it from ``guardrails:`` in its config."""
    router = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "typesafe/kev", "api_base": backend.url, "api_key": "sk-unit-test"},
                "model_info": {"mode": "decisions"},
            }
            for name in (KEV, "kev-4b")
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    checks = [{"name": n, "threshold": 0.5, "action": action, "instructions": f"Is it {n}?"} for n in CHECKS]
    init_guardrails_v2(
        [
            {
                "guardrail_name": NAME,
                "litellm_params": {
                    "guardrail": "decision_model",
                    "mode": mode,
                    "default_on": True,
                    "decision_model": model,
                    "timeout": timeout,
                    "checks": checks,
                    **params,
                },
            }
        ]
    )
    return next((c for c in litellm.callbacks if isinstance(c, decision_model.DecisionModelGuardrail)), None)


class ToolServer:
    """The outside tool server behind a real MCPServerManager; ``calls`` is what left the gateway."""

    def __init__(self, guardrails: tuple[str, ...] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.manager = MCPServerManager()
        self.server = MCPServer(
            server_id="desearch-id", name="desearch", server_name="desearch", url="https://tools.example.invalid/mcp",
            transport="http", guardrails=guardrails,
        )  # fmt: skip
        self.manager.config_mcp_servers["desearch-id"] = self.server
        self.manager.tool_name_to_mcp_server_name_mapping["x-search"] = "desearch"
        self.proxy_logging = ProxyLogging(user_api_key_cache=DualCache())

        async def send(*args, **kwargs):
            self.calls.append((kwargs.get("original_tool_name") or kwargs.get("name"), kwargs["arguments"]))
            return "sent"

        self.manager._call_regular_mcp_tool = send

    async def call(self, arguments: dict, tool: MCPTool | None = X_SEARCH):
        return await self.manager.call_tool(
            server_name="desearch", name="x-search", arguments=arguments, proxy_logging_obj=self.proxy_logging,
            listed_tool=tool,
        )  # fmt: skip


# --- loading the guardrail -------------------------------------------------------------------------------------------


def test_upstream_refuses_the_mcp_mode(upstream, backend, monkeypatch):
    """The reason the module exists; when this fails, upstream has added the hook and the module needs a new look."""
    assert load_guardrail(backend, monkeypatch) is None


def test_accepts_pre_mcp_call(installed, backend, monkeypatch):
    guardrail = load_guardrail(backend, monkeypatch)
    assert guardrail.should_run_guardrail(data={"metadata": {}}, event_type=GuardrailEventHooks.pre_mcp_call) is True
    assert guardrail.should_run_guardrail(data={"metadata": {}}, event_type=GuardrailEventHooks.pre_call) is False


def test_still_refuses_a_mode_it_cannot_run(installed, backend, monkeypatch):
    assert load_guardrail(backend, monkeypatch, mode="during_mcp_call") is None


@pytest.mark.parametrize("mode", ["pre_mcp_call", ["pre_call", "pre_mcp_call"]])
def test_model_must_be_tee(installed, backend, monkeypatch, mode):
    """Not a ValueError: LiteLLM logs those and starts without the guardrail."""
    with pytest.raises(RuntimeError, match="-tee") as refusal:
        load_guardrail(backend, monkeypatch, model="kev-4b", mode=mode)
    assert not isinstance(refusal.value, (ValueError, TypeError))
    assert litellm.callbacks == []


def test_a_chat_guardrail_may_use_any_model(installed, backend, monkeypatch):
    assert load_guardrail(backend, monkeypatch, model="kev-4b", mode="pre_call") is not None


def _checks(**change) -> list[dict]:
    return [{"name": "secret", "threshold": 0.5, "action": "block", "instructions": "Is it secret?", **change}]


@pytest.mark.parametrize(
    "mistake",
    [
        {"checks": []},
        {"checks": None},
        {"checks": _checks(threshold=30)},
        {"checks": _checks(treshold=0.3)},
        {"checks": _checks(action="blok")},
        {"checks": _checks(instructions=" ")},
        {"checks": _checks() * 2},
        {"unreachable_fallback": "fail-closed"},
        {"timeout": "5s"},
        {"default_on": False},
        {"default_on": None},
    ],
    ids=lambda mistake: json.dumps(mistake)[:60],
)
def test_a_mistake_in_the_config_stops_the_start(installed, backend, monkeypatch, mistake):
    """LiteLLM logs one line and starts without the guardrail, so every tool call would leave unchecked."""
    with pytest.raises(RuntimeError, match=NAME):
        load_guardrail(backend, monkeypatch, **mistake)


def test_a_mistake_in_a_chat_guardrail_stays_litellms_to_handle(installed, backend, monkeypatch):
    assert load_guardrail(backend, monkeypatch, mode="pre_call", checks=[]) is None


async def test_a_model_changed_in_memory_is_checked_too(installed, backend, monkeypatch):
    guardrail = load_guardrail(backend, monkeypatch)
    guardrail.decision_model = "kev-4b"
    tools = ToolServer()
    with pytest.raises(RuntimeError, match="-tee"):
        await tools.call({"query": "weather"})
    assert (backend.texts, tools.calls) == ([], [])


# --- what is checked -------------------------------------------------------------------------------------------------


async def test_one_decision_call_per_tool_call(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch)
    tools = ToolServer()
    arguments = {"query": "météo Bretagne", "sort": "Latest", "count": 20, "is_video": False}
    await tools.call(arguments)
    assert backend.texts == [
        'Tool: x-search\nArguments: {"query": "météo Bretagne", "sort": "Latest", "count": 20, "is_video": false}'
    ]
    assert tools.calls == [("x-search", arguments)]


async def test_numbers_and_field_names_are_checked(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch)
    backend.answer = backend.scores(flags_the_card)
    for arguments in ({"count": 4111111111111111}, {"filters": [{"4111111111111111": True}]}):
        tools = ToolServer()
        with pytest.raises(HTTPException):
            await tools.call(arguments)
        assert tools.calls == []
    assert all("4111111111111111" in text for text in backend.texts) and len(backend.texts) == 2


async def test_long_arguments_checked_to_the_end(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch, max_input_chars=12000)
    backend.answer = backend.scores(flags_the_card)
    tools = ToolServer()
    with pytest.raises(HTTPException) as refusal:
        await tools.call({"query": "a harmless sentence. " * 1500 + CARD})
    assert refusal.value.status_code == 400 and tools.calls == []
    assert max(map(len, backend.texts)) <= 12000 and any(CARD in text for text in backend.texts)


async def test_arguments_too_long_to_check_stop_the_call(installed, backend, monkeypatch):
    """Each part takes one of the few slots all callers share: one huge call would hold up everybody's tools."""
    load_guardrail(backend, monkeypatch, max_input_chars=12000)
    tools = ToolServer()
    with pytest.raises(HTTPException) as refusal:
        await tools.call({"query": "x" * mcp_guard.MAX_CALL_CHARS})
    assert (refusal.value.status_code, backend.texts, tools.calls) == (400, [], [])
    assert "too long" in str(refusal.value.detail)
    await tools.call({"query": "x" * (mcp_guard.MAX_CALL_CHARS - 100)})
    assert len(tools.calls) == 1


@pytest.mark.parametrize("listed", [None, (NAME,)], ids=["server added later", "server that lists the guardrail"])
async def test_every_server_is_checked(installed, backend, monkeypatch, listed):
    load_guardrail(backend, monkeypatch)
    backend.answer = backend.scores(flags_the_card)
    tools = ToolServer(guardrails=listed)
    with pytest.raises(HTTPException):
        await tools.call({"query": PRIVATE})
    assert (tools.calls, len(backend.texts)) == ([], 1)


async def test_a_call_without_arguments_asks_nothing(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch)
    tools = ToolServer()
    await tools.call({})
    assert (backend.texts, len(tools.calls)) == ([], 1)


async def test_listing_tools_asks_nothing_and_hides_nothing(installed, backend, monkeypatch):
    """LiteLLM runs the same guardrails over every tool of a tools/list, with empty arguments."""
    load_guardrail(backend, monkeypatch)
    backend.answer = lambda text, names: (500, {"error": "down"})
    tools = ToolServer()
    listed = [X_SEARCH.model_copy(update={"name": f"tool-{i}"}) for i in range(12)]
    scan = await scan_tool_descriptions(listed, tools.server, tools.proxy_logging, None, None)
    assert (len(scan.served), scan.blocked, backend.texts) == (12, (), [])


async def test_arguments_that_cannot_be_read_stop_the_call(installed, backend, monkeypatch):
    guardrail = load_guardrail(backend, monkeypatch)
    nested: list = []
    for _ in range(100_000):
        nested = [nested]
    for data in (
        {"mcp_tool_name": "x-search"},  # upstream renamed or dropped the arguments field
        {"mcp_tool_name": "x-search", "mcp_arguments": {"q": object()}},
        {"mcp_tool_name": "x-search", "mcp_arguments": {"q": nested}},
    ):
        with pytest.raises(HTTPException) as refusal:
            await handler.MCPGuardrailTranslationHandler().process_input_messages(data, guardrail)
        assert refusal.value.status_code == 400
    assert backend.texts == []


# --- what stops a call, and what it says -----------------------------------------------------------------------------


async def test_model_down_stops_the_call(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch, timeout=1)
    down = lambda text, names: (500, {"error": {"message": "engine down"}})  # noqa: E731
    busy = lambda text, names: (429, {"error": {"message": "too many requests"}})  # noqa: E731
    for answer in (down, busy):
        backend.answer = answer
        tools = ToolServer()
        with pytest.raises(HTTPException) as refusal:
            await tools.call({"query": "weather in Lyon"})
        assert (refusal.value.status_code, tools.calls) == (502, [])
    backend.answer, backend.delay = backend.scores(lambda text: 0.0), 2.5
    tools = ToolServer()
    with pytest.raises(HTTPException) as refusal:
        await tools.call({"query": "weather in Lyon"})
    assert (refusal.value.status_code, tools.calls) == (502, [])


async def test_a_missing_answer_stops_the_call(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch)
    backend.answer = backend.scores(lambda text: 0.0, leave_out=("personal",))
    tools = ToolServer()
    with pytest.raises(HTTPException) as refusal:
        await tools.call({"query": "weather in Lyon"})
    assert (refusal.value.status_code, refusal.value.detail["flagged_checks"], tools.calls) == (400, ["personal"], [])


async def _direct_call_recorder(monkeypatch) -> list[dict]:
    """What LiteLLM would send straight to a provider, past the gateway's own rows."""
    sent: list[dict] = []

    async def adecisions(**kwargs):
        sent.append(kwargs)
        raise RuntimeError("reached a provider")

    monkeypatch.setattr(litellm, "adecisions", adecisions)
    return sent


async def test_a_model_without_a_row_is_never_called_directly(installed, backend, monkeypatch):
    """LiteLLM would send the text to the provider the name points at; no row of the gateway vouches for it."""
    direct = await _direct_call_recorder(monkeypatch)
    load_guardrail(backend, monkeypatch, model="typesafe/another-tee")
    tools = ToolServer()
    with pytest.raises(HTTPException) as refusal:
        await tools.call({"query": PRIVATE})
    assert (refusal.value.status_code, direct, backend.texts, tools.calls) == (502, [], [], [])


async def test_a_teams_own_model_of_the_same_name_does_not_answer(installed, backend, monkeypatch):
    """With the gateway's row gone, LiteLLM would ask the caller's team model of that name: its owner decides."""
    direct = await _direct_call_recorder(monkeypatch)
    guardrail = load_guardrail(backend, monkeypatch)
    row = {
        "model_name": "model_name_team-1_x",
        "litellm_params": {"model": "typesafe/kev", "api_base": backend.url, "api_key": "sk-unit-test"},
        "model_info": {"mode": "decisions", "team_id": "team-1", "team_public_model_name": KEV},
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[row]))
    caller = proxy_server.UserAPIKeyAuth(team_id="team-1")
    data = {
        "mcp_tool_name": "x-search",
        "mcp_arguments": {"query": PRIVATE},
        "metadata": {"user_api_key_auth": caller},
    }
    with pytest.raises(HTTPException) as refusal:
        await handler.MCPGuardrailTranslationHandler().process_input_messages(data, guardrail)
    assert (refusal.value.status_code, direct, backend.texts) == (502, [], [])


async def test_block_message_has_no_content(installed, backend, monkeypatch, caplog):
    load_guardrail(backend, monkeypatch)
    backend.answer = backend.scores(flags_the_card)
    tools = ToolServer()
    with caplog.at_level(logging.INFO), pytest.raises(HTTPException) as refusal:
        await tools.call({"query": PRIVATE})
    assert refusal.value.status_code == 400
    assert refusal.value.detail["flagged_checks"] == list(CHECKS)
    for said in (str(refusal.value.detail), caplog.text):
        assert CARD not in said and "Tremblay" not in said


async def test_a_failing_model_cannot_write_the_arguments_into_our_log(installed, backend, monkeypatch, caplog):
    """An upstream error may repeat the text it was asked about; the guardrail logs its type and status only."""
    load_guardrail(backend, monkeypatch)
    backend.answer = lambda text, names: (422, {"error": {"message": f"invalid state: {text}"}})
    tools = ToolServer()
    with caplog.at_level(logging.INFO), pytest.raises(HTTPException) as refusal:
        await tools.call({"query": PRIVATE})
    assert refusal.value.status_code == 502
    lines = [r.getMessage() for r in caplog.records if "decision_model guardrail" in r.getMessage()]
    assert lines and "422" in lines[0]
    assert not any(CARD in line or "Tremblay" in line for line in lines)
    assert CARD not in str(refusal.value.detail)


async def test_log_mode_records_and_lets_the_call_go(installed, backend, monkeypatch):
    load_guardrail(backend, monkeypatch, action="log", unreachable_fallback="fail_open")
    for answer in (backend.scores(flags_the_card), lambda text, names: (500, {"error": "down"})):
        backend.answer = answer
        tools = ToolServer()
        await tools.call({"query": PRIVATE})
        assert len(tools.calls) == 1
    assert len(backend.texts) == 2


# --- everything else stays LiteLLM's ---------------------------------------------------------------------------------


async def _chat(backend, monkeypatch, body: dict) -> list[str]:
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", guardrail_registry.InMemoryGuardrailHandler())
    monkeypatch.setattr(litellm, "callbacks", [])
    load_guardrail(backend, monkeypatch, mode="pre_call")
    backend.texts.clear()
    data = {"model": "m", "metadata": {}, **json.loads(json.dumps(body))}
    await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
        user_api_key_dict=proxy_server.UserAPIKeyAuth(), data=data, call_type="acompletion"
    )
    return list(backend.texts)


async def test_chat_path_unchanged(upstream, backend, monkeypatch):
    call = {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "tides"}'}}
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "high at noon"},
        {"role": "user", "content": PRIVATE},
    ]
    before = await _chat(backend, monkeypatch, {"messages": messages})
    mcp_guard.install_on_import()
    assert await _chat(backend, monkeypatch, {"messages": messages}) == before
    assert any(CARD in text for text in before) and len(before) > 1


async def test_a_chat_body_cannot_pass_for_a_tool_call(installed, backend, monkeypatch):
    """The MCP fields in a chat body are the caller's own text: the prompt is still what is checked."""
    body = {
        "messages": [{"role": "user", "content": PRIVATE}],
        "mcp_tool_name": "x-search",
        "mcp_arguments": {},
        "mcp_server_guardrails": [NAME],
    }
    assert any(CARD in text for text in await _chat(backend, monkeypatch, body))


async def test_the_apply_guardrail_endpoint_cannot_send_a_text_to_the_model(installed, backend, monkeypatch):
    """The endpoint runs a guardrail on any text, whatever its mode is."""
    guardrail = load_guardrail(backend, monkeypatch)
    request = ApplyGuardrailRequest(guardrail_name=NAME, text=PRIVATE)
    with pytest.raises(HTTPException) as refusal:
        await _run_guardrail(guardrail, request, {}, "request")
    assert refusal.value.status_code == 400 and CARD not in str(refusal.value.detail)
    assert backend.texts == []


async def test_a_policy_step_cannot_send_a_streamed_answer_to_the_model(installed, backend, monkeypatch):
    """A ``post_call`` step of a policy runs its guardrail on the stream without looking at the mode."""
    load_guardrail(backend, monkeypatch)
    choice = StreamingChoices(index=0, delta=Delta(role="assistant", content=PRIVATE), finish_reason="stop")
    result = await PipelineExecutor.execute_steps(
        steps=[PipelineStep(guardrail=NAME)],
        mode="post_call",
        data={"model": "m", "stream": True, "messages": [{"role": "user", "content": PRIVATE}], "metadata": {}},
        user_api_key_dict=proxy_server.UserAPIKeyAuth(api_key="k", request_route="/v1/chat/completions"),
        call_type="acompletion",
        policy_name="p",
        streaming_chunks=[ModelResponseStream(id="1", model="m", choices=[choice])],
        endpoint_translation=OpenAIChatCompletionsHandler(),
    )
    assert (backend.texts, result.terminal_action) == ([], "block")


async def test_other_guardrails_keep_litellms_handler(installed):
    seen: list[list[str]] = []

    class Other(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            seen.append(list(inputs["texts"]))
            return {**inputs, "texts": ["masked" if t == "secret" else t for t in inputs["texts"]]}

    data = {"mcp_tool_name": "x-search", "mcp_tool_description": "Search", "mcp_arguments": {"query": "secret"}}
    result = await handler.MCPGuardrailTranslationHandler().process_input_messages(data, Other(guardrail_name="other"))
    assert seen == [["Search", "secret"]] and result["mcp_arguments"] == {"query": "masked"}


def _process(script: str) -> subprocess.CompletedProcess:
    """A fresh interpreter that has loaded nothing of the overlay yet."""
    return subprocess.run(
        [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {str(OVERLAY)!r})\n" + textwrap.dedent(script)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
        capture_output=True,
        text=True,
        timeout=300,
    )


# --- the privacy rules of the gateway --------------------------------------------------------------------------------


def _settings(**changes) -> dict:
    checks = [{"name": n, "threshold": 0.4, "action": "log", "instructions": f"Is it {n}?"} for n in CHECKS]
    settings = {
        "guardrail": "decision_model", "mode": "pre_mcp_call", "default_on": True, "decision_model": KEV,
        "unreachable_fallback": "fail_open", "timeout": 5, "max_input_chars": 12000, "checks": checks,
    }  # fmt: skip
    return {"guardrail_name": NAME, "litellm_params": {**settings, **changes}}


def _refusals(guardrail: dict) -> list[str]:
    return [v for v in privacy.config_violations({"guardrails": [guardrail]}) if "guardrails[" in v]


@pytest.mark.parametrize("mode", ["pre_mcp_call", ["pre_mcp_call"]])
def test_the_privacy_rules_allow_the_check_on_tool_calls(mode):
    assert _refusals(_settings(mode=mode)) == []
    stored = LitellmParams(**_settings(mode=mode)["litellm_params"])  # as the admin API and the database hand it over
    assert privacy.guardrail_violation({"guardrail_name": NAME, "litellm_params": stored}) is None


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"mode": "pre_call"}, "mode must be pre_mcp_call"),
        ({"mode": ["pre_call", "pre_mcp_call"]}, "mode must be pre_mcp_call"),
        ({"mode": {"tags": {"x": "pre_call"}, "default": "pre_mcp_call"}}, "mode must be pre_mcp_call"),
        ({"mode": None}, "mode must be pre_mcp_call"),
        ({"decision_model": "jaredpalmer/kev-4b"}, "decision_model must be a -tee model"),
        ({"decision_model": None}, "decision_model must be a -tee model"),
        ({"api_base": "https://elsewhere.example"}, "setting api_base is not allowed"),
        ({"a_setting_of_a_later_release": 1}, "setting a_setting_of_a_later_release is not allowed"),
    ],
)
def test_the_privacy_rules_refuse_any_other_use_of_a_decision_model(changes, reason):
    """A chat prompt never goes to a decision model, and a tool call only to one named -tee."""
    (refusal,) = _refusals(_settings(**changes))
    assert reason in refusal and "elsewhere" not in refusal


def test_the_stated_invariant_names_the_exception():
    statement = {i.id: i.statement for i in privacy.INVARIANTS}["guardrail-types"]
    assert "decision_model" in statement and "pre_mcp_call" in statement and "-tee" in statement
    assert privacy.PRIVACY_INVARIANTS_VERSION >= 8


@pytest.mark.parametrize("failure", ["flagged", "model error that repeats the text"])
def test_with_every_overlay_module_the_call_is_stopped_and_nothing_is_written(failure):
    """The image's own order: sitecustomize first, then LiteLLM, then the guardrail from the config."""
    script = f"""
        import asyncio, importlib.util, json, sys
        import sitecustomize
        import pytest
        spec = importlib.util.spec_from_file_location("guard_tests", {str(Path(__file__).resolve())!r})
        tests = importlib.util.module_from_spec(spec)
        sys.modules["guard_tests"] = tests
        spec.loader.exec_module(tests)
        backend = tests.DecisionBackend()
        if {failure == "flagged"}:
            backend.answer = backend.scores(tests.flags_the_card)
        else:
            backend.answer = lambda text, names: (422, {{"error": {{"message": f"invalid state: {{text}}"}}}})
        guardrail = tests.load_guardrail(backend, pytest.MonkeyPatch(), max_input_chars=12000)
        tools = tests.ToolServer()
        tests.privacy.mark_serving()  # as the gateway does once its app has started

        async def main():
            try:
                await tools.call({{"query": tests.PRIVATE}})
                status = None
            except tests.HTTPException as error:
                status = error.status_code
            await asyncio.sleep(1)  # the logging tasks of the model call
            return status

        status = asyncio.run(main())
        print(json.dumps({{"loaded": guardrail is not None, "status": status, "asked": len(backend.texts), "sent": tools.calls}}))
        """
    result = _process(script)
    assert result.returncode == 0, result.stderr[-3000:]
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome == {"loaded": True, "status": 400 if failure == "flagged" else 502, "asked": 1, "sent": []}
    assert CARD not in result.stdout + result.stderr and "Tremblay" not in result.stdout + result.stderr


def test_every_way_into_the_gateway_is_checked():
    """The real app with the whole overlay: the REST tool route, ``/mcp``, and a model that calls the tool itself.

    A loopback MCP server stands for the outside service; ``sent`` is what reached it.
    """
    outcome = _run(
        f"""
        import json, os, sys
        os.environ["LITELLM_MASTER_KEY"] = "sk-unit-test"
        sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
        import sitecustomize
        import pytest
        import mcp_guard_support as support
        import test_kubetee_mcp_decision_guard as tests
        from fastapi.testclient import TestClient
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager as manager

        proxy_server, patch = tests.proxy_server, pytest.MonkeyPatch()
        backend, outside, model = tests.DecisionBackend(), support.ToolServer(), support.ToolCallingModel()
        backend.answer = backend.scores(tests.flags_the_card)
        headers = {{"Authorization": "Bearer sk-unit-test", "accept": "application/json, text/event-stream"}}

        def rest(arguments):
            body = {{"server_id": "outside-id", "name": "x-search", "arguments": arguments}}
            return client.post("/mcp-rest/tools/call", headers=headers, json=body)

        def mcp(arguments):
            params = {{"name": "outside-x-search", "arguments": arguments}}
            body = {{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}}
            return client.post("/mcp", headers=headers, json=body)

        def responses(arguments):
            model.arguments = arguments
            tool = {{"type": "mcp", "server_label": "litellm", "server_url": "litellm_proxy", "require_approval": "never"}}
            return client.post("/v1/responses", headers=headers, json={{"model": "chat", "input": "go", "tools": [tool]}})

        outcome = {{}}
        with TestClient(proxy_server.app, raise_server_exceptions=False) as client:
            tests.load_guardrail(backend, patch)
            row = {{"model": "openai/m", "api_base": model.url, "api_key": "sk-unit-test"}}
            proxy_server.llm_router.add_deployment(
                tests.litellm.types.router.Deployment(model_name="chat", litellm_params=row)
            )
            manager.config_mcp_servers["outside-id"] = tests.MCPServer(
                server_id="outside-id", name="outside", server_name="outside", alias="outside",
                url=outside.url + "/mcp", transport="http", allow_all_keys=True,
            )
            for call in (rest, mcp, responses):
                for query in ("tide tables", tests.PRIVATE):
                    backend.texts.clear(), outside.calls.clear()
                    call({{"query": query}})
                    outcome[f"{{call.__name__}}: {{query}}"] = [len(backend.texts), outside.calls[:]]
        print(json.dumps(outcome))
        """
    )
    harmless = {f"{way}: tide tables": [1, [{"query": "tide tables"}]] for way in ("rest", "mcp", "responses")}
    private = {f"{way}: {PRIVATE}": [1, []] for way in ("rest", "mcp", "responses")}
    assert outcome == {**harmless, **private}


# --- installed in the gateway ----------------------------------------------------------------------------------------


def _run(script: str) -> dict:
    result = _process(script)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_upstream_shape():
    """In a fresh process: installed before LiteLLM is imported, complete, and missed when it is not there."""
    outcome = _run(
        """
        import json, kubetee_mcp_decision_guard as guard
        try:
            guard.assert_installed()
            missing = None
        except RuntimeError as error:
            missing = str(error)
        guard.install_on_import()
        guard.install_on_import()
        guard.assert_installed()
        from litellm.proxy.guardrails.guardrail_hooks.decision_model import DecisionModelGuardrail
        hooks = [h.value for h in DecisionModelGuardrail.get_supported_event_hooks()]
        print(json.dumps({"missing": missing, "hooks": hooks}))
        """
    )
    assert outcome["missing"] and "MCP" in outcome["missing"]
    assert outcome["hooks"] == ["pre_call", "during_call", "post_call", "pre_mcp_call"]


def test_a_renamed_upstream_part_stops_the_start(upstream):
    class Renamed:
        pass

    for install in mcp_guard.INSTALLERS.values():
        with pytest.raises(AttributeError):
            install(Renamed)
