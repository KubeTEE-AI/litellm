# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Let LiteLLM's decision-model guardrail check MCP tool calls, with one question per call.

An MCP tool call leaves the gateway for an outside service (a web search, a social
network, a chain explorer). Upstream's ``decision_model`` guardrail asks a decision model
yes/no questions about a text and stops the request on a "yes", which is the check such a
call needs, but as shipped (1.115.0) it cannot do it: it refuses ``mode: pre_mcp_call``,
and with that opened it would ask once per text (the tool's description, every field
description, every string: 20 calls for one search), never see a number or a field name,
hide every tool from ``tools/list`` while the model is down, and write the text into the
log when the model's error repeats it.

This module changes these things, right after the three upstream modules execute:

* the guardrail accepts ``pre_mcp_call``;
* on the MCP path it is asked once about ``mcp_call_text``: the tool name and all the
  arguments as JSON, so numbers, nested values and field names are in it (more than once
  only when the text is longer than ``max_input_chars`` and is cut in overlapping parts);
* a guardrail with that mode must name a ``-tee`` model that is a row of this gateway: it
  reads what the check protects, so LiteLLM's other ways to resolve a name (a direct call
  to a provider, a model of the caller's team with the same name) count as a failed call;
* a guardrail with only that mode answers to the MCP handler alone: the apply-guardrail
  endpoint and a policy step on a streamed answer ignore the mode, and would send the
  model a chat text;
* a mistake in the settings of a guardrail with that mode stops the start (LiteLLM would log
  one line and start without it), and so do two that LiteLLM accepts in silence: a missing
  ``default_on: true`` and an unknown key in a check;
* a call of more than ``MAX_CALL_CHARS`` characters is refused: its parts would hold the few
  slots that every caller's check waits for;
* its log line for a failed model call names the error's type and status, not its text.

The change sits in the MCP translation handler, not in ``apply_guardrail``, on purpose. A
chat body can carry ``mcp_tool_name``: a guardrail that looked for that field could be
pointed away from the prompt by the caller. Only MCP calls reach the handler. A guardrail
with a chat mode, and every other guardrail, keep upstream's behaviour.

``tools/list`` runs the same guardrails over every tool, with empty arguments. Nothing of
the caller leaves there, nor in a call without arguments, so neither asks the model.

Not covered, because LiteLLM runs no ``pre_mcp_call`` guardrail on them: a client's answer
to a tool server's follow-up question (``input_responses``), the arguments of
``prompts/get`` and the address in ``resources/read``; nor on what a tool server gets when
its own settings (off by default) allow it: ``allow_elicitation``, ``allow_sampling``,
``forward_client_meta``. A key or team with ``disable_global_guardrails``, which only an
admin can set, is checked on the servers that list the guardrail and on no other.

Unconditional: sitecustomize installs it in every gateway process, and
kubetee-entrypoint.sh asserts it on the real modules before LiteLLM starts. Without a
guardrail in the config it does nothing.
"""

from __future__ import annotations

import contextvars
import functools
import importlib
import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final

GUARDRAIL_MODULE: Final = "litellm.proxy.guardrails.guardrail_hooks.decision_model.decision_model"
HANDLER_MODULE: Final = "litellm.proxy.mcp_server.guardrail_translation.handler"
REGISTRY_MODULE: Final = "litellm.proxy.guardrails.guardrail_registry"
# A longer call is refused: its parts would take the slots that every caller's check waits for.
MAX_CALL_CHARS: Final = 100_000
_MARKER: Final = "_kubetee_mcp_decision_guard"
_TEE_SUFFIX: Final = "-tee"
_TOOL_CALLS_ONLY: Final = ["pre_mcp_call"]
# Set while the MCP handler asks about a tool call; never read from the request, which the caller writes.
_CHECKING_TOOL_CALL: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "kubetee_checking_tool_call", default=False
)


class DecisionModelNotServed(RuntimeError):
    """The guardrail's model is not a row of this gateway."""


def mcp_call_text(tool_name: str, arguments: object) -> str:
    """Everything a tool call sends out, as the one text the decision model is asked about."""
    return f"Tool: {tool_name}\nArguments: {json.dumps(arguments, ensure_ascii=False)}"


def _require_tee_model(guardrail: Any) -> None:
    """RuntimeError, because LiteLLM logs a ValueError and starts without the guardrail."""
    if not str(guardrail.decision_model).endswith(_TEE_SUFFIX):
        raise RuntimeError(
            f"guardrail {guardrail.guardrail_name}: decision_model {guardrail.decision_model!r} is not a {_TEE_SUFFIX} "
            "model, and a pre_mcp_call check sends it the text it protects"
        )


def _refused(reason: str) -> Exception:
    from fastapi import HTTPException

    return HTTPException(status_code=400, detail={"error": reason})


def _checks_tool_calls_only(guardrail: Any) -> bool:
    mode = guardrail.event_hook
    return (list(mode) if isinstance(mode, (list, tuple)) else [mode]) == _TOOL_CALLS_ONLY


async def _check_tool_call(guardrail: Any, data: Mapping[str, Any], logging_obj: Any) -> None:
    if "mcp_arguments" not in data and "arguments" not in data:
        raise _refused("MCP tool call stopped: its arguments could not be read, so they could not be checked")
    arguments = data.get("mcp_arguments") or data.get("arguments")
    if not arguments:
        return
    _require_tee_model(guardrail)
    try:
        text = mcp_call_text(data.get("mcp_tool_name") or data.get("name") or "", arguments)
    except (TypeError, ValueError, RecursionError):
        raise _refused("MCP tool call stopped: its arguments are not plain JSON, so they could not be checked") from None
    if len(text) > MAX_CALL_CHARS:
        raise _refused(f"MCP tool call stopped: it is too long to be checked (over {MAX_CALL_CHARS} characters)")
    checking = _CHECKING_TOOL_CALL.set(True)
    try:
        await guardrail.apply_guardrail(
            inputs={"texts": [text]}, request_data=data, input_type="request", logging_obj=logging_obj
        )
    finally:
        _CHECKING_TOOL_CALL.reset(checking)


def _install_guardrail(module: Any) -> None:
    """Accept ``pre_mcp_call``, for tool calls and a TEE row only, and keep error texts out of the log."""
    guardrail = module.DecisionModelGuardrail
    if getattr(guardrail, _MARKER, False):
        return
    build, supported, on_failure, apply, call = (
        guardrail.__init__,
        guardrail.get_supported_event_hooks.__func__,
        guardrail._handle_call_failure,
        guardrail.apply_guardrail,
        guardrail._call_decisions,
    )
    hook = module.GuardrailEventHooks.pre_mcp_call

    def get_supported_event_hooks(cls: Any) -> list[Any]:
        hooks = list(supported(cls))
        return hooks if hook in hooks else [*hooks, hook]

    @functools.wraps(build)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        build(self, *args, **kwargs)
        if self.runs_on_mcp_events((hook,)):
            _require_tee_model(self)

    @functools.wraps(on_failure)
    def _handle_call_failure(self: Any, error: Exception) -> None:
        status = getattr(error, "status_code", None)
        on_failure(self, RuntimeError(f"{type(error).__name__}{f' {status}' if isinstance(status, int) else ''}"))

    @functools.wraps(apply)
    async def apply_guardrail(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _checks_tool_calls_only(self) and not _CHECKING_TOOL_CALL.get():
            raise _refused(f"guardrail {self.guardrail_name} checks MCP tool calls only")
        return await apply(self, *args, **kwargs)

    @functools.wraps(call)
    async def _call_decisions(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.runs_on_mcp_events((hook,)) and (
            module.judge_target(self._router_provider(), self.decision_model).via != "router"
        ):
            raise DecisionModelNotServed
        return await call(self, *args, **kwargs)

    guardrail.__init__ = __init__
    guardrail.apply_guardrail = apply_guardrail
    guardrail._call_decisions = _call_decisions
    guardrail.get_supported_event_hooks = classmethod(get_supported_event_hooks)
    guardrail._handle_call_failure = _handle_call_failure
    setattr(guardrail, _MARKER, True)


def _install_handler(module: Any) -> None:
    """Hand the whole call to a decision-model guardrail; every other guardrail keeps upstream's handler."""
    handler = module.MCPGuardrailTranslationHandler
    upstream = handler.process_input_messages
    if getattr(upstream, _MARKER, False):
        return

    @functools.wraps(upstream)
    async def process_input_messages(
        self: Any, data: dict[str, Any], guardrail_to_apply: Any, litellm_logging_obj: Any = None
    ) -> dict[str, Any]:
        if not getattr(type(guardrail_to_apply), _MARKER, False):
            return await upstream(self, data, guardrail_to_apply, litellm_logging_obj)
        await _check_tool_call(guardrail_to_apply, data, litellm_logging_obj)
        return data

    setattr(process_input_messages, _MARKER, True)
    handler.process_input_messages = process_input_messages


def _setting(settings: Any, name: str) -> Any:
    return settings.get(name) if isinstance(settings, Mapping) else getattr(settings, name, None)


def _is_tool_call_check(settings: Any) -> bool:
    mode = _setting(settings, "mode")
    modes = list(mode) if isinstance(mode, (list, tuple)) else [mode]
    return _setting(settings, "guardrail") == "decision_model" and "pre_mcp_call" in modes


def _unnoticed_mistake(settings: Any) -> str | None:
    """A setting LiteLLM accepts in silence although it leaves calls unchecked, or checked with another limit."""
    from litellm.types.proxy.guardrails.guardrail_hooks.decision_model import DecisionModelCheck

    if _setting(settings, "default_on") is not True:
        return "default_on must be true, or a tool server that does not list the guardrail is not checked"
    checks = _setting(settings, "checks")
    unknown = {
        str(key)
        for check in (checks if isinstance(checks, (list, tuple)) else ())
        if isinstance(check, Mapping)
        for key in check.keys() - DecisionModelCheck.model_fields.keys()
    }
    return f"unknown setting in checks: {', '.join(sorted(unknown))}" if unknown else None


def _install_registry(module: Any) -> None:
    """Stop the start on a tool-call check with a mistake in it.

    LiteLLM logs a ValueError or a TypeError in one line and starts without the guardrail, and
    then every tool call leaves unchecked. For a guardrail from the database or the admin API
    LiteLLM catches any error, keeps the previous version and reports the refusal.
    """
    registry = module.InMemoryGuardrailHandler
    build = registry.initialize_guardrail
    if getattr(build, _MARKER, False):
        return

    @functools.wraps(build)
    def initialize_guardrail(self: Any, guardrail: Any, *args: Any, **kwargs: Any) -> Any:
        settings = guardrail["litellm_params"]
        if not _is_tool_call_check(settings):
            return build(self, guardrail, *args, **kwargs)
        name = guardrail["guardrail_name"]
        mistake = _unnoticed_mistake(settings)
        if mistake:
            raise RuntimeError(f"guardrail {name}: {mistake}")
        try:
            return build(self, guardrail, *args, **kwargs)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"guardrail {name}: invalid configuration: {error}") from error

    setattr(initialize_guardrail, _MARKER, True)
    registry.initialize_guardrail = initialize_guardrail


INSTALLERS: Final[Mapping[str, Callable[[Any], None]]] = MappingProxyType(
    {
        GUARDRAIL_MODULE: _install_guardrail,
        HANDLER_MODULE: _install_handler,
        REGISTRY_MODULE: _install_registry,
    }
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    for name, install in INSTALLERS.items():
        after_import(name, install)


def assert_installed() -> None:
    """Fail unless every change is in place on the modules this process uses."""
    guardrail = importlib.import_module(GUARDRAIL_MODULE).DecisionModelGuardrail
    handler = importlib.import_module(HANDLER_MODULE).MCPGuardrailTranslationHandler
    if not getattr(guardrail, _MARKER, False) or "pre_mcp_call" not in {
        hook.value for hook in guardrail.get_supported_event_hooks()
    }:
        raise RuntimeError("the decision-model guardrail does not accept MCP tool calls")
    if not getattr(handler.process_input_messages, _MARKER, False):
        raise RuntimeError("the MCP guardrail handler does not hand whole tool calls to the decision model")
    registry = importlib.import_module(REGISTRY_MODULE).InMemoryGuardrailHandler
    if not getattr(registry.initialize_guardrail, _MARKER, False):
        raise RuntimeError("a mistake in an MCP decision-model guardrail would not stop the start")
