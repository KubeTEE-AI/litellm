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

This module changes four things, right after the two upstream modules execute:

* the guardrail accepts ``pre_mcp_call``;
* on the MCP path it is asked once about ``mcp_call_text``: the tool name and all the
  arguments as JSON, so numbers, nested values and field names are in it (more than once
  only when the text is longer than ``max_input_chars`` and is cut in overlapping parts);
* a guardrail with that mode must name a ``-tee`` model: it reads what the check protects;
* its log line for a failed model call names the error's type and status, not its text.

The change sits in the MCP translation handler, not in ``apply_guardrail``, on purpose. A
chat body can carry ``mcp_tool_name``: a guardrail that looked for that field could be
pointed away from the prompt by the caller. Only MCP calls reach the handler. Chat
requests, and every other guardrail, keep upstream's behaviour.

``tools/list`` runs the same guardrails over every tool, with empty arguments. Nothing of
the caller leaves there, nor in a call without arguments, so neither asks the model.

Not covered, because LiteLLM runs no ``pre_mcp_call`` guardrail on them: a client's answer
to a tool server's follow-up question (``input_responses``), the arguments of
``prompts/get`` and the address in ``resources/read``.

Unconditional: sitecustomize installs it in every gateway process, and
kubetee-entrypoint.sh asserts it on the real modules before LiteLLM starts. Without a
guardrail in the config it does nothing.
"""

from __future__ import annotations

import functools
import importlib
import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final

GUARDRAIL_MODULE: Final = "litellm.proxy.guardrails.guardrail_hooks.decision_model.decision_model"
HANDLER_MODULE: Final = "litellm.proxy.mcp_server.guardrail_translation.handler"
_MARKER: Final = "_kubetee_mcp_decision_guard"
_TEE_SUFFIX: Final = "-tee"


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

    return HTTPException(status_code=400, detail={"error": f"MCP tool call stopped: {reason}"})


async def _check_tool_call(guardrail: Any, data: Mapping[str, Any], logging_obj: Any) -> None:
    if "mcp_arguments" not in data and "arguments" not in data:
        raise _refused("its arguments could not be read, so they could not be checked")
    arguments = data.get("mcp_arguments") or data.get("arguments")
    if not arguments:
        return
    _require_tee_model(guardrail)
    try:
        text = mcp_call_text(data.get("mcp_tool_name") or data.get("name") or "", arguments)
    except (TypeError, ValueError, RecursionError):
        raise _refused("its arguments are not plain JSON, so they could not be checked") from None
    await guardrail.apply_guardrail(
        inputs={"texts": [text]}, request_data=data, input_type="request", logging_obj=logging_obj
    )


def _install_guardrail(module: Any) -> None:
    """Accept ``pre_mcp_call``, require a TEE model for it, and keep error texts out of the log."""
    guardrail = module.DecisionModelGuardrail
    if getattr(guardrail, _MARKER, False):
        return
    build, supported, on_failure = (
        guardrail.__init__,
        guardrail.get_supported_event_hooks.__func__,
        guardrail._handle_call_failure,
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

    guardrail.__init__ = __init__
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


INSTALLERS: Final[Mapping[str, Callable[[Any], None]]] = MappingProxyType(
    {GUARDRAIL_MODULE: _install_guardrail, HANDLER_MODULE: _install_handler}
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    for name, install in INSTALLERS.items():
        after_import(name, install)


def assert_installed() -> None:
    """Fail unless both changes are in place on the modules this process uses."""
    guardrail = importlib.import_module(GUARDRAIL_MODULE).DecisionModelGuardrail
    handler = importlib.import_module(HANDLER_MODULE).MCPGuardrailTranslationHandler
    if not getattr(guardrail, _MARKER, False) or "pre_mcp_call" not in {
        hook.value for hook in guardrail.get_supported_event_hooks()
    }:
        raise RuntimeError("the decision-model guardrail does not accept MCP tool calls")
    if not getattr(handler.process_input_messages, _MARKER, False):
        raise RuntimeError("the MCP guardrail handler does not hand whole tool calls to the decision model")
