# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Refuse LiteLLM custom-code guardrails inside the confidential gateway.

Upstream's custom-code guardrail compiles PROXY_ADMIN-supplied Python with
RestrictedPython and runs it in the gateway process: POST
/guardrails/test_custom_code, and guardrails of type ``custom_code`` from the
config or the database. The proxy admin is the operator, and that process
holds the gateway's TLS key, its KBS values and the attestation agent, so one
sandbox escape would hand all of them to the operator.

Every one of those paths compiles through
``custom_code.sandbox.compile_sandboxed``. This module replaces that function
right after the sandbox module executes, before any importer binds the name,
with one that refuses every source except upstream's built-in
response-rejection guardrail (a constant shipped in this measured image).
From 1.112.9 the guardrail class passes the function a module it parsed
itself (``ast.parse`` of the guardrail's code) instead of the source text; a
parsed module is let through only when it has the structure of that same
constant parsed the same way, so every other code is still refused.
The refusal is a SyntaxError, which the endpoint and the guardrail already
report as a compilation error.

Unconditional: sitecustomize installs it in every gateway process, and
kubetee-entrypoint.sh asserts it on the real modules before LiteLLM starts.
"""

from __future__ import annotations

import ast
import importlib
import sys
from collections.abc import Callable
from types import CodeType
from typing import Any, Final

SANDBOX_MODULE: Final = "litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox"
_IMPORTERS: Final = (
    "litellm.proxy.guardrails.guardrail_endpoints",
    "litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail",
)
_BUILTIN_MODULE: Final = "litellm.proxy.guardrails.guardrail_hooks.custom_code.response_rejection_code"
_MARKER: Final = "_kubetee_code_guard"
REFUSAL: Final = (
    "custom code guardrails are disabled on this confidential gateway: "
    "operator-supplied code would run beside the gateway's keys"
)


def _is_builtin(source: object) -> bool:
    """Whether ``source`` is upstream's built-in guardrail, as text or as the module parsed from it."""
    builtin = importlib.import_module(_BUILTIN_MODULE).RESPONSE_REJECTION_GUARDRAIL_CODE
    if isinstance(source, str):
        return source == builtin
    if type(source) is ast.Module:
        return ast.dump(source) == ast.dump(ast.parse(builtin, filename="<guardrail>", mode="exec"))
    return False


def _guard(original: Callable[..., CodeType]) -> Callable[..., CodeType]:
    def compile_sandboxed(source: str | ast.Module, filename: str = "<guardrail>") -> CodeType:
        if _is_builtin(source):
            return original(source, filename)
        raise SyntaxError(REFUSAL)

    setattr(compile_sandboxed, _MARKER, True)
    return compile_sandboxed


def install(sandbox: Any) -> None:
    """Replace ``sandbox.compile_sandboxed`` and every name already bound to it."""
    current = sandbox.compile_sandboxed
    if getattr(current, _MARKER, False):
        return
    guarded = _guard(current)
    sandbox.compile_sandboxed = guarded
    for name in _IMPORTERS:
        importer = sys.modules.get(name)
        if importer is not None and getattr(importer, "compile_sandboxed", None) is current:
            importer.compile_sandboxed = guarded


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(SANDBOX_MODULE, install)


def assert_installed() -> None:
    """Fail unless every compile path in this process is the refusing one."""
    for name in (SANDBOX_MODULE, *_IMPORTERS):
        module = importlib.import_module(name)
        if not getattr(getattr(module, "compile_sandboxed", None), _MARKER, False):
            raise RuntimeError(f"custom code guardrails are not refused in {name}")
