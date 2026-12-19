# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Custom-code guardrails cannot run admin-supplied code inside the confidential gateway."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_code_guard as code_guard  # noqa: E402

ADMIN_CODE = "def apply_guardrail(inputs, request_data, input_type):\n    return {'action': 'allow'}\n"


def _run(script: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-S", "-c", textwrap.dedent(script)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


PRELUDE = f"""
import asyncio, json, sys
sys.path.insert(0, {str(OVERLAY)!r})
import kubetee_code_guard
"""


def test_admin_code_is_refused_on_every_compile_path():
    outcome = _run(
        PRELUDE
        + f"""
kubetee_code_guard.install_on_import()
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.guardrails import guardrail_endpoints as endpoints
from litellm.proxy.guardrails.guardrail_hooks.custom_code import sandbox
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeGuardrail
from litellm.proxy.guardrails.guardrail_hooks.custom_code.response_rejection_code import RESPONSE_REJECTION_GUARDRAIL_CODE
kubetee_code_guard.assert_installed()
admin = {ADMIN_CODE!r}
out = {{}}
for name, compile_ in (("sandbox", sandbox.compile_sandboxed), ("endpoints", endpoints.compile_sandboxed)):
    try:
        compile_(admin)
        out[name] = "compiled"
    except SyntaxError as error:
        out[name] = str(error)
try:
    CustomCodeGuardrail(custom_code=admin, guardrail_name="operator-code")
    out["guardrail"] = "compiled"
except Exception as error:
    out["guardrail"] = type(error).__name__ + ": " + str(error)
response = asyncio.run(endpoints.test_custom_code_guardrail(
    request=endpoints.TestCustomCodeGuardrailRequest(custom_code=admin, test_input={{"texts": ["hello"]}}),
    user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
))
out["endpoint"] = [response.success, response.error_type, response.error]
builtin = CustomCodeGuardrail(custom_code=RESPONSE_REJECTION_GUARDRAIL_CODE, guardrail_name="response_rejection")
out["builtin"] = callable(builtin._compiled_function)
print(json.dumps(out))
"""
    )
    for path in ("sandbox", "endpoints"):
        assert "disabled" in outcome[path], outcome
    assert outcome["guardrail"].startswith("CustomCodeCompilationError") and "disabled" in outcome["guardrail"]
    success, error_type, error = outcome["endpoint"]
    assert (success, error_type) == (False, "compilation") and "disabled" in error
    assert outcome["builtin"] is True


def test_a_parsed_module_passes_only_as_the_builtin_guardrail():
    """From 1.112.9 the guardrail class compiles a module it parsed itself, not the source text."""
    import ast

    from litellm.proxy.guardrails.guardrail_hooks.custom_code import sandbox
    from litellm.proxy.guardrails.guardrail_hooks.custom_code.response_rejection_code import (
        RESPONSE_REJECTION_GUARDRAIL_CODE,
    )

    original = sandbox.compile_sandboxed
    try:
        code_guard.install(sandbox)
        guarded = sandbox.compile_sandboxed
        assert guarded(ast.parse(RESPONSE_REJECTION_GUARDRAIL_CODE, filename="<guardrail>", mode="exec")) is not None
        assert guarded(RESPONSE_REJECTION_GUARDRAIL_CODE) is not None
        with pytest.raises(SyntaxError, match="disabled"):
            guarded(ast.parse(ADMIN_CODE, filename="<guardrail>", mode="exec"))
        changed = ast.parse(RESPONSE_REJECTION_GUARDRAIL_CODE, filename="<guardrail>", mode="exec")
        changed.body.append(ast.parse("leak = 1").body[0])
        with pytest.raises(SyntaxError, match="disabled"):
            guarded(changed)
        with pytest.raises(SyntaxError, match="disabled"):
            guarded(ast.Expression(body=ast.Constant(value=1)))
    finally:
        sandbox.compile_sandboxed = original


def test_install_after_import_rebinds_the_imported_names():
    from litellm.proxy.guardrails import guardrail_endpoints as endpoints
    from litellm.proxy.guardrails.guardrail_hooks.custom_code import custom_code_guardrail, sandbox

    originals = {module: module.compile_sandboxed for module in (sandbox, endpoints, custom_code_guardrail)}
    try:
        code_guard.install(sandbox)
        code_guard.install(sandbox)
        for module in originals:
            assert getattr(module.compile_sandboxed, "_kubetee_code_guard", False), module.__name__
            with pytest.raises(SyntaxError, match="disabled"):
                module.compile_sandboxed(ADMIN_CODE)
        code_guard.assert_installed()
    finally:
        for module, original in originals.items():
            module.compile_sandboxed = original


def test_a_missing_guard_is_detected():
    outcome = _run(
        PRELUDE
        + """
try:
    kubetee_code_guard.assert_installed()
    print(json.dumps({"detected": False}))
except RuntimeError as error:
    print(json.dumps({"detected": True, "error": str(error)}))
"""
    )
    assert outcome["detected"] is True
