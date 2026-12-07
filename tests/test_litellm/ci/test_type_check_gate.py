"""Regression tests for the basedpyright gate's canonical child environment.

Runnable with only the standard library on the workflow runner:

    python3 tests/test_litellm/ci/test_type_check_gate.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Final, Protocol, cast
from unittest import mock

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_SCRIPTS: Final = _REPO_ROOT / "litellm" / "scripts"


def _load_checkout_script(name: str, alias: str) -> ModuleType:
    """Load a checkout script without modifying the process import paths."""
    path: Final = _SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


# Register the sibling dependency before the gate imports it by module name.
_load_checkout_script("lint_base_counts", "lint_base_counts")
_module: Final = _load_checkout_script("type_check_gate", "ci_type_check_gate")


class _SubprocessApi(Protocol):
    """The actual subprocess invocation issued by the gate under test."""

    def run(
        self,
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        env: Mapping[str, str],
    ) -> subprocess.CompletedProcess[str]: ...


class _GateApi(Protocol):
    """Typed subset of the dynamically loaded gate used by these tests."""

    subprocess: _SubprocessApi
    NODE_HEAP_OPTION: str
    __file__: str | None

    def run_basedpyright(self, cwd: Path, env_dir: Path) -> str: ...

    def environment_fingerprints(self) -> tuple[str, ...]: ...


gate: Final[_GateApi] = cast(_GateApi, _module)


class TypeCheckGateEnvironmentTests(unittest.TestCase):
    def test_child_environment_is_sanitized_without_mutating_the_caller(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            child_env = kwargs.get("env")
            assert isinstance(child_env, dict)
            captured.append(cast(dict[str, str], child_env))
            return subprocess.CompletedProcess(
                command,
                0,
                stdout='{"generalDiagnostics": []}',
                stderr="",
            )

        injected = {
            "PYTHONPATH": "injected-search-path",
            "PYTHONHOME": "injected-python-home",
            "PYTHONSAFEPATH": "1",
            "NODE_OPTIONS": "",
            "UNRELATED_TEST_VALUE": "preserved",
        }
        with (
            mock.patch.dict(os.environ, injected),
            mock.patch.object(
                gate.subprocess,
                "run",
                side_effect=fake_run,
            ),
        ):
            result = gate.run_basedpyright(
                cwd=_REPO_ROOT,
                env_dir=_REPO_ROOT / "nonexistent-test-env",
            )
            # The child gets its own environment, not a mutation of os.environ.
            self.assertEqual(os.environ["PYTHONPATH"], "injected-search-path")

        self.assertEqual(json.loads(result), {"generalDiagnostics": []})
        self.assertEqual(len(captured), 1)
        child_env = captured[0]
        self.assertTrue(all(not name.startswith("PYTHON") for name in child_env))
        self.assertEqual(child_env["UNRELATED_TEST_VALUE"], "preserved")
        self.assertEqual(child_env["NODE_OPTIONS"], gate.NODE_HEAP_OPTION)

    def test_gate_implementation_participates_in_the_cache_fingerprint(self) -> None:
        if gate.__file__ is None:
            self.fail("the gate module must have a concrete source file")
        gate_hash = hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
        self.assertIn(f"gate:{gate_hash}", gate.environment_fingerprints())


if __name__ == "__main__":
    unittest.main()
