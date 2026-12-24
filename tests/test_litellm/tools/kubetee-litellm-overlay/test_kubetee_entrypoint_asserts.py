# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""kubetee-entrypoint.sh's patch assertions, run the way the image runs them.

Each ``assert_installed`` line of the entrypoint runs verbatim in a fresh
interpreter whose only overlay setup is ``sitecustomize`` (the overlay directory
on the path, as site-packages is in the image): the same import order, every
overlay hook registered together, no test stubs. The opt-in variables change
which import hooks sitecustomize registers, so the lines run once per
combination the clusters use. A hook that hides another overlay's hook on the
same module fails here instead of in a crash-looping pod.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
ENTRYPOINT = OVERLAY / "kubetee-entrypoint.sh"

_PYTHON_C = re.compile(r"^\s*/app/\.venv/bin/python -c '([^']*)'\s*$")
_GUARD = re.compile(r'^\s*if \[ -n "\$\{([A-Z0-9_]+)\+set\}" \]; then\s*$')

# Variables that make sitecustomize register more import hooks.
_OPT_INS = ("KUBETEE_GAMMA_AUTH_FACTORY", "KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS")
_COMBINATIONS = {
    "defaults": {},
    # staging and production: btauth/1 on.
    "gamma": {"KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build"},
    "every opt-in": {
        "KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build",
        "KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS": "scanner.kubetee.svc",
    },
}

_FACTORY_MODULE = textwrap.dedent("""
    import httpx

    async def _verify(method, target, headers, body):
        raise RuntimeError("not used")

    def build():
        return {
            "verify_identity": _verify,
            "key_for_hotkey": lambda hotkey: "sk-unused",
            "receiver_hotkey": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE",
            "netuid": 90,
            "reconciler_url": "https://reconciler.gamma.svc:8443",
            "reconciler_client": lambda: httpx.AsyncClient(),
            "public_base_url": "https://llm.kubetee.ai",
        }
    """)


def _assertion_lines() -> list[tuple[str | None, str]]:
    """``(guard variable or None, python code)`` for each assert_installed line, in order."""
    lines: list[tuple[str | None, str]] = []
    guard: str | None = None
    for raw in ENTRYPOINT.read_text().splitlines():
        if match := _GUARD.match(raw):
            guard = match.group(1)
        elif raw.strip() == "fi":
            guard = None
        elif (match := _PYTHON_C.match(raw)) and "assert_installed" in match.group(1):
            lines.append((guard, match.group(1)))
    return lines


def test_the_entrypoint_assertion_lines_are_found():
    """The parser sees the lines that matter, so the tests below cannot pass vacuously."""
    codes = [code for _, code in _assertion_lines()]
    proxy = [code for code in codes if code.startswith("from litellm.proxy.proxy_server import app")]
    assert len(proxy) == 1, codes
    for call in (
        "kubetee_privacy.assert_installed()",
        "kubetee_videos.assert_installed()",
        "assert_download_gate(_app)",
        "assert_hotkey_auth(_app)",
        "redpill_tee.assert_installed()",
        "kubetee_client_tls.assert_installed(_app)",
        "kubetee_route_guard.assert_installed(_app)",
        "kubetee_attestation.assert_installed()",
    ):
        assert call in proxy[0], call
    assert any("kubetee_code_guard.assert_installed()" in code for code in codes), codes
    assert any("assert_scanner_trust()" in code for code in codes), codes


@pytest.mark.parametrize("combination", sorted(_COMBINATIONS))
def test_every_entrypoint_assertion_passes_in_a_fresh_interpreter(tmp_path, combination):
    (tmp_path / "entrypoint_test_factory.py").write_text(_FACTORY_MODULE)
    env = {name: value for name, value in os.environ.items() if name not in _OPT_INS}
    env.update(_COMBINATIONS[combination])
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(OVERLAY), os.environ.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    ran = 0
    for guard, code in _assertion_lines():
        if guard is not None and guard not in env:
            continue
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert result.returncode == 0, f"{combination}: {code}\n" + result.stdout[-3000:] + result.stderr[-3000:]
        ran += 1
    assert ran >= 2
