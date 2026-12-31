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
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
ENTRYPOINT = OVERLAY / "kubetee-entrypoint.sh"

_PYTHON_C = re.compile(r"^\s*/app/\.venv/bin/python -c '([^']*)'\s*$")
_GUARD = re.compile(r'^\s*if \[ -n "\$\{([A-Z0-9_]+)\+set\}" \]; then\s*$')

# Variables that make sitecustomize register more import hooks.
_OPT_INS = ("KUBETEE_GAMMA_AUTH_FACTORY", "KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS", "KUBETEE_CLIENT_E2EE",
            "KUBETEE_CHUTES_E2EE")
_CLIENT_E2EE_KEY_STEP = "/app/.venv/bin/python -m kubetee_client_e2ee"
_COMBINATIONS = {
    "defaults": {},
    # staging and production: btauth/1 on.
    "gamma": {"KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build"},
    "every opt-in": {
        "KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build",
        "KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS": "scanner.kubetee.svc",
        "KUBETEE_CLIENT_E2EE": "on",
    },
    # Client-to-gateway encryption beside btauth/1, whose middleware it must sit inside.
    "gamma and client e2ee": {
        "KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build",
        "KUBETEE_CLIENT_E2EE": "on",
    },
    "client e2ee alone": {"KUBETEE_CLIENT_E2EE": "on"},
    # Set to off: the entrypoint step and the import hook run, and install nothing.
    "client e2ee set to off": {"KUBETEE_CLIENT_E2EE": "off"},
    # The proxy app checks the Chutes instances ahead of requests.
    "chutes e2ee": {"KUBETEE_CHUTES_E2EE": "enforce"},
    "chutes e2ee set to off": {"KUBETEE_CHUTES_E2EE": "off"},
    # The clients of NEAR AI's rows with the checks in front, and its evidence for clients.
    "near evidence": {"KUBETEE_NEAR_EVIDENCE": "enforce", "KUBETEE_PROVIDER_EVIDENCE": "on"},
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
        "kubetee_mcp_started_calls.assert_installed()",
        "kubetee_mcp_caller_key.assert_installed()",
        "assert_download_gate(_app)",
        "assert_hotkey_auth(_app)",
        "redpill_tee.assert_installed()",
        "kubetee_chutes_e2ee.assert_checks_ahead(_app)",
        "kubetee_near_evidence.assert_checks_ahead(_app)",
        "kubetee_client_tls.assert_installed(_app)",
        "kubetee_token_count.assert_installed()",
        "kubetee_route_guard.assert_installed(_app)",
        "kubetee_attestation.assert_installed()",
        "kubetee_client_e2ee.assert_installed(_app)",
        "kubetee_request_size.assert_installed(_app)",
        "kubetee_request_entries.assert_installed(_app)",
        "kubetee_redaction.assert_installed()",
    ):
        assert call in proxy[0], call
    assert any("kubetee_code_guard.assert_installed()" in code for code in codes), codes
    assert any("kubetee_mcp_decision_guard.assert_installed()" in code for code in codes), codes
    assert any("assert_scanner_trust()" in code for code in codes), codes


def test_the_entrypoint_makes_the_client_e2ee_key_before_the_proxy_is_imported():
    """The key step is guarded by the setting and comes before the first line that imports the proxy."""
    lines = ENTRYPOINT.read_text().splitlines()
    step = next(index for index, raw in enumerate(lines) if raw.strip() == _CLIENT_E2EE_KEY_STEP)
    assert _GUARD.match(lines[step - 1]).group(1) == "KUBETEE_CLIENT_E2EE"
    assert lines[step + 1].strip() == "fi"
    first_proxy_import = next(index for index, raw in enumerate(lines) if "litellm.proxy.proxy_server" in raw and not raw.lstrip().startswith("#"))
    assert step < first_proxy_import


@pytest.fixture
def memory_dir():
    """A directory on a memory file system: /dev/shm in the container these tests run in."""
    assert Path("/dev/shm").is_dir(), "run with .github/scripts/kubetee-overlay-tests.sh: /dev/shm is the memory file system used here"
    path = Path(tempfile.mkdtemp(prefix="kubetee-entrypoint-", dir="/dev/shm"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _key_step(env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "kubetee_client_e2ee"], cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False
    )


def _client_e2ee_env(tmp_path: Path, value: str, key_file: Path) -> dict[str, str]:
    env = {name: item for name, item in os.environ.items() if name not in _OPT_INS}
    env.update(
        KUBETEE_CLIENT_E2EE=value,
        KUBETEE_CLIENT_E2EE_KEY_FILE=str(key_file),
        PYTHONPATH=os.pathsep.join([str(tmp_path), str(OVERLAY), os.environ.get("PYTHONPATH", "")]),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def _client_e2ee_assertion() -> str:
    return next(code for _, code in _assertion_lines() if "kubetee_client_e2ee.assert_installed(_app)" in code)


@pytest.mark.parametrize("value", ["", "1", "true", "ON", "enforce", "on "])
def test_a_value_of_the_setting_that_is_not_on_or_off_stops_the_start(tmp_path, memory_dir, value):
    """Both entrypoint lines that read the setting stop: the key step, and the assertion that imports the proxy."""
    key_file = memory_dir / "client-e2ee.key"
    env = _client_e2ee_env(tmp_path, value, key_file)
    made = _key_step(env, tmp_path)
    assert made.returncode != 0 and "KUBETEE_CLIENT_E2EE must be on or off" in made.stderr, made.stderr[-2000:]
    assert not key_file.exists() and "kubetee: client E2EE" not in made.stdout
    checked = subprocess.run(
        [sys.executable, "-c", _client_e2ee_assertion()], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900, check=False
    )
    assert checked.returncode != 0 and "KUBETEE_CLIENT_E2EE must be on or off" in checked.stderr, checked.stderr[-2000:]
    assert "kubetee: client E2EE" not in checked.stdout


def test_a_key_file_on_a_disk_stops_the_start(tmp_path, memory_dir):
    """``tmp_path`` is on the container's disk. No key is made there, and a key that is there is not used."""
    on_disk = tmp_path / "client-e2ee.key"
    env = _client_e2ee_env(tmp_path, "on", on_disk)
    made = _key_step(env, tmp_path)
    assert made.returncode != 0 and "must be on a memory file system (tmpfs)" in made.stderr, made.stderr[-2000:]
    assert not on_disk.exists()
    # A key made where it may be, then moved to the disk: the assertion line refuses to read it.
    in_memory = memory_dir / "client-e2ee.key"
    assert _key_step({**env, "KUBETEE_CLIENT_E2EE_KEY_FILE": str(in_memory)}, tmp_path).returncode == 0
    shutil.copy2(in_memory, on_disk)
    checked = subprocess.run(
        [sys.executable, "-c", _client_e2ee_assertion()], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900, check=False
    )
    assert checked.returncode != 0 and "must be on a memory file system (tmpfs)" in checked.stderr, checked.stderr[-2000:]
    assert "kubetee: client E2EE on" not in checked.stdout


@pytest.mark.parametrize("combination", sorted(_COMBINATIONS))
def test_every_entrypoint_assertion_passes_in_a_fresh_interpreter(tmp_path, memory_dir, combination):
    (tmp_path / "entrypoint_test_factory.py").write_text(_FACTORY_MODULE)
    env = {name: value for name, value in os.environ.items() if name not in _OPT_INS}
    env.update(_COMBINATIONS[combination])
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(OVERLAY), os.environ.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if "KUBETEE_CLIENT_E2EE" in env:
        # The entrypoint's own step: this container's key, made before the proxy is imported, on a
        # memory file system as in the pod (the real check reads this container's real mount table).
        key_file = memory_dir / "client-e2ee.key"
        env["KUBETEE_CLIENT_E2EE_KEY_FILE"] = str(key_file)
        made = _key_step(env, tmp_path)
        assert made.returncode == 0, made.stdout[-3000:] + made.stderr[-3000:]
        assert key_file.exists() is (env["KUBETEE_CLIENT_E2EE"] == "on")

    ran = 0
    client_e2ee = []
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
        client_e2ee += [line for line in result.stdout.splitlines() if line.startswith("kubetee: client E2EE")]
        ran += 1
    assert ran >= 2
    if env.get("KUBETEE_CLIENT_E2EE") == "on":
        assert len(client_e2ee) == 1 and re.fullmatch(r"kubetee: client E2EE on, key [0-9a-f]{64}", client_e2ee[0]), client_e2ee
    else:
        assert client_e2ee == ["kubetee: client E2EE off"]
