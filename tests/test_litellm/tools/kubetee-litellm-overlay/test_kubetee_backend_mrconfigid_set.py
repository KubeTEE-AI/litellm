# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Per-backend accepted MRCONFIGIDs (KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS).

The backend gate in ``kubetee_attestation`` accepts, for a backend named in
the map by its api_base hostname, only one of that backend's own MRCONFIGIDs;
a backend not in the map keeps the single KUBETEE_BACKEND_EXPECTED_MRCONFIGID.
A malformed map is refused at import and by the entrypoint before LiteLLM
starts. Network-free; no cluster, no Trustee, no backend.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
import uuid
from pathlib import Path
from typing import Any, Final

import pytest

_OVERLAY_DIR: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
_ENV: Final = "KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS"

# The image's default single value, and two synthetic per-model values.
OLD: Final = (
    "0484a58e5927efd31bf871c74bcc9f1768f4335bb92340176989b3c5b320f934"
    "1d772b9e3e9c4fe4d824613cc19e6e0b"
)
KIMI_NEW: Final = "5a" * 46 + "8152"
MIMO_NEW: Final = "d2" * 46 + "fae3"
KIMI: Final = "model-a.region-1.backend.example"
KIMI39: Final = "model-a2.region-1.backend.example"
MIMO: Final = "model-b.region-2.backend.example"
MAP: Final = {KIMI: [OLD, KIMI_NEW], KIMI39: [OLD, KIMI_NEW], MIMO: [OLD, MIMO_NEW]}


def _ensure_litellm() -> None:
    try:  # pragma: no cover - trivial import probe
        import litellm.integrations.custom_logger  # noqa: F401

        return
    except Exception:
        pass
    litellm_mod = types.ModuleType("litellm")
    integrations = types.ModuleType("litellm.integrations")
    custom_logger = types.ModuleType("litellm.integrations.custom_logger")

    class CustomLogger:  # noqa: D401 - stub base class
        pass

    custom_logger.CustomLogger = CustomLogger
    sys.modules["litellm"] = litellm_mod
    sys.modules["litellm.integrations"] = integrations
    sys.modules["litellm.integrations.custom_logger"] = custom_logger


def _load(name: str, alias: str | None = None):
    spec = importlib.util.spec_from_file_location(alias or name, _OVERLAY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"cannot load {name}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias or name] = module
    spec.loader.exec_module(module)
    return module


_ensure_litellm()
sys.path.insert(0, str(_OVERLAY_DIR))
os.environ.pop(_ENV, None)
mm: Final = _load("kubetee_backend_mrconfigid")
ka: Final = _load("kubetee_attestation")


def _evidence(host: str | None, mrconfigid: str | None, tee: str = "tdx") -> dict[str, Any]:
    body: dict[str, Any] = {"mr_td": "aa" * 48, "rtmr_0": "11" * 48}
    if mrconfigid is not None:
        body["mr_config_id"] = mrconfigid
    ev: dict[str, Any] = {
        "tee": tee,
        "role": "image-gen",
        "quote": "AA==",
        "claims": {"quote": {"body": body}},
        "epoch": {"id": "e", "valid_until": "2099-01-01T00:05:00Z"},
    }
    if host is not None:
        ev["api_base"] = f"https://{host}:443/v1"
    return ev


def _mrconfigid_trips(ev: dict[str, Any]) -> list[str]:
    trips, _ = ka._verify_backend_evidence(ev, registry={"records": []})
    return [t for t in trips if t.startswith("mrconfigid")]


@pytest.fixture
def mapped(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ka, "_ACCEPTED_MRCONFIGIDS", mm.parse(json.dumps(MAP)))
    return ka._ACCEPTED_MRCONFIGIDS


@pytest.fixture(autouse=True)
def _clean_breakers():
    ka._breakers.clear()
    ka._breaker_notified.clear()
    yield
    ka._breakers.clear()
    ka._breaker_notified.clear()


# --- no-op until configured -------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   ", "{}"])
def test_unset_or_empty_map_is_a_noop(raw: str | None) -> None:
    assert mm.parse(raw) == {}


def test_module_default_is_noop() -> None:
    assert ka._ACCEPTED_MRCONFIGIDS == {}
    # Same results as before the change: the single expected value decides.
    assert _mrconfigid_trips(_evidence(KIMI, OLD)) == []
    assert _mrconfigid_trips(_evidence(MIMO, MIMO_NEW)) == [
        f"mrconfigid-drift: got {MIMO_NEW[:24]} expected {OLD[:24]}"
    ]
    assert _mrconfigid_trips(_evidence(None, None)) == [
        "mrconfigid-absent: TDX evidence carries no readable MRCONFIGID"
    ]
    # An SNP backend has no MRCONFIGID and the single check never tripped on it.
    assert _mrconfigid_trips(_evidence(None, None, tee="snp")) == []


# --- old and new accepted for one backend -----------------------------------


@pytest.mark.parametrize("host,new", [(KIMI, KIMI_NEW), (KIMI39, KIMI_NEW), (MIMO, MIMO_NEW)])
def test_old_and_new_both_accepted_for_one_backend(mapped, host: str, new: str) -> None:
    assert _mrconfigid_trips(_evidence(host, OLD)) == []
    assert _mrconfigid_trips(_evidence(host, new)) == []
    _, accepted_old = ka._check_mrconfigid(_evidence(host, OLD), {"mrconfigid": OLD})
    _, accepted_new = ka._check_mrconfigid(_evidence(host, new), {"mrconfigid": new})
    assert accepted_old == {"source": "per-backend", "host": host, "value": OLD, "index": 1, "of": 2}
    assert accepted_new == {"source": "per-backend", "host": host, "value": new, "index": 2, "of": 2}


# --- a value of backend A is refused for backend B --------------------------


def test_value_accepted_for_a_is_refused_for_b(mapped) -> None:
    assert _mrconfigid_trips(_evidence(KIMI, KIMI_NEW)) == []
    assert _mrconfigid_trips(_evidence(MIMO, KIMI_NEW)) == [
        f"mrconfigid-drift: got {KIMI_NEW[:24]} not among the 2 accepted for {MIMO}"
    ]
    assert _mrconfigid_trips(_evidence(KIMI, MIMO_NEW)) == [
        f"mrconfigid-drift: got {MIMO_NEW[:24]} not among the 2 accepted for {KIMI}"
    ]


def test_unknown_value_is_drift(mapped) -> None:
    assert _mrconfigid_trips(_evidence(KIMI, "ee" * 48))[0].startswith("mrconfigid-drift:")
    # Prefix or case variants are not the value.
    assert _mrconfigid_trips(_evidence(KIMI, KIMI_NEW[:48]))[0].startswith("mrconfigid-drift:")


@pytest.mark.parametrize("tee", ["tdx", "snp"])
def test_mapped_backend_without_mrconfigid_is_refused(mapped, tee: str) -> None:
    trips = _mrconfigid_trips(_evidence(KIMI, None, tee=tee))
    assert trips and trips[0].startswith(f"mrconfigid-absent: backend {KIMI}")


def test_host_matching_is_exact(mapped) -> None:
    # A subdomain, a parent or a look-alike host is not the mapped backend: it
    # falls back to the single expected value, which refuses the new digest.
    for host in (f"x.{KIMI}", KIMI.split(".", 1)[1], KIMI.replace("model-a", "model-c")):
        assert _mrconfigid_trips(_evidence(host, KIMI_NEW)) == [
            f"mrconfigid-drift: got {KIMI_NEW[:24]} expected {OLD[:24]}"
        ]


# --- the fallback for backends not in the map -------------------------------


def test_unmapped_backend_keeps_the_single_expected_value(mapped) -> None:
    other = "glm.example.internal"
    assert _mrconfigid_trips(_evidence(other, OLD)) == []
    assert _mrconfigid_trips(_evidence(other, KIMI_NEW)) == [
        f"mrconfigid-drift: got {KIMI_NEW[:24]} expected {OLD[:24]}"
    ]
    _, accepted = ka._check_mrconfigid(_evidence(other, OLD), {"mrconfigid": OLD})
    assert accepted == {"source": "default", "host": other, "value": OLD, "index": 1, "of": 1}


# --- malformed configuration is refused at startup --------------------------

_MALFORMED: Final = [
    pytest.param("not json", id="not-json"),
    pytest.param("[]", id="not-object"),
    pytest.param(json.dumps({KIMI: []}), id="empty-list"),
    pytest.param(json.dumps({KIMI: OLD}), id="string-not-list"),
    pytest.param(json.dumps({KIMI: [OLD[:-2]]}), id="short-value"),
    pytest.param(json.dumps({KIMI: [OLD.upper()]}), id="uppercase-value"),
    pytest.param(json.dumps({KIMI: [OLD, OLD]}), id="duplicate-value"),
    pytest.param(json.dumps({KIMI: [None]}), id="null-value"),
    pytest.param(json.dumps({KIMI: ["*"]}), id="wildcard-value"),
    pytest.param(json.dumps({"*": [OLD]}), id="wildcard-host"),
    pytest.param(json.dumps({f"*.{KIMI}": [OLD]}), id="wildcard-subdomain"),
    pytest.param(json.dumps({f"https://{KIMI}": [OLD]}), id="scheme"),
    pytest.param(json.dumps({f"{KIMI}:443": [OLD]}), id="port"),
    pytest.param(json.dumps({f"{KIMI}/v1": [OLD]}), id="path"),
    pytest.param(json.dumps({KIMI.upper(): [OLD]}), id="uppercase-host"),
    pytest.param(json.dumps({"": [OLD]}), id="empty-host"),
    pytest.param('{"%s": ["%s"], "%s": ["%s"]}' % (KIMI, OLD, KIMI, KIMI_NEW), id="host-twice"),
]


@pytest.mark.parametrize("raw", _MALFORMED)
def test_malformed_map_raises(raw: str) -> None:
    with pytest.raises(ValueError, match=_ENV):
        mm.parse(raw)


@pytest.mark.parametrize("raw", _MALFORMED)
def test_malformed_map_refuses_import(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv(_ENV, raw)
    with pytest.raises(ValueError, match=_ENV):
        _load("kubetee_attestation", alias=f"kubetee_attestation_{uuid.uuid4().hex}")
    with pytest.raises(ValueError, match=_ENV):
        mm.assert_from_env()


def test_valid_map_from_environment(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv(_ENV, json.dumps(MAP))
    fresh = _load("kubetee_attestation", alias=f"kubetee_attestation_{uuid.uuid4().hex}")
    assert fresh._ACCEPTED_MRCONFIGIDS == {host: tuple(values) for host, values in MAP.items()}
    mm.assert_from_env()
    assert capsys.readouterr().out.strip() == "kubetee backend MRCONFIGID sets: 3 backends, 6 accepted values"


def _entrypoint_gate() -> str:
    text = (_OVERLAY_DIR / "kubetee-entrypoint.sh").read_text()
    match = re.search(
        r'^if \[ -n "\$\{KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS\+set\}" \]; then\n.*?\nfi\n',
        text,
        re.M | re.S,
    )
    assert match, "the entrypoint must check the MRCONFIGID map before LiteLLM starts"
    # It runs before the base entrypoint.
    assert text.index(match.group(0)) < text.index('exec /app/docker-entrypoint.sh "$@"')
    return match.group(0)


@pytest.mark.parametrize(
    "raw,ok",
    [(json.dumps(MAP), True), ("", True), (json.dumps({KIMI: []}), False), ("not json", False)],
)
def test_entrypoint_gate_refuses_a_malformed_map(raw: str, ok: bool, tmp_path: Path) -> None:
    gate = _entrypoint_gate()
    python = "/app/.venv/bin/python"
    if not os.path.exists(python):
        gate = gate.replace(python, sys.executable)
    # Only the checked module on the path: the overlay directory also holds a
    # sitecustomize.py, which the real image runs from site-packages anyway.
    (tmp_path / "kubetee_backend_mrconfigid.py").write_text(
        (_OVERLAY_DIR / "kubetee_backend_mrconfigid.py").read_text()
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(tmp_path), _ENV: raw}
    result = subprocess.run(["sh", "-eu", "-c", gate], env=env, capture_output=True, text=True, timeout=60)
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert _ENV in result.stderr


def test_entrypoint_gate_is_skipped_when_unset() -> None:
    gate = _entrypoint_gate().replace("/app/.venv/bin/python", "/nonexistent/python")
    result = subprocess.run(["sh", "-eu", "-c", gate], env={"PATH": "/usr/bin:/bin"}, capture_output=True)
    assert result.returncode == 0


# --- breaker, log and response headers --------------------------------------


def _observe(monkeypatch: pytest.MonkeyPatch, endpoint: str, ev: dict[str, Any]) -> None:
    async def no_registry(force: bool = False):
        return None

    monkeypatch.setattr(ka, "_load_registry", no_registry)
    asyncio.run(ka._observe_backend_evidence(endpoint, ev))


def test_breaker_records_and_exports_the_accepted_value(mapped, monkeypatch, caplog) -> None:
    endpoint = f"https://{KIMI}:443/kubetee/evidence"
    caplog.set_level("WARNING", logger="kubetee.attestation")
    _observe(monkeypatch, endpoint, _evidence(KIMI, KIMI_NEW))
    state = ka.breaker_state(endpoint)
    assert state["state"] == "CLOSED"
    assert state["mrconfigid_accepted"] == {
        "source": "per-backend", "host": KIMI, "value": KIMI_NEW, "index": 2, "of": 2,
    }
    assert state["accepted_mrconfigids"][KIMI] == ["0484a58e...6e0b", "5a5a5a5a...8152"]
    headers = ka.mrconfigid_headers(endpoint)
    assert headers == {
        "X-KubeTEE-Backend-Mrconfigid": KIMI_NEW,
        "X-KubeTEE-Backend-Mrconfigid-Accepted": "per-backend; 2 of 2",
    }
    for value in headers.values():
        value.encode("latin-1")
    accepted_lines = [r.getMessage() for r in caplog.records if "MRCONFIGID accepted" in r.getMessage()]
    assert accepted_lines == [
        f"backend MRCONFIGID accepted: endpoint={endpoint} host={KIMI} value={KIMI_NEW} source=per-backend (2 of 2)"
    ]
    # Logged once per value, not per fetch.
    _observe(monkeypatch, endpoint, _evidence(KIMI, KIMI_NEW))
    assert sum("MRCONFIGID accepted" in r.getMessage() for r in caplog.records) == 1


def test_breaker_opens_for_a_value_of_another_backend(mapped, monkeypatch, caplog) -> None:
    endpoint = f"https://{MIMO}/kubetee/evidence"
    caplog.set_level("WARNING", logger="kubetee.attestation")
    _observe(monkeypatch, endpoint, _evidence(MIMO, KIMI_NEW))
    state = ka.breaker_state(endpoint)
    assert state["open"] and "mrconfigid-drift" in state["last_reason"]
    assert state["mrconfigid_accepted"] is None
    assert ka.mrconfigid_headers(endpoint) == {}
    assert any("backend breaker OPEN" in r.getMessage() for r in caplog.records)
