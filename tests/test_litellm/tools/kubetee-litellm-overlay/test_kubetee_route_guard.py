# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Retired-video backend protection against the current upstream callback contracts."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

module_path = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/kubetee_route_guard.py"
spec = importlib.util.spec_from_file_location("kubetee_route_guard", module_path)
assert spec and spec.loader
route_guard = importlib.util.module_from_spec(spec)
sys.modules["kubetee_route_guard"] = route_guard
spec.loader.exec_module(route_guard)


def hook(data: dict | None = None, call_type: str = "avideo_generation") -> None:
    asyncio.run(route_guard.kubetee_route_guard_logger.async_pre_call_hook(None, None, data or {}, call_type))


@pytest.mark.parametrize("call_type", ["avideo_status", "avideo_content"])
def test_unresolvable_video_id_fails_closed_without_backend(call_type: str) -> None:
    with pytest.raises(HTTPException) as error:
        hook({"video_id": "unresolvable-test-id"}, call_type)
    assert error.value.status_code == 404


def test_video_enumeration_is_blocked():
    with pytest.raises(HTTPException) as error:
        hook(call_type="avideo_list")
    assert error.value.status_code == 404


def test_well_formed_video_id_lacks_any_backend_contact():
    from litellm.types.videos.utils import encode_video_id_with_provider

    video_id = encode_video_id_with_provider(
        video_id="test", provider="hosted_vllm",
        model_id="00000000-0000-0000-0000-000000000000",
    )
    assert route_guard._video_id_is_resolvable(video_id)
    hook({"video_id": video_id}, "avideo_status")


def test_non_video_callbacks_are_not_intercepted():
    hook({"model": "test"}, "acompletion")



# --- the Antigravity relay ---------------------------------------------------

_FRESH = """
import sys
sys.path.insert(0, sys.argv[1])
{before}
from fastapi.testclient import TestClient
from litellm.proxy.proxy_server import app
client = TestClient(app, raise_server_exceptions=False)
calls = [
    ("GET", "/antigravity/code-assist/status"),
    ("POST", "/antigravity/code-assist/v1internal:streamGenerateContent"),
    ("GET", "/antigravity/code-assist/v1internal/operations/op-1"),
]
print("statuses", [client.request(method, path, json={{}} if method == "POST" else None).status_code for method, path in calls])
import kubetee_route_guard
try:
    kubetee_route_guard.assert_installed(app)
except RuntimeError as error:
    print("refused", error)
else:
    print("asserted")
"""


def _fresh_proxy(before: str) -> str:
    import os
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", _FRESH.format(before=before), str(module_path.parent)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout


def test_the_antigravity_relay_is_never_mounted():
    """In the image's import order the lazily mounted relay answers 404 on each of its paths, and the check passes."""
    out = _fresh_proxy("import sitecustomize")
    assert "statuses [404, 404, 404]" in out, out
    assert "asserted" in out.splitlines(), out


def test_without_the_removal_the_antigravity_relay_is_served_and_the_check_refuses():
    out = _fresh_proxy("")
    assert "404" not in next(line for line in out.splitlines() if line.startswith("statuses")), out
    assert "refused kubetee_route_guard: the app serves ['/antigravity/code-assist/status'" in out, out


def test_the_check_refuses_a_base_that_moved_the_relay(monkeypatch):
    from litellm.proxy import _lazy_features

    kept = tuple(f for f in _lazy_features.LAZY_FEATURES if f.module_path != route_guard.ANTIGRAVITY_MODULE)
    monkeypatch.setattr(_lazy_features, "LAZY_FEATURES", kept)
    with pytest.raises(RuntimeError, match="no longer mounts"):
        route_guard.assert_installed(None)
