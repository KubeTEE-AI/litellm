"""The GLM reasoning-effort contract follows the public model name, with or without the `-tee` suffix.

The gateway is renaming every public model to `<name>-tee` and keeps the old name as a hidden
`model_group_alias` (monorepo plan docs/plans/2026-12-07_205619-litellm-model-rename-tee.md).
The hook runs before alias resolution on the name the client sent, so it must match both names.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_glm_effort as glm  # noqa: E402

GLM53_NAMES = (
    "z-ai/glm-5.3",
    "z-ai/glm-5.3-tee",
    "glm-5.3-tee",
    "GLM-5.3-TEE",
    "z-ai/glm-5.3-flash",
    "z-ai/glm-5.3-flash-tee",
    "glm-5.3-flash-tee",
    "openai/zai-org/GLM-5.3",
)
GLM52_NAMES = ("z-ai/glm-5.2", "z-ai/glm-5.2-tee")
OTHER_NAMES = ("moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro-tee", "z-ai/glm-5.3-teex", "tee", "-tee", None, 7)


def _run(data: dict) -> dict:
    asyncio.run(glm.kubetee_glm_effort_logger.async_pre_call_hook(None, None, data, "completion"))
    return data


@pytest.mark.parametrize(
    ("model", "segment"),
    [
        ("z-ai/glm-5.3", "glm-5.3"),
        ("z-ai/glm-5.3-tee", "glm-5.3"),
        ("glm-5.3-tee", "glm-5.3"),
        ("GLM-5.3-TEE", "glm-5.3"),
        ("z-ai/glm-5.3-flash-tee", "glm-5.3-flash"),
        (" z-ai/glm-5.3-Tee ", "glm-5.3"),
        ("openai/zai-org/GLM-5.3", "glm-5.3"),
        ("moonshotai/kimi-k3.1-pro-tee", "kimi-k3.1-pro"),
        ("tee", "tee"),
        ("-tee", "-tee"),
        (None, ""),
        (7, ""),
    ],
)
def test_model_segment_drops_one_trailing_tee(model, segment):
    assert glm._model_segment(model) == segment


@pytest.mark.parametrize("model", GLM53_NAMES)
def test_glm53_rejects_none_under_every_name(model):
    with pytest.raises(HTTPException) as caught:
        _run({"model": model, "reasoning_effort": "none"})
    assert caught.value.status_code == 400


@pytest.mark.parametrize("model", GLM53_NAMES)
@pytest.mark.parametrize("effort", ["medium", "minimal", "MEDIUM"])
def test_glm53_maps_other_efforts_to_max_under_every_name(model, effort):
    data = _run({"model": model, "reasoning_effort": effort, "optional_params": {"reasoning_effort": effort}})
    assert data["reasoning_effort"] == "max"
    assert data["optional_params"]["reasoning_effort"] == "max"


@pytest.mark.parametrize("model", GLM53_NAMES)
@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_glm53_passes_supported_efforts(model, effort):
    assert _run({"model": model, "reasoning_effort": effort})["reasoning_effort"] == effort


@pytest.mark.parametrize("model", GLM52_NAMES)
def test_glm52_none_disables_thinking_under_both_names(model):
    data = _run({"model": model, "reasoning_effort": "none"})
    assert "reasoning_effort" not in data
    assert data["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("model", GLM52_NAMES)
def test_glm52_low_maps_to_high_under_both_names(model):
    assert _run({"model": model, "reasoning_effort": "low"})["reasoning_effort"] == "high"


@pytest.mark.parametrize("model", OTHER_NAMES)
def test_other_models_are_untouched(model):
    data = {"model": model, "reasoning_effort": "none"}
    assert _run(dict(data)) == data


@pytest.mark.parametrize("model", GLM53_NAMES)
def test_no_effort_is_left_alone(model):
    assert _run({"model": model}) == {"model": model}
