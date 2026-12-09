"""A two-deployment router and a probe that tells whether it pins a session to one deployment."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final
from unittest.mock import patch

from pydantic import BaseModel, TypeAdapter

import litellm

GROUP: Final = "pair"
OTHER_GROUP: Final = "other"
SESSION_AFFINITY: Final = {GROUP: ["session_affinity"]}
_SESSION: Final = {"session_id": "session-0001"}
DEPLOYMENT_IDS: Final = ("A", "B")
_DEPLOYMENTS: Final = tuple(
    {
        "model_name": GROUP,
        "litellm_params": {"model": "openai/gpt-4o", "api_key": f"sk-{model_id}", "mock_response": "ok"},
        "model_info": {"id": model_id},
    }
    for model_id in DEPLOYMENT_IDS
)


@asynccontextmanager
async def affinity_router(**arguments: object) -> AsyncIterator[litellm.Router]:  # kwargs-ok: Router's arguments
    with patch.object(litellm, "callbacks", []):
        router: Final = litellm.Router(model_list=[dict(d) for d in _DEPLOYMENTS], num_retries=0, **arguments)
        try:
            yield router
        finally:
            router.retire()


class _ModelInfo(BaseModel):
    id: str


class _Candidate(BaseModel):
    model_info: _ModelInfo


_CANDIDATES: Final = TypeAdapter(tuple[_Candidate, ...])


async def session_is_pinned(router: litellm.Router) -> bool:
    """Serve one turn of a session, then ask the router which deployments the next turn may use: a
    pinned session keeps only one of them, an unpinned one keeps both."""
    _ = await router.acompletion(model=GROUP, messages=[{"role": "user", "content": "hi"}], metadata=dict(_SESSION))
    remaining: Final = await router.async_callback_filter_deployments(
        model=GROUP,
        healthy_deployments=[dict(d) for d in _DEPLOYMENTS],
        messages=None,
        parent_otel_span=None,
        request_kwargs={"metadata": dict(_SESSION)},
    )
    candidates: Final = tuple(candidate.model_info.id for candidate in _CANDIDATES.validate_python(remaining))
    assert candidates in (("A",), ("B",), DEPLOYMENT_IDS)
    return len(candidates) == 1
