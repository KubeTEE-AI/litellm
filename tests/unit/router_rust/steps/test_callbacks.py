from collections.abc import Callable
from typing import Final

import pytest

import litellm
from litellm.router_api import ChangeSet
from tests.unit.router_rust.steps.affinity_helpers import (
    DEPLOYMENT_IDS,
    GROUP,
    OTHER_GROUP,
    SESSION_AFFINITY,
    affinity_router,
    session_is_pinned,
)


@pytest.mark.asyncio
async def test_a_runtime_affinity_map_pins_a_group_the_router_started_without():
    async with affinity_router() as router:
        assert not await session_is_pinned(router)

        router.apply(ChangeSet(settings={"model_group_affinity_config": SESSION_AFFINITY}))

        assert await session_is_pinned(router)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "new_map",
    [
        pytest.param({OTHER_GROUP: ["session_affinity"]}, id="group removed"),
        pytest.param({}, id="empty map"),
        pytest.param(None, id="null map"),
    ],
)
async def test_a_runtime_affinity_map_unpins_a_group_it_leaves_out(new_map: dict[str, list[str]] | None):
    async with affinity_router(model_group_affinity_config={**SESSION_AFFINITY, OTHER_GROUP: ["session_affinity"]}) as (
        router
    ):
        assert await session_is_pinned(router)

        router.apply(ChangeSet(settings={"model_group_affinity_config": new_map}))

        assert not await session_is_pinned(router)


@pytest.mark.asyncio
async def test_a_runtime_affinity_map_can_turn_a_group_back_on():
    async with affinity_router(model_group_affinity_config=SESSION_AFFINITY) as router:
        router.apply(ChangeSet(settings={"model_group_affinity_config": {}}))
        router.apply(ChangeSet(settings={"model_group_affinity_config": SESSION_AFFINITY}))

        assert await session_is_pinned(router)


@pytest.mark.asyncio
async def test_a_malformed_affinity_map_keeps_the_live_one_and_the_other_settings_still_apply():
    async with affinity_router(model_group_affinity_config=SESSION_AFFINITY) as router:
        router.apply(ChangeSet(settings={"model_group_affinity_config": {GROUP: "session_affinity"}, "num_retries": 3}))

        assert await session_is_pinned(router)
        assert router.num_retries == 3


@pytest.mark.asyncio
async def test_clearing_the_affinity_map_never_turns_off_global_session_affinity():
    """``session_affinity`` in ``optional_pre_call_checks`` is not runtime-toggleable: neither an empty
    check list nor an empty per-group map applied beside it removes it."""
    async with affinity_router(optional_pre_call_checks=["session_affinity"]) as router:
        router.apply(ChangeSet(settings={"optional_pre_call_checks": [], "model_group_affinity_config": {}}))

        assert await session_is_pinned(router)


def _reasoning_kept_for(router: litellm.Router) -> Callable[[], bool]:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    reasoning: Final = {
        "type": "reasoning",
        "id": "rs_minted",
        "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "A"),
        "summary": [{"type": "summary_text", "text": "thinking"}],
    }
    targets: Final = tuple(router.registry().deployment(model_id) for model_id in DEPLOYMENT_IDS)

    def kept() -> bool:
        return router.registry().decryptable_reasoning(GROUP, [reasoning], targets) == (reasoning,)

    return kept


@pytest.mark.asyncio
async def test_a_runtime_affinity_map_turns_encrypted_content_affinity_on_and_off():
    async with affinity_router() as router:
        reasoning_kept: Final = _reasoning_kept_for(router)
        assert not reasoning_kept()

        router.apply(ChangeSet(settings={"model_group_affinity_config": {GROUP: ["encrypted_content_affinity"]}}))
        assert reasoning_kept()

        router.apply(ChangeSet(settings={"model_group_affinity_config": {}}))
        assert not reasoning_kept()
