import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest

from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.management_helpers.affinity_config_rename_sync import (
    renamed_affinity_config,
    sync_affinity_config_for_renamed_model,
)

_INVALIDATE: Final = "litellm.proxy.management_helpers.affinity_config_rename_sync.invalidate_config_param"
_SESSION: Final = ["session_affinity"]
_DEPLOYMENT: Final = ["deployment_affinity"]


@pytest.mark.parametrize(
    ("config", "keep_old", "expected"),
    [
        pytest.param({"kimi": _SESSION, "glm": _SESSION}, False, {"kimi-tee": _SESSION, "glm": _SESSION}, id="move"),
        pytest.param(
            {"kimi": _SESSION, "glm": _SESSION},
            True,
            {"kimi": _SESSION, "kimi-tee": _SESSION, "glm": _SESSION},
            id="copy while a sibling keeps the old name",
        ),
        pytest.param(
            {"kimi": _SESSION, "kimi-tee": _DEPLOYMENT}, False, {"kimi-tee": _DEPLOYMENT}, id="new name entry wins"
        ),
        pytest.param({"glm": _SESSION}, False, None, id="old name not in the map"),
        pytest.param({"kimi": _SESSION, "kimi-tee": _DEPLOYMENT}, True, None, id="copy onto an existing entry"),
    ],
)
def test_renamed_affinity_config(
    config: Mapping[str, list[str]], keep_old: bool, expected: Mapping[str, list[str]] | None
):
    assert renamed_affinity_config(config, "kimi", "kimi-tee", keep_old=keep_old) == expected


class _FakeConfigTable:
    """The ``router_settings`` row and the deployment count the sync reads, answering its raw SQL."""

    def __init__(self, stored: object, sibling_deployments: int) -> None:
        self.router_settings: dict[str, object] = {"num_retries": 2, "model_group_affinity_config": stored}
        self._sibling_deployments: Final = sibling_deployments

    async def query_raw(self, sql: str, *params: str) -> Sequence[Mapping[str, object]]:
        if sql.startswith("SELECT COUNT(*)"):
            return [{"deployment_count": self._sibling_deployments}]
        if sql.startswith("SELECT"):
            return [{"config": json.dumps(self.router_settings["model_group_affinity_config"])}]
        if sql.startswith('UPDATE "LiteLLM_Config"'):
            self.router_settings = {**self.router_settings, "model_group_affinity_config": json.loads(params[0])}
            return [{"param_name": "router_settings"}]
        raise AssertionError(f"unexpected SQL: {sql}")

    @asynccontextmanager
    async def tx(self) -> AsyncIterator["_FakeConfigTable"]:
        yield self


async def _rename(table: _FakeConfigTable) -> AsyncMock:
    prisma_client: Final = SimpleNamespace(db=PrismaWrapper(original_prisma=table, iam_token_db_auth=False))
    with patch(_INVALIDATE, new=AsyncMock()) as invalidate:
        await sync_affinity_config_for_renamed_model(
            prisma_client, model_id="m-1", old_name="kimi", new_name="kimi-tee", llm_router=None
        )
    return invalidate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sibling_deployments", "expected"),
    [
        pytest.param(0, {"kimi-tee": _SESSION, "glm": _SESSION}, id="last row renamed"),
        pytest.param(1, {"kimi": _SESSION, "glm": _SESSION, "kimi-tee": _SESSION}, id="a sibling keeps the old name"),
    ],
)
async def test_rename_rewrites_the_stored_affinity_map_and_evicts_the_cached_row(
    sibling_deployments: int, expected: Mapping[str, list[str]]
):
    table: Final = _FakeConfigTable({"kimi": _SESSION, "glm": _SESSION}, sibling_deployments)

    invalidate: Final = await _rename(table)

    assert table.router_settings == {"num_retries": 2, "model_group_affinity_config": expected}
    invalidate.assert_awaited_once_with("router_settings")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        pytest.param({"glm": _SESSION}, id="group not in the map"),
        pytest.param(None, id="no map stored"),
        pytest.param({"kimi": "session_affinity"}, id="malformed map"),
    ],
)
async def test_rename_leaves_the_stored_row_alone_when_there_is_nothing_to_carry(stored: object):
    table: Final = _FakeConfigTable(stored, sibling_deployments=0)

    invalidate: Final = await _rename(table)

    assert table.router_settings == {"num_retries": 2, "model_group_affinity_config": stored}
    invalidate.assert_not_awaited()
