"""A ``model_group_affinity_config`` stored through the admin API reaches a running gateway."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, TypeAdapter

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_affinity_config as affinity  # noqa: E402

# What sitecustomize does at interpreter start, before LiteLLM is imported.
affinity.install_on_import()

import litellm  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.management_endpoints import model_management_endpoints as endpoints  # noqa: E402
from litellm.router_api import ChangeSet  # noqa: E402
from litellm.router_rust.core import RustCore  # noqa: E402

GROUP: Final = "pair"
OTHER_GROUP: Final = "other"
SESSION_AFFINITY: Final = {GROUP: ["session_affinity"]}
DEPLOYMENT_IDS: Final = ("A", "B")
_SESSION: Final = {"session_id": "session-0001"}
_DEPLOYMENTS: Final = tuple(
    {
        "model_name": GROUP,
        "litellm_params": {"model": "openai/gpt-4o", "api_key": f"sk-{model_id}", "mock_response": "ok"},
        "model_info": {"id": model_id},
    }
    for model_id in DEPLOYMENT_IDS
)


def test_the_overlay_is_installed_on_every_patched_object():
    affinity.assert_installed()
    assert "optional_pre_call_checks" in proxy_server.RUNTIME_UPDATABLE_ROUTER_SETTINGS


# --- (b) a running router ------------------------------------------------------------------------


@asynccontextmanager
async def affinity_router(**arguments: object) -> AsyncIterator[litellm.Router]:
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


@pytest.mark.asyncio
async def test_the_overlay_is_still_needed():
    """Upstream's own ``apply`` drops the map; retire the overlay once this fails."""
    from litellm import constants

    assert affinity.SETTING not in constants.RUNTIME_UPDATABLE_ROUTER_SETTINGS
    async with affinity_router() as router:
        RustCore.apply.__wrapped__(router._core, ChangeSet(settings={"model_group_affinity_config": SESSION_AFFINITY}))

        assert not await session_is_pinned(router)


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
    async with affinity_router(
        model_group_affinity_config={**SESSION_AFFINITY, OTHER_GROUP: ["session_affinity"]}
    ) as router:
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


# --- (c) startup and polls: the proxy applies the resolved router_settings ----------------------


def _router_settings_db_row(values: Mapping[str, object]) -> MagicMock:
    row: Final = MagicMock()
    row.param_value = dict(values)
    prisma: Final = MagicMock()
    prisma.db.litellm_config.find_first = AsyncMock(return_value=row)
    return prisma


@pytest.mark.asyncio
async def test_a_stored_affinity_map_pins_sessions_at_startup_when_the_config_file_has_none():
    proxy_config: Final = proxy_server.ProxyConfig()
    async with affinity_router() as router:
        await proxy_config._add_router_settings_from_db_config(
            llm_router=router,
            prisma_client=_router_settings_db_row({"model_group_affinity_config": SESSION_AFFINITY}),
        )

        assert await session_is_pinned(router)


@pytest.mark.asyncio
async def test_a_config_file_affinity_map_wins_over_the_stored_one():
    proxy_config: Final = proxy_server.ProxyConfig()
    proxy_config.router_settings.load_yaml({"model_group_affinity_config": SESSION_AFFINITY})
    async with affinity_router(model_group_affinity_config=SESSION_AFFINITY) as router:
        await proxy_config._add_router_settings_from_db_config(
            llm_router=router, prisma_client=_router_settings_db_row({"model_group_affinity_config": {}})
        )

        assert await session_is_pinned(router)


# --- (a) /config/update -----------------------------------------------------------------------


@pytest.fixture
def admin_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, MagicMock]]:
    from fastapi.testclient import TestClient

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    table: Final = MagicMock()
    table.find_unique = AsyncMock(return_value=None)
    table.find_first = AsyncMock(return_value=None)
    table.find_many = AsyncMock(return_value=[])
    table.upsert = AsyncMock(return_value=None)
    prisma: Final = MagicMock()
    prisma.db.litellm_config = table
    prisma.writer_db.litellm_config = table
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server.proxy_config, "add_deployment", AsyncMock())

    async def admin() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key="sk-test-key", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    proxy_server.app.dependency_overrides[user_api_key_auth] = admin
    try:
        yield TestClient(proxy_server.app, raise_server_exceptions=False), table
    finally:
        proxy_server.app.dependency_overrides.pop(user_api_key_auth, None)


def test_config_update_persists_a_model_group_affinity_config(admin_client):
    client, table = admin_client

    response = client.post(
        "/config/update", json={"router_settings": {"model_group_affinity_config": SESSION_AFFINITY}}
    )

    assert response.status_code == 200
    persisted = json.loads(table.upsert.call_args.kwargs["data"]["create"]["param_value"])
    assert persisted["model_group_affinity_config"] == SESSION_AFFINITY


def test_config_update_refuses_a_config_file_affinity_map_and_accepts_the_same_value(admin_client):
    client, table = admin_client
    store: Final = proxy_server.proxy_config.router_settings
    store.load_yaml({"model_group_affinity_config": SESSION_AFFINITY})
    try:
        rejected = client.post(
            "/config/update",
            json={"router_settings": {"model_group_affinity_config": {"pair-tee": ["session_affinity"]}}},
        )
        table.upsert.assert_not_called()
        accepted = client.post(
            "/config/update", json={"router_settings": {"model_group_affinity_config": SESSION_AFFINITY}}
        )
    finally:
        store.load_yaml({})

    assert rejected.status_code == 400
    assert (
        "router_settings key 'model_group_affinity_config' is set in the config file"
        in (rejected.json()["error"]["message"])
    )
    assert accepted.status_code == 200


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param({"gpt-4": "session_affinity"}, id="flags not a list"),
        pytest.param(["gpt-4"], id="not a map"),
    ],
)
def test_config_update_refuses_a_malformed_model_group_affinity_config(admin_client, malformed):
    client, table = admin_client

    response = client.post("/config/update", json={"router_settings": {"model_group_affinity_config": malformed}})

    assert response.status_code == 422
    table.upsert.assert_not_called()


# --- (d) model rename ---------------------------------------------------------------------------

_SESSION_FLAGS: Final = ["session_affinity"]
_DEPLOYMENT_FLAGS: Final = ["deployment_affinity"]


@pytest.mark.parametrize(
    ("config", "keep_old", "expected"),
    [
        pytest.param(
            {"kimi": _SESSION_FLAGS, "glm": _SESSION_FLAGS},
            False,
            {"kimi-tee": _SESSION_FLAGS, "glm": _SESSION_FLAGS},
            id="move",
        ),
        pytest.param(
            {"kimi": _SESSION_FLAGS, "glm": _SESSION_FLAGS},
            True,
            {"kimi": _SESSION_FLAGS, "kimi-tee": _SESSION_FLAGS, "glm": _SESSION_FLAGS},
            id="copy while a sibling keeps the old name",
        ),
        pytest.param(
            {"kimi": _SESSION_FLAGS, "kimi-tee": _DEPLOYMENT_FLAGS},
            False,
            {"kimi-tee": _DEPLOYMENT_FLAGS},
            id="new name entry wins",
        ),
        pytest.param({"glm": _SESSION_FLAGS}, False, None, id="old name not in the map"),
        pytest.param(
            {"kimi": _SESSION_FLAGS, "kimi-tee": _DEPLOYMENT_FLAGS}, True, None, id="copy onto an existing entry"
        ),
    ],
)
def test_renamed_affinity_config(config, keep_old, expected):
    assert affinity.renamed_affinity_config(config, "kimi", "kimi-tee", keep_old=keep_old) == expected


class _FakeConfigTable:
    """The ``router_settings`` row and the deployment count the sync reads, answering its raw SQL."""

    def __init__(self, stored: object, sibling_deployments: int) -> None:
        self.router_settings: dict[str, object] = {"num_retries": 2, "model_group_affinity_config": stored}
        self._sibling_deployments = sibling_deployments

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
    async def tx(self) -> AsyncIterator[_FakeConfigTable]:
        yield self


async def _rename(table: _FakeConfigTable) -> AsyncMock:
    from litellm.proxy.db.prisma_client import PrismaWrapper

    prisma_client: Final = SimpleNamespace(db=PrismaWrapper(original_prisma=table, iam_token_db_auth=False))
    with patch("litellm.proxy.utils.invalidate_config_param", new=AsyncMock()) as invalidate:
        await affinity.sync_affinity_config_for_renamed_model(
            prisma_client, model_id="m-1", old_name="kimi", new_name="kimi-tee", llm_router=None
        )
    return invalidate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sibling_deployments", "expected"),
    [
        pytest.param(0, {"kimi-tee": _SESSION_FLAGS, "glm": _SESSION_FLAGS}, id="last row renamed"),
        pytest.param(
            1,
            {"kimi": _SESSION_FLAGS, "glm": _SESSION_FLAGS, "kimi-tee": _SESSION_FLAGS},
            id="a sibling keeps the old name",
        ),
    ],
)
async def test_rename_rewrites_the_stored_affinity_map_and_evicts_the_cached_row(sibling_deployments, expected):
    table: Final = _FakeConfigTable({"kimi": _SESSION_FLAGS, "glm": _SESSION_FLAGS}, sibling_deployments)

    invalidate: Final = await _rename(table)

    assert table.router_settings == {"num_retries": 2, "model_group_affinity_config": expected}
    invalidate.assert_awaited_once_with("router_settings")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        pytest.param({"glm": _SESSION_FLAGS}, id="group not in the map"),
        pytest.param(None, id="no map stored"),
        pytest.param({"kimi": "session_affinity"}, id="malformed map"),
    ],
)
async def test_rename_leaves_the_stored_row_alone_when_there_is_nothing_to_carry(stored):
    table: Final = _FakeConfigTable(stored, sibling_deployments=0)

    invalidate: Final = await _rename(table)

    assert table.router_settings == {"num_retries": 2, "model_group_affinity_config": stored}
    invalidate.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_rename_sync_carries_the_affinity_entry_after_the_allowlists():
    """Both rename sites in the model endpoints call the allowlist sync by its module-level name."""
    calls: Final[list[tuple[str, dict[str, object]]]] = []

    async def allowlists(**kwargs: object) -> None:
        calls.append(("allowlists", kwargs))

    async def carry(prisma_client: object, **kwargs: object) -> None:
        calls.append(("affinity", {"prisma_client": prisma_client, **kwargs}))

    module: Final = ModuleType("fake_model_management_endpoints")
    module.sync_model_allowlists_for_renamed_model = allowlists  # type: ignore[attr-defined]
    affinity.install_endpoints(module)
    affinity.install_endpoints(module)  # idempotent
    rename: Final = dict(prisma_client="db", model_id="m-1", old_name="kimi", new_name="kimi-tee", llm_router=None)

    with patch.object(affinity, "sync_affinity_config_for_renamed_model", carry):
        await module.sync_model_allowlists_for_renamed_model(**rename, user_api_key_cache="cache")

    assert calls == [("allowlists", {**rename, "user_api_key_cache": "cache"}), ("affinity", rename)]
    assert getattr(endpoints.sync_model_allowlists_for_renamed_model, affinity.MARKER)
