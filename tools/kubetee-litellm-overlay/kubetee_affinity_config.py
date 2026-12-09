"""``router_settings.model_group_affinity_config`` from the database, applied to a running gateway.

Upstream builds the per-group affinity map into the router only at init: the router drops it from
``ChangeSet.settings`` because it is not in ``RUNTIME_UPDATABLE_ROUTER_SETTINGS``, so a map stored
through ``/config/update`` never reaches a running gateway, nor one that starts with no map in its
config file. This overlay, installed by ``sitecustomize`` in every proxy worker, wraps upstream
objects at import and leaves the core tree as released:

(a) ``proxy_server``'s reference to the runtime-updatable set gains the name, so ``/config/update``
    keeps accepting and persisting it. The router's own reference is left alone: the wrapper in (b)
    takes the map out of the changeset, so it never reaches the Rust settings document.
(b) ``RustCore.apply`` pushes a map given in ``ChangeSet.settings`` into the live affinity checks:
    a group added is pinned, a group removed or an empty (or ``None``) map unpins, and a malformed
    map is logged and ignored. The global ``optional_pre_call_checks`` flags are not touched and
    stay non-toggleable.
(c) At startup and on every poll the proxy applies the resolved ``router_settings`` through the
    same ``apply``, so a stored map takes effect when the config file has none, and a config-file
    map still wins (the settings store resolves file over DB, and ``/config/update`` refuses it).
(d) A model rename through the model update endpoints carries the stored map's entry to the new
    name: copied while another deployment still carries the old name, moved once none does.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any, Final

from kubetee_import_hooks import after_import

SETTING: Final = "model_group_affinity_config"
MARKER: Final = "_kubetee_affinity_config"
CORE_MODULE: Final = "litellm.router_rust.core"
PROXY_MODULE: Final = "litellm.proxy.proxy_server"
ENDPOINTS_MODULE: Final = "litellm.proxy.management_endpoints.model_management_endpoints"
RENAME_SYNC: Final = "sync_model_allowlists_for_renamed_model"

_LOCK_SQL: Final = (
    """SELECT ("param_value"->'model_group_affinity_config')::text AS config FROM "LiteLLM_Config" """
    """WHERE "param_name" = 'router_settings' FOR UPDATE"""
)
_WRITE_SQL: Final = (
    """UPDATE "LiteLLM_Config" SET "param_value" = """
    """jsonb_set("param_value", '{model_group_affinity_config}', $1::jsonb) """
    """WHERE "param_name" = 'router_settings' RETURNING "param_name\""""
)


def _adapter() -> Any:
    from pydantic import TypeAdapter

    return TypeAdapter(dict[str, list[str]])


def valid_affinity_config(value: object) -> dict[str, list[str]] | None:
    """The map to apply (``None`` given clears it), or ``None`` when ``value`` is malformed."""
    from pydantic import ValidationError

    from litellm._logging import verbose_router_logger

    try:
        return {} if value is None else _adapter().validate_python(value)
    except ValidationError as invalid:
        verbose_router_logger.error("Ignoring invalid %s: %s", SETTING, invalid)
        return None


def push_affinity_config(checks: Any, config: dict[str, list[str]]) -> None:
    """Point the router's optional checks, and every live affinity check, at ``config``."""
    from litellm.router_utils.pre_call_checks.deployment_affinity_check import (
        DeploymentAffinityCheck,
        warn_on_unknown_model_group_affinity_flags,
    )
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    if config != checks.model_group_affinity_config:
        warn_on_unknown_model_group_affinity_flags(config)
    checks.model_group_affinity_config = config
    for callback in checks.optional_callbacks or ():
        if isinstance(callback, (DeploymentAffinityCheck, EncryptedContentAffinityCheck)):
            callback.model_group_affinity_config = config
    if config:
        checks.ensure_deployment_affinity_callback()
    # Builds the encrypted-content check a group newly enables; the global flag stays as it is.
    checks._add_encrypted_content_affinity(False)


def install_core(core: ModuleType) -> None:
    """(b): ``RustCore.apply`` applies the map and passes the rest of the changeset on unchanged."""
    original = core.RustCore.apply
    if getattr(original, MARKER, False):
        return

    def apply(self: Any, changes: Any) -> Any:
        settings: Mapping[str, object] = changes.settings
        if SETTING not in settings:
            return original(self, changes)
        config: Final = valid_affinity_config(settings[SETTING])
        rest: Final = {name: value for name, value in settings.items() if name != SETTING}
        result: Final = original(self, dataclasses.replace(changes, settings=rest))
        if config is not None:
            push_affinity_config(self._checks, config)
        return result

    setattr(apply, MARKER, True)
    apply.__wrapped__ = original  # type: ignore[attr-defined]
    core.RustCore.apply = apply


def install_proxy(proxy: ModuleType) -> None:
    """(a): the ``/config/update`` allow-list reads the module's reference to the set."""
    if SETTING not in proxy.RUNTIME_UPDATABLE_ROUTER_SETTINGS:
        proxy.RUNTIME_UPDATABLE_ROUTER_SETTINGS = frozenset({*proxy.RUNTIME_UPDATABLE_ROUTER_SETTINGS, SETTING})


def renamed_affinity_config(
    config: Mapping[str, Sequence[str]], old_name: str, new_name: str, *, keep_old: bool
) -> Mapping[str, Sequence[str]] | None:
    """The map after ``old_name`` is renamed to ``new_name``, or ``None`` when the rename leaves it unchanged.

    An entry already set for the new name is kept."""
    flags: Final = config.get(old_name)
    if flags is None or (keep_old and new_name in config):
        return None
    with_new: Final = {**config, new_name: config.get(new_name, flags)}
    return with_new if keep_old else {group: checks for group, checks in with_new.items() if group != old_name}


async def sync_affinity_config_for_renamed_model(
    prisma_client: object, *, model_id: str, old_name: str, new_name: str, llm_router: object
) -> None:
    """(d): rewrite the stored map's key in one locked transaction, then evict the cached row."""
    from pydantic import ValidationError

    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.management_helpers.access_group_model_sync import raw_executor, raw_transactions, still_backed
    from litellm.proxy.utils import invalidate_config_param

    if old_name == new_name:
        return
    keep_old: Final = await still_backed(raw_executor(prisma_client), llm_router, old_name, model_id)
    async with raw_transactions(prisma_client).tx() as transaction:
        rows: Final = await transaction.query_raw(_LOCK_SQL)
        stored: Final = next((row.get("config") for row in rows if isinstance(row, Mapping)), None)
        if not isinstance(stored, str):
            return
        try:
            config: Final = _adapter().validate_json(stored)
        except ValidationError as invalid:
            verbose_proxy_logger.warning("Stored %s is malformed, left unchanged on rename: %s", SETTING, invalid)
            return
        renamed: Final = renamed_affinity_config(config, old_name, new_name, keep_old=keep_old)
        if renamed is None:
            return
        _ = await transaction.query_raw(_WRITE_SQL, json.dumps(renamed))
    await invalidate_config_param("router_settings")


def install_endpoints(endpoints: ModuleType) -> None:
    """(d): both rename sites call the allowlist sync by its imported name; the map follows it."""
    original = getattr(endpoints, RENAME_SYNC)
    if getattr(original, MARKER, False):
        return

    async def sync_renamed_model(
        *, prisma_client: object, model_id: str, old_name: str, new_name: str, llm_router: object, **kwargs: Any
    ) -> Any:
        result: Final = await original(
            prisma_client=prisma_client,
            model_id=model_id,
            old_name=old_name,
            new_name=new_name,
            llm_router=llm_router,
            **kwargs,
        )
        await sync_affinity_config_for_renamed_model(
            prisma_client, model_id=model_id, old_name=old_name, new_name=new_name, llm_router=llm_router
        )
        return result

    setattr(sync_renamed_model, MARKER, True)
    sync_renamed_model.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(endpoints, RENAME_SYNC, sync_renamed_model)


def install_on_import() -> None:
    after_import(CORE_MODULE, install_core)
    after_import(PROXY_MODULE, install_proxy)
    after_import(ENDPOINTS_MODULE, install_endpoints)


def assert_installed() -> None:
    import importlib

    core: Final = importlib.import_module(CORE_MODULE)
    proxy: Final = importlib.import_module(PROXY_MODULE)
    endpoints: Final = importlib.import_module(ENDPOINTS_MODULE)
    if not getattr(core.RustCore.apply, MARKER, False):
        raise RuntimeError("model_group_affinity_config is not applied to a running router")
    if SETTING not in proxy.RUNTIME_UPDATABLE_ROUTER_SETTINGS:
        raise RuntimeError("model_group_affinity_config is not accepted by /config/update")
    if not getattr(getattr(endpoints, RENAME_SYNC), MARKER, False):
        raise RuntimeError("a model rename does not carry the stored affinity map")
