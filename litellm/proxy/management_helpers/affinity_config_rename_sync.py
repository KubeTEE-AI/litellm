"""
Keep the stored ``router_settings.model_group_affinity_config`` keyed by deployment names that still exist.

The map is keyed by model group name, so a rename that leaves it alone drops the group's affinity
under the new name. A rename copies the old entry to the new name while another deployment still
carries the old one, and moves it once none does. An entry already set for the new name is kept.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy.management_helpers.access_group_model_sync import raw_executor, raw_transactions, still_backed
from litellm.proxy.utils import invalidate_config_param
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel

_ROUTER_SETTINGS: Final = "router_settings"
_AFFINITY_CONFIG: Final = TypeAdapter(dict[str, list[str]])

_LOCK_SQL: Final = (
    """SELECT ("param_value"->'model_group_affinity_config')::text AS config FROM "LiteLLM_Config" """
    """WHERE "param_name" = 'router_settings' FOR UPDATE"""
)
_WRITE_SQL: Final = (
    """UPDATE "LiteLLM_Config" SET "param_value" = """
    """jsonb_set("param_value", '{model_group_affinity_config}', $1::jsonb) """
    """WHERE "param_name" = 'router_settings' RETURNING "param_name\""""
)


class _StoredConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    config: str | None = None


def renamed_affinity_config(
    config: Mapping[str, Sequence[str]], old_name: str, new_name: str, *, keep_old: bool
) -> Mapping[str, Sequence[str]] | None:
    """The map after ``old_name`` is renamed to ``new_name``, or ``None`` when the rename leaves it unchanged."""
    flags: Final = config.get(old_name)
    if flags is None or (keep_old and new_name in config):
        return None
    with_new: Final = {**config, new_name: config.get(new_name, flags)}
    return with_new if keep_old else {group: checks for group, checks in with_new.items() if group != old_name}


async def sync_affinity_config_for_renamed_model(
    prisma_client: object,
    *,
    model_id: str,
    old_name: str,
    new_name: str,
    llm_router: Router | None,
) -> None:
    if old_name == new_name:
        return
    keep_old: Final = await still_backed(raw_executor(prisma_client), llm_router, old_name, model_id)
    async with raw_transactions(prisma_client).tx() as transaction:
        rows: Final = await transaction.query_raw(_LOCK_SQL)
        stored: Final = next((_StoredConfig.model_validate(row).config for row in rows), None)
        if stored is None:
            return
        try:
            config: Final = _AFFINITY_CONFIG.validate_json(stored)
        except ValidationError as invalid:
            verbose_proxy_logger.warning(
                "Stored model_group_affinity_config is not a map of flag lists, left unchanged on rename: %s", invalid
            )
            return
        renamed: Final = renamed_affinity_config(config, old_name, new_name, keep_old=keep_old)
        if renamed is None:
            return
        _ = await transaction.query_raw(_WRITE_SQL, json.dumps(renamed))
    await invalidate_config_param(_ROUTER_SETTINGS)
