from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import inspect
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints import key_management_endpoints as native

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"))

RAW_KEY = "sk-gamma-credit-guard-test-key"
HEADER = "x-kubetee-gamma-metadata-sha256"
VERIFIED_HEADER = "x-kubetee-gamma-metadata-sha256-verified"
UNITS_PER_CREDIT = 1_000_000_000
CUSTOMER = "5CustomerHotkey"
GAMMA_TEAM = "gamma-test-team"
TEAM_ENV = "KUBETEE_GAMMA_TEAM_ID"
BILLING_KEY_INFO = json.loads((Path(__file__).parent / "gamma_litellm_key_info.json").read_text(encoding="utf-8"))
BILLING_WIRE = json.loads((Path(__file__).parent / "gamma_litellm_wire.json").read_text(encoding="utf-8"))


def metadata_hash(metadata: dict) -> str:
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def gamma_metadata(*, block: int, credits: str) -> dict:
    return {
        "operator_note": "preserve this field",
        "gamma_v1_3": {
            "service_namespace": "gamma-test-service",
            "customer_hotkey": CUSTOMER,
            "receiver_hotkey": "5ReceiverHotkey",
            "netuid": 7,
            "service_generation": 3,
            "last_finalized_block": block,
            "budget_scope": "lifetime_gamma_spent",
            "credit_units": credits,
            "zero_credit_block": credits == "0",
        },
    }


def gamma_create_scope(body: dict) -> dict:
    metadata = body.get("metadata")
    if not isinstance(metadata, dict) or "gamma_v1_3" not in metadata:
        return body
    return {
        "models": ["gamma/model"],
        "allowed_routes": ["/v1/chat/completions", "/v1/models"],
        "team_id": GAMMA_TEAM,
        **body,
    }


def existing_row(metadata: dict):
    from litellm.proxy._types import LiteLLM_VerificationToken, hash_token

    return LiteLLM_VerificationToken(
        token=hash_token(RAW_KEY),
        key_alias=CUSTOMER,
        team_id=GAMMA_TEAM,
        models=["gamma/model"],
        key_type="default",
        allowed_routes=["/v1/chat/completions", "/v1/models"],
        max_budget=1.5,
        metadata=metadata,
        blocked=False,
    )


class MemoryPrisma:
    def __init__(self, row, archived_row=None):
        self.row = row
        self.archived_row = archived_row
        self.db = SimpleNamespace(litellm_verificationtoken=self, litellm_deletedverificationtoken=self)
        self.writer_db = self.db
        self.updates = []

    async def find_unique(self, *, where, include=None):
        assert include in (None, {"object_permission": True}, {"litellm_budget_table": True})
        if self.row is None or where["token"] != self.row.token:
            return None
        return copy.deepcopy(self.row)

    async def update_data(self, *, token, data):
        from litellm.proxy.utils import hash_token_if_needed

        self.updates.append({key: copy.deepcopy(value) for key, value in data.items()})
        token_hash = hash_token_if_needed(token)
        assert self.row is not None and token_hash == self.row.token
        self.row = self.row.model_copy(
            update={key: copy.deepcopy(value) for key, value in data.items() if key != "token"}
        )
        return {"token": token_hash, "data": self.row.model_dump()}

    async def find_first(self, *, where, order=None):
        if order == {"deleted_at": "desc"} and self.archived_row is not None:
            if where["token"] == self.archived_row.token:
                return copy.deepcopy(self.archived_row)
        if self.row is None or self.row.key_alias != where.get("key_alias"):
            return None
        if where.get("NOT") == {"token": self.row.token}:
            return None
        return copy.deepcopy(self.row)

    async def find_many(self, *, where, **kwargs):
        # _check_team_key_limits: the team's existing keys.
        if self.row is None or self.row.team_id != where.get("team_id"):
            return []
        return [copy.deepcopy(self.row)]

    async def insert_data(self, *, data, table_name, **kwargs):
        from litellm.proxy._types import LiteLLM_VerificationToken, hash_token

        assert table_name == "key" and self.row is None
        fields = copy.deepcopy(data)
        for field in (
            "aliases",
            "config",
            "permissions",
            "metadata",
            "model_max_budget",
            "budget_fallbacks",
            "router_settings",
            "budget_limits",
        ):
            if isinstance(fields.get(field), str):
                fields[field] = json.loads(fields[field])
        fields["token"] = hash_token(fields["token"])
        fields["org_id"] = fields.pop("organization_id", None)
        self.row = LiteLLM_VerificationToken.model_validate(fields)
        return copy.deepcopy(self.row)


class Lock:
    def __init__(self, acquired=True):
        self.acquired = AsyncMock(return_value=acquired)
        self.released = AsyncMock()

    async def acquire_lock(self, *, cronjob_id, ttl, allow_reentrant):
        assert allow_reentrant is False, "a reentrant lease admits a second writer from the same pod"
        return await self.acquired(cronjob_id=cronjob_id, ttl=ttl)

    async def release_lock(self, cronjob_id):
        await self.released(cronjob_id)


def raw_request(payload: bytes, expected_hash: str | None, *, path: str = "/key/update") -> Request:
    async def receive():
        return {"type": "http.request", "body": payload}

    headers = [] if expected_hash is None else [(HEADER.encode(), expected_hash.encode())]
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": headers,
        },
        receive,
    )


def request(body: dict, expected_hash: str | None, *, path: str = "/key/update") -> Request:
    if path == "/key/generate":
        body = gamma_create_scope(body)
    payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
    return raw_request(payload, expected_hash, path=path)


def install_runtime(monkeypatch, db, lock, team=GAMMA_TEAM):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    async def get_team_object(team_id, **kwargs):
        if team_id != team:
            raise HTTPException(status_code=404, detail={"error": f"Team doesn't exist in db. Team={team_id}"})
        return LiteLLM_TeamTableCachedObj(team_id=team_id)

    monkeypatch.setenv(TEAM_ENV, team)
    monkeypatch.setattr(native, "get_team_object", get_team_object)
    proxy_logging = SimpleNamespace(db_spend_update_writer=SimpleNamespace(pod_lock_manager=lock))
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", SimpleNamespace())
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "litellm_proxy_admin_name", "test-admin")
    monkeypatch.setattr(native, "delete_cache_key_object", AsyncMock())
    monkeypatch.setattr(native, "invalidate_cached_object_permissions", AsyncMock())
    monkeypatch.setattr(native, "sync_key_update_access_group_membership", AsyncMock())
    monkeypatch.setattr(native, "sync_key_access_group_membership", AsyncMock())
    monkeypatch.setattr(native.KeyManagementEventHooks, "async_key_updated_hook", AsyncMock())


def update_body(old_metadata: dict, *, block: int, credits: str) -> dict:
    return {
        "key": RAW_KEY,
        "max_budget": int(credits) / UNITS_PER_CREDIT,
        "metadata": gamma_metadata(block=block, credits=credits),
        "blocked": False,
    }


@pytest.mark.asyncio
async def test_stale_read_cannot_overwrite_newer_credit_update(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()

    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    caller = UserAPIKeyAuth(user_role="proxy_admin")

    newer = update_body(original, block=200, credits="2000000000")
    await native.update_key_fn(
        request=request(newer, old_hash),
        data=native.UpdateKeyRequest.model_validate(newer),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.metadata["gamma_v1_3"]["last_finalized_block"] == 200
    assert db.row.max_budget == 2
    await asyncio.sleep(0)

    stale = update_body(original, block=150, credits="1500000000")
    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(stale, old_hash),
            data=native.UpdateKeyRequest.model_validate(stale),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    assert error.value.status_code == 409
    assert db.row.metadata["gamma_v1_3"]["last_finalized_block"] == 200
    assert db.row.max_budget == 2
    assert len(db.updates) == 1
    assert lock.acquired.await_count == 2
    assert lock.released.await_count == 2
    lock.acquired.assert_awaited_with(cronjob_id=lock.acquired.await_args.kwargs["cronjob_id"], ttl=60)


@pytest.mark.asyncio
async def test_fractional_credit_unit_in_raw_budget_is_rejected_not_rounded(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1000000000")
    old_hash = metadata_hash(original)
    row = existing_row(copy.deepcopy(original)).model_copy(update={"max_budget": 1.0})
    db = MemoryPrisma(row)
    install_runtime(monkeypatch, db, Lock())

    desired = gamma_metadata(block=200, credits="1000000000")
    body = {
        "key": RAW_KEY,
        "max_budget": 1.0,
        "metadata": desired,
        "blocked": False,
    }
    payload = json.dumps(body, separators=(",", ":")).replace('"max_budget":1.0', '"max_budget":1.0000000000000001')
    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=raw_request(payload.encode(), old_hash),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.updates == []


@pytest.mark.asyncio
async def test_same_block_conflict_and_idempotent_replay_needs_no_write(monkeypatch):
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(original).model_copy(update={"spend": 0.30000000000000004}))
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    install_runtime(monkeypatch, db, Lock())
    changed = update_body(original, block=150, credits="2000000000")
    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(changed, metadata_hash(original)),
            data=native.UpdateKeyRequest(**changed),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        )
    assert error.value.status_code == 409
    assert db.updates == []

    identical = update_body(original, block=150, credits="1500000000")
    await native.update_key_fn(
        request=request(identical, metadata_hash(original)),
        data=native.UpdateKeyRequest(**identical),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
    )
    assert db.updates == []
    assert db.row.max_budget == 1.5


@pytest.mark.asyncio
async def test_metadata_drift_during_native_validation_cannot_reach_row_update(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    original_validate = native._validate_update_key_data

    async def drift_during_validation(**kwargs):
        drifted = gamma_metadata(block=300, credits="3000000000")
        db.row = existing_row(drifted).model_copy(update={"max_budget": 3.0})
        await original_validate(**kwargs)

    monkeypatch.setattr(native, "_validate_update_key_data", drift_during_validation)
    desired = update_body(original, block=200, credits="2000000000")
    with pytest.raises(native.ProxyException) as error:
        await native.update_key_fn(
            request=request(desired, old_hash),
            data=native.UpdateKeyRequest.model_validate(desired),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert str(error.value.code) == "409"
    assert db.row.metadata["gamma_v1_3"]["last_finalized_block"] == 300
    assert db.updates == []
    assert lock.released.await_count == 1


@pytest.mark.asyncio
async def test_explicit_gamma_creation_is_single_flight_and_second_create_conflicts(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    metadata = gamma_metadata(block=200, credits="2000000000")
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": metadata,
        "blocked": False,
    }
    empty_hash = metadata_hash({})
    caller = UserAPIKeyAuth(user_role="proxy_admin")

    await native.generate_key_fn(
        request=request(body, empty_hash, path="/key/generate"),
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row is not None
    assert db.row.max_budget == 2
    assert db.row.models == ["gamma/model"]
    assert db.row.key_type == "default"
    assert db.row.allowed_routes == ["/v1/chat/completions", "/v1/models"]
    assert db.row.metadata["gamma_v1_3"]["credit_units"] == "2000000000"

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, empty_hash, path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    assert error.value.status_code == 409
    assert lock.acquired.await_count == 2
    assert lock.released.await_count == 2


def test_real_fastapi_routes_enforce_conditional_update_and_pass_creation_header(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    app = FastAPI()
    app.include_router(native.router)
    caller = UserAPIKeyAuth(user_role="proxy_admin")
    app.dependency_overrides[native.user_api_key_auth] = lambda: caller
    monkeypatch.setattr(proxy_server, "app", app)
    guard.install()
    client = TestClient(app)

    newer = update_body(original, block=200, credits="2000000000")
    response = client.post("/key/update", json=newer, headers={HEADER: old_hash})
    assert response.status_code == 200, response.text
    assert response.headers[VERIFIED_HEADER] == old_hash
    stale = update_body(original, block=150, credits="1500000000")
    response = client.post("/key/update", json=stale, headers={HEADER: old_hash})
    assert response.status_code == 409, response.text
    assert VERIFIED_HEADER not in response.headers

    invalid = update_body(gamma_metadata(block=200, credits="2000000000"), block=200, credits="2000000000")
    invalid["spend"] = 0
    response = client.post("/key/update", json=invalid, headers={HEADER: metadata_hash(invalid["metadata"])})
    assert response.status_code == 400, response.text
    assert VERIFIED_HEADER not in response.headers

    lock.acquired.return_value = False
    unavailable = update_body(gamma_metadata(block=200, credits="2000000000"), block=200, credits="2000000000")
    response = client.post("/key/update", json=unavailable, headers={HEADER: metadata_hash(unavailable["metadata"])})
    assert response.status_code == 503, response.text
    assert VERIFIED_HEADER not in response.headers
    lock.acquired.return_value = True

    created = {
        "key": "sk-another-explicit-gamma-key",
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
        "models": ["gamma/model"],
        "allowed_routes": ["/v1/chat/completions", "/v1/models"],
        "team_id": GAMMA_TEAM,
    }
    monkeypatch.setattr(proxy_server, "prisma_client", MemoryPrisma(None))
    response = client.post("/key/generate", json=created, headers={HEADER: metadata_hash({})})
    assert response.status_code == 200, response.text
    assert response.headers[VERIFIED_HEADER] == metadata_hash({})

    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        MemoryPrisma(existing_row({"customer": "generic"}).model_copy(update={"max_budget": 1.0})),
    )
    response = client.post("/key/update", json={"key": RAW_KEY, "max_budget": 3.0})
    assert response.status_code == 200, response.text
    assert VERIFIED_HEADER not in response.headers

    generic = {
        "key": "sk-generic-create-key",
        "key_alias": "generic-create-key",
        "max_budget": 2.0,
        "metadata": {"customer": "generic"},
        "blocked": False,
    }
    monkeypatch.setattr(proxy_server, "prisma_client", MemoryPrisma(None))
    response = client.post("/key/generate", json=generic)
    assert response.status_code == 200, response.text
    assert VERIFIED_HEADER not in response.headers


@pytest.mark.asyncio
async def test_generic_update_without_header_keeps_legacy_behavior(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    row = existing_row({"customer": "generic"}).model_copy(update={"max_budget": 1.0})
    db = MemoryPrisma(row)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {"key": RAW_KEY, "max_budget": 3.0}

    response = await native.update_key_fn(
        request=request(body, None),
        data=native.UpdateKeyRequest.model_validate(body),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )
    assert response["max_budget"] == 3
    assert db.row.metadata == {"customer": "generic"}
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
async def test_gamma_update_without_expected_hash_fails_closed(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(original))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = update_body(original, block=200, credits="2000000000")

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, None),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.updates == []
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("acquisition", [None, False])
async def test_failed_lock_acquisition_is_retryable_and_never_writes(monkeypatch, acquisition):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(original))
    lock = Lock(acquisition)
    install_runtime(monkeypatch, db, lock)
    body = update_body(original, block=200, credits="2000000000")

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, old_hash),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 503
    assert error.value.headers == {"Retry-After": "1"}
    assert db.updates == []
    assert lock.released.await_count == 0


@pytest.mark.asyncio
async def test_missing_shared_lock_manager_fails_closed(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(original))
    install_runtime(monkeypatch, db, None)
    body = update_body(original, block=200, credits="2000000000")

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, metadata_hash(original)),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 503
    assert db.updates == []


@pytest.mark.asyncio
async def test_zero_credit_requires_blocked_and_funded_topup_can_unblock(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="0")
    old_hash = metadata_hash(original)
    row = existing_row(original).model_copy(update={"max_budget": 0.0, "blocked": True})
    db = MemoryPrisma(row)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    caller = UserAPIKeyAuth(user_role="proxy_admin")

    zero = update_body(original, block=200, credits="0")
    zero["blocked"] = False
    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(zero, old_hash),
            data=native.UpdateKeyRequest.model_validate(zero),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.updates == []

    zero["blocked"] = True
    await native.update_key_fn(
        request=request(zero, old_hash),
        data=native.UpdateKeyRequest.model_validate(zero),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.blocked is True

    funded_metadata = gamma_metadata(block=250, credits="1000000000")
    funded = update_body(funded_metadata, block=250, credits="1000000000")
    funded["blocked"] = False
    await native.update_key_fn(
        request=request(funded, metadata_hash(zero["metadata"])),
        data=native.UpdateKeyRequest.model_validate(funded),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.blocked is False
    assert db.row.max_budget == 1
    assert lock.released.await_count == 3


@pytest.mark.asyncio
async def test_operator_hold_requires_blocked_even_when_funded(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    original["kubetee_operator_hold"] = True
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    caller = UserAPIKeyAuth(user_role="proxy_admin")
    desired = update_body(original, block=200, credits="2000000000")
    desired["metadata"]["kubetee_operator_hold"] = True
    desired["blocked"] = False

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(desired, old_hash),
            data=native.UpdateKeyRequest.model_validate(desired),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    assert error.value.status_code == 423
    assert db.updates == []

    desired["blocked"] = True
    await native.update_key_fn(
        request=request(desired, old_hash),
        data=native.UpdateKeyRequest.model_validate(desired),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.metadata["kubetee_operator_hold"] is True
    assert db.row.blocked is True
    assert lock.released.await_count == 2


@pytest.mark.asyncio
async def test_stale_metadata_rewrite_during_native_preparation_is_rejected(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    original_prepare = native.prepare_key_update_data

    async def replace_with_stale_operator_metadata(**kwargs):
        prepared = dict(await original_prepare(**kwargs))
        prepared["metadata"] = {**original, "kubetee_operator_hold": True}
        return prepared

    monkeypatch.setattr(native, "prepare_key_update_data", replace_with_stale_operator_metadata)
    desired = update_body(original, block=200, credits="2000000000")
    with pytest.raises(native.ProxyException) as error:
        await native.update_key_fn(
            request=request(desired, old_hash),
            data=native.UpdateKeyRequest.model_validate(desired),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert str(error.value.code) == "400"
    assert db.updates == []
    assert lock.released.await_count == 1


@pytest.mark.asyncio
async def test_native_non_admin_permission_rejection_still_applies(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(original).model_copy(update={"user_id": "owner"}))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    desired = update_body(original, block=200, credits="2000000000")

    with pytest.raises(native.ProxyException) as error:
        await native.update_key_fn(
            request=request(desired, metadata_hash(original)),
            data=native.UpdateKeyRequest.model_validate(desired),
            user_api_key_dict=UserAPIKeyAuth(user_id="outsider", user_role="internal_user"),
            litellm_changed_by=None,
        )
    assert str(error.value.code) == "403"
    assert db.updates == []
    assert lock.released.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "lock_acquired"),
    [
        (lambda body: body.update({"spend": 0}), False),
        (lambda body: body.update({"duration": "1d"}), False),
        (lambda body: body.update({"models": ["another/model"]}), False),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"receiver_hotkey": "another-owner"}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"service_generation": 4}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"budget_scope": "monthly"}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"zero_credit_block": True}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"credit_units": 2000000000}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"customer_alias": "extra"}), True),
        (lambda body: body.update({"key_alias": "not-the-hotkey"}), True),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"last_finalized_block": 149}), True),
        (
            lambda body: (
                body["metadata"]["gamma_v1_3"].update({"credit_units": "1000000000"}),
                body.update({"max_budget": 1.0}),
            ),
            True,
        ),
    ],
)
async def test_credit_policy_malformed_mutations_are_rejected(monkeypatch, mutation, lock_acquired):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = update_body(copy.deepcopy(original), block=200, credits="2000000000")
    mutation(body)

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, old_hash),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.updates == []
    assert lock.acquired.await_count == int(lock_acquired)
    assert lock.released.await_count == int(lock_acquired)


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked,expected_status", [(False, 400), (True, 200)])
async def test_zero_credit_creation_requires_explicit_block(monkeypatch, blocked, expected_status):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 0.0,
        "metadata": gamma_metadata(block=200, credits="0"),
        "blocked": blocked,
    }
    call = native.generate_key_fn(
        request=request(body, metadata_hash({}), path="/key/generate"),
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )
    if expected_status == 400:
        with pytest.raises(HTTPException) as error:
            await call
        assert error.value.status_code == 400
        assert db.row is None
    else:
        response = await call
        assert response.max_budget == 0
        assert db.row.blocked is True


@pytest.mark.asyncio
async def test_gamma_creation_accepts_explicit_null_key_type(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
        "key_type": None,
    }

    await native.generate_key_fn(
        request=request(body, metadata_hash({}), path="/key/generate"),
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )
    assert db.row.key_type is None
    assert db.row.allowed_routes == ["/v1/chat/completions", "/v1/models"]


@pytest.mark.asyncio
async def test_default_generation_time_limit_is_rejected_before_insert(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())
    monkeypatch.setattr(native.litellm, "default_key_generate_params", {"duration": "1d"})
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    with pytest.raises(native.ProxyException) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert str(error.value.code) == "400"
    assert db.row is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_scope",
    [
        {"models": []},
        {"models": ["gamma/*"]},
        {"models": ["gamma/model", "gamma/model"]},
        {"allowed_routes": []},
        {"allowed_routes": ["*"]},
        {"allowed_routes": ["/v1/chat/completions"]},
        {"key_type": "llm_api"},
    ],
)
async def test_invalid_generation_scope_is_rejected_before_insert(monkeypatch, invalid_scope):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
        **invalid_scope,
    }

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.row is None
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["all-proxy-models", "all-team-models"])
async def test_reserved_proxy_wide_model_aliases_are_rejected(monkeypatch, model_name):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
        "models": [model_name],
        "key_type": "llm_api",
    }

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.row is None


@pytest.mark.asyncio
async def test_literal_create_scope_survives_configured_default_routes(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())
    monkeypatch.setattr(native.litellm, "default_key_generate_params", {"allowed_routes": ["/v1/admin/broader"]})
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    await native.generate_key_fn(
        request=request(body, metadata_hash({}), path="/key/generate"),
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )
    assert db.row.allowed_routes == ["/v1/chat/completions", "/v1/models"]
    assert db.row.key_type == "default"


@pytest.mark.asyncio
async def test_generic_creation_without_expected_hash_keeps_legacy_behavior(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": "generic-key",
        "max_budget": 2.0,
        "metadata": {"customer": "generic"},
        "blocked": False,
    }

    response = await native.generate_key_fn(
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )
    assert response.max_budget == 2
    assert db.row.metadata == {"customer": "generic"}
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
async def test_concurrent_create_lock_denial_fails_closed(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock(False)
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 503
    assert db.row is None
    assert lock.released.await_count == 0


@pytest.mark.asyncio
async def test_gamma_creation_without_expected_hash_does_not_fall_back(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, None, path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.row is None
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
async def test_archived_gamma_key_cannot_be_recreated(monkeypatch):
    from datetime import datetime, timezone

    from litellm.proxy._types import LiteLLM_DeletedVerificationToken

    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    archived = LiteLLM_DeletedVerificationToken.model_validate(
        {
            **existing_row(gamma_metadata(block=150, credits="1500000000")).model_dump(),
            "deleted_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "deleted_by": "previous-admin",
        }
    )
    db = MemoryPrisma(None, archived_row=archived)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 409
    assert db.row is None
    assert lock.released.await_count == 1


def test_health_callback_and_distribution_inventories_activate_guard(monkeypatch):
    import sys
    from pathlib import Path
    from unittest.mock import Mock

    guard = importlib.import_module("kubetee_gamma_credit_guard")
    install = Mock()
    monkeypatch.setattr(guard, "install", install)
    monkeypatch.setitem(sys.modules, "kubetee_gamma_credit_guard", guard)
    root = Path(__file__).resolve().parents[4]
    health_path = root / "tools/kubetee-litellm-overlay/kubetee_health_latest.py"
    spec = importlib.util.spec_from_file_location("kubetee_health_latest_gamma_test", health_path)
    assert spec and spec.loader
    health = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(health)
    install.assert_called_once_with()
    dockerfile = (root / "tools/kubetee-litellm-overlay/Dockerfile").read_text()
    assert "kubetee_gamma_credit_guard.py" in dockerfile


@pytest.mark.parametrize("scenario", sorted(BILLING_WIRE["scenarios"]))
def test_billing_adapter_wire_traffic_is_accepted_by_the_real_routes(monkeypatch, scenario):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    db = MemoryPrisma(None)
    lock = Lock()
    steps = BILLING_WIRE["scenarios"][scenario]
    install_runtime(monkeypatch, db, lock, team=json.loads(steps[0]["body"])["team_id"])
    app = FastAPI()
    app.include_router(native.router)
    app.dependency_overrides[native.user_api_key_auth] = lambda: UserAPIKeyAuth(user_role="proxy_admin")
    monkeypatch.setattr(proxy_server, "app", app)
    guard.install()
    client = TestClient(app)
    key_info = []

    for step in steps:
        if step["kind"] == "operator":
            db.row = db.row.model_copy(
                update={"metadata": {**db.row.metadata, **step["metadata"]}, "blocked": step["blocked"]}
            )
            continue
        response = client.post(
            step["path"],
            content=step["body"].encode("utf-8"),
            headers={HEADER: step["expected_sha256"], "content-type": "application/json"},
        )
        assert response.status_code == 200, response.text
        assert response.headers[VERIFIED_HEADER] == step["expected_sha256"]
        expected = step["row"]
        assert db.row.key_alias == expected["key_alias"]
        assert Decimal(str(db.row.max_budget)) == Decimal(expected["max_budget"])
        assert db.row.blocked is expected["blocked"]
        assert db.row.models == expected["models"]
        assert db.row.allowed_routes == expected["allowed_routes"]
        assert db.row.team_id == expected["team_id"]
        assert db.row.metadata == expected["metadata"]
        info = client.get("/key/info", params={"key": db.row.token})
        assert info.status_code == 200, info.text
        key_info.append(info.json())

    capture = os.environ.get("GAMMA_KEY_INFO_CAPTURE")
    if capture:
        Path(capture, f"{scenario}.json").write_text(json.dumps(key_info, indent=2, sort_keys=True) + "\n")
    assert key_info == BILLING_KEY_INFO[scenario]
    writes = sum(step["kind"] == "request" for step in steps)
    assert lock.acquired.await_count == writes
    assert lock.released.await_count == writes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "expected_hash", "expected_status"),
    [
        (lambda body: body.update({"key_alias": "not-the-customer-hotkey"}), metadata_hash({}), 400),
        (lambda body: None, metadata_hash({"gamma_v1_3": {}}), 409),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"customer_alias": "extra"}), metadata_hash({}), 400),
        (lambda body: body["metadata"]["gamma_v1_3"].pop("service_generation"), metadata_hash({}), 400),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"budget_scope": "monthly"}), metadata_hash({}), 400),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"zero_credit_block": True}), metadata_hash({}), 400),
        (lambda body: body["metadata"]["gamma_v1_3"].update({"credit_units": "02000000000"}), metadata_hash({}), 400),
    ],
)
async def test_creation_requires_the_exact_proof_owner_alias_and_empty_hash(
    monkeypatch, mutation, expected_hash, expected_status
):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }
    mutation(body)

    with pytest.raises(HTTPException) as error:
        await native.generate_key_fn(
            request=request(body, expected_hash, path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == expected_status
    assert db.row is None
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credits", "raw_budget"),
    [
        # A cap above the proven credit.
        ("2000000000", "3.0"),
        # 2**53 + 1 credits: exact in the proof, rounded by the native float field.
        ("9007199254740993000000000", "9007199254740993"),
    ],
)
async def test_cap_must_equal_the_proven_credit_exactly(monkeypatch, credits, raw_budget):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    metadata = gamma_metadata(block=200, credits=credits)
    payload = (
        '{"key":' + json.dumps(RAW_KEY) + ',"max_budget":' + raw_budget + ',"metadata":' + json.dumps(metadata) + "}"
    ).encode("utf-8")

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=raw_request(payload, metadata_hash(original)),
            data=native.UpdateKeyRequest.model_validate_json(payload),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert error.value.status_code == 400
    assert db.updates == []
    assert db.row.max_budget == 1.5


@pytest.mark.asyncio
async def test_key_appearing_after_the_first_existence_check_is_not_overwritten(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    unguarded_writer_row = existing_row({"customer": "created by an unguarded route"}).model_copy(
        update={"key_alias": "another-alias"}
    )
    original_alias_check = native._enforce_unique_key_alias

    async def alias_check_then_concurrent_insert(**kwargs):
        await original_alias_check(**kwargs)
        db.row = unguarded_writer_row

    monkeypatch.setattr(native, "_enforce_unique_key_alias", alias_check_then_concurrent_insert)
    body = {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
    }

    with pytest.raises((HTTPException, native.ProxyException)) as error:
        await native.generate_key_fn(
            request=request(body, metadata_hash({}), path="/key/generate"),
            data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )
    assert str(getattr(error.value, "status_code", None) or error.value.code) == "409"
    assert db.row == unguarded_writer_row
    assert lock.released.await_count == 1


class MemoryRedisCache:
    def __init__(self):
        self.values = {}

    async def async_set_cache(self, key, value, nx=False, ttl=None, **kwargs):
        if nx and key in self.values:
            return False
        self.values[key] = value
        return True

    async def async_get_cache(self, key, **kwargs):
        return self.values.get(key)

    async def async_delete_cache(self, key):
        return int(self.values.pop(key, None) is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contender", ["same_pod", "other_pod", "same_pod_after_lease_expiry", "forked_worker_sharing_the_pod_id"]
)
async def test_only_one_guarded_mutation_per_key_is_in_flight(monkeypatch, contender):
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager

    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    old_hash = metadata_hash(original)
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    redis = MemoryRedisCache()
    install_runtime(monkeypatch, db, PodLockManager(redis_cache=redis))
    caller = UserAPIKeyAuth(user_role="proxy_admin")
    first_entered, first_may_finish = asyncio.Event(), asyncio.Event()
    original_prepare = native.prepare_key_update_data

    async def hold_the_first_writer_inside_the_lock(**kwargs):
        if not first_entered.is_set():
            first_entered.set()
            await first_may_finish.wait()
        return await original_prepare(**kwargs)

    monkeypatch.setattr(native, "prepare_key_update_data", hold_the_first_writer_inside_the_lock)
    first = update_body(original, block=200, credits="2000000000")
    first_writer = asyncio.create_task(
        native.update_key_fn(
            request=request(first, old_hash),
            data=native.UpdateKeyRequest.model_validate(first),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    )
    await first_entered.wait()
    if contender == "other_pod":
        other_pod = SimpleNamespace(pod_lock_manager=PodLockManager(redis_cache=redis))
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", SimpleNamespace(db_spend_update_writer=other_pod))
    if contender == "same_pod_after_lease_expiry":
        redis.values.clear()
    if contender == "forked_worker_sharing_the_pod_id":
        forked = PodLockManager(redis_cache=redis)
        forked.pod_id = proxy_server.proxy_logging_obj.db_spend_update_writer.pod_lock_manager.pod_id
        forked_writer = SimpleNamespace(pod_lock_manager=forked)
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", SimpleNamespace(db_spend_update_writer=forked_writer))
        # A forked worker starts with no in-process marker of its own.
        guard._in_flight.clear()

    second = update_body(original, block=250, credits="2500000000")
    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(second, old_hash),
            data=native.UpdateKeyRequest.model_validate(second),
            user_api_key_dict=caller,
            litellm_changed_by=None,
        )
    assert error.value.status_code == 503
    assert db.updates == []

    first_may_finish.set()
    await first_writer
    assert db.row.metadata["gamma_v1_3"]["last_finalized_block"] == 200
    assert db.row.max_budget == 2
    assert redis.values == {}


def create_body(**overrides) -> dict:
    return {
        "key": RAW_KEY,
        "key_alias": CUSTOMER,
        "max_budget": 2.0,
        "metadata": gamma_metadata(block=200, credits="2000000000"),
        "blocked": False,
        **overrides,
    }


async def create(body: dict):
    return await native.generate_key_fn(
        request=request(body, metadata_hash({}), path="/key/generate"),
        data=native.GenerateKeyRequest.model_validate(gamma_create_scope(body)),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
    )


@pytest.mark.asyncio
async def test_gamma_key_is_created_in_the_configured_gamma_team(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    install_runtime(monkeypatch, db, Lock())

    await create(create_body())

    assert db.row.team_id == GAMMA_TEAM
    assert db.row.user_id is None, "a Gamma key must not inherit any user's role"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested", "expected_status"),
    [
        (GAMMA_TEAM, None, 400),
        (GAMMA_TEAM, "another-team", 400),
        ("team-that-was-never-created", "team-that-was-never-created", 400),
        ("", GAMMA_TEAM, 503),
        (None, GAMMA_TEAM, 503),
    ],
)
async def test_gamma_key_outside_the_existing_configured_team_is_never_created(
    monkeypatch, configured, requested, expected_status
):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(None)
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    if configured is None:
        monkeypatch.delenv(TEAM_ENV)
    else:
        monkeypatch.setenv(TEAM_ENV, configured)

    with pytest.raises(HTTPException) as error:
        await create(create_body(team_id=requested))

    assert error.value.status_code == expected_status
    assert db.row is None
    assert lock.acquired.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "another-team"])
async def test_gamma_key_that_left_the_team_cannot_be_funded(monkeypatch, team_id):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(copy.deepcopy(original)).model_copy(update={"team_id": team_id}))
    install_runtime(monkeypatch, db, Lock())
    body = update_body(original, block=200, credits="2000000000")

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, metadata_hash(original)),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )

    assert error.value.status_code == 400
    assert db.updates == []


@pytest.mark.asyncio
async def test_gamma_top_up_cannot_move_the_key_to_another_team(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    install_runtime(monkeypatch, db, Lock())
    body = {**update_body(original, block=200, credits="2000000000"), "team_id": "another-team"}

    with pytest.raises(HTTPException) as error:
        await native.update_key_fn(
            request=request(body, metadata_hash(original)),
            data=native.UpdateKeyRequest.model_validate(body),
            user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
            litellm_changed_by=None,
        )

    assert error.value.status_code == 400
    assert db.row.team_id == GAMMA_TEAM
    assert db.updates == []


# --- routes that could change a Gamma key outside the conditional update ------
# Each of these writes the key row directly. Resetting spend or deleting the
# key (the adapter would recreate it) hands the whole lifetime credit back.


def gamma_row():
    return existing_row(gamma_metadata(block=150, credits="1500000000"))


def plain_row():
    return existing_row({"customer": "generic"}).model_copy(update={"team_id": "another-team"})


def guarded_runtime(monkeypatch, row):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    db = MemoryPrisma(row)
    install_runtime(monkeypatch, db, Lock())
    return guard, db


async def bulk_update(db, **changes):
    return await native._process_single_key_update(
        update_key_request=native.UpdateKeyRequest(key=RAW_KEY, **changes),
        user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin"),
        litellm_changed_by=None,
        prisma_client=db,
        user_api_key_cache=SimpleNamespace(),
        proxy_logging_obj=SimpleNamespace(),
        llm_router=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [{"max_budget": 1000.0}, {"spend": 0.0}, {"blocked": False}, {"metadata": {}}])
async def test_bulk_update_cannot_change_a_gamma_key(monkeypatch, changes):
    _, db = guarded_runtime(monkeypatch, gamma_row())

    with pytest.raises(HTTPException) as error:
        await bulk_update(db, **changes)

    assert error.value.status_code == 403
    assert db.updates == []


@pytest.mark.asyncio
async def test_bulk_update_cannot_move_a_key_into_the_gamma_team(monkeypatch):
    _, db = guarded_runtime(monkeypatch, plain_row())

    with pytest.raises(HTTPException) as error:
        await bulk_update(db, team_id=GAMMA_TEAM)

    assert error.value.status_code == 403
    assert db.updates == []


@pytest.mark.asyncio
async def test_bulk_update_of_a_key_outside_the_gamma_team_is_untouched(monkeypatch):
    guard, db = guarded_runtime(monkeypatch, plain_row())
    seen = AsyncMock(return_value={"updated": True})
    monkeypatch.setattr(guard, "_original_single_key_update", seen)

    assert await bulk_update(db, max_budget=3.0) == {"updated": True}
    assert seen.await_args.kwargs["existing_key_row"].token == db.row.token


@pytest.mark.asyncio
async def test_a_gamma_key_cannot_be_regenerated(monkeypatch):
    guard, db = guarded_runtime(monkeypatch, gamma_row())
    seen = AsyncMock()
    monkeypatch.setattr(guard, "_original_key_regeneration", seen)

    with pytest.raises(HTTPException) as error:
        await native._execute_virtual_key_regeneration(key_in_db=db.row, key=RAW_KEY, data=None)

    assert error.value.status_code == 403
    seen.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_key_outside_the_gamma_team_is_still_regenerated(monkeypatch):
    guard, db = guarded_runtime(monkeypatch, plain_row())
    seen = AsyncMock(return_value="regenerated")
    monkeypatch.setattr(guard, "_original_key_regeneration", seen)

    assert await native._execute_virtual_key_regeneration(key_in_db=db.row, key=RAW_KEY, data=None) == "regenerated"


@pytest.mark.parametrize("reset_to", [0, 0.5])
def test_the_spend_of_a_gamma_key_cannot_be_reset(monkeypatch, reset_to):
    guarded_runtime(monkeypatch, gamma_row())

    with pytest.raises(HTTPException) as error:
        native._validate_reset_spend_value(reset_to, gamma_row().model_copy(update={"spend": 1.0}))

    assert error.value.status_code == 403


def test_the_spend_of_a_key_outside_the_gamma_team_can_still_be_reset(monkeypatch):
    guarded_runtime(monkeypatch, plain_row())

    assert native._validate_reset_spend_value(0, plain_row().model_copy(update={"spend": 1.0})) == 0.0


@pytest.mark.asyncio
async def test_a_gamma_key_cannot_be_deleted_alone_or_among_others(monkeypatch):
    guard, db = guarded_runtime(monkeypatch, gamma_row())
    seen = AsyncMock()
    monkeypatch.setattr(guard, "_original_persist_deleted", seen)

    for keys in ([db.row], [plain_row(), db.row]):
        with pytest.raises(HTTPException) as error:
            await native.persist_deleted_verification_tokens(
                keys=keys, prisma_client=db, user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin")
            )
        assert error.value.status_code == 403
    seen.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_key_outside_the_gamma_team_is_still_deleted(monkeypatch):
    guard, db = guarded_runtime(monkeypatch, plain_row())
    seen = AsyncMock()
    monkeypatch.setattr(guard, "_original_persist_deleted", seen)

    await native.persist_deleted_verification_tokens(
        keys=[db.row], prisma_client=db, user_api_key_dict=UserAPIKeyAuth(user_role="proxy_admin")
    )

    seen.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        {"team_id": GAMMA_TEAM, "metadata": {}},
        {"team_id": "another-team", "metadata": {"gamma_v1_3": {}}},
    ],
)
async def test_no_key_enters_the_gamma_team_except_through_the_guarded_creation(monkeypatch, target):
    # /key/service-account/generate and every other creation path end here.
    guard, db = guarded_runtime(monkeypatch, None)
    seen = AsyncMock()
    monkeypatch.setattr(guard, "_original_generate_helper", seen)

    with pytest.raises(HTTPException) as error:
        await native.generate_key_helper_fn(request_type="key", table_name="key", **target)

    assert error.value.status_code == 403
    seen.assert_not_awaited()
    assert db.row is None


def global_spend_reset_endpoint():
    [route] = [route for route in proxy_server.app.routes if getattr(route, "path", None) == "/global/spend/reset"]
    return route.endpoint


@pytest.mark.asyncio
async def test_global_spend_reset_is_refused_while_a_gamma_team_is_configured(monkeypatch):
    guard, _ = guarded_runtime(monkeypatch, gamma_row())
    seen = AsyncMock()
    monkeypatch.setattr(guard, "_original_global_spend_reset", seen)

    with pytest.raises(HTTPException) as error:
        await global_spend_reset_endpoint()()

    assert error.value.status_code == 403
    seen.assert_not_awaited()


@pytest.mark.asyncio
async def test_global_spend_reset_is_untouched_without_a_gamma_team(monkeypatch):
    guard, _ = guarded_runtime(monkeypatch, plain_row())
    monkeypatch.delenv(TEAM_ENV)
    seen = AsyncMock(return_value={"status": "success"})
    monkeypatch.setattr(guard, "_original_global_spend_reset", seen)

    assert await global_spend_reset_endpoint()() == {"status": "success"}


# --- strict budget enforcement scoped to the Gamma team -----------------------
# Real ``reserve_budget_for_request`` and spend counters from the base image;
# the proxy-wide ``fail_closed_budget_enforcement`` flag stays off throughout.

PRICED_MODEL = "gamma/priced"
CHAT = {"model": PRICED_MODEL, "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 8}
# 9 input tokens + 8 output tokens at 0.001 per token.
MAX_COST = 0.017


async def reservation_context(monkeypatch, token: UserAPIKeyAuth, *, max_output_tokens=None, price=0.001):
    import litellm
    from litellm.caching.dual_cache import DualCache

    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    monkeypatch.setenv(TEAM_ENV, GAMMA_TEAM)
    cache = DualCache()
    # The spend the proxy already knows for this key seeds its counter.
    await cache.async_set_cache(key=token.token, value=token)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    router = litellm.Router(
        model_list=[
            {
                "model_name": PRICED_MODEL,
                "litellm_params": {
                    # Limits are registered globally under this name: one name per ceiling.
                    "model": f"openai/gamma-priced-{max_output_tokens}-{price}",
                    "api_key": "unit-test-upstream-key",
                    "api_base": "http://127.0.0.1:9",
                    "input_cost_per_token": price,
                    "output_cost_per_token": price,
                },
                "model_info": {} if max_output_tokens is None else {"max_output_tokens": max_output_tokens},
            }
        ]
    )
    return router, cache


async def reserve(
    monkeypatch,
    token: UserAPIKeyAuth,
    *,
    body=CHAT,
    route="/v1/chat/completions",
    max_output_tokens=None,
    price=0.001,
    team_object=None,
):
    from unittest.mock import MagicMock

    from litellm.proxy.spend_tracking import budget_reservation

    router, cache = await reservation_context(
        monkeypatch, token, max_output_tokens=max_output_tokens, price=price
    )
    return await budget_reservation.reserve_budget_for_request(
        request_body=dict(body),
        route=route,
        llm_router=router,
        valid_token=token,
        team_object=team_object,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=cache,
        proxy_logging_obj=MagicMock(),
        fail_closed_budget_enforcement=False,
    )


async def auth_reserve(
    monkeypatch,
    token: UserAPIKeyAuth,
    *,
    body=CHAT,
    route="/v1/chat/completions",
    skip_budget_checks,
    general_settings,
    price=0.001,
):
    """The real auth-path call, including LiteLLM's own skip branches."""
    from unittest.mock import MagicMock

    from litellm.proxy.auth import user_api_key_auth as auth_module

    router, cache = await reservation_context(monkeypatch, token, price=price)
    await auth_module._reserve_budget_after_common_checks(
        user_api_key_auth_obj=token,
        request_data=dict(body),
        route=route,
        llm_router=router,
        team_object=None,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=cache,
        proxy_logging_obj=MagicMock(),
        skip_budget_checks=skip_budget_checks,
        general_settings=general_settings,
        request=None,
    )
    return token.budget_reservation


@pytest.mark.asyncio
async def test_gamma_team_request_that_does_not_fit_its_credit_is_refused(monkeypatch):
    import litellm

    token = UserAPIKeyAuth(token="gamma-tight", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.9995)

    with pytest.raises(litellm.BudgetExceededError) as error:
        await reserve(monkeypatch, token)

    assert error.value.max_budget == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "another-team"])
async def test_the_same_request_on_a_key_outside_the_gamma_team_keeps_default_behaviour(monkeypatch, team_id):
    token = UserAPIKeyAuth(token=f"plain-tight-{team_id}", team_id=team_id, max_budget=1.0, spend=0.9995)

    reservation = await reserve(monkeypatch, token)

    # LiteLLM's default: admitted with the reservation resized to what is left.
    assert reservation is not None
    assert reservation["reserved_cost"] == pytest.approx(0.0005)


@pytest.mark.asyncio
async def test_gamma_team_request_within_its_credit_is_reserved_in_full(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-fits", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.5)

    reservation = await reserve(monkeypatch, token)

    assert reservation["reserved_cost"] == pytest.approx(MAX_COST)
    assert [entry["entity_type"] for entry in reservation["entries"]] == ["Key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_budget", [None, 0, 0.0])
async def test_gamma_team_key_without_a_positive_budget_is_refused_not_unlimited(monkeypatch, max_budget):
    import litellm

    token = UserAPIKeyAuth(token=f"gamma-no-budget-{max_budget!r}", team_id=GAMMA_TEAM, max_budget=max_budget)

    with pytest.raises(litellm.BudgetExceededError) as error:
        await reserve(monkeypatch, token)

    assert error.value.max_budget == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("max_budget", [None, 0])
async def test_key_without_a_budget_outside_the_gamma_team_stays_unlimited(monkeypatch, max_budget):
    token = UserAPIKeyAuth(token=f"plain-no-budget-{max_budget!r}", team_id="another-team", max_budget=max_budget)

    assert await reserve(monkeypatch, token) is None


@pytest.mark.asyncio
async def test_gamma_team_request_for_an_unpriced_model_is_refused(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-unpriced", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token, body={**CHAT, "model": "gamma/never-priced"})

    assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_unpriced_model_outside_the_gamma_team_keeps_default_behaviour(monkeypatch):
    token = UserAPIKeyAuth(token="plain-unpriced", team_id="another-team", max_budget=1.0, spend=0.0)

    assert await reserve(monkeypatch, token, body={**CHAT, "model": "gamma/never-priced"}) is None


@pytest.mark.asyncio
async def test_gamma_team_model_listing_is_not_a_billable_request(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-models", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    assert await reserve(monkeypatch, token, body={}, route="/v1/models") is None


@pytest.mark.asyncio
async def test_gamma_key_moved_out_of_the_team_is_still_enforced_strictly(monkeypatch):
    import litellm

    token = UserAPIKeyAuth(
        token="gamma-moved",
        team_id="another-team",
        max_budget=1.0,
        spend=0.9995,
        metadata=gamma_metadata(block=150, credits="1000000000"),
    )

    with pytest.raises(litellm.BudgetExceededError):
        await reserve(monkeypatch, token)


def chat_with(**caps) -> dict:
    return {"model": PRICED_MODEL, "messages": CHAT["messages"], **caps}


# LiteLLM reserves the first stated cap, clamped to the model's output ceiling
# (16384 when the model declares none), while the upstream may honour another
# field or the unclamped value. Both overspent a prepaid credit in a live run.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caps",
    [
        {"max_completion_tokens": 1, "max_tokens": 500},
        {"max_tokens": 8, "max_output_tokens": 9},
        {"max_tokens": 8, "inferenceConfig": {"maxTokens": 500}},
        {},
        {"max_tokens": 16385},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"max_tokens": "8"},
    ],
)
async def test_gamma_request_whose_output_its_reservation_cannot_bound_is_refused(monkeypatch, caps):
    token = UserAPIKeyAuth(token=f"gamma-caps-{len(str(caps))}", team_id=GAMMA_TEAM, max_budget=1000.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token, body=chat_with(**caps))

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_gamma_output_cap_above_the_models_declared_ceiling_is_refused(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-ceiling", team_id=GAMMA_TEAM, max_budget=1000.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token, body=chat_with(max_tokens=8), max_output_tokens=4)

    assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("caps", [{"max_tokens": 4}, {"max_completion_tokens": 4}, {"max_tokens": 4, "max_completion_tokens": 4}])
async def test_gamma_output_cap_at_the_ceiling_is_reserved_in_full(monkeypatch, caps):
    token = UserAPIKeyAuth(token=f"gamma-at-ceiling-{len(caps)}-{next(iter(caps))}", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    reservation = await reserve(monkeypatch, token, body=chat_with(**caps), max_output_tokens=4)

    assert reservation["reserved_cost"] == pytest.approx(MAX_COST - 0.004)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"extra_body": {"max_tokens": 500}},
        {"extra_body": {}},
        {"fastest_response": True},
        {"target_model_names": f"{PRICED_MODEL},{PRICED_MODEL}"},
        {"fallbacks": [PRICED_MODEL]},
        {"context_window_fallback_dict": {}},
        {"additional_drop_params": ["max_tokens"]},
        {"drop_params": True},
        {"model": f"{PRICED_MODEL},{PRICED_MODEL}"},
        {"model": f"{PRICED_MODEL},"},
        {"model": [PRICED_MODEL]},
    ],
)
async def test_gamma_request_that_can_be_served_beyond_its_reservation_is_refused(monkeypatch, fields):
    token = UserAPIKeyAuth(token=f"gamma-shape-{len(str(fields))}", team_id=GAMMA_TEAM, max_budget=1000.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token, body={**CHAT, **fields})

    assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{"extra_body": {"max_tokens": 500}}, {"drop_params": True}])
async def test_request_shape_rule_does_not_apply_outside_the_gamma_team(monkeypatch, fields):
    name = f"plain-shape-{len(str(fields))}"
    token = UserAPIKeyAuth(token=name, team_id="another-team", max_budget=1000.0, spend=0.0)

    assert await reserve(monkeypatch, token, body={**CHAT, **fields}) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("caps", [{"max_completion_tokens": 1, "max_tokens": 500}, {}, {"max_tokens": 16385}])
async def test_output_cap_rule_does_not_apply_outside_the_gamma_team(monkeypatch, caps):
    token = UserAPIKeyAuth(token=f"plain-caps-{len(str(caps))}", team_id="another-team", max_budget=1000.0, spend=0.0)

    assert await reserve(monkeypatch, token, body=chat_with(**caps)) is not None


# --- reservation must be mandatory on the real auth path ----------------------


@pytest.mark.asyncio
async def test_a_skipped_budget_check_still_reserves_a_gamma_request(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-skip", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    reservation = await auth_reserve(monkeypatch, token, skip_budget_checks=True, general_settings={})

    assert reservation is not None
    assert reservation["reserved_cost"] == pytest.approx(MAX_COST)
    assert [entry["entity_type"] for entry in reservation["entries"]] == ["Key"]


@pytest.mark.asyncio
async def test_an_unpriced_check_skip_does_not_make_a_zero_priced_gamma_model_free(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-zero-price", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await auth_reserve(monkeypatch, token, skip_budget_checks=True, general_settings={}, price=0)

    assert error.value.status_code == 503
    assert token.budget_reservation is None


@pytest.mark.asyncio
async def test_a_zero_priced_model_outside_gamma_keeps_its_skipped_check(monkeypatch):
    token = UserAPIKeyAuth(token="plain-zero-price", team_id="another-team", max_budget=1.0, spend=0.0)

    assert (
        await auth_reserve(monkeypatch, token, skip_budget_checks=True, general_settings={}, price=0)
        is None
    )


@pytest.mark.asyncio
async def test_disabling_budget_reservation_refuses_gamma_instead_of_serving_unreserved(monkeypatch):
    token = UserAPIKeyAuth(token="gamma-disabled", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await auth_reserve(
            monkeypatch,
            token,
            skip_budget_checks=False,
            general_settings={"disable_budget_reservation": True},
        )

    assert error.value.status_code == 503
    assert token.budget_reservation is None


@pytest.mark.asyncio
async def test_disabling_budget_reservation_still_applies_outside_gamma(monkeypatch):
    token = UserAPIKeyAuth(token="plain-disabled", team_id="another-team", max_budget=1.0, spend=0.0)

    assert (
        await auth_reserve(
            monkeypatch,
            token,
            skip_budget_checks=False,
            general_settings={"disable_budget_reservation": True},
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"messages": CHAT["messages"]}, {"model": "", "messages": CHAT["messages"]}])
async def test_a_gamma_chat_request_without_one_explicit_model_is_refused_even_with_a_proxy_default_model(
    monkeypatch, body
):
    token = UserAPIKeyAuth(token="gamma-default-model", team_id=GAMMA_TEAM, max_budget=1.0, spend=0.0)

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token, body=body)

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_a_request_without_a_model_outside_gamma_keeps_default_behaviour(monkeypatch):
    token = UserAPIKeyAuth(token="plain-no-model", team_id="another-team", max_budget=1.0, spend=0.0)

    assert await reserve(monkeypatch, token, body={"messages": CHAT["messages"]}) is None


# --- request-time key contract ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("budget_duration", "1h"),
        ("budget_id", "budget-tier"),
        ("budget_reset_at", "2030-01-01T00:00:00Z"),
        ("expires", "2030-01-01T00:00:00Z"),
        ("budget_limits", [{"budget_duration": "1h", "max_budget": 1000.0}]),
        ("model_max_budget", {"gamma/priced": 1.0}),
        ("aliases", {"gamma/priced": "a/different-model"}),
        ("config", {"max_tokens": 1000}),
        ("user_id", "a-user"),
        ("key_type", "management"),
        ("models", ["*"]),
        ("allowed_routes", ["*"]),
        ("permissions", {"chat_completions": True}),
        ("object_permission_id", "permission-row"),
    ],
)
async def test_a_gamma_key_altered_outside_the_guard_cannot_keep_spending_under_the_altered_rules(
    monkeypatch, field, value
):
    from datetime import datetime, timezone

    if field in {"expires", "budget_reset_at"}:
        value = datetime(2030, 1, 1, tzinfo=timezone.utc)
    token = UserAPIKeyAuth(
        token=f"gamma-altered-{field}", team_id=GAMMA_TEAM, max_budget=1000.0, spend=0.0, **{field: value}
    )

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token)

    assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        {"temp_budget_increase": 1.0},
        {"end_user_budget_id": "end-user-budget"},
        {"throttle_on_budget_exceeded": True},
    ],
)
async def test_gamma_metadata_altered_outside_the_guard_is_refused_at_request_time(monkeypatch, metadata):
    token = UserAPIKeyAuth(
        token=f"gamma-altered-metadata-{next(iter(metadata))}",
        team_id=GAMMA_TEAM,
        max_budget=1000.0,
        spend=0.0,
        metadata=metadata,
    )

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token)

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_an_altered_key_outside_the_gamma_team_keeps_default_behaviour(monkeypatch):
    token = UserAPIKeyAuth(
        token="plain-aliases",
        team_id="another-team",
        max_budget=1000.0,
        spend=0.0,
        aliases={"gamma/priced": "a/different-model"},
    )

    assert await reserve(monkeypatch, token) is not None


@pytest.mark.asyncio
async def test_an_operator_hold_refuses_inference_even_if_the_key_is_unblocked(monkeypatch):
    token = UserAPIKeyAuth(
        token="gamma-held",
        team_id=GAMMA_TEAM,
        max_budget=1000.0,
        spend=0.0,
        blocked=False,
        metadata={"kubetee_operator_hold": True},
    )

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token)

    assert error.value.status_code == 423


@pytest.mark.asyncio
async def test_an_operator_hold_must_be_boolean(monkeypatch):
    token = UserAPIKeyAuth(
        token="gamma-bad-hold",
        team_id=GAMMA_TEAM,
        max_budget=1000.0,
        spend=0.0,
        metadata={"kubetee_operator_hold": "true"},
    )

    with pytest.raises(HTTPException) as error:
        await reserve(monkeypatch, token)

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_an_operator_can_set_and_clear_a_hold_without_changing_credit(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    original = gamma_metadata(block=150, credits="1500000000")
    db = MemoryPrisma(existing_row(copy.deepcopy(original)))
    lock = Lock()
    install_runtime(monkeypatch, db, lock)
    caller = UserAPIKeyAuth(user_role="proxy_admin")

    held = update_body(original, block=150, credits="1500000000")
    held["metadata"]["kubetee_operator_hold"] = True
    held["blocked"] = True
    await native.update_key_fn(
        request=request(held, metadata_hash(original)),
        data=native.UpdateKeyRequest.model_validate(held),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.metadata["kubetee_operator_hold"] is True
    assert db.row.blocked is True
    assert Decimal(str(db.row.max_budget)) == Decimal("1.5")
    assert db.row.metadata["gamma_v1_3"]["credit_units"] == "1500000000"

    cleared = update_body(original, block=150, credits="1500000000")
    cleared["metadata"]["kubetee_operator_hold"] = False
    cleared["blocked"] = False
    await native.update_key_fn(
        request=request(cleared, metadata_hash(held["metadata"])),
        data=native.UpdateKeyRequest.model_validate(cleared),
        user_api_key_dict=caller,
        litellm_changed_by=None,
    )
    assert db.row.metadata["kubetee_operator_hold"] is False
    assert db.row.blocked is False
    assert db.row.metadata["gamma_v1_3"]["credit_units"] == "1500000000"


@pytest.mark.asyncio
async def test_a_gamma_request_needs_its_own_key_reservation_even_when_another_budget_object_would_reserve(
    monkeypatch,
):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    token = UserAPIKeyAuth(token="gamma-team-only-budget", team_id=GAMMA_TEAM, max_budget=None, spend=0.0)
    team = LiteLLM_TeamTableCachedObj(team_id=GAMMA_TEAM, max_budget=1000.0)

    with pytest.raises(Exception) as error:
        await reserve(monkeypatch, token, team_object=team)

    assert getattr(error.value, "max_budget", None) == 0


@pytest.mark.asyncio
async def test_a_reservation_without_this_keys_counter_is_not_accepted_for_a_gamma_request(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    token = UserAPIKeyAuth(token="gamma-other-counter", team_id=GAMMA_TEAM, max_budget=1000.0, spend=0.0)
    seen = AsyncMock(
        return_value={"reserved_cost": 0.017, "entries": [{"entity_type": "Team", "entity_id": GAMMA_TEAM}]}
    )
    seen.__signature__ = inspect.signature(guard._original_reserve)

    async def call():
        router, cache = await reservation_context(monkeypatch, token)
        monkeypatch.setattr(guard, "_original_reserve", seen)
        return await guard._gamma_scoped_reserve(
            request_body=dict(CHAT),
            route="/v1/chat/completions",
            llm_router=router,
            valid_token=token,
            team_object=None,
            user_object=None,
            prisma_client=None,
            user_api_key_cache=cache,
            proxy_logging_obj=SimpleNamespace(),
        )

    with pytest.raises(HTTPException) as error:
        await call()

    assert error.value.status_code == 503


# --- installation and its edge-visible signal ---------------------------------


def test_sitecustomize_installs_the_guard_without_the_health_callback(monkeypatch):
    import sys
    from unittest.mock import Mock

    guard = importlib.import_module("kubetee_gamma_credit_guard")
    install = Mock()
    monkeypatch.setattr(guard, "install", install)
    monkeypatch.setitem(sys.modules, "kubetee_gamma_credit_guard", guard)
    root = Path(__file__).resolve().parents[4]
    path = root / "tools/kubetee-litellm-overlay/sitecustomize.py"
    spec = importlib.util.spec_from_file_location("kubetee_sitecustomize_gamma_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    install.assert_called_once_with()


def test_guard_status_is_served_for_the_edge_and_reports_team_configuration(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    monkeypatch.setenv(TEAM_ENV, GAMMA_TEAM)
    client = TestClient(proxy_server.app)

    response = client.get(guard.GUARD_STATUS_PATH)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "installed": True,
        "version": guard.GUARD_VERSION,
        "team_configured": True,
    }
    monkeypatch.delenv(TEAM_ENV)
    assert client.get(guard.GUARD_STATUS_PATH).json()["team_configured"] is False


def test_reinstalling_the_guard_does_not_duplicate_its_status_route(monkeypatch):
    guard = importlib.import_module("kubetee_gamma_credit_guard")
    guard.install()
    guard.install()

    paths = [getattr(route, "path", None) for route in proxy_server.app.routes]
    assert paths.count(guard.GUARD_STATUS_PATH) == 1
    assert paths.index(guard.GUARD_STATUS_PATH) == 0
