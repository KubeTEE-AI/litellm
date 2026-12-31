# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A signed ``POST /key/generate`` with ``"agent": true``: the gateway makes this key itself.

The key service still decides whether the account may have it. It is asked with ``"approve_only": true`` and answers
with a refusal, which the caller gets unchanged, or with ``{"allow": true, "access_group_id": "<id>"}``. Of a yes
only the id is used, after a check of its form; an answer with any other field, or without one of these two, ends
the attempt. The gateway then builds the request from five fields of its own (``key_request``) and hands it to
LiteLLM's key function in this process. The value of the key is in the answer to the caller and nowhere else:
LiteLLM stores its hash.

The body of such a request holds ``key_alias`` and ``agent`` and nothing else. Every other body is forwarded to the
key service as it came. No key is made when the key service does not know ``approve_only``, or while LiteLLM is set
to write the keys it makes to a secret manager (``store_virtual_keys``; kubetee_privacy refuses that setting too) or
into its change records (``store_audit_logs`` with an enterprise license).
"""

import hashlib
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, NamedTuple

import httpx

Ask = Callable[[bytes], Awaitable[httpx.Response]]
MakeKey = Callable[[dict[str, Any]], Awaitable[Mapping[str, Any]]]

MARK = "kubetee_agent"  # as the key service reads it from the key's metadata
_ALIAS = re.compile(r"[A-Za-z0-9._-]{1,64}")
_ACCESS_GROUP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_LOG = logging.getLogger("kubetee.gamma.account_key")


class Answer(NamedTuple):
    status: int
    content: bytes
    content_type: str = "application/json"


class Refused(Exception):
    """The attempt ends here; ``answer`` is for the caller."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.answer = Answer(status, json.dumps({"error": {"code": code, "message": message}}).encode())


class AliasTaken(Exception):
    """LiteLLM has a key of this name already."""


def _no_key(message: str) -> Refused:
    return Refused(503, "unavailable", f"no key was made: {message}")


class _Fields(tuple[tuple[str, Any], ...]):
    """The names and values of one JSON object as they came, a name that is given twice included."""


def requested_alias(body: bytes) -> str | None:
    """The name of the key ``body`` asks the gateway to make, or None for a body that is forwarded as it came."""
    try:
        parsed = json.loads(body, object_pairs_hook=_Fields)
    except (ValueError, RecursionError):
        raise Refused(400, "invalid_request", "the body must be a JSON object") from None
    if not isinstance(parsed, _Fields) or not any(name == "agent" for name, _ in parsed):
        return None
    fields = dict(parsed)
    if len(fields) != len(parsed):
        raise Refused(400, "invalid_request", "a field is given twice")
    if set(fields) - {"key_alias", "agent"}:
        raise Refused(403, "forbidden", "a field is not allowed")
    if fields["agent"] is not True:
        raise Refused(400, "invalid_request", "agent must be true")
    alias = fields.get("key_alias")
    if not isinstance(alias, str) or _ALIAS.fullmatch(alias) is None:
        raise Refused(400, "invalid_request", "key_alias is not valid")
    return alias


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a field is given twice")
    return found


def approved_access_group(content: bytes) -> str:
    """The access group id in a yes. Any other answer is a ValueError."""
    answer = json.loads(content, object_pairs_hook=_unique)
    if not isinstance(answer, dict) or set(answer) != {"allow", "access_group_id"}:
        raise ValueError("the answer has other fields than a yes")
    group = answer["access_group_id"]
    if answer["allow"] is not True or not isinstance(group, str) or _ACCESS_GROUP_ID.fullmatch(group) is None:
        raise ValueError("the answer is not a yes")
    return group


def key_request(hotkey: str, alias: str, access_group_id: str) -> dict[str, Any]:
    """The whole request for the key. Nothing in it but ``access_group_id`` comes from the key service."""
    return {
        "team_id": hotkey,
        "key_alias": f"{hotkey}/{alias}",
        "models": ["no-default-models"],
        "access_group_ids": [access_group_id],
        "metadata": {MARK: True},
    }


def _does_not_know_the_question(response: httpx.Response) -> bool:
    """The refusal of a field by a key service from before ``approve_only``; the other two fields were checked here."""
    try:
        return response.status_code == 403 and response.json()["error"]["message"] == "a field is not allowed"
    except (ValueError, KeyError, TypeError):
        return False


async def account_key(hotkey: str, alias: str, ask: Ask, make_key: MakeKey | None) -> Answer:
    """Ask the key service, make the key, and give the caller the answer it gets for every new key."""
    if make_key is None:
        raise _no_key("this gateway cannot make keys")
    try:
        response = await ask(json.dumps({"key_alias": alias, "agent": True, "approve_only": True}).encode())
    except Exception as error:
        _LOG.warning("the key service did not answer: %s", type(error).__name__)
        raise _no_key("the key service did not answer") from None
    if _does_not_know_the_question(response):
        _LOG.error("no key was made: the key service does not know approve_only, update it first")
        raise _no_key("the key service cannot approve this request yet")
    if 400 <= response.status_code < 600:
        return Answer(
            response.status_code, response.content, response.headers.get("content-type", "application/json")
        )
    try:
        if response.status_code != 200:
            raise ValueError(f"status {response.status_code}")
        group = approved_access_group(response.content)
    except (ValueError, RecursionError):
        # The answer itself is not logged: it is not what it should be, so nobody knows what is in it.
        _LOG.error("no key was made: the key service answered with something else than a yes or a refusal")
        raise _no_key("the answer of the key service is not valid") from None
    request = key_request(hotkey, alias, group)
    try:
        made = await make_key(dict(request))
        reply = _reply(request, made)
    except AliasTaken:
        raise Refused(409, "alias_taken", "key alias already in use") from None
    except Exception as error:
        _LOG.error("the key was not made: %s", type(error).__name__)
        raise Refused(503, "unavailable", "key management is unavailable") from None
    _LOG.info("key made for %s, token %s", request["key_alias"], reply["token"][:12])
    return Answer(200, json.dumps({**reply, "key_alias": alias}).encode())


def _reply(request: Mapping[str, Any], made: Mapping[str, Any]) -> dict[str, Any]:
    """What the caller gets, once ``made`` is the key that was asked for."""
    key, token = made.get("key"), made.get("token_id")
    metadata = made.get("metadata")
    if (
        not isinstance(key, str)
        or not key.startswith("sk-")
        or token != hashlib.sha256(key.encode()).hexdigest()
        or any(made.get(name) != request[name] for name in ("team_id", "key_alias", "models", "access_group_ids"))
        or not isinstance(metadata, Mapping)
        or metadata.get(MARK) is not True
    ):
        raise RuntimeError("LiteLLM made another key than the one asked for")
    return {
        "key": key,
        "token": token,
        "expires": made.get("expires"),
        "max_budget": made.get("max_budget"),
        "models": [],  # "no-default-models" is a marker, not a model: the key has the models of its access group
    }


def assert_keys_are_not_stored() -> None:
    """LiteLLM can write the value of each new key to a secret manager and into its change records. It must not."""
    import litellm
    from litellm.proxy.management_helpers.audit_logs import is_audit_logging_enabled

    if getattr(litellm._key_management_settings, "store_virtual_keys", None):
        raise RuntimeError("key_management_settings.store_virtual_keys is on")
    if is_audit_logging_enabled():
        raise RuntimeError("store_audit_logs is on")


async def make_key(request: dict[str, Any]) -> Mapping[str, Any]:
    """LiteLLM's own ``/key/generate``, called in this process as the proxy administrator."""
    from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.key_management_endpoints import KeyAliasConflictError, generate_key_fn
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    assert_keys_are_not_stored()
    try:
        made = await generate_key_fn(
            data=GenerateKeyRequest(**request),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, user_id=litellm_proxy_admin_name
            ),
            litellm_changed_by=None,
            key_writer=None,
        )
    except KeyAliasConflictError:
        raise AliasTaken from None
    return made.model_dump(mode="json")
