# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The gateway makes the key of a signed request with ``"agent": true`` itself.

The requests are signed and go through the btauth/1 middleware. The key service is a stand-in that answers what a
case says; LiteLLM's own key function runs in this process against rows kept in memory.
"""

import asyncio
import hashlib
import io
import json
import logging
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools" / "kubetee-litellm-overlay"), str(Path(__file__).resolve().parent)]

import kubetee_gamma_account_key as account_key  # noqa: E402
import litellm  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from mcp_started_calls_support import NoDatabase  # noqa: E402
from test_kubetee_gamma_hotkey_auth import (  # noqa: E402
    RECONCILER_URL,
    SignedGatewayFixture,
    native_application,
    signed_call,
)

GROUP = "00000000-1111-4222-8333-444444444444"
YES = {"allow": True, "access_group_id": GROUP}
BODY = b'{"key_alias": "agent-261231-0a1b", "agent": true}'
HOTKEY = SignedGatewayFixture.caller.ss58_address
FIVE = {
    "team_id": HOTKEY,
    "key_alias": f"{HOTKEY}/agent-261231-0a1b",
    "models": ["no-default-models"],
    "access_group_ids": [GROUP],
    "metadata": {"kubetee_agent": True},
}


class Rows(NoDatabase):
    """The key table in memory; every other table answers nothing."""

    def __init__(self) -> None:
        self.keys: list[dict] = []
        self.fails: Exception | None = None
        self.db = _Tables(self)

    async def find_first(self, where: dict):
        await asyncio.sleep(0)
        return next((SimpleNamespace(**row) for row in self.keys if row["key_alias"] == where["key_alias"]), None)

    async def insert_data(self, data, table_name, **kwargs):
        assert table_name == "key"
        if self.fails is not None:
            raise self.fails
        row = {**data, "token": hashlib.sha256(data["token"].encode()).hexdigest()}
        self.keys.append(row)
        return SimpleNamespace(token=row["token"], litellm_budget_table=None, created_at=None, updated_at=None)

    def jsonify_object(self, data):
        return dict(data)


class _Tables(NoDatabase):
    def __init__(self, rows: Rows) -> None:
        self.litellm_verificationtoken = rows

    async def query_raw(self, *args):
        return []


@pytest.fixture
def rows(monkeypatch):
    kept = Rows()
    monkeypatch.setattr(proxy_server, "prisma_client", kept)
    monkeypatch.setattr(litellm, "_key_management_settings", None)
    return kept


class Made:
    """Stands where LiteLLM's key function stands; ``asked`` is what it was asked for."""

    def __init__(self, **changes: object) -> None:
        self.asked: list[dict] = []
        self.changes = changes

    async def __call__(self, request: dict) -> dict:
        self.asked.append(json.loads(json.dumps(request)))
        key = "sk-unit-made"
        return {**request, "key": key, "token_id": hashlib.sha256(key.encode()).hexdigest(), "expires": None,
                "max_budget": None, **self.changes}  # fmt: skip


async def ask(answer, body: bytes = BODY, make_key=account_key.make_key, fixture=None):
    fixture = fixture or SignedGatewayFixture()
    fixture.reconciler_response = (
        answer if isinstance(answer, (httpx.Response, Exception)) else httpx.Response(200, json=answer)
    )
    app = native_application(fixture, make_key=make_key)
    return await signed_call(fixture, app, "POST", "/key/generate", body), fixture


def code(response: httpx.Response) -> str:
    assert set(response.json()) == {"error"} and set(response.json()["error"]) == {"code", "message"}
    return response.json()["error"]["code"]


# --- a yes ---------------------------------------------------------------------------------------


async def test_the_gateway_asks_and_makes_the_key_itself(rows):
    response, fixture = await ask(YES)

    assert response.status_code == 200, response.text
    reply = response.json()
    assert set(reply) == {"key", "token", "key_alias", "expires", "max_budget", "models"}
    assert reply["key"].startswith("sk-")
    assert reply["token"] == hashlib.sha256(reply["key"].encode()).hexdigest()
    assert (reply["key_alias"], reply["models"]) == ("agent-261231-0a1b", [])
    (forwarded,) = fixture.forwarded
    assert str(forwarded.url) == f"{RECONCILER_URL}/v1/key-admin/generate"
    assert forwarded.headers["x-kubetee-gamma-hotkey"] == HOTKEY
    assert response.headers["x-kubetee-request-id"] == forwarded.headers["x-kubetee-request-id"]
    assert json.loads(forwarded.content) == {"key_alias": "agent-261231-0a1b", "agent": True, "approve_only": True}
    (row,) = rows.keys
    assert row["token"] == reply["token"]
    assert (row["team_id"], row["key_alias"]) == (HOTKEY, f"{HOTKEY}/agent-261231-0a1b")
    assert (row["models"], row["access_group_ids"]) == (["no-default-models"], [GROUP])
    assert json.loads(row["metadata"]) == {"kubetee_agent": True}
    assert row["max_budget"] is None and row["expires"] is None


async def test_the_request_for_the_key_has_five_fields_of_the_gateway(rows):
    made = Made()
    response, _ = await ask(YES, make_key=made)
    assert response.status_code == 200
    assert made.asked == [FIVE]


async def test_the_five_fields_are_all_that_litellm_is_given(rows, monkeypatch):
    from litellm.proxy.management_endpoints import key_management_endpoints as endpoints

    given = []
    original = endpoints.generate_key_fn

    async def generate_key_fn(**arguments):
        given.append(arguments["data"].model_dump(exclude_unset=True))
        return await original(**arguments)

    monkeypatch.setattr(endpoints, "generate_key_fn", generate_key_fn)
    response, _ = await ask(YES)
    assert response.status_code == 200
    assert given == [FIVE]


# --- anything but a yes --------------------------------------------------------------------------

OTHER_FIELDS = {
    "key": "sk-chosen-by-another",
    "send_invite_email": True,
    "auto_rotate": True,
    "metadata": {"logging": []},
    "max_budget": 1,
    "duration": "30d",
    "models": ["all-team-models"],
    "key_type": "management",
    "team_id": "another",
    "user_id": "another",
    "url": "https://elsewhere.invalid",
    "unknown": None,
}


@pytest.mark.parametrize("field", OTHER_FIELDS)
async def test_another_field_in_the_answer_ends_the_attempt(rows, field, caplog):
    made = Made()
    response, _ = await ask({**YES, field: OTHER_FIELDS[field]}, make_key=made)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert made.asked == [] and rows.keys == []
    assert "sk-chosen-by-another" not in caplog.text + response.text


@pytest.mark.parametrize(
    "answer",
    [
        {},
        [],
        "yes",
        None,
        {"allow": True},
        {"access_group_id": GROUP},
        {**YES, "allow": 1},
        {**YES, "allow": "true"},
        {**YES, "allow": False},
        {**YES, "access_group_id": None},
        {**YES, "access_group_id": ""},
        {**YES, "access_group_id": "*"},
        {**YES, "access_group_id": [GROUP]},
        {**YES, "access_group_id": GROUP + "\n"},
        {**YES, "access_group_id": "../x"},
        {**YES, "access_group_id": "a" * 129},
        {"key": "sk-made-elsewhere", "token": "a" * 64, "key_alias": "agent-261231-0a1b"},
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, content=b'{"allow": false, "allow": true, "access_group_id": "g"}'),
        httpx.Response(201, json=YES),
        httpx.Response(302, headers={"location": "https://elsewhere.invalid"}),
    ],
)
async def test_an_answer_that_is_not_a_yes_makes_no_key(rows, answer, caplog):
    made = Made()
    answer = answer if isinstance(answer, httpx.Response) else httpx.Response(200, content=json.dumps(answer).encode())
    response, _ = await ask(answer, make_key=made)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert "no key was made" in response.json()["error"]["message"]
    assert made.asked == []
    assert "sk-made-elsewhere" not in caplog.text + response.text


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, "unknown_account"),
        (409, "alias_taken"),
        (429, "limit_reached"),
        (429, "rate_limited"),
        (503, "unavailable"),
    ],
)
async def test_a_refusal_reaches_the_caller_unchanged(rows, status, error):
    body = {"error": {"code": error, "message": "as the key service says it"}}
    made = Made()
    response, _ = await ask(httpx.Response(status, json=body), make_key=made)
    assert (response.status_code, response.json()) == (status, body)
    assert made.asked == []


async def test_a_key_service_that_does_not_know_the_question_gets_no_key_made(rows, caplog):
    """The answer of the version before ``approve_only``."""
    made = Made()
    old = httpx.Response(403, json={"error": {"code": "forbidden", "message": "a field is not allowed"}})
    response, _ = await ask(old, make_key=made)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert response.json()["error"]["message"] == "no key was made: the key service cannot approve this request yet"
    assert made.asked == [] and rows.keys == []
    assert "update it first" in caplog.text


async def test_a_key_service_that_does_not_answer_gets_no_key_made(rows):
    made = Made()
    response, _ = await ask(httpx.ConnectError("refused"), make_key=made)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert made.asked == []


# --- the body ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b'{"key_alias": "a", "agent": true, "max_budget": 5}', 403),
        (b'{"key_alias": "a", "agent": true, "duration": "30d"}', 403),
        (b'{"key_alias": "a", "agent": true, "models": []}', 403),
        (b'{"key_alias": "a", "agent": true, "approve_only": true}', 403),
        (b'{"key_alias": "a", "\\u0061gent": true, "models": []}', 403),
        (b'{"key_alias": "a", "agent": false}', 400),
        (b'{"key_alias": "a", "agent": 1}', 400),
        (b'{"key_alias": "a", "agent": null}', 400),
        (b'{"key_alias": "a", "agent": false, "agent": true}', 400),
        (b'{"key_alias": "a", "key_alias": "b", "agent": true}', 400),
        (b'{"agent": true}', 400),
        (b'{"key_alias": "a/b", "agent": true}', 400),
        (b'{"key_alias": "", "agent": true}', 400),
        (b'{"key_alias": "a\\n", "agent": true}', 400),
        (b'{"key_alias": 5, "agent": true}', 400),
        (b'{"key_alias": "a", "agent": true', 400),
        (b"[" * 200_000, 400),
        ('{"key_alias": "a", "agent": true, "models": []}'.encode("utf-16"), 403),
        (b"\xef\xbb\xbf" + b'{"key_alias": "a", "agent": true, "models": []}', 403),
    ],
)
async def test_a_body_with_anything_else_is_refused_before_anyone_is_asked(rows, body, status):
    made = Made()
    response, fixture = await ask(YES, body=body, make_key=made)
    assert response.status_code == status, response.text
    assert code(response) == {400: "invalid_request", 403: "forbidden"}[status]
    assert fixture.forwarded == [] and made.asked == []


@pytest.mark.parametrize(
    "body",
    [
        b'{"key_alias":"laptop"}',
        b'{"key_alias":"laptop","max_budget":1.5,"duration":"30d","models":["m"]}',
        b'{"key_alias":"laptop","approve_only":true}',
        b'{"metadata":{"agent":true}}',
        b'["agent"]',
        b"5",
        b"",
    ],
)
async def test_every_other_body_is_forwarded_as_it_came(rows, body):
    made = Made()
    answer = httpx.Response(200, json={"key": "sk-made-by-the-key-service", "token": "a" * 64})
    response, fixture = await ask(answer, body=body, make_key=made)
    assert response.status_code == 200
    assert response.json()["key"] == "sk-made-by-the-key-service"
    assert fixture.forwarded[0].content == (body or b"{}")
    assert made.asked == []


# --- making it -----------------------------------------------------------------------------------


async def test_a_name_that_is_taken_is_a_409(rows):
    assert (await ask(YES))[0].status_code == 200
    response, _ = await ask(YES)
    assert (response.status_code, code(response)) == (409, "alias_taken")
    assert len(rows.keys) == 1


async def test_two_requests_at_once_with_one_name_make_one_key(rows):
    """The key service says yes once: its own test and the test of the pair show that."""
    fixture = SignedGatewayFixture()
    second = SignedGatewayFixture()
    taken = {"error": {"code": "alias_taken", "message": "key alias already in use"}}
    answers = await asyncio.gather(ask(YES, fixture=fixture), ask(httpx.Response(409, json=taken), fixture=second))
    assert sorted(response.status_code for response, _ in answers) == [200, 409]
    assert len(rows.keys) == 1


async def test_a_stop_between_the_yes_and_the_key_leaves_nothing_behind(rows):
    async def stopped(request):
        raise asyncio.CancelledError

    with pytest.raises(BaseException):  # noqa: B017  # the client's transport may wrap it
        await ask(YES, make_key=stopped)
    assert rows.keys == []
    assert (await ask(YES))[0].status_code == 200
    assert len(rows.keys) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"key": "not-a-key"},
        {"key": None},
        {"token_id": "a" * 64},
        {"team_id": "another"},
        {"key_alias": "another"},
        {"models": []},
        {"access_group_ids": []},
        {"metadata": {}},
        {"metadata": None},
        {"metadata": {"kubetee_agent": 1}},
    ],
)
async def test_another_key_than_the_one_asked_for_is_not_given_out(rows, changes):
    response, _ = await ask(YES, make_key=Made(**changes))
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert "sk-" not in response.text


async def test_a_gateway_without_a_way_to_make_keys_asks_nobody(rows):
    response, fixture = await ask(YES, make_key=None)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert fixture.forwarded == []


@pytest.mark.parametrize("place", ["a secret manager", "the change records"])
async def test_no_key_is_made_while_litellm_would_write_its_value_down(rows, monkeypatch, place):
    from litellm.types.secret_managers.main import KeyManagementSettings

    if place == "a secret manager":
        monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(store_virtual_keys=True))
    else:
        monkeypatch.setattr(litellm, "store_audit_logs", True)
        monkeypatch.setattr(proxy_server, "premium_user", True)
    response, _ = await ask(YES)
    assert (response.status_code, code(response)) == (503, "unavailable")
    assert rows.keys == []


# --- where the key is not ------------------------------------------------------------------------


def everything_said(caplog) -> tuple[io.StringIO, list[logging.Logger]]:
    loggers = [logging.getLogger(name) for name in list(logging.root.manager.loggerDict)]
    for logger in loggers:
        caplog.set_level(logging.DEBUG, logger=logger.name)
    return io.StringIO(), loggers


@pytest.mark.parametrize("fails", [None, RuntimeError("the database is gone")])
async def test_the_key_is_in_no_log_line(rows, monkeypatch, caplog, fails):
    """At debug level too, which the gateway never uses, with the key's value chosen here."""
    from litellm.proxy.management_endpoints import key_management_endpoints as endpoints

    monkeypatch.setattr(endpoints.secrets, "token_urlsafe", lambda size=None: "unit-value-of-the-key")
    out, _ = everything_said(caplog)
    rows.fails = fails
    with redirect_stdout(out), redirect_stderr(out):
        response, _ = await ask(YES)
        await asyncio.sleep(0.2)  # what LiteLLM does after the answer
    said = out.getvalue() + caplog.text
    assert "unit-value-of-the-key" not in said
    if fails is None:
        assert response.json()["key"] == "sk-unit-value-of-the-key"
        assert response.json()["token"] not in said.replace(response.json()["token"][:12], "")
        assert any("key made for" in line for line in caplog.messages)
    else:
        assert (response.status_code, code(response)) == (503, "unavailable")
        assert "unit-value-of-the-key" not in response.text


async def test_the_key_is_in_no_cache(rows, monkeypatch):
    written = []

    class Cache:
        def __getattr__(self, name):
            async def record(*args, **kwargs):
                written.append(repr((name, args, kwargs)))

            return record

    monkeypatch.setattr(proxy_server, "user_api_key_cache", Cache())
    monkeypatch.setattr(proxy_server, "redis_usage_cache", Cache())
    response, _ = await ask(YES)
    await asyncio.sleep(0.2)
    assert response.status_code == 200
    assert not [entry for entry in written if response.json()["key"] in entry]
