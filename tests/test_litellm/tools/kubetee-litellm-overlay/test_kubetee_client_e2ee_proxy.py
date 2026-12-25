# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-to-gateway encryption on the real proxy application.

The real LiteLLM proxy app with every overlay hook as the image registers them
(``sitecustomize``), ``KUBETEE_CLIENT_E2EE=on``, the real router, and a local
model backend that records what it is sent. Each case is sent twice, plain and
encrypted: the gateway must treat the decrypted request like the plain one
(authentication, the content filter on a row, routing, usage, cost, the proof),
and the two answers must be the same once the encrypted one is opened.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The setting and the key file, as the pod spec and the entrypoint give them: before the overlay loads.
os.environ["KUBETEE_CLIENT_E2EE"] = "on"
# The key file must be on a memory file system, and here the real check reads the container's real
# mount table: /dev/shm is tmpfs in the container these tests run in, as the pod's TLS directory is.
_MEMORY = Path("/dev/shm")
assert _MEMORY.is_dir(), "run with .github/scripts/kubetee-overlay-tests.sh: /dev/shm is the memory file system used here"
os.environ["KUBETEE_CLIENT_E2EE_KEY_FILE"] = str(Path(tempfile.mkdtemp(prefix="kubetee-e2ee-", dir=_MEMORY)) / "client-e2ee.key")

from content_filter_support import MASTER_KEY, Backend, call, load_overlay  # noqa: E402

load_overlay()

import client_e2ee_support as s  # noqa: E402
import kubetee_client_e2ee as gateway  # noqa: E402

assert gateway.main() == 0  # the entrypoint's key step

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.guardrails import guardrail_registry  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

SECRET = "AKIAIOSFODNN7EXAMPLE"  # AWS's documented example key id
MASKED = "maskedcodename"
FILTER = "outside-content-filter"
GUARDED = "outside/guarded"
PLAIN = "outside/plain"
DOWN = "inside/down"
TEXT = "a lighthouse at dusk, plan 4711"

BACKEND = Backend()


class Usage(CustomLogger):
    """What the gateway's own accounting is handed for each call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        logged = kwargs.get("standard_logging_object") or {}
        self.calls.append(
            {
                "model_group": logged.get("model_group"),
                "model_id": logged.get("model_id"),
                "prompt_tokens": logged.get("prompt_tokens"),
                "completion_tokens": logged.get("completion_tokens"),
                "total_tokens": logged.get("total_tokens"),
                "response_cost": logged.get("response_cost"),
                "call_type": logged.get("call_type"),
                "status": logged.get("status"),
            }
        )


# One instance for the file: LiteLLM keeps the callbacks it has seen.
USAGE = Usage()


@pytest.fixture
def proxy(monkeypatch):
    BACKEND.calls.clear()
    USAGE.calls.clear()
    handler = guardrail_registry.InMemoryGuardrailHandler()
    usage = USAGE
    monkeypatch.setattr(litellm, "callbacks", [usage])
    monkeypatch.setattr(guardrail_registry, "IN_MEMORY_GUARDRAIL_HANDLER", handler)
    handler.initialize_guardrail(
        {
            "guardrail_id": "g-1",
            "guardrail_name": FILTER,
            "litellm_params": {
                "guardrail": "litellm_content_filter",
                "mode": "pre_call",
                "patterns": [{"pattern_type": "prebuilt", "pattern_name": "aws_access_key", "action": "BLOCK"}],
                "blocked_words": [{"keyword": MASKED, "action": "MASK"}],
            },
        },
        source="db",
    )
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                # A row outside the TEE fleet, with the content filter on it.
                BACKEND.row(GUARDED, "row-guarded", tags=["origin=saygm"], guardrails=[FILTER], input_cost_per_token=0.001),
                BACKEND.row(PLAIN, "row-plain", tags=["origin=saygm"], input_cost_per_token=0.002),
                BACKEND.row(DOWN, "row-down", tags=["origin=saygm"], prefix="down"),
            ],
            num_retries=0,
        ),
    )
    return usage


def _chat(text: str, model: str, **more: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], **more}


def _auth(key: str | None) -> dict[str, str]:
    return {} if key is None else {"Authorization": f"Bearer {key}"}


async def _send(content: bytes, headers: dict[str, str]) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post(s.PATH, content=content, headers=headers)


async def _plain(payload: Any, *, key: str | None = MASTER_KEY, **headers: str) -> httpx.Response:
    return await _send(json.dumps(payload).encode(), {**_auth(key), "Content-Type": "application/json", **headers})


async def _encrypted(payload: Any, *, key: str | None = MASTER_KEY, **headers: str) -> s.Opened:
    pod = gateway.pod_key()
    document, content_key = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    response = await _send(document, {**_auth(key), "Content-Type": s.CONTENT_TYPE, **headers})
    # Nothing of the request or of the answer is readable on the wire.
    for readable in (b"lighthouse", b"4711", b"hello", b"error", SECRET.encode(), MASKED.encode(), b"outside/"):
        assert readable not in response.content, readable
    assert response.headers["x-kubetee-e2ee"] == s.VERSION
    return s.open_http_response(response, content_key)


_VOLATILE = re.compile(rb'"(request_id|created)":\s*("[0-9a-f-]+"|[0-9]+)')


def _stable(body: bytes) -> bytes:
    """A body without the members that differ from one call to the next."""
    return _VOLATILE.sub(b"", body)


# What the application in the middle bills and routes on: the same for both forms of a call.
BILLING = (
    "x-litellm-model-group",
    "x-litellm-model-id",
    "x-litellm-response-cost",
    "x-litellm-response-cost-input",
    "x-litellm-response-cost-output",
    "x-litellm-key-spend",
    "x-litellm-attempted-retries",
    "x-litellm-attempted-fallbacks",
)


async def _both(usage: Usage, payload: Any, *, key: str | None = MASTER_KEY) -> tuple[httpx.Response, s.Opened]:
    """One call plain and once more encrypted; asserts that the two were handled alike."""
    BACKEND.calls.clear()
    usage.calls.clear()
    plain = await _plain(payload, key=key)
    await _settled(usage, plain.status_code)
    plain_backend, plain_usage = list(BACKEND.calls), list(usage.calls)

    BACKEND.calls.clear()
    usage.calls.clear()
    opened = await _encrypted(payload, key=key)
    await _settled(usage, opened.status)

    assert opened.http_status == opened.status == plain.status_code
    assert opened.content_type == plain.headers.get("content-type")
    assert _stable(opened.body) == _stable(plain.content)
    assert BACKEND.calls == plain_backend  # the provider was sent the same bytes, or nothing, both times
    assert usage.calls == plain_usage  # and the gateway accounted the same call
    for name in BILLING:
        assert opened.clear_headers.get(name) == plain.headers.get(name), name
    return plain, opened


async def _settled(usage: Usage, status: int) -> None:
    """The accounting callback runs after the answer is sent: wait for it."""
    if status != 200:
        await asyncio.sleep(0.2)
        return
    for _ in range(200):
        if usage.calls:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the gateway accounted nothing for an answered call")


def _chat_calls() -> list[dict[str, Any]]:
    return [json.loads(body) for _, path, body in BACKEND.calls if path.endswith("/chat/completions")]


# --- installed on the real application -------------------------------------------------------------------


def test_the_real_application_carries_the_middleware_where_the_start_check_wants_it(proxy):
    assert gateway.assert_installed(proxy_server.app) == f"client E2EE on, key {gateway.pod_key().kid}"
    assert gateway.assert_installed() == f"client E2EE on, key {gateway.pod_key().kid}"
    names = [middleware.cls.__name__ for middleware in proxy_server.app.user_middleware]
    assert names.count("ClientE2EEMiddleware") == 1
    assert names.index("ErrorTextMiddleware") < names.index("ClientE2EEMiddleware")


@on_module_loop
async def test_an_answer_is_the_plain_answer_and_is_accounted_the_same(proxy):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN))
    assert plain.status_code == 200 and json.loads(opened.body)["choices"][0]["message"]["content"] == "hello"
    assert _chat_calls() == [{"model": "backend", "messages": [{"role": "user", "content": TEXT}]}]
    assert proxy.calls[0]["model_group"] == PLAIN and proxy.calls[0]["total_tokens"] == 2
    assert proxy.calls[0]["response_cost"] == pytest.approx(0.002)
    assert opened.clear_headers["x-litellm-response-cost"] == "0.002"


@on_module_loop
async def test_a_stream_is_the_plain_stream_and_is_accounted_the_same(proxy):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN, stream=True))
    assert plain.status_code == 200 and opened.content_type.startswith("text/event-stream")
    assert opened.body.endswith(b"data: [DONE]\n\n") and b'"content":"hello"' in opened.body
    assert _chat_calls()[0]["stream"] is True
    assert len(proxy.calls) == 1 and proxy.calls[0]["model_group"] == PLAIN


@on_module_loop
@pytest.mark.parametrize("key", ["sk-not-a-key", None], ids=["a wrong key", "no key"])
async def test_authentication_runs_on_the_authorization_header_as_for_a_plain_call(proxy, key):
    plain, opened = await _both(proxy, _chat(TEXT, PLAIN), key=key)
    assert plain.status_code == 401 and json.loads(opened.body)["error"]["type"] == "auth_error"
    assert BACKEND.calls == [] and proxy.calls == []


@on_module_loop
async def test_the_content_filter_of_a_row_blocks_an_encrypted_request_like_a_plain_one(proxy):
    plain, opened = await _both(proxy, _chat(f"use {SECRET} now", GUARDED))
    assert plain.status_code == 400
    error = json.loads(opened.body)["error"]
    assert "aws_access_key" in error["message"] and SECRET not in opened.body.decode()
    assert BACKEND.calls == []


@on_module_loop
async def test_the_content_filter_of_a_row_masks_in_an_encrypted_request_like_in_a_plain_one(proxy):
    plain, _ = await _both(proxy, _chat(f"the {MASKED} lighthouse", GUARDED))
    assert plain.status_code == 200
    sent = _chat_calls()[0]["messages"][0]["content"]
    assert MASKED not in sent and "lighthouse" in sent


@on_module_loop
async def test_a_clean_request_passes_the_content_filter_in_both_forms(proxy):
    plain, _ = await _both(proxy, _chat(TEXT, GUARDED))
    assert plain.status_code == 200 and _chat_calls()[0]["messages"][0]["content"] == TEXT
    assert proxy.calls[0]["model_group"] == GUARDED and proxy.calls[0]["response_cost"] == pytest.approx(0.001)


@on_module_loop
@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (_chat(TEXT, DOWN), 500),
        (_chat(TEXT, "no/such-model"), 400),
        ({"model": PLAIN}, 400),
        (["not", "a", "chat"], None),
    ],
    ids=["the provider fails", "an unknown model", "no messages", "not an object"],
)
async def test_an_error_is_the_plain_error_encrypted(proxy, payload, status):
    plain, opened = await _both(proxy, payload)
    assert plain.status_code >= 400 and (status is None or plain.status_code == status), plain.text
    assert b"error" in opened.body or b"detail" in opened.body


@on_module_loop
async def test_a_replayed_request_is_refused_by_the_real_application(proxy):
    pod = gateway.pod_key()
    document, content_key = s.seal_request(
        json.dumps(_chat(TEXT, PLAIN)).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    headers = {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}
    first = await _send(document, headers)
    again = await _send(document, headers)
    assert s.open_http_response(first, content_key).status == 200
    assert again.status_code == 400 and again.json()["error"]["code"] == gateway.CODE_REPLAY
    assert again.headers["x-kubetee-e2ee-error"] == gateway.CODE_REPLAY and "x-kubetee-e2ee" not in again.headers
    assert again.json()["error"]["message"] == gateway.REFUSALS[gateway.CODE_REPLAY][1]
    assert len(_chat_calls()) == 1


@on_module_loop
async def test_a_request_for_a_key_this_instance_does_not_hold_gets_the_refusal_before_authentication(proxy, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    stranger = gateway.PodKey.from_private(X25519PrivateKey.generate())
    document, _ = s.seal_request(b"{}", {stranger.kid: stranger.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())))
    # No API key and no nonce: the refusal still comes, without an attestation and without a provider call.
    response = await _send(document, {"Content-Type": s.CONTENT_TYPE})
    assert response.status_code == 409 and response.json()["error"]["code"] == gateway.CODE_KEY_UNKNOWN
    assert "attestation" not in response.json() and "attestation_error" in response.json()
    assert BACKEND.calls == []


@on_module_loop
async def test_a_query_string_cannot_change_the_model_of_an_encrypted_request(proxy):
    """The route takes ``model`` from the query before the body: a plain request shows it, an encrypted one is refused."""
    pod = gateway.pod_key()
    payload = _chat("a lighthouse keeper counts ships", PLAIN)
    before = len(_chat_calls())
    plain = await call("POST", f"/v1/chat/completions?model={GUARDED}", json=payload)
    assert plain.status_code == 200 and plain.headers["x-litellm-model-group"] == GUARDED
    assert len(_chat_calls()) == before + 1
    document, _ = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        refused = await client.post(
            f"/v1/chat/completions?model={GUARDED}",
            content=document,
            headers={**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE},
        )
    assert refused.status_code == 400 and refused.json()["error"]["code"] == gateway.CODE_MALFORMED
    assert refused.headers["x-kubetee-e2ee-error"] == gateway.CODE_MALFORMED
    assert len(_chat_calls()) == before + 1
    # The same document without the query is accepted: the refusal ran nothing and recorded nothing.
    accepted = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE})
    assert accepted.status_code == 200 and accepted.headers["x-litellm-model-group"] == PLAIN


@on_module_loop
async def test_other_routes_refuse_the_content_type_and_plain_requests_on_them_are_untouched(proxy):
    pod = gateway.pod_key()
    document, _ = s.seal_request(b"{}", {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())))
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        for path in ("/v1/embeddings", "/v1/responses", "/chat/completions", "/key/generate"):
            refused = await client.post(path, content=document, headers={**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE})
            assert refused.status_code == 415 and refused.json()["error"]["code"] == gateway.CODE_ROUTE, path
    embeddings = await call("POST", "/v1/embeddings", json={"model": PLAIN, "input": "a lighthouse"})
    assert embeddings.status_code == 200 and "x-kubetee-e2ee" not in embeddings.headers
    assert BACKEND.calls[-1][1].endswith("/embeddings")


@on_module_loop
async def test_the_gateway_logs_nothing_of_an_encrypted_call_that_it_does_not_log_of_a_plain_one(proxy, caplog):
    caplog.set_level(logging.INFO, logger="LiteLLM Proxy")
    pod = gateway.pod_key()
    payload = _chat(f"use {SECRET} now, plan 4711", GUARDED)
    document, content_key = s.seal_request(
        json.dumps(payload).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    nonce = s.random_nonce()
    response = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE, "X-KubeTEE-E2EE-Nonce": nonce})
    assert s.open_http_response(response, content_key).status == 400
    text = "\n".join(record.getMessage() for record in caplog.records)
    envelope = json.loads(document)
    for secret in (SECRET, "4711", content_key.hex(), s.b64u(content_key), nonce, envelope["ct"][:40], envelope["recipients"][0]["wk"]):
        assert secret not in text


# --- the key's own settings: budget, allowed models, aliases ---------------------------------------------------------

BUDGET_KEY = "sk-e2ee-test-over-budget"
ALLOW_KEY = "sk-e2ee-test-one-model"
ALIAS_KEY = "sk-e2ee-test-alias"
TEAM_ALIAS_KEY = "sk-e2ee-test-team-alias"


class _NoDatabase:
    """Stands where the database client stands, so that keys are looked up at all; every call answers nothing."""

    def __getattr__(self, name: str) -> "_NoDatabase":
        return _NoDatabase()

    async def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None


@pytest.fixture
async def keys(proxy, monkeypatch):
    """Four virtual keys, where the proxy keeps the keys it has read: one over its budget, one allowed a single
    model, one with a model alias, one whose team has a model alias. The budget refusal has the status both
    gateways configure."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import hash_token
    from litellm.redis.stores.auth_cache import AuthObject

    monkeypatch.setattr(proxy_server, "prisma_client", _NoDatabase())
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 402)
    for key, fields in {
        BUDGET_KEY: {"max_budget": 0.001, "spend": 0.5},
        ALLOW_KEY: {"models": [PLAIN]},
        ALIAS_KEY: {"aliases": {PLAIN: GUARDED}},
        # Where the proxy's key lookup puts the aliases of the key's team.
        TEAM_ALIAS_KEY: {"team_model_aliases": {PLAIN: GUARDED}},
    }.items():
        token = hash_token(key)
        await proxy_server.user_api_key_cache.async_set_cache(
            key=AuthObject.virtual_key(token), value=UserAPIKeyAuth(token=token, **fields)
        )
    return proxy


@on_module_loop
async def test_a_key_over_its_budget_is_refused_the_same_in_both_forms(keys):
    plain, opened = await _both(keys, _chat(TEXT, PLAIN), key=BUDGET_KEY)
    assert plain.status_code == 402 and json.loads(opened.body)["error"]["type"] == "budget_exceeded"
    assert "Budget has been exceeded" in json.loads(opened.body)["error"]["message"]
    assert BACKEND.calls == [] and keys.calls == []


@on_module_loop
async def test_the_budget_refusal_of_the_real_proxy_is_what_btauth_maps_and_it_maps_it_on_the_plaintext(keys):
    """btauth/1 leaves its mapping on the scope; the layer applies it to the real proxy's real refusal, before
    encryption. (The real btauth/1 middleware around the layer is in ``test_kubetee_client_e2ee_btauth.py``.)"""
    import kubetee_gamma_hotkey_auth as hotkey_auth

    plain = await _plain(_chat(TEXT, PLAIN), key=BUDGET_KEY)
    assert plain.status_code == 402
    assert hotkey_auth.is_native_refusal(402, plain.content, [(b"content-type", b"application/json")])

    async def through_btauth(scope, receive, send):
        marked = {**scope, hotkey_auth.NATIVE_RESPONSE_SCOPE_KEY: hotkey_auth._native_response_send}
        await proxy_server.app(marked, receive, send)

    pod = gateway.pod_key()
    document, content_key = s.seal_request(
        json.dumps(_chat(TEXT, PLAIN)).encode(), {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time()))
    )
    transport = httpx.ASGITransport(app=through_btauth, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        response = await client.post(s.PATH, content=document, headers={**_auth(BUDGET_KEY), "Content-Type": s.CONTENT_TYPE})
    opened = s.open_http_response(response, content_key)
    assert response.status_code == opened.status == 402
    assert json.loads(opened.body)["error"] == "insufficient_balance"
    assert b"Budget" not in opened.body and b"insufficient_balance" not in response.content
    assert response.headers["x-litellm-call-id"] and BACKEND.calls == []


@on_module_loop
async def test_the_models_a_key_may_call_are_enforced_the_same_in_both_forms(keys):
    allowed, _ = await _both(keys, _chat(TEXT, PLAIN), key=ALLOW_KEY)
    assert allowed.status_code == 200 and len(_chat_calls()) == 1
    refused, opened = await _both(keys, _chat(TEXT, GUARDED), key=ALLOW_KEY)
    assert refused.status_code == 403 and json.loads(opened.body)["error"]["type"] == "key_model_access_denied"
    assert BACKEND.calls == [] and keys.calls == []


@on_module_loop
async def test_a_model_alias_on_the_key_changes_the_model_and_the_encrypted_part_says_which_one_answered(keys):
    """The key belongs to whoever adds ``Authorization``. An alias on it sends the model name of the request to
    another model, and the ``model`` of the answer still says the name the request used: a plain call shows it.
    The encrypted part therefore names the model group and the row that answered."""
    plain, opened = await _both(keys, _chat(TEXT, PLAIN), key=ALIAS_KEY)
    assert plain.status_code == 200 and plain.headers["x-litellm-model-group"] == GUARDED
    assert json.loads(opened.body)["model"] == PLAIN  # the answer keeps the name that was asked for
    assert opened.sealed_headers["x-litellm-model-group"] == GUARDED != PLAIN
    assert opened.sealed_headers["x-litellm-model-id"] == "row-guarded"
    assert keys.calls[0]["model_group"] == GUARDED
    # Without an alias the copy names the model that was asked for.
    _, direct = await _both(keys, _chat(TEXT, PLAIN), key=ALLOW_KEY)
    assert direct.sealed_headers["x-litellm-model-group"] == PLAIN and direct.sealed_headers["x-litellm-model-id"] == "row-plain"


@on_module_loop
async def test_a_model_alias_on_the_team_of_the_key_changes_the_model_and_the_encrypted_part_says_so(keys):
    """A team's alias does what a key's alias does, for every key of the team: whoever manages the team of
    the key that is added to the request decides which model a model name leads to. The alias stands where
    the proxy's key lookup puts it (``team_model_aliases`` on the key it read); the lookup of the team in the
    database is not part of this test."""
    plain, opened = await _both(keys, _chat(TEXT, PLAIN), key=TEAM_ALIAS_KEY)
    assert plain.status_code == 200 and plain.headers["x-litellm-model-group"] == GUARDED
    assert json.loads(opened.body)["model"] == PLAIN  # the answer keeps the name that was asked for
    assert opened.sealed_headers["x-litellm-model-group"] == GUARDED != PLAIN
    assert opened.sealed_headers["x-litellm-model-id"] == "row-guarded"
    assert keys.calls[0]["model_group"] == GUARDED


@on_module_loop
@pytest.mark.parametrize(
    "header",
    [{"x-litellm-team-id": "another-team"}, {"x-litellm-agent-id": "another-agent"}, {"x-litellm-model": GUARDED}],
    ids=["a team id", "an agent id", "a model header"],
)
async def test_a_request_header_does_not_change_the_model_or_the_content(proxy, header):
    """What the application in the middle can add in clear beside ``Authorization``: the same model is called
    with the same bytes, plain and encrypted, with the header and without it."""
    BACKEND.calls.clear()
    without = await _plain(_chat(TEXT, PLAIN))
    plain = await _plain(_chat(TEXT, PLAIN), **header)
    opened = await _encrypted(_chat(TEXT, PLAIN), **header)
    assert without.status_code == plain.status_code == opened.status == 200
    assert BACKEND.calls[0] == BACKEND.calls[1] == BACKEND.calls[2] and len(BACKEND.calls) == 3
    for answer in (without.headers, plain.headers, opened.clear_headers, opened.sealed_headers):
        assert answer["x-litellm-model-group"] == PLAIN and answer["x-litellm-model-id"] == "row-plain"


# --- a fallback of the router ----------------------------------------------------------------------------------------


@on_module_loop
async def test_a_router_fallback_to_another_row_is_the_same_in_both_forms(proxy, monkeypatch):
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                BACKEND.row(DOWN, "row-down", tags=["origin=saygm"], prefix="down"),
                BACKEND.row(PLAIN, "row-plain", tags=["origin=saygm"], input_cost_per_token=0.002),
            ],
            fallbacks=[{DOWN: [PLAIN]}],
            num_retries=0,
        ),
    )
    plain, opened = await _both(proxy, _chat(TEXT, DOWN))
    assert plain.status_code == 200 and json.loads(opened.body)["choices"][0]["message"]["content"] == "hello"
    # The failing row was tried, then the other one: the same two calls for the encrypted request.
    assert [path.split("/")[1] for _, path, _ in BACKEND.calls] == ["down", "ok"]
    assert opened.clear_headers["x-litellm-attempted-fallbacks"] == plain.headers["x-litellm-attempted-fallbacks"] == "1"
    assert opened.clear_headers["x-litellm-model-id"] == plain.headers["x-litellm-model-id"] == "row-plain"
    # The row that answered, where the application in the middle cannot change it.
    assert opened.sealed_headers["x-litellm-model-id"] == "row-plain"
    assert opened.sealed_headers["x-litellm-model-group"] == plain.headers["x-litellm-model-group"]
    assert len(proxy.calls) == 1 and proxy.calls[0]["model_id"] == "row-plain"


# --- a compressed request ---------------------------------------------------------------------------------------------


@on_module_loop
async def test_what_a_content_encoding_does_to_an_encrypted_request_on_the_real_application(proxy):
    """The proxy's decompression middleware sits outside every overlay middleware and removes the
    ``Content-Encoding`` it handles, so the layer's own refusal fires only for the encodings the proxy leaves:

    - ``gzip`` on a gzip body: the proxy decodes it and the layer reads the document;
    - ``gzip`` on a body that is not gzip: the proxy removes the header and the layer reads the body as it is;
    - an encoding the proxy does not decode (``br``, an unknown name, two encodings): the header reaches the
      layer, which refuses the request with its own code.
    """
    import gzip

    names = [middleware.cls.__name__ for middleware in proxy_server.app.user_middleware]
    assert names.index("RequestBodyDecompressionMiddleware") < names.index("ClientE2EEMiddleware")
    pod = gateway.pod_key()
    public = {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}
    headers = {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}

    def sealed() -> tuple[bytes, bytes]:
        return s.seal_request(json.dumps(_chat(TEXT, PLAIN)).encode(), public, ts=str(int(time.time())))

    before = len(_chat_calls())
    document, content_key = sealed()
    decoded = await _send(gzip.compress(document), {**headers, "Content-Encoding": "gzip"})
    assert s.open_http_response(decoded, content_key).status == 200 and len(_chat_calls()) == before + 1

    document, content_key = sealed()
    as_it_is = await _send(document, {**headers, "Content-Encoding": "gzip"})
    assert s.open_http_response(as_it_is, content_key).status == 200 and len(_chat_calls()) == before + 2

    for encoding in ("br", "x-unknown", "gzip, br"):
        document, _ = sealed()
        refused = await _send(document, {**headers, "Content-Encoding": encoding})
        assert refused.status_code == 400 and refused.json()["error"]["code"] == gateway.CODE_MALFORMED, encoding
        assert refused.headers["x-kubetee-e2ee-error"] == gateway.CODE_MALFORMED and "x-kubetee-e2ee" not in refused.headers
    assert len(_chat_calls()) == before + 2


@on_module_loop
async def test_the_size_limit_applies_to_the_decoded_document(proxy):
    import gzip

    large = gzip.compress(b'{"v":"' + b"A" * (gateway.MAX_ENVELOPE + 1) + b'"}')
    assert len(large) < gateway.MAX_ENVELOPE // 100
    refused = await _send(large, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE, "Content-Encoding": "gzip"})
    assert refused.status_code == 413 and "x-kubetee-e2ee" not in refused.headers


# --- a miss, with the gateway's real attestation code -------------------------------------------------------------------


@on_module_loop
async def test_a_miss_carries_the_attestation_the_real_attestation_code_makes(proxy, monkeypatch):
    """The 409 path end to end: the real ``get_attestation_payload`` lists the pod key in the keyset and binds
    the nonce of the request, and the answer passes every middleware of the real application whole. Only the
    call to the hardware is replaced, by a quote larger than the error text buffer."""
    import base64

    import kubetee_attestation as ka
    import kubetee_ear
    import kubetee_error_text
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    quote = "Q" * (kubetee_error_text.BUFFER_MAX + 4096)
    minted: list[str] = []

    async def evidence(runtime_data: str) -> dict[str, str]:
        minted.append(runtime_data)
        return {"fake": "raw"}

    monkeypatch.setattr(ka, "TEE_TYPE", "tdx")
    monkeypatch.setattr(ka, "_pod_name", lambda: "pod-test")
    monkeypatch.setattr(ka, "_aa_get_evidence", evidence)
    monkeypatch.setattr(ka, "_hardware_evidence", lambda raw, report_data: {"quote": quote})
    monkeypatch.setattr(ka, "_read_tls_cert_pem", lambda: ka.kubetee_ephemeral.boot_key(ka._TLS_DOMAIN).cert_pem)
    monkeypatch.setattr(kubetee_ear, "load_initdata_text", lambda: None)
    monkeypatch.setattr(kubetee_ear, "load_cached_ear", lambda: None)

    stranger = gateway.PodKey.from_private(X25519PrivateKey.generate())
    document, _ = s.seal_request(b"{}", {stranger.kid: stranger.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())))
    nonce = s.random_nonce()
    # No API key: the client needs this answer to learn the key before it can send anything.
    response = await _send(document, {"Content-Type": s.CONTENT_TYPE, "X-KubeTEE-E2EE-Nonce": nonce})
    assert response.status_code == 409 and response.headers["x-kubetee-e2ee-error"] == gateway.CODE_KEY_UNKNOWN
    assert "x-kubetee-e2ee" not in response.headers and len(response.content) > kubetee_error_text.BUFFER_MAX
    assert int(response.headers["content-length"]) == len(response.content)
    answer = response.json()
    assert set(answer) == {"error", "attestation"}
    assert answer["error"] == {
        "message": gateway.REFUSALS[gateway.CODE_KEY_UNKNOWN][1],
        "type": "kubetee_e2ee_error",
        "param": None,
        "code": gateway.CODE_KEY_UNKNOWN,
    }
    envelope = answer["attestation"]
    assert envelope["nonce"] == nonce and envelope["quote"] == quote and len(minted) == 1
    assert [entry["spki_sha256"] for entry in envelope["keyset"]["e2ee_keys"]] == [gateway.pod_key().kid]
    # The client's own check of that envelope, apart from the hardware's signature that a test cannot have.
    root = s.TestRoot()
    envelope["evidence"]["test_root_signature"] = base64.b64encode(
        root.sign(base64.b64decode(envelope["evidence"]["quote_report_data"]))
    ).decode()
    kid, public = s.verify_envelope(envelope, nonce, root.public, ka._TLS_DOMAIN)
    assert kid == gateway.pod_key().kid and public == gateway.pod_key().spki[len(s.SPKI_PREFIX) :]
    with pytest.raises(s.ClientRefusal):
        s.verify_envelope(envelope, s.random_nonce(), root.public, ka._TLS_DOMAIN)
    assert BACKEND.calls == []
