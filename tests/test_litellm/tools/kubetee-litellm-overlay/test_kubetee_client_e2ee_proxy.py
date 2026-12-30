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
DECIDES = "outside/decides"
DECIDES_DOWN = "inside/decides-down"
CLAUDE = "outside/claude"
# Looked for on the wire with the space before the number: a random key id may hold the digits.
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
    for recorded in (BACKEND.calls, BACKEND.headers, BACKEND.stored, BACKEND.instead):
        recorded.clear()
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
                # Rows of the decision routes, and one of a provider that speaks the Messages API itself.
                *(
                    BACKEND.row(
                        group, row, tags=["origin=saygm"], mode="decisions", model="eu_jev/backend",
                        api_base=f"{BACKEND.url}/{prefix}", input_cost_per_token=0.003,
                    )
                    for group, row, prefix in ((DECIDES, "row-decides", "ok"), (DECIDES_DOWN, "row-decides-down", "down"))
                ),
                BACKEND.row(
                    CLAUDE, "row-claude", tags=["origin=saygm"], model="anthropic/claude", api_base=f"{BACKEND.url}/ok"
                ),
            ],
            num_retries=0,
        ),
    )
    return usage


def _chat(text: str, model: str, **more: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": text}], **more}


def _auth(key: str | None) -> dict[str, str]:
    return {} if key is None else {"Authorization": f"Bearer {key}"}


async def _send(content: bytes, headers: dict[str, str], *, path: str = s.PATH) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post(path, content=content, headers=headers)


async def _plain(payload: Any, *, key: str | None = MASTER_KEY, path: str = s.PATH, **headers: str) -> httpx.Response:
    return await _send(
        payload if isinstance(payload, bytes) else json.dumps(payload).encode(),
        {**_auth(key), "Content-Type": "application/json", **headers},
        path=path,
    )


def _sealed(payload: Any, *, path: str = s.PATH) -> tuple[bytes, bytes]:
    """``(request document, content key)`` for this process's key."""
    pod = gateway.pod_key()
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return s.seal_request(body, {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}, ts=str(int(time.time())), path=path)


async def _encrypted(payload: Any, *, key: str | None = MASTER_KEY, path: str = s.PATH, **headers: str) -> s.Opened:
    document, content_key = _sealed(payload, path=path)
    response = await _send(document, {**_auth(key), "Content-Type": s.CONTENT_TYPE, **headers}, path=path)
    # Nothing of the request or of the answer is readable on the wire.
    for readable in (b"lighthouse", b" 4711", b"hello", b"error", SECRET.encode(), MASKED.encode(), b"outside/"):
        assert readable not in response.content, readable
    assert response.headers["x-kubetee-e2ee"] == s.VERSION
    return s.open_http_response(response, content_key)


# Members that differ, and the ids the gateway makes itself: of a streamed message, and of a response for one key.
_VOLATILE = re.compile(rb'"(request_id|created)":\s*("[0-9a-f-]+"|[0-9]+)|(?<=")msg_[0-9a-f-]{36}(?=")|(?<=")resp_[^"]+(?=")')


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


async def _both(
    usage: Usage, payload: Any, *, key: str | None = MASTER_KEY, path: str = s.PATH, **headers: str
) -> tuple[httpx.Response, s.Opened]:
    """One call plain and once more encrypted; asserts that the two were handled alike."""
    BACKEND.calls.clear()
    usage.calls.clear()
    plain = await _plain(payload, key=key, path=path, **headers)
    await _settled(usage, plain.status_code)
    plain_backend, plain_usage = list(BACKEND.calls), list(usage.calls)

    BACKEND.calls.clear()
    usage.calls.clear()
    opened = await _encrypted(payload, key=key, path=path, **headers)
    await _settled(usage, opened.status)

    assert opened.http_status == opened.status == plain.status_code
    assert opened.content_type == plain.headers.get("content-type")
    assert _stable(opened.body) == _stable(plain.content)
    assert BACKEND.calls == plain_backend  # the provider was sent the same bytes, or nothing, both times
    assert usage.calls == plain_usage  # and the gateway accounted the same call
    for name in BILLING:
        assert opened.clear_headers.get(name) == plain.headers.get(name), name
    return plain, opened


async def _settled(usage: Usage, status: int, calls: int = 1) -> None:
    """The accounting callback runs after the answer is sent: wait for it."""
    if status != 200:
        await asyncio.sleep(0.2)
        return
    for _ in range(200):
        if len(usage.calls) >= calls:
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
    for path in ("/v1/completions", "/v1/rerank", "/v1/images/edits", "/v1/videos", "/v1/messages/count_tokens", "/key/generate"):
        document, _ = _sealed({"model": PLAIN}, path=path)
        refused = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}, path=path)
        assert refused.status_code == 415 and refused.json()["error"]["code"] == gateway.CODE_ROUTE, path
    assert BACKEND.calls == []
    completion = await call("POST", "/v1/completions", json={"model": PLAIN, "prompt": "a lighthouse"})
    assert completion.status_code == 200 and "x-kubetee-e2ee" not in completion.headers
    assert BACKEND.calls[-1][1].endswith("/completions")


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
    for secret in (SECRET, " 4711", content_key.hex(), s.b64u(content_key), nonce, envelope["ct"][:40], envelope["recipients"][0]["wk"]):
        assert secret not in text


# --- the key's own settings: budget, allowed models, aliases ---------------------------------------------------------

BUDGET_KEY = "sk-e2ee-test-over-budget"
ALLOW_KEY = "sk-e2ee-test-one-model"
ALIAS_KEY = "sk-e2ee-test-alias"
TEAM_ALIAS_KEY = "sk-e2ee-test-team-alias"
USER_KEY = "sk-e2ee-test-ordinary-user"


class _NoDatabase:
    """Stands where the database client stands, so that keys are looked up at all; every call answers nothing."""

    def __getattr__(self, name: str) -> "_NoDatabase":
        return _NoDatabase()

    async def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None


@pytest.fixture
async def keys(proxy, monkeypatch):
    """Virtual keys, where the proxy keeps the keys it has read: one over its budget, one allowed a single
    model, one with a model alias, one whose team has a model alias, one of an ordinary user. The budget refusal
    has the status both gateways configure."""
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
        USER_KEY: {"user_id": "user-1"},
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
async def test_a_document_of_many_megabytes_is_answered_plain_or_compressed(proxy):
    """An encrypted request with a key may be as large as a plain one: 24 MiB of content, over 32 MiB of document."""
    import gzip

    pod = gateway.pod_key()
    public = {pod.kid: pod.spki[len(s.SPKI_PREFIX) :]}
    headers = {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}
    chat = json.dumps(_chat(TEXT + " " + "x" * (24 * 1024 * 1024), PLAIN)).encode()
    for encoding in ({}, {"Content-Encoding": "gzip"}):
        before = len(_chat_calls())
        document, content_key = s.seal_request(chat, public, ts=str(int(time.time())))
        assert len(document) > 32 * 1024 * 1024
        answer = await _send(gzip.compress(document, 1) if encoding else document, {**headers, **encoding})
        assert s.open_http_response(answer, content_key).status == 200 and len(_chat_calls()) == before + 1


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


# --- the other routes -------------------------------------------------------------------------------------------------

RESPONSES, MESSAGES, EMBEDDINGS = "/v1/responses", "/v1/messages", "/v1/embeddings"
DECISIONS, SYSTEMONE, IMAGES = "/v1/decisions", "/v1/systemone", "/v1/images/generations"


def _ask(path: str, text: str = TEXT, model: str | None = None, **more: Any) -> dict[str, Any]:
    """A request of the route that carries ``text``."""
    question = {"instructions": "Is it dark?"}
    body = {
        RESPONSES: {"input": text, "store": False},
        MESSAGES: {"max_tokens": 64, "messages": [{"role": "user", "content": text}]},
        EMBEDDINGS: {"input": text},
        DECISIONS: {"input": text, "questions": [{"type": "predicate", "name": "dark", **question}]},
        SYSTEMONE: {"state": text, "questions": {"dark": {"type": "noul", **question}}},
        IMAGES: {"prompt": text},
    }[path]
    return {"model": model or (DECIDES if path in (DECISIONS, SYSTEMONE) else PLAIN), **body, **more}


# What only the answer of the route holds.
ANSWERS = {
    RESPONSES: b'"text":"hello"',
    MESSAGES: b'"text":"hello"',
    EMBEDDINGS: b'"embedding":[0.1]',
    DECISIONS: b'"name":"dark"',
    SYSTEMONE: b'"dark":{"type":"noul"',
    IMAGES: b'"b64_json":"aGk="',
}
on_each_route = pytest.mark.parametrize("path", list(ANSWERS))


@on_module_loop
@on_each_route
async def test_an_answer_of_each_route_is_the_plain_answer_and_is_accounted_the_same(proxy, path):
    plain, opened = await _both(proxy, _ask(path), path=path)
    assert plain.status_code == 200 and opened.content_type == "application/json", plain.text
    assert ANSWERS[path] in opened.body
    assert len(BACKEND.calls) == 1 and TEXT.encode() in BACKEND.calls[0][2]
    assert len(proxy.calls) == 1 and proxy.calls[0]["model_group"] == _ask(path)["model"]


@on_module_loop
@pytest.mark.parametrize(
    ("path", "model", "events"),
    [
        (RESPONSES, PLAIN, ["response.created", "response.output_text.delta", "response.completed"]),
        (MESSAGES, PLAIN, ["message_start", "content_block_delta", "message_stop"]),
        (MESSAGES, CLAUDE, ["message_start", "content_block_delta", "message_stop"]),
        (IMAGES, PLAIN, ["image_generation.partial_image", "image_generation.completed"]),
    ],
    ids=["responses", "messages", "messages of an Anthropic row", "images"],
)
async def test_a_stream_of_each_route_keeps_its_named_events(proxy, path, model, events):
    plain, opened = await _both(proxy, _ask(path, model=model, stream=True), path=path)
    assert plain.status_code == 200 and opened.content_type.startswith("text/event-stream"), plain.text
    names = [line[len(b"event: ") :].decode() for line in opened.body.split(b"\n") if line.startswith(b"event: ")]
    assert [name for name in names if name in events] == events
    assert len(proxy.calls) == 1 and proxy.calls[0]["model_group"] == model


@on_module_loop
@pytest.mark.parametrize(
    ("path", "case"),
    [
        (path, case)
        for path in ANSWERS
        for case in ("the provider fails", "an unknown model", "not an object", "a wrong key", "no key")
        # A Responses request that is not an object does not say "store": false: the layer answers it itself.
        if (path, case) != (RESPONSES, "not an object")
    ],
)
async def test_an_error_of_each_route_is_the_plain_error_of_that_route_encrypted(proxy, path, case):
    down = DECIDES_DOWN if path in (DECISIONS, SYSTEMONE) else DOWN
    payload = {"the provider fails": _ask(path, model=down), "an unknown model": _ask(path, model="no/such-model")}.get(case, _ask(path))
    if case == "not an object":
        payload = ["not", "an", "object"]
    key = {"a wrong key": "sk-not-a-key", "no key": None}.get(case, MASTER_KEY)
    BACKEND.calls.clear()
    plain, opened = await _both(proxy, payload, key=key, path=path)
    expected = {"the provider fails": 500, "a wrong key": 401, "no key": 401}.get(case, 400)
    assert plain.status_code == expected, plain.text
    document = json.loads(opened.body)
    assert document["error"]["message"]
    if path == MESSAGES and case == "the provider fails":
        assert document["type"] == "error" and document["error"]["type"] == "api_error"  # Anthropic's form
    assert proxy.calls == [] and bool(BACKEND.calls) is (case == "the provider fails")


@on_module_loop
@pytest.mark.parametrize("key", [MASTER_KEY, None], ids=["a key", "no key"])
@pytest.mark.parametrize("more", [{}, {"store": True}, {"background": True}], ids=["as asked", "to be kept", "in the background"])
@pytest.mark.parametrize("path", [s.PATH, RESPONSES, MESSAGES, EMBEDDINGS])
async def test_a_list_with_too_many_entries_is_refused_in_the_same_words_in_both_forms(proxy, path, more, key):
    """The refusal of a list over the limit of entries (kubetee_request_entries) names the list, also for an
    encrypted Responses request, whose body this layer reads ahead of the application."""
    ask = _chat(TEXT, PLAIN) if path == s.PATH else _ask(path)
    plain, opened = await _both(proxy, {**ask, **more, "tags": [f"t{number}" for number in range(101)]}, key=key, path=path)
    assert plain.status_code == 400, plain.text
    message = "This request has 101 entries in 'tags'. The gateway accepts at most 100."
    assert json.loads(opened.body)["error"]["message"] == message, opened.body
    assert BACKEND.calls == [] and proxy.calls == []


@on_module_loop
@pytest.mark.parametrize("key", [MASTER_KEY, None], ids=["a key", "no key"])
@pytest.mark.parametrize(
    ("more", "sentence"),
    [
        ("/b" * 40, "This request has 43 segments in its path. The gateway accepts at most 32."),
        ("/" + "a," * 100, "This request has 101 names in its path. The gateway accepts at most 100."),
        ("/" + "c" * 9000, "This request has 9021 characters in its path. The gateway accepts at most 8192."),
    ],
    ids=["segments", "names", "characters"],
)
@pytest.mark.parametrize("path", [s.PATH, RESPONSES, MESSAGES, EMBEDDINGS])
async def test_a_path_over_a_limit_is_refused_in_the_same_words_in_both_forms(proxy, path, more, sentence, key):
    """The path is counted before anything reads the request (kubetee_request_entries): the answer is the same
    short one whether the body is encrypted or not, and holds nothing of the request."""
    longer = path + more
    sentence = sentence.replace("9021", str(len(longer))).replace("43", str(longer.count("/")))
    BACKEND.calls.clear()
    proxy.calls.clear()
    plain = await _plain(_ask(path) if path != s.PATH else _chat(TEXT, PLAIN), key=key, path=longer)
    document, _ = _sealed(_ask(path) if path != s.PATH else _chat(TEXT, PLAIN), path=longer)
    encrypted = await _send(document, {**_auth(key), "Content-Type": s.CONTENT_TYPE}, path=longer)
    for answer in (plain, encrypted):
        assert answer.status_code == 400, answer.text
        assert answer.json()["error"]["message"] == sentence, answer.text
        assert len(answer.content) < 300
    assert BACKEND.calls == [] and proxy.calls == []
    # The longest path of each kind that passes is answered by the application, encrypted or not.
    within = path + "/b" * (32 - path.count("/"))
    document, _ = _sealed(_ask(path) if path != s.PATH else _chat(TEXT, PLAIN), path=within)
    for answer in (await _plain({}, key=key, path=within),
                   await _send(document, {**_auth(key), "Content-Type": s.CONTENT_TYPE}, path=within)):
        assert "The gateway accepts at most" not in answer.text, answer.text


@on_module_loop
async def test_a_responses_request_with_as_many_entries_as_the_limit_is_answered_in_both_forms(proxy):
    plain, opened = await _both(proxy, {**_ask(RESPONSES), "tags": [f"t{number}" for number in range(100)]}, path=RESPONSES)
    assert plain.status_code == 200 and ANSWERS[RESPONSES] in opened.body, plain.text
    # One over the limit does not open the rule on answers that a provider would keep.
    kept = await _encrypted({**_ask(RESPONSES), "store": True, "tags": ["a"]}, path=RESPONSES)
    assert kept.status == 400 and json.loads(kept.body) == {"error": gateway.STORE_ERROR}


@on_module_loop
@on_each_route
async def test_the_encrypted_part_of_each_route_says_which_row_answered(proxy, path):
    plain, opened = await _both(proxy, _ask(path), path=path)
    row = "row-decides" if path in (DECISIONS, SYSTEMONE) else "row-plain"
    assert opened.sealed_headers["x-litellm-model-id"] == plain.headers["x-litellm-model-id"] == row
    # The image route names no model group, plain or encrypted: there the client can read the row only.
    group = None if path == IMAGES else _ask(path)["model"]
    assert opened.sealed_headers.get("x-litellm-model-group") == plain.headers.get("x-litellm-model-group") == group


@on_module_loop
@on_each_route
async def test_only_routing_and_billing_headers_of_each_route_are_in_clear(proxy, path, monkeypatch):
    """Everything else the plain answer has in headers is inside, on every route. A proof header is a digest of the
    text: in clear it would let the application in the middle test a guess."""

    class Proof(CustomLogger):
        async def async_post_call_response_headers_hook(self, *arguments: Any, **named: Any) -> dict[str, str]:
            return {"X-KubeTEE-Proof": "sha256-of-the-text", "X-Of-A-Later-Release": "1"}

    monkeypatch.setattr(litellm, "callbacks", [proxy, Proof()])
    plain, opened = await _both(proxy, _ask(path), path=path)
    assert plain.status_code == 200 and plain.headers["x-kubetee-proof"] == "sha256-of-the-text"
    # What the proxy puts on every answer, whatever it is about: the ones on an answer that has no content.
    refused = await _send(b"{}", {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}, path="/v1/rerank")

    everywhere = {name for name, value in refused.headers.items() if opened.clear_headers.get(name) == value}

    def listed(name: str) -> bool:
        return name.encode() in gateway.CLEAR_HEADERS or name.encode().startswith(gateway.CLEAR_HEADER_PREFIXES)

    framing = {"content-type", "content-length", "x-kubetee-e2ee", "x-kubetee-e2ee-key-id"}
    assert [name for name in set(opened.clear_headers) - framing - everywhere if not listed(name)] == []
    copies = {name.decode() for name in gateway.SEALED_COPIES}
    inside = {name for name in plain.headers if not listed(name) or name in copies} - framing - everywhere
    assert {"x-kubetee-proof", "x-of-a-later-release", "x-litellm-model-id"} <= inside <= set(opened.sealed_headers)


@on_module_loop
@pytest.mark.parametrize("path", [RESPONSES, MESSAGES, EMBEDDINGS])
async def test_the_content_filter_of_a_row_works_on_each_route_as_for_a_plain_request(proxy, path):
    """On the routes where LiteLLM runs it at all (``test_kubetee_content_filter.py`` lists the others)."""
    plain, opened = await _both(proxy, _ask(path, f"use {SECRET} now", GUARDED), path=path)
    assert plain.status_code == 400 and BACKEND.calls == []
    assert b"aws_access_key" in opened.body and SECRET.encode() not in opened.body
    plain, _ = await _both(proxy, _ask(path, f"the {MASKED} lighthouse", GUARDED), path=path)
    assert plain.status_code == 200 and MASKED.encode() not in BACKEND.calls[0][2] and b"lighthouse" in BACKEND.calls[0][2]


@on_module_loop
@on_each_route
async def test_a_key_over_its_budget_is_refused_on_each_route_as_for_a_plain_request(keys, path):
    plain, opened = await _both(keys, _ask(path), key=BUDGET_KEY, path=path)
    assert plain.status_code == 402 and "Budget has been exceeded" in json.loads(opened.body)["error"]["message"]
    assert BACKEND.calls == [] and keys.calls == []


@on_module_loop
@pytest.mark.parametrize("path", [RESPONSES, MESSAGES, EMBEDDINGS, IMAGES])
async def test_a_model_alias_on_the_key_shows_in_the_encrypted_part_of_each_route(keys, path):
    _, opened = await _both(keys, _ask(path), key=ALIAS_KEY, path=path)
    assert opened.status == 200 and opened.sealed_headers["x-litellm-model-id"] == "row-guarded"
    assert opened.sealed_headers.get("x-litellm-model-group") == (None if path == IMAGES else GUARDED)


@on_module_loop
@on_each_route
async def test_a_request_encrypted_for_one_route_is_refused_on_every_other(proxy, path):
    document, content_key = _sealed(_ask(path), path=path)
    headers = {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}
    for other in {s.PATH, *ANSWERS} - {path}:
        refused = await _send(document, headers, path=other)
        assert refused.status_code == 400 and refused.json()["error"]["code"] == gateway.CODE_DECRYPT, other
    assert BACKEND.calls == []
    accepted = await _send(document, headers, path=path)
    assert s.open_http_response(accepted, content_key).status == 200
    await _settled(proxy, 200)


@on_module_loop
@on_each_route
async def test_the_name_of_a_route_without_v1_takes_plain_requests_only(proxy, path):
    """The path is bound into the ciphertext, so each route has one name for encrypted requests: the one with ``/v1``."""
    alias = path.removeprefix("/v1")
    document, _ = _sealed(_ask(path), path=alias)
    refused = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}, path=alias)
    assert refused.status_code == 415 and refused.json()["error"]["code"] == gateway.CODE_ROUTE
    assert BACKEND.calls == []
    plain = await _plain(_ask(path), path=alias)
    # Every route but Messages has the short name for plain requests.
    assert plain.status_code == (404 if path == MESSAGES else 200), plain.text
    await _settled(proxy, plain.status_code)


@on_module_loop
async def test_messages_headers_of_an_anthropic_client_work_and_its_query_does_not(proxy):
    """Anthropic's own clients send the key in ``x-api-key`` and betas in ``anthropic-beta``; some add ``?beta=true``."""
    headers = {"x-api-key": MASTER_KEY, "anthropic-version": "2023-06-01", "anthropic-beta": "context-1m-2025-08-07"}
    BACKEND.headers.clear()
    plain, opened = await _both(proxy, _ask(MESSAGES, model=CLAUDE), key=None, path=MESSAGES, **headers)
    assert plain.status_code == 200 and ANSWERS[MESSAGES] in opened.body, plain.text
    assert [sent.get("anthropic-beta") for sent in BACKEND.headers] == ["context-1m-2025-08-07"] * 2
    document, _ = _sealed(_ask(MESSAGES, model=CLAUDE), path=MESSAGES)
    refused = await _send(document, {**headers, "Content-Type": s.CONTENT_TYPE}, path=MESSAGES + "?beta=true")
    assert refused.status_code == 400 and refused.json()["error"]["code"] == gateway.CODE_MALFORMED


# --- answers a provider keeps ------------------------------------------------------------------------------------------


@pytest.fixture
def ids_belong_to_keys(keys, monkeypatch):
    """The proxy's own check of who may read a stored response, as both gateways run it."""
    from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity

    monkeypatch.setattr(litellm, "callbacks", [keys, ResponsesIDSecurity()])
    return keys


async def _read_back(response_id: str) -> httpx.Response:
    return await call("GET", f"{RESPONSES}/{response_id}", headers=_auth(USER_KEY))


NOT_KEPT = {"store": False}


@on_module_loop
@pytest.mark.parametrize(
    "asked",
    [{}, {"store": True}, {"store": None}, {"store": 0}, {"store": "false"}, {**NOT_KEPT, "background": True}],
    ids=["nothing said", "true", "null", "zero", "a string", "in the background"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_response_the_provider_would_keep_is_refused_when_it_is_encrypted(ids_belong_to_keys, asked, stream):
    """A provider keeps a response unless the request says ``"store": false``, and whoever holds the API key reads it
    back in clear: the application in the middle, which is the party the encryption keeps out."""
    payload = {"model": PLAIN, "input": TEXT, "stream": stream, **asked}

    opened = await _encrypted(payload, key=USER_KEY, path=RESPONSES)
    assert opened.status == opened.http_status == 400 and opened.content_type == "application/json"
    error = json.loads(opened.body)["error"]
    assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", "store", gateway.CODE_STORE)
    assert '"store": false' in error["message"]
    assert BACKEND.calls == [] and BACKEND.stored == {}


# Members with which LiteLLM changes the body it sends to the provider, after the client's own members.
REWRITES = [
    {"extra_body": {"store": True}},
    {"kwargs": {"store": True}},
    {"additional_drop_params": ["store"]},
]


@on_module_loop
@pytest.mark.parametrize("more", REWRITES, ids=lambda more: next(iter(more)))
async def test_a_member_that_undoes_store_false_is_refused_when_it_is_encrypted(ids_belong_to_keys, more):
    payload = {"model": PLAIN, "input": TEXT, **NOT_KEPT, **more}
    await _plain(payload, key=USER_KEY, path=RESPONSES)
    await _settled(ids_belong_to_keys, 200)
    # Plain, the provider is not told "store": false any more and keeps the answer.
    assert json.loads(BACKEND.calls[0][2]).get("store") is not False and len(BACKEND.stored) == 1
    BACKEND.calls.clear()
    BACKEND.stored.clear()
    opened = await _encrypted(payload, key=USER_KEY, path=RESPONSES)
    assert opened.status == 400 and json.loads(opened.body)["error"]["code"] == gateway.CODE_STORE
    assert BACKEND.calls == [] and BACKEND.stored == {}


@on_module_loop
@pytest.mark.parametrize(
    "more",
    [
        {"drop_params": True},
        {"metadata": {"store": "true"}},
        {"litellm_metadata": {"store": True}},
        {"litellm_params": {"store": True}},
        {"optional_params": {"store": True}},
        {"extra_json": {"store": True}},
    ],
    ids=lambda more: next(iter(more)),
)
async def test_no_other_member_undoes_store_false(ids_belong_to_keys, more):
    """If this fails after a base update, the member belongs in ``kubetee_client_e2ee.REWRITING_MEMBERS``."""
    opened = await _encrypted({"model": PLAIN, "input": TEXT, **NOT_KEPT, **more}, key=USER_KEY, path=RESPONSES)
    await _settled(ids_belong_to_keys, 200)
    assert opened.status == 200 and json.loads(BACKEND.calls[0][2])["store"] is False and BACKEND.stored == {}


def _written(members: str) -> bytes:
    """A Responses request with ``members`` as they are written here, which ``json.dumps`` would not write."""
    return f'{{"model":{json.dumps(PLAIN)},"input":{json.dumps(TEXT)},{members}}}'.encode()


@on_module_loop
@pytest.mark.parametrize(
    "members",
    ['"store":true,"store":false', '"st\\u006fre":false', '"background":true,"background":false,"store":false',
     '"store":false,"metadata":{"store":true,"background":true}'],
    ids=["the last store is false", "an escaped name", "the last background is false", "nested members"],
)
async def test_a_request_litellm_reads_as_not_kept_is_answered(ids_belong_to_keys, members):
    opened = await _encrypted(_written(members), key=USER_KEY, path=RESPONSES)
    await _settled(ids_belong_to_keys, 200)
    assert opened.status == 200 and json.loads(BACKEND.calls[0][2])["store"] is False and BACKEND.stored == {}


@on_module_loop
@pytest.mark.parametrize(
    "members",
    ['"store":false,"store":true', '"store":false,"st\\u006fre":true', '"store":false,"background":true',
     '"store":false,"background":false,"b\\u0061ckground":true', '"store":false,"extr\\u0061_body":{"store":true}'],
    ids=["the last store is true", "an escaped store", "background", "an escaped background", "an escaped extra_body"],
)
async def test_a_request_litellm_reads_as_kept_is_refused(ids_belong_to_keys, members):
    opened = await _encrypted(_written(members), key=USER_KEY, path=RESPONSES)
    assert opened.status == 400 and json.loads(opened.body)["error"]["code"] == gateway.CODE_STORE
    assert BACKEND.calls == [] and BACKEND.stored == {}


@on_module_loop
@pytest.mark.parametrize(
    "body",
    [
        _written('"store":false,"metadata":{"a":"\\ud800"}'),
        b"\xef\xbb\xbf" + _written('"store":false'),
        _written('"store":false,"pad":"' + "p" * (1 << 20) + '","top_p":NaN'),
    ],
    ids=["half a surrogate pair", "a byte order mark", "NaN in a large body"],
)
async def test_a_body_only_the_standard_parser_reads_is_refused(ids_belong_to_keys, body):
    """Python's ``json`` reads each of these and finds ``"store": false``; LiteLLM's reader refuses them."""
    assert json.loads(body)["store"] is False
    assert (await _plain(body, key=USER_KEY, path=RESPONSES)).status_code == 400
    opened = await _encrypted(body, key=USER_KEY, path=RESPONSES)
    assert opened.status == 400 and json.loads(opened.body)["error"]["code"] == gateway.CODE_STORE
    assert BACKEND.calls == [] and BACKEND.stored == {}


@on_module_loop
@pytest.mark.parametrize(
    "key, status", [(None, 401), ("sk-e2ee-test-nobody", 401), (USER_KEY, 200)], ids=["no key", "wrong key", "good key"]
)
async def test_an_encrypted_request_is_parsed_as_often_as_a_plain_one(ids_belong_to_keys, monkeypatch, key, status):
    """The storage rule reads the body before the key is checked: that must not add a second parse of it."""
    import meteorjson

    body = _written('"store":false,"metadata":{},"tools":[],"pad":[' + "{}," * 100_000 + "0]")
    parses: list[str] = []

    def count(module: Any) -> None:
        read = module.loads

        def loads(document: Any, *args: Any, **kwargs: Any) -> Any:
            if len(document) >= 300_000:
                parses.append(module.__name__)
            return read(document, *args, **kwargs)

        monkeypatch.setattr(module, "loads", loads)

    count(json)
    count(meteorjson)
    plain = await _plain(body, key=key, path=RESPONSES)
    await _settled(ids_belong_to_keys, status)
    of_plain = list(parses)
    parses.clear()
    ids_belong_to_keys.calls.clear()
    opened = await _encrypted(body, key=key, path=RESPONSES)
    await _settled(ids_belong_to_keys, status)
    assert plain.status_code == opened.status == status
    assert parses == of_plain and (status == 200 or parses == ["meteorjson"])


@on_module_loop
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_the_key_that_made_a_response_reads_it_back_in_clear_if_the_provider_kept_it(ids_belong_to_keys, stream):
    """Why the rule exists. If this fails after a base update, the rule for Responses may no longer be needed."""
    kept = await _plain({"model": PLAIN, "input": TEXT, "stream": stream}, key=USER_KEY, path=RESPONSES)
    await _settled(ids_belong_to_keys, 200)
    response_id = re.search(rb'"id": ?"(resp_[^"]+)"', kept.content).group(1).decode()
    read = await _read_back(response_id)
    await _settled(ids_belong_to_keys, 200, calls=2)
    assert read.status_code == 200 and b"hello" in read.content and len(BACKEND.stored) == 1


@on_module_loop
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_a_response_that_is_not_kept_cannot_be_read_back(ids_belong_to_keys, stream):
    payload = {"model": PLAIN, "input": TEXT, "stream": stream, **NOT_KEPT}
    plain, opened = await _both(ids_belong_to_keys, payload, key=USER_KEY, path=RESPONSES)
    assert plain.status_code == 200 and json.loads(BACKEND.calls[0][2])["store"] is False
    response_id = re.search(rb'"id":"(resp_[^"]+)"', opened.body).group(1).decode()
    assert (await _read_back(response_id)).status_code == 404 and BACKEND.stored == {}


@on_module_loop
async def test_a_key_cannot_read_back_a_message_the_provider_kept(ids_belong_to_keys):
    """The gateway may answer Messages through the provider's Responses API, which keeps the answer. The id of that
    answer is not one the gateway gave to this key, so the key is refused it: Messages needs no rule of its own."""
    plain, opened = await _both(ids_belong_to_keys, _ask(MESSAGES), key=USER_KEY, path=MESSAGES)
    assert plain.status_code == 200 and BACKEND.calls[0][1].endswith("/responses") and len(BACKEND.stored) == 1
    for response_id in (json.loads(opened.body)["id"], *BACKEND.stored):
        refused = await _read_back(response_id)
        assert refused.status_code == 403 and b"hello" not in refused.content
    # A client that wants nothing kept says so here too, and the provider is told.
    BACKEND.stored.clear()
    await _both(ids_belong_to_keys, _ask(MESSAGES, **NOT_KEPT), key=USER_KEY, path=MESSAGES)
    assert json.loads(BACKEND.calls[0][2])["store"] is False and BACKEND.stored == {}


# --- large answers -----------------------------------------------------------------------------------------------------


@on_module_loop
@pytest.mark.parametrize("path", [IMAGES, EMBEDDINGS])
async def test_a_large_answer_comes_back_whole(proxy, path):
    if path == IMAGES:
        answer = {"created": 1, "data": [{"b64_json": s.base64.b64encode(os.urandom(6 * 1024 * 1024)).decode()}]}
    else:
        vector = [round(index / 7, 6) for index in range(1024)]
        rows = [{"object": "embedding", "index": index, "embedding": vector} for index in range(256)]
        answer = {"object": "list", "model": "backend", "usage": {"prompt_tokens": 1, "total_tokens": 1}, "data": rows}
    BACKEND.instead[path.removeprefix("/v1")] = json.dumps(answer).encode()
    plain = await _plain(_ask(path), path=path)
    document, content_key = _sealed(_ask(path), path=path)
    response = await _send(document, {**_auth(MASTER_KEY), "Content-Type": s.CONTENT_TYPE}, path=path)
    opened = s.open_http_response(response, content_key)
    assert plain.status_code == opened.status == 200 and len(plain.content) > 2 * 1024 * 1024
    assert _stable(opened.body) == _stable(plain.content)
    assert int(response.headers["content-length"]) == len(response.content)
    await _settled(proxy, 200, calls=2)
