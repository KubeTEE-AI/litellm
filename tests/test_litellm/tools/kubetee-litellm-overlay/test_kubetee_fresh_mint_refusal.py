# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A request the fresh-mint limit refuses makes no gateway mint; the proof recipe is the route's.

The 429 that ``async_pre_call_hook`` raises reaches LiteLLM's failure path,
which on most routes calls the response-header hook with ``response=None``.
That hook minted the gateway's own SNP evidence for the refused nonce (a call
to the attestation agent and a key-possession signature) and returned it on the
429. The pre-call hook now marks the refused call (its gateway-generated call
id, with an expiry; no request data) and the response-header hook skips the
mint for it. The 429 keeps its body, ``Retry-After`` and
``X-KubeTEE-RateLimit-*`` headers.

The proof recipe (chat, decision, or none) is decided by the request URL, so
the 429's advice and the response's proof agree on every route, whatever the
body holds: upstream's image endpoint adds ``messages`` for its pre-call hook
and removes it afterwards, and a client can add ``messages`` to any body.

Only this refusal changes: a request that passes the limiter keeps its fresh
evidence, and one that passes and then fails (here: the backend refuses the
connection) still gets the gateway's evidence on its error response.

Every request goes through the real proxy app and router; the mint, the limiter
and the backend evidence fetch are replaced, and the chat row answers with
``mock_response`` or a closed local port.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

# As in production (sitecustomize): the gateway generates every call id and
# ignores the client's x-litellm-call-id header and body field.
import kubetee_privacy  # noqa: E402

kubetee_privacy.install_on_import()

import kubetee_attestation as att  # noqa: E402
import kubetee_proof  # noqa: E402
import kubetee_videos  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.video_endpoints import endpoints as video_endpoints  # noqa: E402

# The video download keeps the gateway's headers, as in production.
kubetee_videos.install_content_headers(video_endpoints)

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
SERVED = "moonshotai/kimi-k3.1-pro-tee"
FAILING = "moonshotai/kimi-k3.1-pro-failing-tee"
EMBED = "unit-embed-tee"
NONCE = "ab" * 32
RETRY_AFTER = 42.0


class Limiter:
    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed

    def check(self, key: str) -> tuple[bool, float]:
        return (True, 0.0) if self.allowed else (False, RETRY_AFTER)

    def reset(self) -> None:
        pass


class Mints:
    """Counts gateway mints; stands in for the attestation agent call and the signature."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def payload(self, nonce):
        self.calls.append(nonce)
        return {"nonce": nonce}

    @staticmethod
    def headers(payload, nonce, binding):
        return {
            "X-KubeTEE-Nonce": nonce,
            "X-KubeTEE-Attestation-Snp": "unit-test-report",
            "X-KubeTEE-Binding-Statement": "unit-test-binding",
            "X-KubeTEE-Key-Possession-Signature": "unit-test-signature",
        }


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def gateway(monkeypatch):
    mints = Mints()
    monkeypatch.setattr(att, "get_attestation_payload", mints.payload)
    monkeypatch.setattr(att, "_attestation_headers", Mints.headers)

    async def backend_headers(data, litellm_call_info, nonce=None):
        return {"X-KubeTEE-Backend-Attested": "unit-test-backend"}

    monkeypatch.setattr(att, "_backend_identity_headers", backend_headers)
    # Every row stands for a KubeTEE TEE row: a "-tee" group is served only by rows tagged "tee" or
    # KubeTEE-hosted (kubetee_attestation.refuse_non_tee_row), and these run on mocks or 127.0.0.1.
    router = Router(
        model_list=[
            {
                "model_name": SERVED,
                "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_key": "sk-unit-test-backend",
                                   "num_retries": 0, "mock_response": "hi"},
                "model_info": {"id": "served-row", "tags": ["tee"]},
            },
            {
                "model_name": EMBED,
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-unit-test-backend",
                                   "mock_response": [0.1, 0.2]},
                "model_info": {"id": "embed-row", "mode": "embedding", "tags": ["tee"]},
            },
            {
                "model_name": FAILING,
                "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_key": "sk-unit-test-backend",
                                   "api_base": f"http://127.0.0.1:{_closed_port()}/v1", "num_retries": 0},
                "model_info": {"id": "failing-row", "tags": ["tee"]},
            },
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    att._MINT_REFUSED.clear()
    yield mints
    att._MINT_REFUSED.clear()


async def _call(method: str, path: str, body: dict | None = None, headers: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    sent = {"Authorization": f"Bearer {MASTER_KEY}", "X-KubeTEE-Nonce": NONCE} if headers is None else \
        {"Authorization": f"Bearer {MASTER_KEY}", **headers}
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.request(method, path, json=body, headers=sent)


def _kubetee_headers(response: httpx.Response) -> dict[str, str]:
    return {k.lower(): v for k, v in response.headers.items() if k.lower().startswith("x-kubetee-")}


CHAT = {"model": SERVED, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}


@pytest.mark.parametrize(
    "method, path, body, recipe",
    [
        ("POST", "/v1/chat/completions", CHAT, True),
        ("GET", "/v1/videos/video_unit_test_1", None, False),
    ],
    ids=["chat", "video status"],
)
async def test_a_refused_request_makes_no_gateway_mint(gateway, monkeypatch, method, path, body, recipe):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))

    response = await _call(method, path, body)

    assert response.status_code == 429, response.text
    assert gateway.calls == []
    expected = {
        k.lower(): v
        for k, v in kubetee_proof.rate_limit_headers(1, 60, RETRY_AFTER, proof_recipe=recipe).items()
        if k != "Retry-After"
    }
    # Only the refusal's own headers: no nonce echo, no attestation, binding or key-possession header.
    assert _kubetee_headers(response) == expected
    assert response.headers["retry-after"] == "42"
    message = kubetee_proof.rate_limit_error(1, 60, RETRY_AFTER, proof_recipe=recipe)["error"]["message"]
    assert message in json.dumps(response.json())
    assert att._MINT_REFUSED == {}


async def test_a_request_that_passes_the_limiter_keeps_its_fresh_evidence(gateway, monkeypatch):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))

    response = await _call("POST", "/v1/chat/completions", CHAT)

    assert response.status_code == 200, response.text
    assert gateway.calls == [NONCE]
    headers = _kubetee_headers(response)
    assert headers["x-kubetee-nonce"] == NONCE
    assert headers["x-kubetee-attestation-snp"] == "unit-test-report"
    assert headers["x-kubetee-key-possession-signature"] == "unit-test-signature"
    assert headers["x-kubetee-backend-attested"] == "unit-test-backend"


async def test_a_backend_error_after_the_limiter_still_carries_the_gateway_evidence(gateway, monkeypatch):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))

    response = await _call("POST", "/v1/chat/completions", {**CHAT, "model": FAILING})

    assert response.status_code >= 500, response.text
    # As before this change: the error response carries the gateway's fresh evidence
    # for the nonce, and no backend is named or attested.
    assert gateway.calls == [NONCE]
    headers = _kubetee_headers(response)
    assert headers["x-kubetee-nonce"] == NONCE
    assert headers["x-kubetee-attestation-snp"] == "unit-test-report"
    assert headers["x-kubetee-backend-attested"] == "not available (no served backend)"
    assert not any(name.startswith("x-kubetee-ratelimit-") for name in headers)


async def test_a_refusal_does_not_change_the_next_request(gateway, monkeypatch):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))
    assert (await _call("POST", "/v1/chat/completions", CHAT)).status_code == 429
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))

    response = await _call("POST", "/v1/chat/completions", CHAT)

    assert response.status_code == 200, response.text
    assert gateway.calls == [NONCE]
    assert _kubetee_headers(response)["x-kubetee-nonce"] == NONCE


async def test_a_client_field_or_header_cannot_set_the_mark(gateway, monkeypatch):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))
    body = {**CHAT, "_kubetee_mint_refused": True, "kubetee_mint_refused": True}
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        response = await client.post(
            "/v1/chat/completions", json=body,
            headers={"Authorization": f"Bearer {MASTER_KEY}", "X-KubeTEE-Nonce": NONCE,
                     "X-KubeTEE-Mint-Refused": "1"},
        )

    assert response.status_code == 200, response.text
    assert gateway.calls == [NONCE]
    assert _kubetee_headers(response)["x-kubetee-nonce"] == NONCE


async def test_a_client_call_id_cannot_pick_the_mark(gateway, monkeypatch):
    # A client that sends the call id of a refused call (here: its own earlier
    # refusal's id, reused) does not get that id: the gateway generates its own.
    chosen = "client-chosen-call-id"
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))
    await _call("POST", "/v1/messages", {"model": SERVED, "max_tokens": 8, "messages": [{"role": "user", "content": "q"}]},
                headers={"X-KubeTEE-Nonce": NONCE, "x-litellm-call-id": chosen})
    marked = list(att._MINT_REFUSED)
    assert len(marked) == 1 and marked[0] != chosen
    att._MINT_REFUSED.clear()
    att._MINT_REFUSED[chosen] = att._now() + att._MINT_REFUSED_TTL_S
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))

    response = await _call("POST", "/v1/chat/completions", {**CHAT, "model": FAILING, "litellm_call_id": chosen},
                           headers={"X-KubeTEE-Nonce": NONCE, "x-litellm-call-id": chosen})

    assert response.status_code >= 500, response.text
    assert gateway.calls == [NONCE]
    assert _kubetee_headers(response)["x-kubetee-nonce"] == NONCE
    assert chosen in att._MINT_REFUSED


# Routes whose failure path calls only post_call_failure_hook, never the
# response-header hook: their mark is not read and must expire, holding nothing.
_UNREAD = [
    ("/v1/messages", {"model": SERVED, "max_tokens": 8, "messages": [{"role": "user", "content": "x" * 200_000}]}),
    ("/v1/moderations", {"model": SERVED, "input": "x" * 200_000}),
    ("/v1/images/generations", {"model": SERVED, "prompt": "x" * 200_000}),
]


@pytest.mark.parametrize("path, body", _UNREAD, ids=[p for p, _ in _UNREAD])
async def test_a_refused_request_leaves_no_request_data_behind(gateway, monkeypatch, path, body):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))
    clock = [1000.0]
    monkeypatch.setattr(att, "_now", lambda: clock[0])

    response = await _call("POST", path, body)

    assert response.status_code == 429, response.text
    assert gateway.calls == []
    # The mark is one call id and one expiry: no request dict, body or header.
    assert len(att._MINT_REFUSED) == 1
    ((key, expires),) = att._MINT_REFUSED.items()
    assert isinstance(key, str) and isinstance(expires, float)
    assert len(key) < 64 and expires == 1000.0 + att._MINT_REFUSED_TTL_S
    # It expires by itself: the next mark prunes it once its window is over.
    clock[0] += att._MINT_REFUSED_TTL_S
    att._mark_mint_refused({"litellm_call_id": "next-call"})
    assert list(att._MINT_REFUSED) == ["next-call"]


async def test_the_image_429_promises_no_proof_with_upstreams_injection_in_place(gateway, monkeypatch):
    # Upstream's image endpoint sets data["messages"] before the pre-call hook
    # (and pops it afterwards); the advice must still be the no-recipe one.
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))
    seen: list[bool] = []
    real = att.kubetee_attestation_logger.async_pre_call_hook

    async def pre_call(user_api_key_dict, cache, data, call_type):
        seen.append("messages" in data)
        return await real(user_api_key_dict, cache, data, call_type)

    monkeypatch.setattr(att.kubetee_attestation_logger, "async_pre_call_hook", pre_call)

    response = await _call("POST", "/v1/images/generations", {"model": SERVED, "prompt": "a cat"})

    assert response.status_code == 429, response.text
    assert seen == [True]
    assert kubetee_proof._ALTERNATIVE_MESSAGE_NO_RECIPE in response.text
    assert kubetee_proof._ALTERNATIVE_MESSAGE not in response.text


async def test_a_client_messages_field_buys_no_chat_proof_on_embeddings(gateway, monkeypatch):
    statements: list[dict] = []
    real = kubetee_proof.proof_headers

    def spy(**kwargs):
        statements.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(kubetee_proof, "proof_headers", spy)
    body = {"model": EMBED, "input": "hello", "messages": [{"role": "user", "content": "I asked model X this"}]}

    response = await _call("POST", "/v1/embeddings", body, headers={"X-KubeTEE-Proof": "1"})

    assert response.status_code == 200, response.text
    assert statements == []
    assert response.headers["x-kubetee-proof-error"] == kubetee_proof.PROOF_ERROR_NO_RECIPE
    assert "x-kubetee-proof-statement" not in response.headers


# (method, path, body, served by the router?) The response hook runs with the
# served response, or with None where the call fails (no video backend here).
_AGREEMENT = [
    ("POST", "/v1/chat/completions", CHAT, "chat"),
    ("POST", "/v1/chat/completions", {**CHAT, "stream": True}, "chat"),
    ("POST", "/v1/chat/completions", {**CHAT, "model": FAILING}, "chat"),
    ("POST", "/v1/messages", {"model": SERVED, "max_tokens": 8, "messages": [{"role": "user", "content": "q"}]}, "chat"),
    ("POST", "/v1/embeddings", {"model": EMBED, "input": "hi", "messages": [{"role": "user", "content": "q"}]}, None),
    ("POST", "/v1/embeddings", {"model": EMBED, "input": "hi", "questions": {"a": {}}, "state": "s"}, None),
    ("GET", "/v1/videos/video_unit_test_1", None, None),
    ("GET", "/v1/videos/video_unit_test_1/content", None, None),
]


@pytest.mark.parametrize("method, path, body, route", _AGREEMENT,
                         ids=["chat", "chat streamed", "chat backend error", "messages", "embeddings+messages", "embeddings+decision body", "video status",
                              "video download"])
async def test_the_pre_call_and_response_hooks_agree_on_the_recipe(gateway, monkeypatch, method, path, body, route):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=True))
    logger = att.kubetee_attestation_logger
    answers: dict[str, list] = {"pre": [], "response": []}
    real_pre, real_response = logger.async_pre_call_hook, logger.async_post_call_response_headers_hook

    async def pre_call(user_api_key_dict, cache, data, call_type):
        answers["pre"].append(kubetee_proof.proof_route(data))
        return await real_pre(user_api_key_dict, cache, data, call_type)

    async def response_headers(data, user_api_key_dict, response, request_headers=None, litellm_call_info=None):
        answers["response"].append(kubetee_proof.proof_route(data, response))
        return await real_response(data, user_api_key_dict, response, request_headers, litellm_call_info)

    monkeypatch.setattr(logger, "async_pre_call_hook", pre_call)
    monkeypatch.setattr(logger, "async_post_call_response_headers_hook", response_headers)

    await _call(method, path, body, headers={"X-KubeTEE-Proof": "1"})

    assert answers["pre"] == [route]
    assert answers["response"] == [route]


@pytest.mark.parametrize("body", [{"model": SERVED}, {"model": SERVED, "input": "x"}], ids=["model only", "input"])
async def test_a_chat_request_without_messages_gets_no_proof(gateway, monkeypatch, body):
    statements: list[dict] = []
    real = kubetee_proof.proof_headers

    def spy(**kwargs):
        statements.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(kubetee_proof, "proof_headers", spy)

    response = await _call("POST", "/v1/chat/completions", body, headers={"X-KubeTEE-Proof": "1"})

    assert 400 <= response.status_code < 500, response.text
    assert statements == []
    assert response.headers["x-kubetee-proof-error"] == kubetee_proof.PROOF_ERROR_NO_RECIPE
    assert "x-kubetee-proof-statement" not in response.headers


def test_the_mark_is_the_call_id_once():
    att._MINT_REFUSED.clear()
    refused = {"litellm_call_id": "call-1", "model": "m", "messages": []}
    att._mark_mint_refused(refused)

    assert not att._take_mint_refused({"litellm_call_id": "call-2", "model": "m", "messages": []})
    assert not att._take_mint_refused(None)
    assert not att._take_mint_refused({"model": "m"})
    # Another dict object of the same call (a fallback's copy, a callback's replacement) matches.
    assert att._take_mint_refused({"litellm_call_id": "call-1"})
    assert not att._take_mint_refused(refused)  # read once
    assert att._MINT_REFUSED == {}


def test_a_request_without_a_call_id_is_not_marked():
    att._MINT_REFUSED.clear()
    att._mark_mint_refused({"model": "m"})
    att._mark_mint_refused({"litellm_call_id": ""})
    att._mark_mint_refused(None)
    assert att._MINT_REFUSED == {}


def test_an_expired_mark_is_not_read(monkeypatch):
    att._MINT_REFUSED.clear()
    clock = [5.0]
    monkeypatch.setattr(att, "_now", lambda: clock[0])
    att._mark_mint_refused({"litellm_call_id": "call-1"})
    clock[0] += att._MINT_REFUSED_TTL_S

    assert not att._take_mint_refused({"litellm_call_id": "call-1"})
    assert att._MINT_REFUSED == {}


def test_the_marks_are_bounded():
    att._MINT_REFUSED.clear()
    for n in range(att._MINT_REFUSED_MAX + 5):
        att._mark_mint_refused({"litellm_call_id": f"call-{n}"})

    assert len(att._MINT_REFUSED) == att._MINT_REFUSED_MAX
    assert not att._take_mint_refused({"litellm_call_id": "call-0"})
    assert att._take_mint_refused({"litellm_call_id": f"call-{att._MINT_REFUSED_MAX + 4}"})
    att._MINT_REFUSED.clear()


# What a refused request returns to the client, by route. The route's own
# error handler decides: some keep the 429's headers, some rebuild the error
# and keep only its message.
_KEEPS_HEADERS = [
    ("POST", "/v1/chat/completions", CHAT, True),
    ("POST", "/v1/embeddings", {"model": EMBED, "input": "q"}, False),
    ("POST", "/v1/responses", {"model": SERVED, "input": "q"}, False),
    ("POST", "/v1/videos", {"model": SERVED, "prompt": "a cat", "seconds": "4", "aspect_ratio": "1:1"}, False),
    ("GET", "/v1/videos/video_unit_test_1", None, False),
    ("GET", "/v1/videos/video_unit_test_1/content", None, False),
]
_REBUILDS_ERROR = [
    ("POST", "/v1/messages", {"model": SERVED, "max_tokens": 8, "messages": [{"role": "user", "content": "q"}]}, True),
    ("POST", "/v1/completions", {"model": SERVED, "prompt": "q"}, False),
    ("POST", "/v1/images/generations", {"model": SERVED, "prompt": "a cat"}, False),
    ("POST", "/v1/moderations", {"model": SERVED, "input": "q"}, False),
    ("POST", "/v1/rerank", {"model": SERVED, "query": "q", "documents": ["a"]}, False),
]


@pytest.mark.parametrize("method, path, body, recipe", _KEEPS_HEADERS, ids=[p for _, p, _, _ in _KEEPS_HEADERS])
async def test_a_refusal_on_these_routes_returns_its_headers_and_message(gateway, monkeypatch, method, path, body, recipe):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))

    response = await _call(method, path, body)

    assert response.status_code == 429, response.text
    headers = kubetee_proof.rate_limit_headers(1, 60, RETRY_AFTER, proof_recipe=recipe)
    assert response.headers["retry-after"] == headers["Retry-After"]
    assert response.headers["x-kubetee-ratelimit-alternative"] == headers["X-KubeTEE-RateLimit-Alternative"]
    message = kubetee_proof.rate_limit_error(1, 60, RETRY_AFTER, proof_recipe=recipe)["error"]["message"]
    assert response.json()["error"]["message"] == message
    assert gateway.calls == []


@pytest.mark.parametrize("method, path, body, recipe", _REBUILDS_ERROR, ids=[p for _, p, _, _ in _REBUILDS_ERROR])
async def test_a_refusal_on_these_routes_returns_only_its_message(gateway, monkeypatch, method, path, body, recipe):
    monkeypatch.setattr(att, "_fresh_mint_limiter", Limiter(allowed=False))

    response = await _call(method, path, body)

    assert response.status_code == 429, response.text
    assert "retry-after" not in response.headers
    assert not any(name.startswith("x-kubetee-") for name in response.headers)
    message = kubetee_proof.rate_limit_error(1, 60, RETRY_AFTER, proof_recipe=recipe)["error"]["message"]
    assert message in response.text
    assert gateway.calls == []
