"""A request the fresh-mint limit refuses makes no gateway mint.

The 429 that ``async_pre_call_hook`` raises reaches LiteLLM's failure path,
which calls the response-header hook with ``response=None``. That hook minted
the gateway's own SNP evidence for the refused nonce (a call to the attestation
agent and a key-possession signature) and returned it on the 429. The pre-call
hook now marks the refused request (its own dict, by identity) and the
response-header hook skips the mint for it. The 429 keeps its body,
``Retry-After`` and ``X-KubeTEE-RateLimit-*`` headers.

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

import kubetee_attestation as att  # noqa: E402
import kubetee_proof  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
SERVED = "moonshotai/kimi-k3.1-pro-tee"
FAILING = "moonshotai/kimi-k3.1-pro-failing-tee"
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
    router = Router(
        model_list=[
            {
                "model_name": SERVED,
                "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_key": "sk-unit-test-backend",
                                   "num_retries": 0, "mock_response": "hi"},
                "model_info": {"id": "served-row"},
            },
            {
                "model_name": FAILING,
                "litellm_params": {"model": "openai/moonshotai/Kimi-K3.1-Pro", "api_key": "sk-unit-test-backend",
                                   "api_base": f"http://127.0.0.1:{_closed_port()}/v1", "num_retries": 0},
                "model_info": {"id": "failing-row"},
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


async def _call(method: str, path: str, body: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.request(
            method, path, json=body,
            headers={"Authorization": f"Bearer {MASTER_KEY}", "X-KubeTEE-Nonce": NONCE},
        )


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


def test_the_mark_matches_only_the_refused_dict_once():
    att._MINT_REFUSED.clear()
    refused = {"model": "m", "messages": []}
    att._mark_mint_refused(refused)

    assert not att._take_mint_refused(dict(refused))  # an equal dict is another request
    assert not att._take_mint_refused(None)
    assert att._take_mint_refused(refused)
    assert not att._take_mint_refused(refused)  # read once
    assert att._MINT_REFUSED == {}


def test_the_marks_are_bounded():
    att._MINT_REFUSED.clear()
    refused = [{"n": n} for n in range(att._MINT_REFUSED_MAX + 5)]
    for data in refused:
        att._mark_mint_refused(data)

    assert len(att._MINT_REFUSED) == att._MINT_REFUSED_MAX
    assert not att._take_mint_refused(refused[0])
    assert att._take_mint_refused(refused[-1])
    att._MINT_REFUSED.clear()
