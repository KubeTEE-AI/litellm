# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A present but malformed X-KubeTEE-Nonce is refused with a 400 before any backend is called.

The nonce asks for request-bound evidence and must be exactly 64 hexadecimal
characters. A malformed one used to get a normal answer with only an
``X-KubeTEE-Attestation-Error`` header, so a client could take the answer for
one that carried evidence. ``async_pre_call_hook`` now refuses it with an
OpenAI-style 400 whose message says what the header must be.

Rules pinned here:
  * absent header: unchanged (the request is served, no evidence headers);
  * valid (64 hex, lower or upper case; surrounding whitespace kept as before):
    served with the fresh evidence, as before;
  * an empty or whitespace-only value counts as absent (served as before);
  * short, long and non-hex values: 400, on chat (streaming included),
    ``/v1/messages``, ``/v1/responses`` and embeddings;
  * the refusal happens before the backend: the refused rows dial a closed
    loopback port, so a call that reached the backend would fail with a 5xx,
    not a 400; no fresh-mint permit is taken and no evidence is minted;
  * nothing reaches the success (billing) path.

Every request goes through the real proxy app and router.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_privacy  # noqa: E402

kubetee_privacy.install_on_import()

import kubetee_attestation as att  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
SERVED = "unit-served-tee"
UNREACHABLE = "unit-unreachable-tee"
EMBED_UNREACHABLE = "unit-embed-unreachable-tee"
NONCE = "ab" * 32


class Limiter:
    def __init__(self) -> None:
        self.calls = 0

    def check(self, key: str) -> tuple[bool, float]:
        self.calls += 1
        return True, 0.0

    def reset(self) -> None:
        pass


class Mints:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def payload(self, nonce):
        self.calls.append(nonce)
        return {"nonce": nonce}

    @staticmethod
    def headers(payload, nonce, binding):
        return {"X-KubeTEE-Nonce": nonce, "X-KubeTEE-Attestation-Snp": "unit-test-report"}


class Successes(CustomLogger):
    """Counts the success events (the path spend is logged from)."""

    def __init__(self) -> None:
        super().__init__()
        self.events = 0

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.events += 1


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def gateway(monkeypatch):
    mints = Mints()
    limiter = Limiter()
    successes = Successes()
    monkeypatch.setattr(att, "get_attestation_payload", mints.payload)
    monkeypatch.setattr(att, "_attestation_headers", Mints.headers)
    monkeypatch.setattr(att, "_fresh_mint_limiter", limiter)

    async def backend_headers(data, litellm_call_info, nonce=None, response=None):
        return {"X-KubeTEE-Backend-Attested": "unit-test-backend"}

    monkeypatch.setattr(att, "_backend_identity_headers", backend_headers)
    closed = f"http://127.0.0.1:{_closed_port()}/v1"
    # Every row stands for a KubeTEE TEE row: a "-tee" group is served only by rows tagged "tee" or
    # KubeTEE-hosted (kubetee_attestation.refuse_non_tee_row), and these run on mocks or 127.0.0.1.
    router = Router(
        model_list=[
            {
                "model_name": SERVED,
                "litellm_params": {"model": "openai/unit-model", "api_key": "sk-unit-test-backend",
                                   "num_retries": 0, "mock_response": "hi"},
                "model_info": {"id": "served-row", "tags": ["tee"]},
            },
            {
                "model_name": UNREACHABLE,
                "litellm_params": {"model": "openai/unit-model", "api_key": "sk-unit-test-backend",
                                   "api_base": closed, "num_retries": 0},
                "model_info": {"id": "unreachable-row", "tags": ["tee"]},
            },
            {
                "model_name": EMBED_UNREACHABLE,
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "sk-unit-test-backend",
                                   "api_base": closed, "num_retries": 0},
                "model_info": {"id": "embed-unreachable-row", "mode": "embedding", "tags": ["tee"]},
            },
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger, successes])
    att._MINT_REFUSED.clear()
    yield {"mints": mints, "limiter": limiter, "successes": successes}
    att._MINT_REFUSED.clear()


async def _call(path: str, body: dict, nonce: str | None) -> httpx.Response:
    headers = {"Authorization": f"Bearer {MASTER_KEY}"}
    if nonce is not None:
        headers["X-KubeTEE-Nonce"] = nonce
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json=body, headers=headers)


def _chat(model: str, **extra) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, **extra}


MALFORMED = {
    "short": "ab" * 31,
    "long": "ab" * 33,
    "non-hex": "zz" + "ab" * 31,
    "inner space": "ab" * 16 + " " + "ab" * 15 + "a",
}

ROUTES = {
    "chat": ("/v1/chat/completions", _chat(UNREACHABLE)),
    "chat streamed": ("/v1/chat/completions", _chat(UNREACHABLE, stream=True)),
    "messages": ("/v1/messages", {"model": UNREACHABLE, "max_tokens": 8,
                                  "messages": [{"role": "user", "content": "hello"}]}),
    "messages streamed": ("/v1/messages", {"model": UNREACHABLE, "max_tokens": 8, "stream": True,
                                           "messages": [{"role": "user", "content": "hello"}]}),
    "responses": ("/v1/responses", {"model": UNREACHABLE, "input": "hello"}),
    "responses streamed": ("/v1/responses", {"model": UNREACHABLE, "input": "hello", "stream": True}),
    "embeddings": ("/v1/embeddings", {"model": EMBED_UNREACHABLE, "input": "hello"}),
}


def _error_message(response: httpx.Response) -> str:
    body = response.json()
    error = body.get("error", body)
    message = error.get("message") if isinstance(error, dict) else error
    return message if isinstance(message, str) else str(body)


@pytest.mark.parametrize("value", list(MALFORMED.values()), ids=list(MALFORMED))
@pytest.mark.parametrize("route", list(ROUTES.values()), ids=list(ROUTES))
async def test_a_malformed_nonce_is_refused_before_the_backend(gateway, route, value):
    path, body = route

    response = await _call(path, body, value)

    # A call that reached the closed-port backend would fail with a 5xx.
    assert response.status_code == 400, response.text
    assert "must be exactly 64 hexadecimal characters" in _error_message(response)
    assert gateway["limiter"].calls == 0
    assert gateway["mints"].calls == []
    assert gateway["successes"].events == 0
    assert "x-kubetee-attestation-snp" not in response.headers


async def test_the_400_is_an_openai_style_error(gateway):
    response = await _call("/v1/chat/completions", _chat(UNREACHABLE), "abc")

    assert response.status_code == 400, response.text
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["message"].startswith(att.INVALID_NONCE_MESSAGE.split(" (")[0])
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "X-KubeTEE-Nonce"


async def test_a_malformed_nonce_is_refused_even_on_a_row_that_would_answer(gateway):
    response = await _call("/v1/chat/completions", _chat(SERVED), "ab" * 31)

    assert response.status_code == 400, response.text
    assert gateway["successes"].events == 0


@pytest.mark.parametrize("value", [None, "", "   "], ids=["absent", "empty", "whitespace only"])
async def test_no_header_changes_nothing(gateway, value):
    response = await _call("/v1/chat/completions", _chat(SERVED), value)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "hi"
    assert gateway["mints"].calls == []
    assert not any(k.lower().startswith("x-kubetee-attestation") for k in response.headers)
    assert gateway["limiter"].calls == 0


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "whitespace only"])
async def test_an_empty_header_on_a_stream_is_served_as_absent(gateway, value):
    response = await _call("/v1/chat/completions", _chat(SERVED, stream=True), value)

    assert response.status_code == 200, response.text
    assert "data:" in response.text
    assert gateway["mints"].calls == []
    assert "x-kubetee-attestation-error" not in response.headers


@pytest.mark.parametrize("value, normalized", [
    (NONCE, NONCE),
    (NONCE.upper(), NONCE),
    (f"  {NONCE}  ", NONCE),
], ids=["lower-case hex", "upper-case hex", "surrounding whitespace"])
async def test_a_valid_nonce_is_served_with_its_evidence(gateway, value, normalized):
    response = await _call("/v1/chat/completions", _chat(SERVED), value)

    assert response.status_code == 200, response.text
    assert gateway["limiter"].calls == 1
    assert gateway["mints"].calls == [normalized]
    assert response.headers["x-kubetee-nonce"] == normalized
    assert response.headers["x-kubetee-attestation-snp"] == "unit-test-report"


async def test_a_valid_nonce_on_a_stream_is_served(gateway):
    response = await _call("/v1/chat/completions", _chat(SERVED, stream=True), NONCE)

    assert response.status_code == 200, response.text
    assert "data:" in response.text
    assert gateway["mints"].calls == [NONCE]
    assert response.headers["x-kubetee-nonce"] == NONCE


def test_the_validator_keeps_todays_rule():
    assert att._nonce_header({"X-KubeTEE-Nonce": ""}) is None
    assert att._nonce_header({"X-KubeTEE-Nonce": "  "}) is None
    assert att._nonce_header({"x-kubetee-nonce": "abc"}) == "abc"
    assert att._validate_nonce(NONCE) == NONCE
    assert att._validate_nonce(NONCE.upper()) == NONCE
    for value in MALFORMED.values():
        assert att._validate_nonce(value) is None
