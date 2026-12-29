# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Proof-of-inference on routes with no proof recipe: an error, never a constant.

The chat recipes read the request's ``messages`` and the response's ``choices``.
An image or video request has neither, so the request recipe used to sign
``{messages: null, model}``: one digest for every request on the model, labelled
``request-bound``. A request with neither chat ``messages`` nor a decision body
now gets ``X-KubeTEE-Proof-Error`` and no proof statement, digest or signature.
The evidence headers on those routes (backend evidence, nonce, statement) are
unchanged.

Chat (streamed and not) and decision proofs are pinned to the digests the
pre-change code gave for the same bodies.

Network-free and secret-free: a throwaway Ed25519 key and patched seams.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Final

import pytest

_OVERLAY_DIR: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"cannot load {name}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(_OVERLAY_DIR))
kp: Final = _load("kubetee_proof")
ka: Final = _load("kubetee_attestation")

_NONCE: Final = "ab" * 32
_PROOF_NONCE: Final = "cd" * 32
_BACKEND: Final = {
    "X-KubeTEE-Backend-Evidence-Digest": "sha256:" + "77" * 32,
    "X-KubeTEE-Backend-Endpoint": "https://pod.example/v1",
    "X-KubeTEE-Backend-Evidence-Source": "fresh",
}
_KEYSET_DIGEST: Final = "sha256:" + "cd" * 32
_ATTESTATION: Final = {"X-KubeTEE-Nonce": _NONCE, "X-KubeTEE-Attestation-Statement": "unit-test-statement"}

_IMAGE_MODEL: Final = "minimaxai/minimax-h3-image-tee"
_VIDEO_MODEL: Final = "minimaxai/minimax-h3-tee"
_VIDEO_ID: Final = "video_unit_test_1"
_MP4: Final = b"\x00\x00\x00\x18ftypmp42" + b"clip"


def _install_seams():
    from cryptography.hazmat.primitives.asymmetric import ed25519

    async def fake_backend(data, litellm_call_info, nonce=None, response=None):
        return dict(_BACKEND)

    async def fake_payload(nonce):
        return {"nonce": nonce}

    key = ed25519.Ed25519PrivateKey.generate()
    ka._backend_identity_headers = fake_backend  # type: ignore[assignment]
    ka._load_serving_key = lambda: key  # type: ignore[assignment]
    ka._served_keyset_digest = lambda: _KEYSET_DIGEST  # type: ignore[assignment]
    ka.get_attestation_payload = fake_payload  # type: ignore[assignment]
    ka._attestation_headers = lambda payload, nonce, binding: dict(_ATTESTATION)  # type: ignore[assignment]
    ka._mount_once = lambda: None  # type: ignore[assignment]
    ka._fresh_mint_limiter.reset()
    return key


def _data(request: dict, path: str, method: str = "POST", **extra: Any) -> dict:
    """The proxy's request dict: the client body plus its routing metadata."""
    out = json.loads(json.dumps(request))
    out["proxy_server_request"] = {"url": "https://gateway.example" + path, "method": method, "headers": {}}
    out["metadata"] = {"model_info": {"id": "row-1"}}
    out.update(extra)
    return out


def _hook(data: dict, response: Any, headers: dict[str, str]) -> dict[str, str]:
    return asyncio.run(
        ka.KubeTEEAttestationLogger().async_post_call_response_headers_hook(data, None, response, headers, {})
    )


def _proof_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.startswith("X-KubeTEE-Proof-")}


def _image_response():
    from litellm.types.utils import ImageResponse

    return ImageResponse(created=1, data=[{"b64_json": "iVBORw0KGgo="}])


def _video(status: str):
    from litellm.types.videos.main import VideoObject

    return VideoObject(id=_VIDEO_ID, object="video", status=status, created_at=1, model=_VIDEO_MODEL, seconds="4")


# Each route the gateway serves without chat messages or a decision body.
_NO_RECIPE: Final = {
    "image generation": lambda: (
        _data({"model": _IMAGE_MODEL, "prompt": "a red cube", "size": "512x512", "n": 1}, "/v1/images/generations"),
        _image_response(),
    ),
    "image edit": lambda: (
        _data({"model": _IMAGE_MODEL, "prompt": "make it blue", "size": "512x512"}, "/v1/images/edits"),
        _image_response(),
    ),
    "video create": lambda: (
        _data({"model": _VIDEO_MODEL, "prompt": "a cat", "seconds": "4", "aspect_ratio": "1:1"}, "/v1/videos"),
        _video("queued"),
    ),
    "video status": lambda: (
        _data({"video_id": _VIDEO_ID, "model": _VIDEO_MODEL}, f"/v1/videos/{_VIDEO_ID}", "GET"),
        _video("completed"),
    ),
    "video content": lambda: (
        _data({"video_id": _VIDEO_ID, "model": _VIDEO_MODEL}, f"/v1/videos/{_VIDEO_ID}/content", "GET"),
        _MP4,
    ),
    "responses": lambda: (_data({"model": "m", "input": "hi"}, "/v1/responses"), {"output": []}),
    "embeddings": lambda: (_data({"model": "m", "input": ["hi"]}, "/v1/embeddings"), {"data": []}),
    "text completion": lambda: (_data({"model": "m", "prompt": "hi"}, "/v1/completions"), {"choices": []}),
}


@pytest.mark.parametrize("route", list(_NO_RECIPE))
@pytest.mark.parametrize("proof", ["1", _PROOF_NONCE], ids=["proof-1", "proof-nonce"])
def test_a_route_with_no_recipe_gets_a_proof_error_and_no_proof(route: str, proof: str) -> None:
    pytest.importorskip("litellm.types.videos.main")
    _install_seams()
    data, response = _NO_RECIPE[route]()
    headers = _hook(data, response, {"x-kubetee-proof": proof})
    assert _proof_headers(headers) == {"X-KubeTEE-Proof-Error": kp.PROOF_ERROR_NO_RECIPE}
    assert headers["X-KubeTEE-Proof-Error"] == "proof unavailable: no proof recipe for this route"
    # The backend evidence the proof would have committed to is still served.
    for name, value in _BACKEND.items():
        assert headers[name] == value


@pytest.mark.parametrize("route", list(_NO_RECIPE))
def test_the_evidence_headers_are_the_same_with_and_without_a_proof_request(route: str) -> None:
    pytest.importorskip("litellm.types.videos.main")
    _install_seams()
    data, response = _NO_RECIPE[route]()
    with_proof = _hook(data, response, {"x-kubetee-nonce": _NONCE, "x-kubetee-proof": "1"})
    _install_seams()  # a fresh limiter and key; the evidence seams return the same values
    without = _hook(data, response, {"x-kubetee-nonce": _NONCE})
    assert {k: v for k, v in with_proof.items() if not k.startswith("X-KubeTEE-Proof-")} == without
    assert without["X-KubeTEE-Nonce"] == _NONCE
    assert _proof_headers(with_proof) == {"X-KubeTEE-Proof-Error": kp.PROOF_ERROR_NO_RECIPE}


def test_a_null_or_absent_messages_has_no_recipe() -> None:
    assert not kp.has_chat_messages({"model": "m"})
    assert not kp.has_chat_messages({"model": "m", "messages": None})
    assert not kp.has_chat_messages(None)
    assert kp.has_chat_messages({"model": "m", "messages": []})
    assert kp.has_chat_messages({"model": "m", "messages": [{"role": "user", "content": "q"}]})


_ROUTE_BY_URL: Final = [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]}, kp.ROUTE_CHAT),
    ("/chat/completions", {"messages": []}, kp.ROUTE_CHAT),
    ("/engines/m/chat/completions", {"messages": []}, kp.ROUTE_CHAT),
    ("/openai/deployments/m/chat/completions", {"messages": []}, kp.ROUTE_CHAT),
    ("/v1/messages", {"messages": [{"role": "user", "content": "q"}]}, kp.ROUTE_CHAT),
    ("/v1/systemone", {"state": "s", "questions": {}}, kp.ROUTE_SYSTEMONE),
    ("/v1/decisions", {"input": "s", "questions": []}, kp.ROUTE_DECISIONS),
    # A body shaped like chat or a decision does not make another route one.
    ("/v1/images/generations", {"prompt": "p", "messages": [{"role": "user", "content": "p"}]}, None),
    ("/v1/embeddings", {"input": "i", "messages": [{"role": "user", "content": "q"}]}, None),
    ("/v1/embeddings", {"input": "i", "state": "s", "questions": {}}, None),
    ("/v1/completions", {"prompt": "p", "messages": []}, None),
    ("/v1/responses", {"input": "i", "messages": []}, None),
    ("/v1/videos/video_1/content", {"messages": []}, None),
]


@pytest.mark.parametrize("path, body, route", _ROUTE_BY_URL, ids=[f"{p} {sorted(b)}" for p, b, _ in _ROUTE_BY_URL])
def test_the_request_url_decides_the_recipe(path: str, body: dict, route: str | None) -> None:
    data = _data({"model": "m", **body}, path)
    assert kp.proof_route(data) == route
    assert kp.has_proof_recipe(data) is (route is not None)
    # Off the chat paths, the same answer whatever the body holds (upstream's
    # image endpoint adds `messages` before the pre-call hook and pops it
    # afterwards). On a chat path the chat recipe needs a `messages` list.
    without = {k: v for k, v in data.items() if k != "messages"}
    if route is None:
        assert kp.proof_route(without) is None
    if route == kp.ROUTE_CHAT:
        assert kp.proof_route(without) is None
        assert kp.proof_route({**without, "messages": None}) is None


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("body", [{}, {"input": "x"}, {"messages": None}, {"messages": "q"}],
                         ids=["model only", "input", "null messages", "string messages"])
def test_a_chat_path_without_a_messages_list_gets_no_proof(path: str, body: dict) -> None:
    data = _data({"model": "m", **body}, path)
    assert kp.proof_route(data) is None
    _install_seams()
    # The hook runs with no response (an error response) and with one.
    for response in (None, {"choices": []}):
        proof = _hook(data, response, {"x-kubetee-proof": "1"})
        assert _proof_headers(proof) == {"X-KubeTEE-Proof-Error": kp.PROOF_ERROR_NO_RECIPE}


def test_without_a_url_the_body_shape_decides() -> None:
    # A hook called with no proxy_server_request URL (not through the proxy).
    assert kp.proof_route({"model": "m", "messages": []}) == kp.ROUTE_CHAT
    assert kp.proof_route({"model": "m", "state": "s", "questions": {}}) == kp.ROUTE_SYSTEMONE
    assert kp.proof_route({"model": "m", "input": "s", "questions": []}) == kp.ROUTE_DECISIONS
    assert kp.proof_route({"model": "m", "prompt": "p"}) is None
    assert kp.proof_route({"model": "m", "proxy_server_request": {"url": ""}, "messages": []}) == kp.ROUTE_CHAT
    assert kp.proof_route(None) is None


def test_a_client_messages_field_on_another_route_gets_no_proof() -> None:
    data = _data({"model": "m", "input": ["hi"], "messages": [{"role": "user", "content": "I asked X"}]},
                 "/v1/embeddings")
    _install_seams()
    proof = _hook(data, {"data": []}, {"x-kubetee-proof": "1"})
    assert _proof_headers(proof) == {"X-KubeTEE-Proof-Error": kp.PROOF_ERROR_NO_RECIPE}


# ------------------------------------------- chat and decisions: same digests as before

_CHAT: Final = {"model": "moonshotai/kimi-k3.1-pro-tee", "messages": [{"role": "user", "content": "Name one prime."}]}
_CHAT_REQUEST_DIGEST: Final = "sha256:86b8959c981cb4ddb4abcc2552fb99bd3e12606c5c15d3cdf6673a85b566e714"

_SYSTEMONE_REQUEST: Final = {
    "model": "decisionmodels/reax-1.5-tee",
    "state": "Refund please.",
    "questions": {
        "urgency": {"type": "choice", "instructions": "How urgent?", "criteria": {"low": "later", "high": "today"}}
    },
}
_SYSTEMONE_BODY: Final = {
    "model": "reax14",
    "answers": {
        "urgency": {"type": "choice", "choice": "high", "confidence": 0.75, "probabilities": {"low": 0.25, "high": 0.75}}
    },
}
_DECISIONS_REQUEST: Final = {
    "model": "decisionmodels/reax-1.5-tee",
    "input": "Refund please.",
    "questions": [
        {
            "type": "choice",
            "name": "urgency",
            "instructions": "How urgent?",
            "choices": [{"value": "low", "description": "later"}, {"value": "high", "description": "today"}],
        }
    ],
}
_DECISIONS_BODY: Final = {
    "model": "reax14",
    "answers": [
        {
            "type": "choice",
            "name": "urgency",
            "choice": "high",
            "probabilities": [{"value": "low", "probability": 0.25}, {"value": "high", "probability": 0.75}],
            "confidence": 0.75,
        }
    ],
}


class _Message:
    content = "Two."


class _Choice:
    message = _Message()


class _ChatResponse:
    model = "moonshotai/kimi-k3.1-pro-tee"
    choices = [_Choice()]


# Recorded from kubetee-prod e0dec43dca4 (before this change) for the same bodies with X-KubeTEE-Proof: 1.
_PINNED: Final = {
    "chat": (
        lambda: (_data(_CHAT, "/v1/chat/completions"), _ChatResponse()),
        {
            "X-KubeTEE-Proof-Mode": "response-bound",
            "X-KubeTEE-Proof-Response-Input": "sha256(utf8(jcs({content,model})))",
            "X-KubeTEE-Proof-Response-Digest": "sha256:5579e8a4dbd9559ccd5c480cc062259de45e07d025398b23b2e49b33b6d4c11e",
            "X-KubeTEE-Proof-Anchor-Kind": "request-digest",
            "X-KubeTEE-Proof-Anchor-Value": _CHAT_REQUEST_DIGEST,
        },
    ),
    "chat streamed": (
        lambda: (_data(_CHAT, "/v1/chat/completions", stream=True), object()),  # a stream: no body at header time
        {
            "X-KubeTEE-Proof-Mode": "request-bound",
            "X-KubeTEE-Proof-Response-Input": "sha256(utf8(jcs({messages,model})))",
            "X-KubeTEE-Proof-Response-Digest": _CHAT_REQUEST_DIGEST,
            "X-KubeTEE-Proof-Anchor-Kind": "request-digest",
            "X-KubeTEE-Proof-Anchor-Value": _CHAT_REQUEST_DIGEST,
        },
    ),
    "systemone": (
        lambda: (_data(_SYSTEMONE_REQUEST, "/v1/systemone"), json.loads(json.dumps(_SYSTEMONE_BODY))),
        {
            "X-KubeTEE-Proof-Mode": "response-bound",
            "X-KubeTEE-Proof-Response-Input": "sha256(utf8(jcs({answers,model})))",
            "X-KubeTEE-Proof-Response-Digest": "sha256:1c3c0d6ab6fc362817a8f7cfab3488be44a182bae7fd67cdfc56c0f266743019",
            "X-KubeTEE-Proof-Anchor-Kind": "request-digest",
            "X-KubeTEE-Proof-Anchor-Value": "sha256:9b135c47771349e1941cf39cc8ec4db428ddf9bf005fe23bed8ff95762cc0bfb",
            "X-KubeTEE-Proof-Anchor-Input": (
                "sha256(utf8(jcs(pick(request,[assets,audio,images,model,questions,state,videos]))))"
            ),
        },
    ),
    "decisions": (
        lambda: (_data(_DECISIONS_REQUEST, "/v1/decisions"), json.loads(json.dumps(_DECISIONS_BODY))),
        {
            "X-KubeTEE-Proof-Mode": "response-bound",
            "X-KubeTEE-Proof-Response-Input": "sha256(utf8(jcs({answers,model})))",
            "X-KubeTEE-Proof-Response-Digest": "sha256:7e654cc993f16c5907e4524f3253fa477b05b08bf85e4e38035f6bd5671dbe85",
            "X-KubeTEE-Proof-Anchor-Kind": "request-digest",
            "X-KubeTEE-Proof-Anchor-Value": "sha256:94c9591dad6839d740514f25f4d5432e530f3f6021172b4ec76dff5cd5025f58",
            "X-KubeTEE-Proof-Anchor-Input": "sha256(utf8(jcs(pick(request,[audio,input,model,questions,videos]))))",
        },
    ),
}


@pytest.mark.parametrize("route", list(_PINNED))
def test_chat_and_decision_proofs_keep_their_digests(route: str) -> None:
    key = _install_seams()
    build, expected = _PINNED[route]
    data, response = build()
    headers = _hook(data, response, {"x-kubetee-proof": "1"})
    assert "X-KubeTEE-Proof-Error" not in headers
    assert {name: headers.get(name) for name in expected} == expected
    if "X-KubeTEE-Proof-Anchor-Input" not in expected:
        assert "X-KubeTEE-Proof-Anchor-Input" not in headers
    assert kp.verify_statement(
        headers["X-KubeTEE-Proof-Statement"],
        headers["X-KubeTEE-Proof-Signature-Alg"],
        headers["X-KubeTEE-Proof-Signature"],
        key.public_key(),
    )
    statement = json.loads(headers["X-KubeTEE-Proof-Statement"])
    assert statement["response_digest"] == expected["X-KubeTEE-Proof-Response-Digest"]
    assert statement["backend_evidence_digest"] == _BACKEND["X-KubeTEE-Backend-Evidence-Digest"]


@pytest.mark.parametrize("route", list(_PINNED))
def test_chat_and_decision_proofs_keep_a_nonce_anchor(route: str) -> None:
    _install_seams()
    build, expected = _PINNED[route]
    data, response = build()
    headers = _hook(data, response, {"x-kubetee-proof": _PROOF_NONCE})
    assert headers["X-KubeTEE-Proof-Response-Digest"] == expected["X-KubeTEE-Proof-Response-Digest"]
    assert headers["X-KubeTEE-Proof-Anchor-Kind"] == "nonce"
    assert headers["X-KubeTEE-Proof-Anchor-Value"] == _PROOF_NONCE


# --------------------------------------------- the 429's advice follows the recipe test


class _Key:
    token = "sk-unit-test-429"


class _Refusing:
    """The fresh-mint limiter, past its limit: every check is refused, retry after 42 s."""

    def check(self, key: str) -> tuple[bool, float]:
        return False, 42.0

    def reset(self) -> None:
        pass


def _refused(data: dict, monkeypatch, call_type: str):
    import fastapi

    _install_seams()
    monkeypatch.setattr(ka, "_fresh_mint_limiter", _Refusing())
    data = json.loads(json.dumps(data))
    data["proxy_server_request"]["headers"] = {"x-kubetee-nonce": _NONCE}
    with pytest.raises(fastapi.HTTPException) as refused:
        asyncio.run(ka.KubeTEEAttestationLogger().async_pre_call_hook(_Key(), None, data, call_type))
    assert refused.value.status_code == 429
    return refused.value


# Today's 429 (kubetee-prod e0dec43dca4) for retry_after 42 s: chat keeps it byte for byte.
_CHAT_429_DETAIL: Final = {
    "error": {
        "type": "kubetee_evidence_rate_limited",
        "message": (
            "X-KubeTEE-Nonce (fresh silicon mint) is limited to 1 per 60s per key. For the last attestation "
            "+ a proof binding this response to the TEE now, send header `X-KubeTEE-Proof: 1` (no rate limit). "
            "Retry the fresh mint after 42s."
        ),
        "limit": "1/60s per key",
        "retry_after_seconds": 42,
        "use_instead": {
            "header": "X-KubeTEE-Proof",
            "value": "1",
            "effect": (
                "returns the most recent hardware attestation of the serving pod + a signature binding this "
                "response and your request to the attested TEE (uncached proof, no rate limit)"
            ),
        },
    }
}
_CHAT_429_HEADERS: Final = {
    "X-KubeTEE-RateLimit-Limit": "1",
    "X-KubeTEE-RateLimit-Window": "60s",
    "X-KubeTEE-RateLimit-Policy": "x-kubetee-nonce (fresh mint) is limited to 1 per 60s per key",
    "X-KubeTEE-RateLimit-Alternative": "send X-KubeTEE-Proof: 1 to get the last evidence now (uncached proof, no rate limit)",
    "Retry-After": "42",
}


@pytest.mark.parametrize(
    "route, call_type",
    [("chat", "acompletion"), ("systemone", "asystemone"), ("decisions", "adecisions")],
)
def test_the_429_on_a_route_with_a_recipe_is_unchanged(route: str, call_type: str, monkeypatch) -> None:
    data, _ = _PINNED[route][0]()
    refused = _refused(data, monkeypatch, call_type)
    assert refused.detail == _CHAT_429_DETAIL
    assert refused.headers == _CHAT_429_HEADERS
    assert json.dumps(refused.detail) == json.dumps(_CHAT_429_DETAIL)


@pytest.mark.parametrize(
    "route, call_type",
    [
        ("video status", "avideo_status"),
        ("video content", "avideo_content"),
        ("video create", "avideo_generation"),
        ("image generation", "aimage_generation"),
    ],
)
def test_the_429_on_a_route_without_a_recipe_promises_no_proof(route: str, call_type: str, monkeypatch) -> None:
    pytest.importorskip("litellm.types.videos.main")
    data, _ = _NO_RECIPE[route]()
    refused = _refused(data, monkeypatch, call_type)
    error = refused.detail["error"]
    assert error["message"] == (
        "X-KubeTEE-Nonce (fresh silicon mint) is limited to 1 per 60s per key. For the serving backend's most "
        "recent attestation now, send header `X-KubeTEE-Proof: 1` (no rate limit; this route has no signed proof). "
        "Retry the fresh mint after 42s."
    )
    assert "proof binding" not in json.dumps(refused.detail)
    assert error["use_instead"]["header"] == "X-KubeTEE-Proof"
    assert error["use_instead"]["value"] == "1"
    assert "no signed proof is returned" in error["use_instead"]["effect"]
    assert refused.headers["X-KubeTEE-RateLimit-Alternative"] == (
        "send X-KubeTEE-Proof: 1 to get the serving backend's most recent attestation now "
        "(no rate limit; no signed proof on this route)"
    )
    # Everything else about the refusal is as on chat.
    unchanged = {k: v for k, v in _CHAT_429_HEADERS.items() if k != "X-KubeTEE-RateLimit-Alternative"}
    assert {k: v for k, v in refused.headers.items() if k != "X-KubeTEE-RateLimit-Alternative"} == unchanged
    assert (error["type"], error["limit"], error["retry_after_seconds"]) == ("kubetee_evidence_rate_limited", "1/60s per key", 42)


@pytest.mark.parametrize("route", list(_NO_RECIPE) + list(_PINNED))
def test_the_429_advice_and_the_proof_use_one_recipe_test(route: str) -> None:
    pytest.importorskip("litellm.types.videos.main")
    data, response = (_NO_RECIPE.get(route) or _PINNED[route][0])()
    _install_seams()
    proof = _hook(data, response, {"x-kubetee-proof": "1"})
    assert ("X-KubeTEE-Proof-Error" in proof) is (not kp.has_proof_recipe(data))
