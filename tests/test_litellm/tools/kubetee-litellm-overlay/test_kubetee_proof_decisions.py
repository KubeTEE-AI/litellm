# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Proof-of-inference on the decision routes (/v1/systemone, /v1/decisions).

A decision request has no `messages` and its response no `choices`, so the chat
recipes bound only the model name: two different decision calls got the same
digest. These gates pin the decision recipes:

  * response-bound: sha256(utf8(jcs({answers,model}))) of the JSON body the
    client receives, recomputable by the client from the parsed body, floats
    included (RFC 8785 number serialization).
  * `X-KubeTEE-Proof: 1` anchors a digest of the decision request
    (pick(request, [...])) and names that recipe in the signed statement and in
    X-KubeTEE-Proof-Anchor-Input; `X-KubeTEE-Proof: <64hex>` keeps the nonce.
  * no response body / streaming: request-bound on the decision request digest.
  * chat proofs are unchanged, byte for byte.

Network-free and secret-free: a throwaway Ed25519 key and patched seams.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

import pytest

_OVERLAY_DIR: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"


def _ensure_packages() -> None:
    """Minimal `litellm` + `fastapi` stubs only when the real ones are absent."""
    try:  # pragma: no cover - trivial import probe
        import litellm.integrations.custom_logger  # noqa: F401
    except Exception:
        litellm_mod = types.ModuleType("litellm")
        integrations = types.ModuleType("litellm.integrations")
        custom_logger = types.ModuleType("litellm.integrations.custom_logger")

        class CustomLogger:  # noqa: D401 - stub base class
            pass

        custom_logger.CustomLogger = CustomLogger
        logging_mod = types.ModuleType("litellm._logging")

        class _L:
            def error(self, *a: Any, **k: Any) -> None:
                pass

            def info(self, *a: Any, **k: Any) -> None:
                pass

        logging_mod.verbose_proxy_logger = _L()
        sys.modules["litellm"] = litellm_mod
        sys.modules["litellm.integrations"] = integrations
        sys.modules["litellm.integrations.custom_logger"] = custom_logger
        sys.modules["litellm._logging"] = logging_mod

    try:  # pragma: no cover - trivial import probe
        import fastapi  # noqa: F401
    except Exception:
        fastapi_mod = types.ModuleType("fastapi")

        class HTTPException(Exception):
            def __init__(self, status_code: int, detail=None, headers=None):
                super().__init__(status_code, detail)
                self.status_code = status_code
                self.detail = detail
                self.headers = headers or {}

        fastapi_mod.HTTPException = HTTPException
        sys.modules["fastapi"] = fastapi_mod


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"cannot load {name}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ensure_packages()
sys.path.insert(0, str(_OVERLAY_DIR))
kp: Final = _load("kubetee_proof")
ka: Final = _load("kubetee_attestation")

_NONCE: Final = "ab" * 32
_BACKEND_DIGEST: Final = "sha256:" + "77" * 32
_KEYSET_DIGEST: Final = "sha256:" + "cd" * 32
_MODEL: Final = "decisionmodels/reax-1.4-tee"
_SYSTEMONE_URL: Final = "https://gateway.example/v1/systemone"
_DECISIONS_URL: Final = "https://gateway.example/v1/decisions"

# The digest both decision calls got before this change: {messages: null, model}.
_CHAT_RECIPE_ON_DECISION: Final = "sha256:f2fef1b619df303e97988583c30d56e8c6848dc999172435b7973ff09b40f4ff"

_SYSTEMONE_REQUEST: Final = {
    "model": _MODEL,
    "state": "Customer wrote: I was charged twice for order #4411 and want one charge refunded today.",
    "questions": {
        "is_refund_request": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "urgency": {
            "type": "choice",
            "instructions": "How urgent is this?",
            "criteria": {"low": "can wait a week", "high": "needs action today"},
        },
        "frustration": {
            "type": "score",
            "instructions": "How frustrated is the customer?",
            "criteria": ["calm", "mildly annoyed", "angry"],
        },
    },
}

_DECISIONS_REQUEST: Final = {
    "model": _MODEL,
    "input": "Customer wrote: I was charged twice for order #4411 and want one charge refunded today.",
    "questions": [
        {"type": "predicate", "name": "is_refund_request", "instructions": "Is the customer asking for a refund?"},
        {
            "type": "choice",
            "name": "urgency",
            "instructions": "How urgent is this?",
            "choices": [
                {"value": "low", "description": "can wait a week"},
                {"value": "high", "description": "needs action today"},
            ],
        },
        {
            "type": "score",
            "name": "frustration",
            "instructions": "How frustrated is the customer?",
            "levels": [{"label": "calm"}, {"label": "mildly annoyed"}, {"label": "angry"}],
        },
    ],
}

# Realistic probabilities: shortest round-trip doubles, one below 1e-6.
_SYSTEMONE_BODY: Final = {
    "model": _MODEL,
    "answers": {
        "is_refund_request": {"type": "noul", "noul": 0.9977678310847432},
        "urgency": {
            "type": "choice",
            "choice": "high",
            "confidence": 0.9312345678901234,
            "probabilities": {"low": 0.06876543210987655, "high": 0.9312345678901234},
        },
        "frustration": {
            "type": "score",
            "score": 1.2,
            "confidence": 0.5,
            "legend": {"0": "calm", "1": "mildly annoyed", "2": "angry"},
            "probabilities": {"0": 2.5e-07, "1": 0.79999975, "2": 0.2},
        },
    },
    "usage": {"input_tokens": 120, "output_tokens": 3},
    "provenance": {"provider": "eu_jev", "request_id": "req-1"},
}

_DECISIONS_BODY: Final = {
    "model": _MODEL,
    "answers": [
        {"type": "predicate", "name": "is_refund_request", "probability": 0.9977678310847432},
        {
            "type": "choice",
            "name": "urgency",
            "choice": "high",
            "probabilities": [
                {"value": "low", "probability": 0.06876543210987655},
                {"value": "high", "probability": 0.9312345678901234},
            ],
            "confidence": 0.9312345678901234,
        },
        {
            "type": "score",
            "name": "frustration",
            "score": 1.0,
            "probabilities": [
                {"value": 0, "label": "calm", "probability": 2.5e-07},
                {"value": 1, "label": "mildly annoyed", "probability": 0.79999975},
                {"value": 2, "label": "angry", "probability": 0.2},
            ],
            "confidence": 0.79999975,
        },
    ],
    "usage": {"input_tokens": 120, "output_tokens": 3, "total_tokens": 123},
}


def _ed25519():
    from cryptography.hazmat.primitives.asymmetric import ed25519

    return ed25519.Ed25519PrivateKey.generate()


def _install_seams():
    async def fake_backend(data, litellm_call_info, nonce=None, response=None):
        return {
            "X-KubeTEE-Backend-Evidence-Digest": _BACKEND_DIGEST,
            "X-KubeTEE-Backend-Endpoint": "https://pod.example/v1",
            "X-KubeTEE-Backend-Evidence-Source": "cache",
        }

    key = _ed25519()
    ka._backend_identity_headers = fake_backend  # type: ignore[assignment]
    ka._load_serving_key = lambda: key  # type: ignore[assignment]
    ka._served_keyset_digest = lambda: _KEYSET_DIGEST  # type: ignore[assignment]
    ka._mount_once = lambda: None  # type: ignore[assignment]
    ka._fresh_mint_limiter.reset()
    return key


def _data(request: dict, url: str, **extra: Any) -> dict:
    """The proxy's request dict: the client body plus its routing metadata."""
    out = json.loads(json.dumps(request))
    out["proxy_server_request"] = {"url": url, "method": "POST", "headers": {}}
    out["metadata"] = {"model_info": {"id": "row-1"}}
    out.update(extra)
    return out


def _hook(data: dict, response: Any, proof: str) -> dict:
    return asyncio.run(
        ka.KubeTEEAttestationLogger().async_post_call_response_headers_hook(
            data, None, response, {"x-kubetee-proof": proof}, {}
        )
    )


def _client_sha256_jcs(obj: Any) -> str:
    """The client side: hash RFC 8785 JCS of values parsed from the body."""
    return "sha256:" + hashlib.sha256(kp.jcs_json(obj).encode("utf-8")).hexdigest()


def _client_response_digest(body_bytes: bytes) -> str:
    body = json.loads(body_bytes)
    return _client_sha256_jcs({"answers": body["answers"], "model": body.get("model")})


def _client_request_digest(body: dict, fields: tuple[str, ...]) -> str:
    return _client_sha256_jcs({k: body[k] for k in fields if k in body})


def _verify(headers: dict, key) -> dict:
    stmt = headers["X-KubeTEE-Proof-Statement"]
    assert kp.verify_statement(
        stmt, headers["X-KubeTEE-Proof-Signature-Alg"], headers["X-KubeTEE-Proof-Signature"], key.public_key()
    )
    return json.loads(stmt)


# --------------------------------------------------------------------------- JCS


# RFC 8785 Appendix B: IEEE 754 bit patterns and their ECMAScript serialization.
_RFC8785_NUMBERS: Final = {
    "0000000000000000": "0",
    "8000000000000000": "0",
    "0000000000000001": "5e-324",
    "8000000000000001": "-5e-324",
    "7fefffffffffffff": "1.7976931348623157e+308",
    "ffefffffffffffff": "-1.7976931348623157e+308",
    "4340000000000000": "9007199254740992",
    "c340000000000000": "-9007199254740992",
    "4430000000000000": "295147905179352830000",
    "44b52d02c7e14af5": "9.999999999999997e+22",
    "44b52d02c7e14af6": "1e+23",
    "44b52d02c7e14af7": "1.0000000000000001e+23",
    "444b1ae4d6e2ef4e": "999999999999999700000",
    "444b1ae4d6e2ef4f": "999999999999999900000",
    "444b1ae4d6e2ef50": "1e+21",
    "3eb0c6f7a0b5ed8c": "9.999999999999997e-7",
    "3eb0c6f7a0b5ed8d": "0.000001",
    "41b3de4355555553": "333333333.3333332",
    "41b3de4355555554": "333333333.33333325",
    "41b3de4355555555": "333333333.3333333",
    "41b3de4355555556": "333333333.3333334",
    "41b3de4355555557": "333333333.33333343",
    "becbf647612f3696": "-0.0000033333333333333333",
    "43143ff3c1cb0959": "1424953923781206.2",
}


@pytest.mark.parametrize(("bits", "expected"), sorted(_RFC8785_NUMBERS.items()))
def test_jcs_numbers_follow_rfc8785(bits: str, expected: str) -> None:
    assert kp.jcs_json(struct.unpack(">d", bytes.fromhex(bits))[0]) == expected


def test_jcs_values_and_key_order() -> None:
    assert kp.jcs_json({"b": [1, 2.0, 0.9977678310847432, True, False, None], "a": "é\n"}) == (
        '{"a":"é\\n","b":[1,2,0.9977678310847432,true,false,null]}'
    )
    assert kp.jcs_json(float("nan")) == "null"
    # Keys sort by UTF-16 code units (RFC 8785 section 3.2.3).
    assert kp.jcs_json({"\U0001f600": 1, "דּ": 2}) == '{"\U0001f600":1,"דּ":2}'
    # The attestation binding's JCS stays strings-only.
    with pytest.raises(TypeError):
        kp.kubetee_binding.jcs({"a": 1})


# ------------------------------------------------------------------ route choice


def test_decision_route_detection() -> None:
    assert kp.decision_route(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), None) == "systemone"
    assert kp.decision_route(_data(_SYSTEMONE_REQUEST, "https://g.example/systemone/"), None) == "systemone"
    assert kp.decision_route(_data(_DECISIONS_REQUEST, _DECISIONS_URL), None) == "decisions"
    assert kp.decision_route(_data(_DECISIONS_REQUEST, "https://g.example/decisions"), None) == "decisions"
    # Chat is never a decision route, whatever the URL host.
    chat = {"messages": [{"role": "user", "content": "q"}], "model": "m"}
    assert kp.decision_route(_data(chat, "https://g.example/v1/chat/completions"), None) is None
    assert kp.decision_route(chat, None) is None
    assert kp.decision_route({}, None) is None
    # Without a URL, the request shape decides.
    assert kp.decision_route(dict(_SYSTEMONE_REQUEST), None) == "systemone"
    assert kp.decision_route(dict(_DECISIONS_REQUEST), None) == "decisions"


# ---------------------------------------------------------- request digests


def test_request_digests_differ_by_request_and_match_for_identical() -> None:
    s1, s_recipe = kp.decision_request_digest("systemone", _data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL))
    s2, _ = kp.decision_request_digest("systemone", _data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL))
    d1, d_recipe = kp.decision_request_digest("decisions", _data(_DECISIONS_REQUEST, _DECISIONS_URL))
    assert s1 == s2
    assert s1 != d1
    assert _CHAT_RECIPE_ON_DECISION not in (s1, d1)
    assert s_recipe == "sha256(utf8(jcs(pick(request,[assets,audio,images,model,questions,state,videos]))))"
    assert d_recipe == "sha256(utf8(jcs(pick(request,[audio,input,model,questions,videos]))))"

    other_state = dict(_SYSTEMONE_REQUEST, state="Customer wrote: thanks, all good.")
    other_q = json.loads(json.dumps(_SYSTEMONE_REQUEST))
    other_q["questions"]["urgency"]["instructions"] = "Is this urgent?"
    other_model = dict(_SYSTEMONE_REQUEST, model="decisionmodels/other-tee")
    with_assets = dict(_SYSTEMONE_REQUEST, assets={"img1": {"format": "png", "base64": "iVBORw0KGgo="}})
    digests = {
        kp.decision_request_digest("systemone", _data(r, _SYSTEMONE_URL))[0]
        for r in (other_state, other_q, other_model, with_assets)
    }
    assert len(digests) == 4 and s1 not in digests

    other_input = dict(_DECISIONS_REQUEST, input=[{"type": "message", "role": "user", "content": "Refund me."}])
    assert kp.decision_request_digest("decisions", _data(other_input, _DECISIONS_URL))[0] != d1

    # Routing metadata and gateway-added keys are not part of the digest; the
    # client recomputes it from its own body.
    assert s1 == _client_request_digest(_SYSTEMONE_REQUEST, kp.SYSTEMONE_REQUEST_FIELDS)
    assert d1 == _client_request_digest(_DECISIONS_REQUEST, kp.DECISIONS_REQUEST_FIELDS)


# --------------------------------------------------------------- hook, both routes


@pytest.mark.parametrize(
    ("request_body", "url", "response_body", "request_fields"),
    [
        (_SYSTEMONE_REQUEST, _SYSTEMONE_URL, _SYSTEMONE_BODY, kp.SYSTEMONE_REQUEST_FIELDS),
        (_DECISIONS_REQUEST, _DECISIONS_URL, _DECISIONS_BODY, kp.DECISIONS_REQUEST_FIELDS),
    ],
    ids=["systemone", "decisions"],
)
def test_proof_1_is_response_bound_with_decision_request_anchor(
    request_body: dict, url: str, response_body: dict, request_fields: tuple[str, ...]
) -> None:
    key = _install_seams()
    h = _hook(_data(request_body, url), json.loads(json.dumps(response_body)), "1")
    stmt = _verify(h, key)

    assert h["X-KubeTEE-Proof-Mode"] == "response-bound"
    assert h["X-KubeTEE-Proof-Response-Input"] == "sha256(utf8(jcs({answers,model})))"
    wire = json.dumps(response_body).encode("utf-8")
    assert h["X-KubeTEE-Proof-Response-Digest"] == _client_response_digest(wire)
    assert stmt["response_digest"] == h["X-KubeTEE-Proof-Response-Digest"]

    assert h["X-KubeTEE-Proof-Anchor-Kind"] == "request-digest"
    assert h["X-KubeTEE-Proof-Anchor-Value"] == _client_request_digest(request_body, request_fields)
    assert h["X-KubeTEE-Proof-Anchor-Input"].startswith("sha256(utf8(jcs(pick(request,[")
    assert stmt["request_anchor"] == {
        "kind": "request-digest",
        "value": h["X-KubeTEE-Proof-Anchor-Value"],
        "input": h["X-KubeTEE-Proof-Anchor-Input"],
    }
    assert h["X-KubeTEE-Proof-Anchor-Value"] != _CHAT_RECIPE_ON_DECISION
    assert stmt["backend_evidence_digest"] == _BACKEND_DIGEST


@pytest.mark.parametrize(
    ("request_body", "url", "response_body"),
    [
        (_SYSTEMONE_REQUEST, _SYSTEMONE_URL, _SYSTEMONE_BODY),
        (_DECISIONS_REQUEST, _DECISIONS_URL, _DECISIONS_BODY),
    ],
    ids=["systemone", "decisions"],
)
def test_proof_nonce_keeps_nonce_anchor(request_body: dict, url: str, response_body: dict) -> None:
    key = _install_seams()
    h = _hook(_data(request_body, url), json.loads(json.dumps(response_body)), _NONCE.upper())
    stmt = _verify(h, key)
    assert h["X-KubeTEE-Proof-Mode"] == "response-bound"
    assert h["X-KubeTEE-Proof-Anchor-Kind"] == "nonce"
    assert h["X-KubeTEE-Proof-Anchor-Value"] == _NONCE
    assert "X-KubeTEE-Proof-Anchor-Input" not in h
    assert stmt["request_anchor"] == {"kind": "nonce", "value": _NONCE}
    assert h["X-KubeTEE-Proof-Response-Digest"] == _client_response_digest(json.dumps(response_body).encode())


def test_digests_differ_across_answers_and_match_for_identical() -> None:
    _install_seams()
    base = _hook(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), json.loads(json.dumps(_SYSTEMONE_BODY)), "1")
    same = _hook(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), json.loads(json.dumps(_SYSTEMONE_BODY)), "1")
    assert base["X-KubeTEE-Proof-Response-Digest"] == same["X-KubeTEE-Proof-Response-Digest"]
    assert base["X-KubeTEE-Proof-Anchor-Value"] == same["X-KubeTEE-Proof-Anchor-Value"]

    # One probability one ulp away changes the digest.
    nudged = json.loads(json.dumps(_SYSTEMONE_BODY))
    nudged["answers"]["is_refund_request"]["noul"] = 0.9977678310847433
    changed = _hook(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), nudged, "1")
    assert changed["X-KubeTEE-Proof-Response-Digest"] != base["X-KubeTEE-Proof-Response-Digest"]

    # usage and provenance are outside the response digest.
    meta = json.loads(json.dumps(_SYSTEMONE_BODY))
    meta["usage"] = {"input_tokens": 999, "output_tokens": 9}
    meta["provenance"] = {"provider": "other"}
    unchanged = _hook(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), meta, "1")
    assert unchanged["X-KubeTEE-Proof-Response-Digest"] == base["X-KubeTEE-Proof-Response-Digest"]

    # The two routes never share a digest.
    other = _hook(_data(_DECISIONS_REQUEST, _DECISIONS_URL), json.loads(json.dumps(_DECISIONS_BODY)), "1")
    assert other["X-KubeTEE-Proof-Response-Digest"] != base["X-KubeTEE-Proof-Response-Digest"]
    assert other["X-KubeTEE-Proof-Anchor-Value"] != base["X-KubeTEE-Proof-Anchor-Value"]


def test_client_recomputation_ignores_body_formatting() -> None:
    """Whitespace, key order and float spelling in the body do not matter."""
    _install_seams()
    h = _hook(_data(_SYSTEMONE_REQUEST, _SYSTEMONE_URL), json.loads(json.dumps(_SYSTEMONE_BODY)), "1")
    pretty = json.dumps(_SYSTEMONE_BODY, indent=2, sort_keys=True).encode()
    respelled = (
        json.dumps(_SYSTEMONE_BODY).replace("2.5e-07", "0.00000025").replace('"score": 1.2', '"score": 1.20').encode()
    )
    assert respelled != json.dumps(_SYSTEMONE_BODY).encode()
    for wire in (pretty, respelled):
        assert _client_response_digest(wire) == h["X-KubeTEE-Proof-Response-Digest"]


@pytest.mark.parametrize(
    ("request_body", "url", "recipe"),
    [
        (_SYSTEMONE_REQUEST, _SYSTEMONE_URL, kp.RECIPE_SYSTEMONE_REQUEST),
        (_DECISIONS_REQUEST, _DECISIONS_URL, kp.RECIPE_DECISIONS_REQUEST),
    ],
    ids=["systemone", "decisions"],
)
@pytest.mark.parametrize("response", [None, {}, {"answers": None}, "not json"], ids=["none", "empty", "null", "str"])
def test_no_body_degrades_to_request_bound_on_the_decision_request(
    request_body: dict, url: str, recipe: str, response: Any
) -> None:
    key = _install_seams()
    h = _hook(_data(request_body, url), response, "1")
    _verify(h, key)
    assert h["X-KubeTEE-Proof-Mode"] == "request-bound"
    assert h["X-KubeTEE-Proof-Response-Input"] == recipe
    assert h["X-KubeTEE-Proof-Response-Digest"] == h["X-KubeTEE-Proof-Anchor-Value"]
    assert h["X-KubeTEE-Proof-Response-Digest"] != _CHAT_RECIPE_ON_DECISION


def test_streaming_flag_degrades_to_request_bound() -> None:
    _install_seams()
    h = _hook(_data(_DECISIONS_REQUEST, _DECISIONS_URL, stream=True), json.loads(json.dumps(_DECISIONS_BODY)), "1")
    assert h["X-KubeTEE-Proof-Mode"] == "request-bound"
    assert h["X-KubeTEE-Proof-Response-Input"] == kp.RECIPE_DECISIONS_REQUEST


# ------------------------------------------------- real types and the real wire


def _route_response_class(path: str) -> Any:
    """The response class the pinned proxy registers for a decision route (MeteorJSONResponse from 1.112.7)."""
    endpoints = pytest.importorskip("litellm.proxy.decisions_endpoints.endpoints")
    return next(route.response_class for route in endpoints.router.routes if getattr(route, "path", None) == path)


def _wire_bytes(response: Any, path: str) -> bytes:
    """The body bytes the proxy endpoint sends: FastAPI + the route's own response class."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.post(path, response_class=_route_response_class(path))
    async def endpoint():
        return response

    return TestClient(app).post(path).content


@pytest.mark.parametrize("route", ["systemone", "decisions"])
def test_real_response_types_through_the_real_encoder(route: str) -> None:
    decisions_types = pytest.importorskip("litellm.types.decisions")
    pytest.importorskip("fastapi.testclient")
    if route == "systemone":
        response = decisions_types.DecisionsResponse.model_validate(_SYSTEMONE_BODY)
        request_body, url = _SYSTEMONE_REQUEST, _SYSTEMONE_URL
    else:
        response = decisions_types.OpenAIDecisionResponse.model_validate(_DECISIONS_BODY)
        request_body, url = _DECISIONS_REQUEST, _DECISIONS_URL
    key = _install_seams()
    h = _hook(_data(request_body, url), response, "1")
    _verify(h, key)
    assert h["X-KubeTEE-Proof-Mode"] == "response-bound"
    wire = _wire_bytes(response, urlsplit(url).path)
    assert b"0.9977678310847432" in wire
    assert h["X-KubeTEE-Proof-Response-Digest"] == _client_response_digest(wire)
    # Without a URL, the response type alone selects the route.
    bare = {k: v for k, v in _data(request_body, url).items() if k != "proxy_server_request"}
    assert kp.decision_route(bare, response) == route


# ------------------------------------------------------------- chat unchanged


def test_chat_proof_is_unchanged() -> None:
    # Values recorded from kubetee-prod before the decision recipes existed.
    assert kp.response_digest("the sky is blue", "xiaomi/mimo-v2.6-pro") == (
        "sha256:fb7cb065c2091f28ed18ea498a7a18b91764fcc2becd1383ce805461d8baf1ed"
    )
    assert kp.request_digest([{"role": "user", "content": "q"}], "m") == (
        "sha256:dd04e0ede1f54393abb4b7a51c457e7e197981e15e39939d02dc6ea9bdad7da7"
    )
    assert kp.build_statement(
        response_mode=kp.MODE_RESPONSE_BOUND,
        response_input=kp.RECIPE_RESPONSE,
        response_digest_value="sha256:" + "11" * 32,
        request_anchor={"kind": "request-digest", "value": "sha256:" + "22" * 32},
        backend_evidence_digest=_BACKEND_DIGEST,
        backend_endpoint="https://pod.example/v1",
        keyset_digest=_KEYSET_DIGEST,
        issued_at="2026-11-27T00:30:00Z",
    ) == (
        '{"backend_endpoint":"https://pod.example/v1","backend_evidence_digest":"sha256:'
        + "77" * 32
        + '","issued_at":"2026-11-27T00:30:00Z","keyset_digest":"sha256:'
        + "cd" * 32
        + '","purpose":"kubetee.proof.v1","request_anchor":{"kind":"request-digest","value":"sha256:'
        + "22" * 32
        + '"},"response_digest":"sha256:'
        + "11" * 32
        + '","response_input":"sha256(utf8(jcs({content,model})))","response_mode":"response-bound",'
        '"version":"kubetee.proof.v1"}'
    )

    class _Msg:
        content = "the sky is blue"

    class _Choice:
        message = _Msg()

    class _Resp:
        model = "xiaomi/mimo-v2.6-pro"
        choices = [_Choice()]

    key = _install_seams()
    chat = {"messages": [{"role": "user", "content": "q"}], "model": "m"}
    h = _hook(_data(chat, "https://g.example/v1/chat/completions"), _Resp(), "1")
    stmt = _verify(h, key)
    assert h["X-KubeTEE-Proof-Mode"] == "response-bound"
    assert h["X-KubeTEE-Proof-Response-Input"] == "sha256(utf8(jcs({content,model})))"
    assert h["X-KubeTEE-Proof-Response-Digest"] == (
        "sha256:fb7cb065c2091f28ed18ea498a7a18b91764fcc2becd1383ce805461d8baf1ed"
    )
    assert stmt["request_anchor"] == {
        "kind": "request-digest",
        "value": "sha256:dd04e0ede1f54393abb4b7a51c457e7e197981e15e39939d02dc6ea9bdad7da7",
    }
    assert "X-KubeTEE-Proof-Anchor-Input" not in h
    assert list(h)[-len(_CHAT_PROOF_HEADER_ORDER) :] == list(_CHAT_PROOF_HEADER_ORDER)


_CHAT_PROOF_HEADER_ORDER: Final = (
    "X-KubeTEE-Proof-Spec",
    "X-KubeTEE-Proof-Mode",
    "X-KubeTEE-Proof-Response-Input",
    "X-KubeTEE-Proof-Response-Digest",
    "X-KubeTEE-Proof-Anchor-Kind",
    "X-KubeTEE-Proof-Anchor-Value",
    "X-KubeTEE-Proof-Backend-Evidence-Digest",
    "X-KubeTEE-Proof-Keyset-Digest",
    "X-KubeTEE-Proof-Issued-At",
    "X-KubeTEE-Proof-Statement",
    "X-KubeTEE-Proof-Signature",
    "X-KubeTEE-Proof-Signature-Alg",
)
