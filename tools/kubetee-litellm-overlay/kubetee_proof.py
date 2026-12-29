# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""KubeTEE proof-of-inference (kubetee.proof.v1) + fresh-mint rate limiting.

This module is PURE: it imports only `kubetee_binding` (sibling, pure), the
`cryptography` signing primitives and, lazily, FastAPI's `jsonable_encoder`
(the proxy's own response encoder, with a plain fallback). It never imports
`kubetee_attestation`, so
it is trivially testable offline and cannot create an import cycle. The
LiteLLM hook (`kubetee_attestation`) calls into it with resolved inputs.

The contract (docs: kubetee-subnet/docs/CLIENT-FACING-ATTESTATION.md)
------------------------------------------------------------------------
Two independent client opt-in headers, both carrying a binding anchor as their
VALUE. They select two evidence tiers against the SAME routed serving pod:

  X-KubeTEE-Nonce: <64hex>   FRESH silicon mint bound to <64hex>. Expensive
                             (one hardware quote per call). RATE-LIMITED to
                             1 fresh mint / minute / API key -> HTTP 429 beyond.
  X-KubeTEE-Proof:  <val>    PROOF-OF-INFERENCE on the routed pod, NOT
                             rate-limited. <val> is either a <64hex> binding
                             nonce (strongest: binds the client's nonce) or the
                             literal `1` (binds a request-digest anchor instead).
                             Returns the pod's LAST CACHED evidence plus a
                             signature binding it to THIS response.

"the last proof of the pod the prompt is sent to": the evidence attached is the
routed pod's own cache entry (per-backend-endpoint cache in the caller, resolved
from the deployment `api_base`), not a gateway-global blob. Each LiteLLM row
routes to its own pod and thus surfaces its own evidence.

What the proof proves
---------------------
A per-response signature over a canonical statement commits to:
  * `response_digest`  – sha256 of the response content (response-bound) OR the
                         request (request-bound on streaming, where the body is
                         not yet assembled at header-freeze).
  * `request_anchor`   – the client nonce (X-KubeTEE-Proof: <64hex>) or a
                         request digest (X-KubeTEE-Proof: 1). Binds the client's
                         request/freshness anchor. On the decision routes a
                         request-digest anchor also names its recipe (`input`,
                         header X-KubeTEE-Proof-Anchor-Input); chat anchors keep
                         the {kind, value} shape.

Decision routes (/v1/systemone, /v1/decisions) bind `answers` + `model` of the
returned JSON body and the decision request fields; see `decision_proof_inputs`.
  * `backend_evidence_digest` – sha256 digest of the attached pod evidence bytes.
  * `keyset_digest`    – the gateway keyset commitment (the signing key is a
                         member of this keyset, so the quote pins the key).
  * `backend_endpoint` + `issued_at` – context + freshness.

Signed by the GATEWAY serving key (the key committed into the gateway's SNP
quote via `keyset_digest`). The
BACKEND TEE is vouched by its attached evidence and its own Ed25519 Layer-2
binding over the quote (which rides along in the evidence). So the chain is:
  gateway-sig(response+nonce+evidence)  ->  evidence(quote)  ->  backend-L2(quote+nonce).
This is the strongest proof achievable gateway-only: the gateway attests "I
assembled this response from backend X (evidence attached), bound to your
request/response." It is NOT a quote whose REPORTDATA is the response hash —
that would require the silicon to sign the response (impossible: the gateway
assembles the response and silicon cannot sign arbitrary post-hoc data).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import time
import weakref
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import kubetee_binding

_log: Final = logging.getLogger("kubetee.proof")

PROOF_PURPOSE: Final = "kubetee.proof.v1"
PROOF_VERSION: Final = "kubetee.proof.v1"

# Self-describing response-digest recipes (emitted verbatim so a verifier never
# has to guess the byte layout). RESPONSE_BOUND is computable only on the
# non-streaming path (the assembled body exists at header-freeze); on streaming
# we fall back to REQUEST_BOUND (binds the request, not the output) and SAY SO.
RECIPE_RESPONSE: Final = "sha256(utf8(jcs({content,model})))"
RECIPE_REQUEST: Final = "sha256(utf8(jcs({messages,model})))"
MODE_RESPONSE_BOUND: Final = "response-bound"
MODE_REQUEST_BOUND: Final = "request-bound"

# A request on a route that is neither chat nor a decision route has no
# recipe (`proof_route`): the chat request recipe over a missing `messages`
# would sign {messages: null, model}, one digest for every request on the
# model (images, videos, and any other route). Such a response gets this error
# and no proof statement or signature; its evidence headers are unchanged.
PROOF_ERROR_NO_RECIPE: Final = "proof unavailable: no proof recipe for this route"


def has_chat_messages(data: Any) -> bool:
    """True when the request carries a chat `messages` list, the chat recipes' input."""
    return isinstance(data, Mapping) and isinstance(data.get("messages"), list)


ROUTE_CHAT: Final = "chat"
# Request paths whose proof uses the chat recipes: OpenAI chat completions
# under every prefix the proxy serves (/v1, none, /engines/{model},
# /openai/deployments/{model}) and Anthropic /v1/messages.
_CHAT_PATH_SUFFIXES: Final = ("/chat/completions", "/v1/messages")


def _request_path(data: Mapping[str, Any] | None) -> str | None:
    server_request = data.get("proxy_server_request") if data is not None else None
    url = server_request.get("url") if isinstance(server_request, Mapping) else None
    if isinstance(url, str) and url:
        return urlsplit(url).path.rstrip("/")
    return None


def proof_route(data: Any, response: Any = None) -> str | None:
    """The proof recipe of a request: `chat`, `systemone`, `decisions`, or None (no recipe).

    The request URL decides, so the answer is the same before and after the
    call whatever the body holds at that moment: upstream's image endpoint adds
    `messages` for its pre-call hook and removes it afterwards, and a client
    can add a `messages` field to any body. A chat path takes the chat recipe
    only with a chat `messages` list: without one the recipe would sign
    {messages: null, model}, one digest for every such request. Without a URL
    (a hook called directly, not through the proxy) the body shape decides, as
    before: a decision body, else a chat `messages` list.
    """
    request = data if isinstance(data, Mapping) else None
    decision = decision_route(request, response)
    if decision is not None:
        return decision
    path = _request_path(request)
    if path is not None:
        return ROUTE_CHAT if path.endswith(_CHAT_PATH_SUFFIXES) and has_chat_messages(request) else None
    return ROUTE_CHAT if has_chat_messages(request) else None


def has_proof_recipe(data: Any, response: Any = None) -> bool:
    """True when X-KubeTEE-Proof can be answered with a signed proof (`proof_route` names a recipe).

    The one recipe test: the response hook's proof and the pre-call 429's
    advice both use it, so the advice never promises a proof the route cannot give.
    """
    return proof_route(data, response) is not None


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _sha256_hex(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def sign_statement(statement: str, key: Any) -> tuple[str, str]:
    """Sign the UTF-8 statement with the gateway key -> (alg, sig_b64).

    Algorithm is REPORTED, not assumed: Ed25519 (EdDSA), EC P-256 (ES256 raw
    r||s, JOSE wire format), or RSA (RS256 PKCS1v15 over SHA-256). Matches the
    dual-alg reporting the spec's verifier contract already accepts.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, utils

    msg = statement.encode("utf-8")
    if isinstance(key, ed25519.Ed25519PrivateKey):
        return "EdDSA", _b64(key.sign(msg))
    if isinstance(key, ec.EllipticCurvePrivateKey):
        der = key.sign(msg, ec.ECDSA(hashes.SHA256()))
        r, s = utils.decode_dss_signature(der)
        size = key.curve.key_size // 8
        return "ES256", _b64(r.to_bytes(size, "big") + s.to_bytes(size, "big"))
    # RSA (cert-manager litellm-tls legacy key).
    return "RS256", _b64(key.sign(msg, padding.PKCS1v15(), hashes.SHA256()))


def verify_statement(statement: str, alg: str, sig_b64: str, public_key: Any) -> bool:
    """Reference verifier (tests only): True if the signature is valid."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, utils

    msg = statement.encode("utf-8")
    sig = base64.b64decode(sig_b64)
    try:
        if alg == "EdDSA":
            public_key.verify(sig, msg)
            return True
        if alg == "ES256":
            size = public_key.curve.key_size // 8
            der = utils.encode_dss_signature(
                int.from_bytes(sig[:size], "big"), int.from_bytes(sig[size:], "big")
            )
            public_key.verify(der, msg, ec.ECDSA(hashes.SHA256()))
            return True
        if alg == "RS256":
            public_key.verify(sig, msg, padding.PKCS1v15(), hashes.SHA256())
            return True
        return False
    except Exception:
        return False


def extract_response_content(response: Any) -> tuple[str, str]:
    """(content, model) from a non-streaming ModelResponse, defensively.

    Concatenates every choice's message content (usually one). Model is read
    from the response when present. Returns ("", model_or_empty) when the
    response carries no parseable content (the caller then degrades to
    request-bound rather than sign an empty digest silently).
    """
    content_parts: list[str] = []
    model = ""
    try:
        model = str(getattr(response, "model", "") or "")
    except Exception:
        model = ""
    try:
        choices = getattr(response, "choices", None) or []
        for ch in choices:
            msg = getattr(ch, "message", None)
            piece = getattr(msg, "content", None) if msg is not None else None
            if isinstance(piece, str):
                content_parts.append(piece)
            elif piece is not None:
                content_parts.append(str(piece))
    except Exception:
        pass
    return "".join(content_parts), model


def response_digest(content: str, model: str) -> str:
    """sha256 over jcs({content, model}); the response-bound digest."""
    blob = kubetee_binding.jcs({"content": content, "model": model})
    return _sha256_hex(blob.encode("utf-8"))


def request_digest(messages: Any, model: Any) -> str:
    """sha256 over jcs({messages, model}); the request-bound anchor/digest.

    `messages` is normalized to a JSON-stable form first (sorted keys, compact)
    so the digest is reproducible from the request the client sent. This is the
    FALLBACK anchor for `X-KubeTEE-Proof: 1`; a client wanting the strongest
    per-request freshness anchor sends `X-KubeTEE-Proof: <64hex>` (a nonce).
    """
    stable = json.dumps(
        {"messages": messages, "model": model},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return _sha256_hex(stable.encode("utf-8"))


def build_statement(
    *,
    response_mode: str,
    response_input: str,
    response_digest_value: str,
    request_anchor: dict[str, str],
    backend_evidence_digest: str,
    backend_endpoint: str,
    keyset_digest: str,
    issued_at: str,
) -> str:
    """The canonical (RFC 8785) proof statement, ready to sign."""
    return kubetee_binding.jcs(
        {
            "purpose": PROOF_PURPOSE,
            "version": PROOF_VERSION,
            "response_mode": response_mode,
            "response_input": response_input,
            "response_digest": response_digest_value,
            "request_anchor": request_anchor,
            "backend_evidence_digest": backend_evidence_digest,
            "backend_endpoint": backend_endpoint,
            "keyset_digest": keyset_digest,
            "issued_at": issued_at,
        }
    )


def proof_headers(
    *,
    response_mode: str,
    response_input: str,
    response_digest_value: str,
    request_anchor: dict[str, str],
    backend_evidence_digest: str,
    backend_endpoint: str,
    keyset_digest: str,
    issued_at: str,
    signing_key: Any,
) -> dict[str, str]:
    """Build the `X-KubeTEE-Proof-*` header set (statement + signature).

    Fail-closed: if `signing_key` is None, returns ONLY the unsigned metadata
    with `X-KubeTEE-Proof-Error: signing key unavailable` and NO signature — a
    proof is never fabricated without its key.
    """
    out: dict[str, str] = {
        "X-KubeTEE-Proof-Spec": PROOF_VERSION,
        "X-KubeTEE-Proof-Mode": response_mode,
        "X-KubeTEE-Proof-Response-Input": response_input,
        "X-KubeTEE-Proof-Response-Digest": response_digest_value,
        "X-KubeTEE-Proof-Anchor-Kind": request_anchor.get("kind", ""),
        "X-KubeTEE-Proof-Anchor-Value": request_anchor.get("value", ""),
        "X-KubeTEE-Proof-Backend-Evidence-Digest": backend_evidence_digest,
        "X-KubeTEE-Proof-Keyset-Digest": keyset_digest,
        "X-KubeTEE-Proof-Issued-At": issued_at,
    }
    statement = build_statement(
        response_mode=response_mode,
        response_input=response_input,
        response_digest_value=response_digest_value,
        request_anchor=request_anchor,
        backend_evidence_digest=backend_evidence_digest,
        backend_endpoint=backend_endpoint,
        keyset_digest=keyset_digest,
        issued_at=issued_at,
    )
    if "input" in request_anchor:
        # Only decision routes carry an anchor recipe; chat output is unchanged.
        out["X-KubeTEE-Proof-Anchor-Input"] = request_anchor["input"]
    out["X-KubeTEE-Proof-Statement"] = statement
    if signing_key is None:
        out["X-KubeTEE-Proof-Error"] = "signing key unavailable"
        return out
    alg, sig = sign_statement(statement, signing_key)
    out["X-KubeTEE-Proof-Signature"] = sig
    out["X-KubeTEE-Proof-Signature-Alg"] = alg
    return out


# ---------------------------------------------------------------------------
# Decision routes: /v1/systemone (call type asystemone) and /v1/decisions
# (call type adecisions). Their requests carry no `messages` and their
# responses no `choices`, so the chat recipes above would bind nothing but the
# model name. These recipes bind the decision request and the returned answers.
#
# Response digest: `answers` and `model` exactly as the JSON body returns them
# (a missing `model` counts as null). `usage` (billing counters) and
# `provenance` (provider metadata) are deliberately outside the digest: they are
# not model output.
#
# Request digest: `pick(request, [...])` is the object of those top-level request
# fields the request carries, a field it does not send is left out (not null).
#
# Numbers follow RFC 8785 (ECMAScript Number serialization). The gateway hashes
# the same parsed values the response serializer writes as shortest
# round-trip floats, so a client that parses the body and runs any RFC 8785
# implementation gets the same bytes; it never depends on the body's own number
# formatting, whitespace or key order.
# ---------------------------------------------------------------------------
ROUTE_SYSTEMONE: Final = "systemone"
ROUTE_DECISIONS: Final = "decisions"
RECIPE_DECISION_RESPONSE: Final = "sha256(utf8(jcs({answers,model})))"
SYSTEMONE_REQUEST_FIELDS: Final = ("assets", "audio", "images", "model", "questions", "state", "videos")
DECISIONS_REQUEST_FIELDS: Final = ("audio", "input", "model", "questions", "videos")
RECIPE_SYSTEMONE_REQUEST: Final = "sha256(utf8(jcs(pick(request,[" + ",".join(SYSTEMONE_REQUEST_FIELDS) + "]))))"
RECIPE_DECISIONS_REQUEST: Final = "sha256(utf8(jcs(pick(request,[" + ",".join(DECISIONS_REQUEST_FIELDS) + "]))))"
_DECISION_PATH_SUFFIXES: Final = (("/systemone", ROUTE_SYSTEMONE), ("/decisions", ROUTE_DECISIONS))
_DECISION_RESPONSE_TYPES: Final = {
    "DecisionsResponse": ROUTE_SYSTEMONE,
    "OpenAIDecisionResponse": ROUTE_DECISIONS,
}


def _jcs_number(value: float) -> str:
    """RFC 8785 section 3.2.2.3: ECMAScript Number::toString of an IEEE double."""
    if isinstance(value, int):
        if -(2**53) < value < 2**53:
            return str(value)
        value = float(value)
    if value == 0:
        return "0"  # also -0
    sign = "-" if value < 0 else ""
    # repr() is the shortest round-trip decimal, the digits ECMAScript requires.
    mantissa, _, exp_text = repr(abs(value)).partition("e")
    int_part, _, frac_part = mantissa.partition(".")
    digits = (int_part + frac_part).lstrip("0")
    exponent = (int(exp_text) if exp_text else 0) - len(frac_part)
    trimmed = digits.rstrip("0")
    exponent += len(digits) - len(trimmed)
    digits = trimmed
    k = len(digits)
    n = k + exponent  # value = 0.<digits> * 10**n
    if k <= n <= 21:
        text = digits + "0" * (n - k)
    elif 0 < n <= 21:
        text = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        text = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        text = digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))
    return sign + text


def jcs_json(obj: Any) -> str:
    """RFC 8785 canonical JSON for any JSON value (numbers, booleans, null too).

    `kubetee_binding.jcs` stays limited to the attestation input class (strings,
    objects, arrays); decision answers carry probabilities, so they need the
    full value space. A non-finite float is written as null, as the response
    serializer does on the wire.
    """
    if obj is None:
        return "null"
    if obj is True:
        return "true"
    if obj is False:
        return "false"
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if isinstance(obj, float):
        return _jcs_number(obj) if math.isfinite(obj) else "null"
    if isinstance(obj, int):
        return _jcs_number(obj)
    if isinstance(obj, Mapping):
        items = sorted(((str(k), v) for k, v in obj.items()), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(jcs_json(k) + ":" + jcs_json(v) for k, v in items) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(jcs_json(v) for v in obj) + "]"
    raise TypeError(f"JCS: unsupported type {type(obj).__name__}")


PIECE: Final = 65_536  # characters
_PIECE_ITEMS: Final = 1_024
HASHED_AT_ONCE: Final = 2**20  # characters
# What is done of a digest on the event loop, before the rest goes to its thread: at most about a millisecond.
BRIEF_TEXT: Final = 65_536  # characters
BRIEF_WORK: Final = 1_000  # pieces, and what ``_Work`` counts


class _Work:
    """What a walk did besides writing its pieces, in units about as long as a piece takes."""

    __slots__ = ("done",)

    def __init__(self) -> None:
        self.done = 0


def jcs_pieces(value: Any, work: _Work | None = None) -> Iterator[str]:
    """The text of ``jcs_json(json_tree(value))`` for a parsed JSON value, in pieces of bounded size.

    For values as large as a request. The pieces keep any one call into C short: it holds the interpreter lock, and
    with it the event loop, from another thread as well. Runs of integers and of strings are written by the C encoder.
    The open levels are on a stack here, not on Python's: a piece costs the same at every depth. ``work`` counts what
    is done before anything is written, ahead of doing it; an empty piece only gives the caller the chance to stop.
    """
    work = work or _Work()
    levels = [_level(value, work)]
    while levels:
        for part in levels[-1]:
            if type(part) is str:
                yield part
            else:
                levels.append(_level(part, work))
                break
        else:
            levels.pop()


def _level(value: Any, work: _Work) -> Iterator[Any]:
    """The pieces of one value; an object or array in it comes as it is, to be written in its place."""
    kind: Final = type(value)
    if kind is str and len(value) <= PIECE:
        yield jcs_json(value)
    elif kind is str:
        yield '"'
        for start in range(0, len(value), PIECE):
            yield _plain(value[start:start + PIECE])
        yield '"'
    elif kind is dict:
        work.done += len(value)
        yield "{"
        work.done += sum(len(str(name)) for name in value) // 64
        yield ""
        for index, (name, item) in enumerate(sorted(
                ((str(name), item) for name, item in value.items()), key=lambda pair: pair[0].encode("utf-16-be"))):
            yield f"{',' if index else ''}{jcs_json(name)}:"
            yield from _item(item, work)
        yield "}"
    elif kind is list or kind is tuple:
        yield "["
        for start in range(0, len(value), _PIECE_ITEMS):
            run = value[start:start + _PIECE_ITEMS]
            work.done += len(run) // 8
            kinds = set(map(type, run))
            if start:
                yield ","
            if (kinds == {int} and -(2**53) < min(run) and max(run) < 2**53) or (
                    kinds == {str} and sum(map(len, run)) <= PIECE):
                yield _plain(run)
                continue
            for index, item in enumerate(run):
                if index:
                    yield ","
                yield from _item(item, work)
        yield "]"
    elif value is None or kind in (bool, int, float):
        yield jcs_json(value)
    else:
        work.done += BRIEF_WORK  # not JSON: how long this takes is not known
        yield ""
        yield jcs_json(json_tree(value))


def _item(value: Any, work: _Work) -> Iterator[Any]:
    return iter((value,)) if type(value) in (dict, list, tuple) else _level(value, work)


def _plain(value: Any) -> str:
    """A string, or a run of integers or strings, as canonical JSON without its quotes or brackets."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))[1:-1]


def json_tree(obj: Any) -> Any:
    """The JSON value tree the proxy serializes for `obj`.

    FastAPI renders an endpoint's returned object through `jsonable_encoder`
    (aliases applied, excluded fields dropped) before the JSON response class
    writes it, so the same call gives the exact values the client receives.
    """
    try:
        from fastapi.encoders import jsonable_encoder
    except Exception:
        dump = getattr(obj, "model_dump", None)
        return dump(mode="json", by_alias=True) if callable(dump) else obj
    return jsonable_encoder(obj)


def _sha256_jcs(obj: Any) -> str:
    return _sha256_hex(jcs_json(obj).encode("utf-8"))


def decision_route(data: Mapping[str, Any] | None, response: Any) -> str | None:
    """`systemone`, `decisions`, or None for every other route (chat included).

    The request URL path decides; without one, the response type, then the
    request shape (a decision request has `questions` and no `messages`).
    """
    data = data or {}
    server_request = data.get("proxy_server_request")
    url = server_request.get("url") if isinstance(server_request, Mapping) else None
    if isinstance(url, str) and url:
        path = urlsplit(url).path.rstrip("/")
        for suffix, route in _DECISION_PATH_SUFFIXES:
            if path.endswith(suffix):
                return route
        return None
    by_type = _DECISION_RESPONSE_TYPES.get(type(response).__name__)
    if by_type is not None:
        return by_type
    if "questions" in data and "messages" not in data:
        if "state" in data:
            return ROUTE_SYSTEMONE
        if "input" in data:
            return ROUTE_DECISIONS
    return None


def decision_request_digest(route: str, request: Mapping[str, Any]) -> tuple[str, str]:
    """(digest, recipe) over pick(request, fields) for the decision route."""
    if route == ROUTE_SYSTEMONE:
        fields, recipe = SYSTEMONE_REQUEST_FIELDS, RECIPE_SYSTEMONE_REQUEST
    else:
        fields, recipe = DECISIONS_REQUEST_FIELDS, RECIPE_DECISIONS_REQUEST
    picked = {k: json_tree(request[k]) for k in fields if k in request}
    return _sha256_jcs(picked), recipe


def decision_response_digest(body: Mapping[str, Any]) -> str:
    """sha256 over jcs({answers, model}) of the decision response JSON body.

    This is also the client's recomputation: pass the parsed response body.
    """
    return _sha256_jcs({"answers": body["answers"], "model": body.get("model")})


@dataclass(frozen=True, slots=True)
class DecisionProof:
    route: str
    response_mode: str
    response_input: str
    response_digest: str
    request_digest: str
    request_input: str


def decision_proof_inputs(data: Mapping[str, Any] | None, response: Any) -> DecisionProof | None:
    """Proof inputs for a decision route, or None for any other route.

    Response-bound when the response body has `answers`; otherwise (no body,
    a streaming request, an unexpected shape) request-bound on the decision
    request digest, and the mode says so. Never a digest of an empty input.
    """
    route = decision_route(data, response)
    if route is None:
        return None
    data = data or {}
    req_digest, req_recipe = decision_request_digest(route, data)
    body: Any = None
    if not data.get("stream") and response is not None:
        try:
            body = json_tree(response)
        except Exception:
            body = None
    if isinstance(body, Mapping) and isinstance(body.get("answers"), (Mapping, list, tuple)):
        return DecisionProof(
            route=route,
            response_mode=MODE_RESPONSE_BOUND,
            response_input=RECIPE_DECISION_RESPONSE,
            response_digest=decision_response_digest(body),
            request_digest=req_digest,
            request_input=req_recipe,
        )
    return DecisionProof(
        route=route,
        response_mode=MODE_REQUEST_BOUND,
        response_input=req_recipe,
        response_digest=req_digest,
        request_digest=req_digest,
        request_input=req_recipe,
    )


# ---------------------------------------------------------------------------
# Routes without a recipe of their own whose response carries a provider's
# evidence (kubetee_provider_evidence): the statement binds the request, and
# with it the envelope's digest. The answer is not covered; a receipt in the
# envelope hashes the provider's bytes, not the client's.
#
# Only used there. Without such evidence these routes keep the proof error.
# ---------------------------------------------------------------------------
_EVIDENCE_REQUEST_FIELDS: Final = (
    ("/completions", ("model", "prompt")),  # not /chat/completions, which has the chat recipe
    ("/embeddings", ("input", "model")),
    ("/responses", ("input", "model")),
)


def evidence_request_recipe(path: str) -> tuple[tuple[str, ...], str] | None:
    """(request fields, recipe) for a request path; None for one without."""
    for suffix, fields in _EVIDENCE_REQUEST_FIELDS:
        if path.rstrip("/").endswith(suffix) and not path.rstrip("/").endswith(_CHAT_PATH_SUFFIXES):
            return fields, f"sha256(utf8(jcs(pick(request,[{','.join(fields)}]))))"
    return None


def picked_request_digest(request: Mapping[str, Any], fields: tuple[str, ...]) -> str:
    """The digest of those request fields the request has. Also the client's recomputation."""
    return RequestDigest(request, fields).finish()


class RequestDigest:
    """The digest of ``picked_request_digest``, which can be begun in one thread and finished in another."""

    def __init__(self, request: Mapping[str, Any], fields: tuple[str, ...]) -> None:
        self._work: Final = _Work()
        self._pieces: Final = jcs_pieces({name: request[name] for name in fields if name in request}, self._work)
        self._hash: Final = hashlib.sha256()
        self.batch: list[str] = []  # written, not hashed yet

    def begin(self) -> str | None:
        """A bounded part of the work: the digest of a small request, or None for one that has to be finished."""
        size = 0
        for piece in self._pieces:
            self.batch.append(piece)
            size += len(piece)
            if size >= BRIEF_TEXT or len(self.batch) + self._work.done >= BRIEF_WORK:
                return None
        return self._end()

    def finish(self) -> str:
        """The rest, however long. The hash is fed in large batches: hashlib lets go of the interpreter lock in every
        update, and each time the wait of another thread for its turn starts again. Fed piece by piece, a thread would
        keep the event loop out throughout."""
        size = 0
        for piece in self._pieces:
            self.batch.append(piece)
            size += len(piece)
            if size >= HASHED_AT_ONCE:
                self._feed()
                size = 0
        return self._end()

    def _feed(self) -> None:
        self._hash.update("".join(self.batch).encode("utf-8"))
        self.batch = []

    def _end(self) -> str:
        self._feed()
        return f"sha256:{self._hash.hexdigest()}"


# By the logging object the gateway makes for the request, for as long as it lives. A string: why there is no digest.
_evidence_requests: Final[weakref.WeakKeyDictionary[Any, DecisionProof | str]] = weakref.WeakKeyDictionary()
# Not the event loop's own pool, which also looks up the names of the providers. One thread: the work is Python's,
# so a second one would only take turns with it, and with the event loop.
_hasher: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kubetee-request-digest")


async def keep_evidence_request(data: Mapping[str, Any]) -> None:
    """Keep the digest of the request as it came in, before a provider is chosen. Never raises.

    LiteLLM edits the items of ``input`` in place for the provider it tries (encrypted reasoning, item ids): read
    after the answer, the request would no longer be the one the client sent. The caller waits for the digest, so
    nothing changes the request meanwhile. A small request is hashed here; one that can have megabytes is finished in
    a thread, one after the other. A client that leaves before its turn takes no turn.
    """
    request = data.get("litellm_logging_obj")
    if request is None:
        return
    found: DecisionProof | str
    try:
        path = _request_path(data)
        recipe = None if path is None else evidence_request_recipe(path)
        if path is None or recipe is None or any(name not in data for name in recipe[0]):
            return
        work: Final = RequestDigest(data, recipe[0])
        digest: Final = work.begin() or await asyncio.get_running_loop().run_in_executor(_hasher, work.finish)
        found = DecisionProof(route=path, response_mode=MODE_REQUEST_BOUND, response_input=recipe[1],
                              response_digest=digest, request_digest=digest, request_input=recipe[1])
    except Exception as error:  # noqa: BLE001 -- the request goes on; its evidence is left out
        found = "the request could not be hashed"
        _log.warning("proof: %s: %s", found, type(error).__name__)
    _evidence_requests[request] = found


def _kept(data: Mapping[str, Any] | None) -> DecisionProof | str | None:
    request = None if data is None else data.get("litellm_logging_obj")
    return None if request is None else _evidence_requests.get(request)


def evidence_proof_inputs(data: Mapping[str, Any] | None) -> DecisionProof | None:
    """The proof inputs ``keep_evidence_request`` kept; None where it kept none. Never made from the request now."""
    kept = _kept(data)
    return kept if isinstance(kept, DecisionProof) else None


def evidence_request_error(data: Mapping[str, Any] | None) -> str | None:
    """Why the digest of this request could not be made; None where that did not happen."""
    kept = _kept(data)
    return kept if isinstance(kept, str) else None


# ---------------------------------------------------------------------------
# Fresh-mint rate limiting (X-KubeTEE-Nonce only) — 1 fresh mint / minute / key
# ---------------------------------------------------------------------------
class FreshMintLimiter:
    """Sliding-window limiter: at most `per_window` fresh mints per key.

    Deliberately minimal and in-memory (like the breaker + evidence cache this
    sits beside). `check` CONSUMES a permit on allow, so it must be called once
    per nonce-bearing request at the pre-call gate.
    """

    __slots__ = ("per_window", "window_s", "_last")

    def __init__(self, per_window: int = 1, window_s: float = 60.0) -> None:
        self.per_window = max(1, int(per_window))
        self.window_s = float(window_s)
        self._last: dict[str, list[float]] = {}

    def check(self, key: str) -> tuple[bool, float]:
        """(allowed, retry_after_seconds). Consumes a permit when allowed."""
        now = time.monotonic()
        interval = self.window_s / self.per_window
        stamps = self._last.setdefault(key, [])
        # Drop stamps outside the window.
        cutoff = now - interval
        stamps[:] = [t for t in stamps if t > cutoff]
        if len(stamps) >= self.per_window:
            retry = interval - (now - stamps[0])
            return False, max(0.0, retry)
        stamps.append(now)
        return True, 0.0

    def reset(self) -> None:
        self._last.clear()


# The X-KubeTEE-Proof: 1 alternative, as the 429 names it. A route with no
# proof recipe returns the serving backend's last attestation and
# X-KubeTEE-Proof-Error, never a signed proof, so its advice says so.
_ALTERNATIVE_HEADER: Final = "send X-KubeTEE-Proof: 1 to get the last evidence now (uncached proof, no rate limit)"
_ALTERNATIVE_HEADER_NO_RECIPE: Final = (
    "send X-KubeTEE-Proof: 1 to get the serving backend's most recent attestation now "
    "(no rate limit; no signed proof on this route)"
)
_ALTERNATIVE_MESSAGE: Final = (
    "For the last attestation + a proof binding this response to the TEE now, "
    "send header `X-KubeTEE-Proof: 1` (no rate limit)."
)
_ALTERNATIVE_MESSAGE_NO_RECIPE: Final = (
    "For the serving backend's most recent attestation now, send header "
    "`X-KubeTEE-Proof: 1` (no rate limit; this route has no signed proof)."
)
_ALTERNATIVE_EFFECT: Final = (
    "returns the most recent hardware attestation of the serving pod + a signature binding "
    "this response and your request to the attested TEE (uncached proof, no rate limit)"
)
_ALTERNATIVE_EFFECT_NO_RECIPE: Final = (
    "returns the most recent hardware attestation of the serving backend (no rate limit); "
    "this route has no proof recipe, so no signed proof is returned (X-KubeTEE-Proof-Error)"
)


def rate_limit_headers(
    limit: int, window_s: float, retry_after: float | None = None, *, proof_recipe: bool = True
) -> dict[str, str]:
    out = {
        "X-KubeTEE-RateLimit-Limit": str(limit),
        "X-KubeTEE-RateLimit-Window": f"{int(window_s)}s",
        "X-KubeTEE-RateLimit-Policy": (
            "x-kubetee-nonce (fresh mint) is limited to "
            f"{limit} per {int(window_s)}s per key"
        ),
        "X-KubeTEE-RateLimit-Alternative": _ALTERNATIVE_HEADER if proof_recipe else _ALTERNATIVE_HEADER_NO_RECIPE,
    }
    if retry_after is not None:
        out["Retry-After"] = str(int(round(retry_after)))
    return out


def rate_limit_error(limit: int, window_s: float, retry_after: float, *, proof_recipe: bool = True) -> dict[str, Any]:
    """The self-documenting 429 body. Names the limit AND the workaround in-band
    so an agent hitting it needs zero external docs to know what to do next.

    `proof_recipe` is `has_proof_recipe` for the refused request: on a route
    with none, the workaround returns evidence only, and the text says so."""
    return {
        "error": {
            "type": "kubetee_evidence_rate_limited",
            "message": (
                "X-KubeTEE-Nonce (fresh silicon mint) is limited to "
                f"{limit} per {int(window_s)}s per key. "
                + (_ALTERNATIVE_MESSAGE if proof_recipe else _ALTERNATIVE_MESSAGE_NO_RECIPE)
                + f" Retry the fresh mint after {int(round(retry_after))}s."
            ),
            "limit": f"{limit}/{int(window_s)}s per key",
            "retry_after_seconds": int(round(retry_after)),
            "use_instead": {
                "header": "X-KubeTEE-Proof",
                "value": "1",
                "effect": _ALTERNATIVE_EFFECT if proof_recipe else _ALTERNATIVE_EFFECT_NO_RECIPE,
            },
        }
    }
