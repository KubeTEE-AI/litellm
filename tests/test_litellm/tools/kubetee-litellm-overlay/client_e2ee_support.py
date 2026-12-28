# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Test doubles for client-to-gateway encryption (``kubetee_client_e2ee``).

Three things live here, each written apart from the module under test:

- **A client** built from primitives only (X25519, HMAC-SHA256, AES-GCM): its own
  HPKE base mode after RFC 9180, its own key derivation, padding and record
  handling, and its own check of an attestation envelope. It seals what the
  gateway opens and opens what the gateway seals; it never calls the module.
- **Pods**: the real middleware around a small chat application, each pod with
  its own key, behind the real error text middleware, and a load balancer whose
  choice of pod a test scripts.
- **A stand-in for the hardware**: a pod's attestation is built with the real
  binding code (keyset, keyset digest, report data), and an Ed25519 "root"
  signs the report data where the SNP report and its AMD certificate chain
  would. The client verifies that signature and recomputes everything under
  it. What the stand-in cannot show is the SNP verification itself, which is
  the verifier's existing job and unchanged by this feature.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))

import kubetee_binding  # noqa: E402
import kubetee_client_e2ee as gateway  # noqa: E402
import kubetee_error_text  # noqa: E402
import kubetee_proof  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "client_e2ee"
WEBCRYPTO_CLIENT = Path(__file__).resolve().parent / "client_e2ee_webcrypto.mjs"

VERSION = "kubetee-e2ee/1"
SUITE = "hpke-base-x25519-hkdf-sha256-aes-256-gcm"
CONTENT_TYPE = "application/kubetee-e2ee+json"
PATH = "/v1/chat/completions"
# Every route that takes an encrypted request, as CLIENT-E2EE.md lists them.
PATHS = (
    PATH,
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/v1/decisions",
    "/v1/systemone",
    "/v1/images/generations",
)
DOMAIN = "llm.test.example"
CONTEXT = "kubetee.test/context"
API_KEY = "sk-test-key"
SPKI_PREFIX = bytes.fromhex("302a300506032b656e032100")  # DER SubjectPublicKeyInfo of an X25519 key


class ClientRefusal(Exception):
    """The client refuses what it was given: an envelope, a key, a record."""


# --- encoding -------------------------------------------------------------------------


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def unb64u(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def jcs(value: Any) -> str:
    """RFC 8785 for objects, arrays and strings (the only types an attestation keyset holds)."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(jcs(k) + ":" + jcs(v) for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(jcs(v) for v in value) + "]"
    raise ClientRefusal("a keyset holds objects, arrays and strings only")


# --- HKDF and HPKE from primitives (RFC 5869, RFC 9180 base mode) --------------------------


def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt or bytes(32), ikm, hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    out, block, counter = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        out += block
        counter += 1
    return out[:length]


def hkdf(ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    return hkdf_expand(hkdf_extract(salt, ikm), info, length)


KEM_ID, KDF_ID = 0x0020, 0x0001  # DHKEM(X25519, HKDF-SHA256), HKDF-SHA256
AEAD_AES_128_GCM, AEAD_AES_256_GCM = 0x0001, 0x0002
_KEM_SUITE = b"KEM" + KEM_ID.to_bytes(2, "big")


def _hpke_suite(aead_id: int) -> bytes:
    return b"HPKE" + KEM_ID.to_bytes(2, "big") + KDF_ID.to_bytes(2, "big") + aead_id.to_bytes(2, "big")


def _labeled_extract(salt: bytes, label: bytes, ikm: bytes, suite: bytes) -> bytes:
    return hkdf_extract(salt, b"HPKE-v1" + suite + label + ikm)


def _labeled_expand(prk: bytes, label: bytes, info: bytes, length: int, suite: bytes) -> bytes:
    return hkdf_expand(prk, length.to_bytes(2, "big") + b"HPKE-v1" + suite + label + info, length)


def _kem_shared_secret(dh: bytes, enc: bytes, recipient_public: bytes) -> bytes:
    prk = _labeled_extract(b"", b"eae_prk", dh, _KEM_SUITE)
    return _labeled_expand(prk, b"shared_secret", enc + recipient_public, 32, _KEM_SUITE)


def hpke_key_schedule(shared_secret: bytes, info: bytes, aead_id: int) -> tuple[bytes, bytes]:
    """``(key, base_nonce)`` of HPKE base mode."""
    suite = _hpke_suite(aead_id)
    context = (
        b"\x00" + _labeled_extract(b"", b"psk_id_hash", b"", suite) + _labeled_extract(b"", b"info_hash", info, suite)
    )
    secret = _labeled_extract(shared_secret, b"secret", b"", suite)
    key_length = 16 if aead_id == AEAD_AES_128_GCM else 32
    return (
        _labeled_expand(secret, b"key", context, key_length, suite),
        _labeled_expand(secret, b"base_nonce", context, 12, suite),
    )


def hpke_seal(
    recipient_public: bytes,
    info: bytes,
    plaintext: bytes,
    *,
    ephemeral: bytes | None = None,
    aad: bytes = b"",
    aead_id: int = AEAD_AES_256_GCM,
) -> bytes:
    """Single-shot ``enc || ciphertext`` to an X25519 key. ``ephemeral`` fixes the sender key (vectors only)."""
    sender = X25519PrivateKey.from_private_bytes(ephemeral) if ephemeral else X25519PrivateKey.generate()
    enc = sender.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    dh = sender.exchange(X25519PublicKey.from_public_bytes(recipient_public))
    key, nonce = hpke_key_schedule(_kem_shared_secret(dh, enc, recipient_public), info, aead_id)
    return enc + AESGCM(key).encrypt(nonce, plaintext, aad)


# --- the client's side of the wire format ------------------------------------------------------


def kid_of(public: bytes) -> str:
    return hashlib.sha256(SPKI_PREFIX + public).hexdigest()


def pad(content: bytes, block: int = 256) -> bytes:
    return content + b"\x80" + bytes(-(len(content) + 1) % block)


def unpad(padded: bytes) -> bytes:
    stripped = padded.rstrip(b"\x00")
    if not stripped.endswith(b"\x80"):
        raise ClientRefusal("a decrypted record is not padded as the format says")
    return stripped[:-1]


def seal_request(
    plaintext: bytes,
    keys: Mapping[str, bytes],
    *,
    ts: str,
    content_key: bytes | None = None,
    ephemeral: Mapping[str, bytes] | None = None,
    method: str = "POST",
    path: str = PATH,
    block: int = 256,
) -> tuple[bytes, bytes]:
    """``(request document, content key)`` for the pod keys in ``keys`` (key id -> raw public key).

    ``block`` is the padding block: a client may pad its request to any block size.
    """
    content_key = content_key or secrets.token_bytes(32)
    recipients = [
        {
            "kid": kid,
            "wk": b64u(
                hpke_seal(public, f"{VERSION} key {kid}".encode(), content_key, ephemeral=(ephemeral or {}).get(kid))
            ),
        }
        for kid, public in keys.items()
    ]
    key = hkdf(content_key, bytes(32), f"{VERSION} request key".encode(), 32)
    iv = hkdf(content_key, bytes(32), f"{VERSION} request iv".encode(), 12)
    aad = f"{VERSION}\nrequest\n{method}\n{path}\n{ts}".encode()
    ciphertext = AESGCM(key).encrypt(iv, pad(plaintext, block), aad)
    document = {"v": VERSION, "ts": ts, "recipients": recipients, "ct": b64u(ciphertext)}
    return json.dumps(document, separators=(",", ":")).encode(), content_key


class RecordOpener:
    """Opens the records of one response in order; the last must be marked final."""

    def __init__(self, content_key: bytes, salt: bytes) -> None:
        self._aead = AESGCM(hkdf(content_key, salt, f"{VERSION} response key".encode(), 32))
        self._iv = hkdf(content_key, salt, f"{VERSION} response iv".encode(), 12)
        self._seq = 0
        self.finished = False

    def open(self, record: bytes, *, final: bool) -> bytes:
        if self.finished:
            raise ClientRefusal("a record follows the final one")
        nonce = bytes(a ^ b for a, b in zip(self._iv, self._seq.to_bytes(12, "big"), strict=True))
        aad = f"{VERSION}\nresponse\n{self._seq}\n{'final' if final else 'more'}".encode()
        try:
            content = unpad(self._aead.decrypt(nonce, record, aad))
        except InvalidTag:
            raise ClientRefusal("a response record does not decrypt") from None
        self._seq += 1
        self.finished = final
        return content


@dataclass
class Opened:
    """A decrypted response: what the gateway's application answered."""

    status: int
    content_type: str
    sealed_headers: dict[str, str]
    body: bytes
    kid: str
    http_status: int
    clear_headers: dict[str, str]


def _open_meta(opener: RecordOpener, document: Mapping[str, Any]) -> dict[str, Any]:
    if document.get("v") != VERSION:
        raise ClientRefusal("the response is not kubetee-e2ee/1")
    meta = json.loads(opener.open(unb64u(document["meta"]), final=False))
    # The key id beside the records is a routing hint anyone on the path can change; this one is authenticated.
    if not isinstance(meta.get("kid"), str):
        raise ClientRefusal("the response does not name the key that opened the request")
    return meta


def open_json_response(body: bytes, content_key: bytes) -> tuple[dict[str, Any], bytes, str]:
    document = json.loads(body)
    opener = RecordOpener(content_key, unb64u(document["salt"]))
    meta = _open_meta(opener, document)
    return meta, opener.open(unb64u(document["data"]), final=True), meta["kid"]


def open_stream_response(body: bytes, content_key: bytes) -> tuple[dict[str, Any], bytes, str]:
    """Open a whole event stream; a stream without its end event is refused."""
    events = [json.loads(block[len(b"data: ") :]) for block in body.split(b"\n\n") if block.startswith(b"data: ")]
    if not events or events[0].get("t") != "start":
        raise ClientRefusal("an encrypted stream begins with its start event")
    opener = RecordOpener(content_key, unb64u(events[0]["salt"]))
    meta = _open_meta(opener, events[0])
    content = b""
    for event in events[1:]:
        if event.get("t") not in ("data", "end"):
            raise ClientRefusal("an encrypted stream holds start, data and end events only")
        content += opener.open(unb64u(event["d"]), final=event["t"] == "end")
    if not opener.finished:
        raise ClientRefusal("the stream ended without its end event: it was cut")
    return meta, content, meta["kid"]


# --- the client's check of an attestation envelope -----------------------------------------


def _framed(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def verify_envelope(
    envelope: Mapping[str, Any], nonce: str, root: Ed25519PublicKey, domain: str = DOMAIN
) -> tuple[str, bytes]:
    """``(key id, raw public key)`` of the E2EE key an envelope attests, or ``ClientRefusal``.

    Recomputed here from the served fields, in order: the keyset digest; the
    binding statement (nonce, keyset digest, key); the report data; then the
    signature over the report data. That signature is the stand-in for the
    whole hardware check of a real client: the report's signature and
    certificate chain, the launch measurement, the guest policy and the init
    data digest in HOST_DATA. Only then is the key in ``e2ee_keys`` used, and
    only when it is listed for the gateway name the client means to reach.
    """
    try:
        keyset = envelope["keyset"]
        bindings = envelope["bindings"]
        statement = json.loads(bindings["report_data_statement"])
        report_data = base64.b64decode(envelope["evidence"]["quote_report_data"])
        signature = base64.b64decode(envelope["evidence"]["test_root_signature"])
        tls_key = keyset["phase6_key_attestation"][0]["pkix_pubkey_b64url"]
        entries = keyset["e2ee_keys"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise ClientRefusal("the envelope is not complete") from None
    if envelope.get("nonce") != nonce or statement.get("nonce") != nonce:
        raise ClientRefusal("the envelope is not bound to this client's nonce")
    digest = "sha256:" + hashlib.sha256(jcs(keyset).encode()).hexdigest()
    if bindings.get("keyset_digest") != digest or statement.get("keyset_digest") != digest:
        raise ClientRefusal("the keyset is not the one the report commits")
    context = statement.get("context", "")
    if not context.endswith("/" + digest) or statement.get("pkix_pubkey_b64url") != tls_key:
        raise ClientRefusal("the binding statement does not match the keyset")
    preimage = (
        b"kubetee.attestation.v2/ReportDataForKeyWithContext"
        + _framed(unb64u(tls_key))
        + _framed(bytes.fromhex(nonce))
        + _framed(context.encode())
    )
    if report_data != hashlib.sha384(preimage).digest() + bytes(16):
        raise ClientRefusal("the report data is not the binding of this nonce and keyset")
    try:
        root.verify(signature, report_data)
    except InvalidSignature:
        raise ClientRefusal("the report is not signed by the hardware root") from None
    if len(entries) != 1:
        raise ClientRefusal("the keyset lists no client E2EE key")
    entry = entries[0]
    spki = unb64u(entry.get("pkix_pubkey_b64url", ""))
    if entry.get("purpose") != VERSION or entry.get("suite") != SUITE or entry.get("key_type") != "x25519":
        raise ClientRefusal("the E2EE key is for another format or suite")
    if entry.get("domain") != domain:
        raise ClientRefusal("the E2EE key is listed for another gateway name")
    if not spki.startswith(SPKI_PREFIX) or len(spki) != 44 or hashlib.sha256(spki).hexdigest() != entry.get("spki_sha256"):
        raise ClientRefusal("the E2EE key does not match its key id")
    return entry["spki_sha256"], spki[len(SPKI_PREFIX) :]


# --- the reference client flow ----------------------------------------------------------------


@dataclass
class ChatResult:
    opened: Opened
    attempts: int
    learned: list[str]


class E2EEClient:
    """Keeps the pod keys it verified; learns a missing one from a key-unknown answer and retries."""

    def __init__(
        self, http: Any, root: Ed25519PublicKey, *, clock: Callable[[], float], max_keys: int = 8, domain: str = DOMAIN
    ) -> None:
        self.http = http
        self.root = root
        self.domain = domain
        self.clock = clock
        self.max_keys = max_keys
        self.keys: dict[str, bytes] = {}

    def _learn(self, envelope: Mapping[str, Any], nonce: str) -> str:
        kid, public = verify_envelope(envelope, nonce, self.root, self.domain)
        self.keys.pop(kid, None)
        self.keys[kid] = public
        while len(self.keys) > self.max_keys:
            self.keys.pop(next(iter(self.keys)))  # the key that was used or learned longest ago
        return kid

    async def fetch_key(self) -> str:
        nonce = secrets.token_hex(32)
        response = await self.http.get("/v1/attestation", params={"nonce": nonce, "e2ee": "1"})
        return self._learn(response.json(), nonce)

    async def chat(
        self,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        attempts: int = 6,
        path: str = PATH,
    ) -> ChatResult:
        learned: list[str] = []
        if not self.keys:
            learned.append(await self.fetch_key())
        plaintext = json.dumps(payload).encode()
        for attempt in range(1, attempts + 1):
            nonce = secrets.token_hex(32)
            document, content_key = seal_request(plaintext, self.keys, ts=str(int(self.clock())), path=path)
            response = await self.http.post(
                path,
                content=document,
                headers={
                    "content-type": CONTENT_TYPE,
                    "authorization": f"Bearer {API_KEY}",
                    "x-kubetee-e2ee-nonce": nonce,
                    **(headers or {}),
                },
            )
            if response.headers.get("x-kubetee-e2ee-error") == "kubetee_e2ee_key_unknown":
                learned.append(self._learn(response.json().get("attestation") or {}, nonce))
                continue
            opened = open_http_response(response, content_key)
            if opened.kid not in self.keys:
                raise ClientRefusal("the answer names a key this request was not encrypted to")
            # The key that answered is live: keep it newest.
            self.keys[opened.kid] = self.keys.pop(opened.kid)
            return ChatResult(opened, attempt, learned)
        raise ClientRefusal("no pod accepted the request")


def open_http_response(response: Any, content_key: bytes) -> Opened:
    if response.headers.get("x-kubetee-e2ee") != VERSION:
        raise ClientRefusal(f"the answer is not encrypted: HTTP {response.status_code} {response.text[:200]}")
    if response.headers["content-type"].startswith("text/event-stream"):
        meta, body, kid = open_stream_response(response.content, content_key)
    else:
        meta, body, kid = open_json_response(response.content, content_key)
    return Opened(
        meta["status"], meta["content_type"], meta["headers"], body, kid, response.status_code, dict(response.headers)
    )


# --- the stand-in hardware root, pods and the load balancer --------------------------------------


class TestRoot:
    """Signs report data where the hardware report and its certificate chain would."""

    __test__ = False

    def __init__(self) -> None:
        self._key = Ed25519PrivateKey.generate()
        self.public = self._key.public_key()

    def sign(self, report_data: bytes) -> bytes:
        return self._key.sign(report_data)

    @property
    def public_raw(self) -> bytes:
        return self.public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def chat_stream_chunks(model: str, words: list[str]) -> list[bytes]:
    chunks = [
        b"data: "
        + json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1766620800,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}],
            },
            separators=(",", ":"),
        ).encode()
        + b"\n\n"
        for word in words
    ]
    return [*chunks, b"data: [DONE]\n\n"]


def answer_for(payload: Mapping[str, Any]) -> str:
    return "echo: " + " ".join(str(message.get("content", "")) for message in payload.get("messages", []))


@dataclass
class Pod:
    """One gateway instance: the real middleware around a chat application, with its own key."""

    name: str
    root: TestRoot
    clock: Callable[[], float]
    key: gateway.PodKey = field(default_factory=lambda: gateway.PodKey.from_private(X25519PrivateKey.generate()))
    e2ee: bool = True
    seen: list[dict[str, Any]] = field(default_factory=list)
    mints: list[str] = field(default_factory=list)
    cut_stream_after: int | None = None

    def __post_init__(self) -> None:
        tls = ec.generate_private_key(ec.SECP256R1())
        self.tls_pkix = tls.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        self.middleware = (
            gateway.ClientE2EEMiddleware(
                self._chat,
                key=lambda: self.key,
                attest=lambda nonce: self.attest(nonce, e2ee=True),
                wrap_inner=kubetee_error_text.ErrorTextMiddleware,
                clock=self.clock,
            )
            if self.e2ee
            else None
        )
        if self.e2ee:
            kubetee_error_text.accept_layer_answers()  # what installing the layer does on the gateway
        # As on the gateway: the error text middleware outermost, encryption inside it.
        self.app = kubetee_error_text.ErrorTextMiddleware(self.middleware or self._chat)

    async def attest(self, nonce: str, *, e2ee: bool) -> dict[str, Any]:
        """An envelope shaped like the gateway's, built with the real binding code."""
        self.mints.append(nonce)
        keyset: dict[str, Any] = {
            "subject": f"{kubetee_binding.VERSION}/{DOMAIN}",
            "not_after": "2027-01-01T00:00:00Z",
            "tls_public_keys": ({"domain": DOMAIN, "spki_sha256": hashlib.sha256(self.tls_pkix).hexdigest()},),
            "signing_keys": (),
            "e2ee_keys": (),
        }
        keyset = kubetee_binding.keyset_with_pkix(keyset, DOMAIN, self.tls_pkix)
        if e2ee and self.e2ee:
            keyset = kubetee_binding.keyset_with_e2ee(keyset, self.key.keyset_entry(DOMAIN))
        binding = kubetee_binding.build_binding_v2(self.tls_pkix, keyset, nonce, CONTEXT)
        return json.loads(
            json.dumps(
                {
                    "nonce": nonce,
                    "pod": self.name,
                    "keyset": keyset,
                    "bindings": {
                        "version": binding.version,
                        "report_data_statement": binding.statement,
                        "keyset_digest": binding.keyset_digest,
                    },
                    "evidence": {
                        "quote_report_data": base64.b64encode(binding.report_data).decode(),
                        "test_root_signature": base64.b64encode(self.root.sign(binding.report_data)).decode(),
                    },
                }
            )
        )

    async def _chat(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        """A chat application: authentication, an error with backend text, an answer, a stream."""
        headers = {bytes(k).lower().decode("latin-1"): bytes(v).decode("latin-1") for k, v in scope["headers"]}
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        self.seen.append({"path": scope["path"], "headers": headers, "body": body})
        base = [(b"x-litellm-call-id", b"call-test-0001")]

        async def reply(status: int, document: Any, extra: list[tuple[bytes, bytes]] = []) -> None:  # noqa: B006
            encoded = json.dumps(document, separators=(",", ":")).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [
                        *base,
                        *extra,
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(encoded)).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": encoded, "more_body": False})

        if scope["path"] == "/v1/attestation":
            query = parse_qs(scope.get("query_string", b"").decode())
            await reply(200, await self.attest(query["nonce"][0], e2ee=query.get("e2ee") == ["1"]))
            return
        if headers.get("authorization") != f"Bearer {API_KEY}":
            await reply(401, {"error": {"message": "Authentication Error, Invalid proxy server token passed", "type": "auth_error", "param": None, "code": "401"}})
            return
        try:
            payload = json.loads(body)
            model = payload["model"]
        except (ValueError, KeyError, TypeError):
            await reply(400, {"error": {"message": "Invalid request body", "type": "invalid_request_error", "param": None, "code": "400"}})
            return
        served = [
            (b"x-litellm-model-group", model.encode()),
            (b"x-litellm-model-id", b"row-1"),
            (b"x-litellm-response-cost", b"0.000123"),
            (b"x-litellm-model-api-base", b"https://backend.internal.example:8443/v1"),
            (b"x-kubetee-pod", self.name.encode()),
            (b"x-ratelimit-remaining-requests", b"59"),
            # A header derived from the request's content, and one nobody listed: neither may leave in clear.
            (b"x-litellm-semantic-filter-tools", b"tool-from-the-request"),
            (b"x-some-later-header", b"derived from the content"),
        ]
        if headers.get("x-kubetee-proof"):
            digest = kubetee_proof.request_digest(payload.get("messages"), model)
            served += [(b"x-kubetee-proof-mode", b"request-bound"), (b"x-kubetee-proof-digest", digest.encode())]
        if model == "boom":
            text = "litellm.BadRequestError: OpenAIException - backend said no. Received Model Group=boom\nAvailable Model Group Fallbacks=None"
            await reply(400, {"error": {"message": text, "type": "invalid_request_error", "param": None, "code": "400"}}, served)
            return
        if not payload.get("stream"):
            await reply(
                200,
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1766620800,
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer_for(payload)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
                },
                served,
            )
            return
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [*base, *served, (b"content-type", b"text/event-stream; charset=utf-8")],
            }
        )
        chunks = chat_stream_chunks(model, answer_for(payload).split(" "))
        for index, chunk in enumerate(chunks):
            if self.cut_stream_after is not None and index >= self.cut_stream_after:
                raise ConnectionError("the application died in the middle of the stream")
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class LoadBalancer:
    """Sends each request to one pod: the scripted ones first, then round robin."""

    def __init__(self, pods: list[Pod]) -> None:
        self.pods = pods
        self.script: deque[int] = deque()
        self.served: list[str] = []
        self._next = 0

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        if self.script:
            index = self.script.popleft()
        else:
            index = self._next % len(self.pods)
            self._next += 1
        self.served.append(self.pods[index].name)
        await self.pods[index].app(scope, receive, send)


def new_pods(root: TestRoot, clock: Callable[[], float], names: tuple[str, ...] = ("pod-a", "pod-b", "pod-c")) -> list[Pod]:
    return [Pod(name, root, clock) for name in names]


def random_nonce() -> str:
    return os.urandom(32).hex()


# --- a raw ASGI call, and the published test vector ---------------------------------------------


@dataclass
class RawResponse:
    """Exactly what an application sent: the start message and every body chunk."""

    status: int
    headers: list[tuple[bytes, bytes]]
    chunks: list[bytes]

    @property
    def body(self) -> bytes:
        return b"".join(self.chunks)

    def header(self, name: str) -> str | None:
        return next((v.decode("latin-1") for k, v in self.headers if k.decode("latin-1").lower() == name), None)

    def json(self) -> Any:
        return json.loads(self.body)


async def call_asgi(
    app: Any,
    *,
    method: str = "POST",
    path: str = PATH,
    headers: Mapping[str, str] | None = None,
    body: bytes = b"",
    query: str = "",
    body_chunks: list[bytes] | None = None,
    crash_ok: bool = False,
) -> RawResponse:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()],
    }
    pending = deque(body_chunks if body_chunks is not None else [body])
    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if pending:
            chunk = pending.popleft()
            return {"type": "http.request", "body": chunk, "more_body": bool(pending)}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    try:
        await app(scope, receive, send)
    except Exception:
        if not crash_ok:
            raise
    start = messages[0]
    assert start["type"] == "http.response.start", messages[:1]
    return RawResponse(
        start["status"],
        [(bytes(k), bytes(v)) for k, v in start.get("headers", [])],
        [m.get("body", b"") for m in messages[1:] if m["type"] == "http.response.body"],
    )


def e2ee_headers(nonce: str | None = None, **extra: str) -> dict[str, str]:
    headers = {"content-type": CONTENT_TYPE, "authorization": f"Bearer {API_KEY}", **extra}
    if nonce is not None:
        headers["x-kubetee-e2ee-nonce"] = nonce
    return headers


def _fixed(label: str) -> bytes:
    return hashlib.sha256(f"kubetee-e2ee/1 test vector: {label}".encode()).digest()


VECTOR_TS = "1766620800"
VECTOR_REQUEST = '{"model":"example-model","messages":[{"role":"user","content":"Hello"}]}'
VECTOR_STREAM_REQUEST = '{"model":"example-model","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
VECTOR_ANSWER = (
    '{"id":"chatcmpl-vector","object":"chat.completion","model":"example-model","choices":[{"index":0,'
    '"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}]}'
)
VECTOR_STREAM_CHUNKS = [
    b'data: {"id":"chatcmpl-vector","object":"chat.completion.chunk","model":"example-model","choices":[{"index":0,"delta":{"content":"Hel"}}]}\n\n',
    b'data: {"id":"chatcmpl-vector","object":"chat.completion.chunk","model":"example-model","choices":[{"index":0,"delta":{"content":"lo!"}}]}\n\n',
    b"data: [DONE]\n\n",
]


async def _vector_application(scope: dict[str, Any], receive: Any, send: Any) -> None:
    body = (await receive())["body"]
    proof = [
        (b"x-kubetee-proof-mode", b"request-bound"),
        (b"x-litellm-model-group", b"example-model"),
        (b"x-litellm-model-id", b"example-row"),
    ]
    if json.loads(body).get("stream"):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream"), *proof]})
        for chunk in VECTOR_STREAM_CHUNKS:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        return
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json"), *proof]})
    await send({"type": "http.response.body", "body": VECTOR_ANSWER.encode(), "more_body": False})


async def build_vector() -> dict[str, Any]:
    """The test vector: the request from this file's client, the answers from the real middleware.

    Every random input is fixed, so each side reproduces the other's bytes.
    """
    pod_private = _fixed("pod private key")
    key = gateway.PodKey.from_raw(pod_private)
    public = key.spki[len(SPKI_PREFIX) :]
    ephemeral = _fixed("ephemeral private key")
    content_key, stream_content_key = _fixed("content key"), _fixed("stream content key")
    salt, stream_salt = _fixed("response salt"), _fixed("stream response salt")
    document, _ = seal_request(
        VECTOR_REQUEST.encode(), {key.kid: public}, ts=VECTOR_TS, content_key=content_key, ephemeral={key.kid: ephemeral}
    )
    stream_document, _ = seal_request(
        VECTOR_STREAM_REQUEST.encode(),
        {key.kid: public},
        ts=VECTOR_TS,
        content_key=stream_content_key,
        ephemeral={key.kid: _fixed("stream ephemeral private key")},
    )

    async def answer(request: bytes, fixed_salt: bytes) -> RawResponse:
        middleware = gateway.ClientE2EEMiddleware(
            _vector_application, key=lambda: key, clock=lambda: float(VECTOR_TS), rng=lambda size: fixed_salt[:size]
        )
        return await call_asgi(middleware, headers=e2ee_headers(), body=request)

    plain, stream = await answer(document, salt), await answer(stream_document, stream_salt)
    return {
        "description": "kubetee-e2ee/1 test vector. Hex unless a field says otherwise; documents are the exact bytes on the wire.",
        "suite": SUITE,
        "pod_private_key": pod_private.hex(),
        "pod_public_key": b64u(public),
        "kid": key.kid,
        "ephemeral_private_key": ephemeral.hex(),
        "content_key": content_key.hex(),
        "ts": VECTOR_TS,
        "request_plaintext": VECTOR_REQUEST,
        "hpke_info": f"{VERSION} key {key.kid}",
        "wrapped_key": json.loads(document)["recipients"][0]["wk"],
        "request_key": hkdf(content_key, bytes(32), f"{VERSION} request key".encode(), 32).hex(),
        "request_iv": hkdf(content_key, bytes(32), f"{VERSION} request iv".encode(), 12).hex(),
        "request_id": hkdf(content_key, bytes(32), f"{VERSION} request id".encode(), 16).hex(),
        "request_aad": f"{VERSION}\nrequest\nPOST\n{PATH}\n{VECTOR_TS}",
        "request_document": document.decode(),
        "salt": salt.hex(),
        "response_key": hkdf(content_key, salt, f"{VERSION} response key".encode(), 32).hex(),
        "response_iv": hkdf(content_key, salt, f"{VERSION} response iv".encode(), 12).hex(),
        "response_status": 200,
        "response_headers": {
            "x-kubetee-proof-mode": "request-bound",
            "x-litellm-model-group": "example-model",
            "x-litellm-model-id": "example-row",
        },
        "response_body": VECTOR_ANSWER,
        "response_document": plain.json(),
        "stream_content_key": stream_content_key.hex(),
        "stream_request_plaintext": VECTOR_STREAM_REQUEST,
        "stream_request_document": stream_document.decode(),
        "stream_salt": stream_salt.hex(),
        "stream_body": b"".join(VECTOR_STREAM_CHUNKS).decode(),
        "response_stream": stream.body.decode(),
    }


if __name__ == "__main__":  # python client_e2ee_support.py: write the vector file
    import asyncio

    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "vector.json").write_text(json.dumps(asyncio.run(build_vector()), indent=2) + "\n")
    print("wrote", FIXTURES / "vector.json")
