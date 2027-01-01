# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A stand-in for the ACI gateway behind Phala's and RedPill's hosts, for the tests of its evidence.

It answers the inference routes and, over the same two hosts, the attestation, the receipts and the session
records. It signs a receipt for the bytes it really received and sent, in the form the real service has
(``fixtures/redpill_aci/receipts``). Its quote is a shell no library accepts: a test that uses it takes the quote,
the evidence and the release as checked (``without_hardware``). The real checks run on real documents in
``test_kubetee_aci_evidence.py``, ``test_kubetee_redpill_quote.py``, ``_evidence.py`` and ``_release.py``.
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))

import kubetee_model_files  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402

PHALA, REDPILL = "inference.phala.com", "tee.redpill.ai"
KEYS = {PHALA: "phala-row-key", REDPILL: "redpill-row-key"}
KEY_ID = "unit-receipt-ed25519"
MODEL = "z-ai/glm-5.3"
ANSWER = "SECRET-ANSWER"
QUOTE_OK = receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "TCB UpToDate")
EVIDENCE_OK = receipts.EvidenceCheck(receipts.EVIDENCE_CONSISTENT, "app 00")
RELEASE_OK = receipts.ReleaseCheck(receipts.RELEASE_MATCHES, "signed release gateway-stable-unit")

PHALA_DIRECT = ("phala-426", "private-ai-verifier/phala-direct/v1", "hardware_proven", "model_instance")
PRIVATEMODE = ("privatemode", "privatemode-proxy/co-deployed-contrast/v1", "verifier_derived", None)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def certificate(host: str) -> tuple[bytes, str]:
    """A self-signed certificate (DER) and the SHA-256 of its public key."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, host)])
    now = datetime.datetime.now(datetime.timezone.utc)
    der = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1)
           .not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1)).sign(key, hashes.SHA256())
           .public_bytes(serialization.Encoding.DER))
    spki = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return der, sha256(spki)


def session_record(name: str, verifier: str, source: str, scope: str | None, content: bytes = b"evidence") -> dict[str, Any]:
    record = {
        "api_version": "aci/1", "upstream_name": name, "verifier_id": verifier,
        "claims": {
            "tee_attested": {"status": "asserted", "source": source, "reason": "verified the TEE quote"},
            "tcb_up_to_date": {"status": "asserted", "source": "hardware_proven", "reason": "UpToDate"},
            "model_weights_provenance": {"status": "unknown"},
            "extra": {} if scope is None else {"evidence_scope": scope}},
        "evidence": {"digest": "sha256:" + sha256(content),
                     "data": "data:application/json;base64," + base64.b64encode(content).decode()}}
    return record


class _Connection:
    def __init__(self, der: bytes) -> None:
        self.der = der

    def getpeercert(self, binary_form: bool = False) -> bytes:
        assert binary_form
        return self.der

    def get_extra_info(self, name: str) -> Any:
        return self if name == "ssl_object" else None


class _Body(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class FakeAci:
    """Both hosts of the one service. What it saw is kept; what it does can be changed by a test."""

    def __init__(self) -> None:
        self.key = Ed25519PrivateKey.generate()
        self.certificates = {host: certificate(host) for host in (PHALA, REDPILL)}
        self.served = dict(self.certificates)  # the certificate each host's connections present
        self.upstream: tuple[str, str, str, str | None] = PHALA_DIRECT
        self.change: Callable[[dict[str, Any]], None] = lambda receipt: None  # before a receipt is signed
        self.break_signature = False
        self.fail: dict[str, list[int | Exception]] = {PHALA: [], REDPILL: []}  # the next answers of a host
        self.receipt_status = 200
        self.receipt_ids: list[str] = []  # the next receipt ids; then fresh ones
        self.answer_headers: dict[str, str] = {}
        self.words = [ANSWER]  # the text of a streamed answer, one event each
        self.session_status = 200
        self.calls: Counter[str] = Counter()  # "<host> <route>"
        self.inference: list[dict[str, Any]] = []  # each request it answered with 200, and its hashes
        self.receipts: dict[str, bytes] = {}
        self.sessions: dict[str, bytes] = {}
        self.nonces: list[str] = []
        self.not_after = int(time.time()) + 86_400

    @property
    def keyset(self) -> dict[str, Any]:
        public = self.key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return {"subject": None, "not_after": self.not_after, "e2ee_public_keys": [],
                "receipt_signing_keys": [{"key_id": KEY_ID, "algo": "ed25519", "public_key": public.hex()}],
                "tls_public_keys": [{"domain": host, "spki_sha256": spki} for host, (_, spki) in self.certificates.items()]}

    @property
    def keyset_digest(self) -> str:
        return "sha256:" + sha256(receipts.jcs(self.keyset))

    def spki(self, host: str) -> str:
        return self.certificates[host][1]

    def attestation(self, nonce: str) -> bytes:
        bound = receipts.report_data(self.keyset_digest, nonce)
        quote = bytearray(1000)
        quote[0:2], quote[4:8], quote[568:632] = (4).to_bytes(2, "little"), (0x81).to_bytes(4, "little"), bound
        return json.dumps({"api_version": "aci/1", "workload_keyset_digest": self.keyset_digest, "attestation": {
            "tee_type": "tdx", "workload_keyset": self.keyset, "report_data": bound[:32].hex(),
            "evidence": {"quote": quote.hex(), "quote_report_data": bound.hex()}}}).encode()

    def _receipt(self, request: httpx.Request, asked: dict[str, Any], sent: bytes) -> str:
        record = session_record(*self.upstream)
        session_id = sha256(receipts.jcs(record))
        self.sessions[session_id] = json.dumps(record).encode()
        receipt_id = self.receipt_ids.pop(0) if self.receipt_ids else f"rcpt-{len(self.receipts):024x}"
        receipt = {
            "api_version": "aci/1", "receipt_id": receipt_id, "method": "POST", "endpoint": request.url.path,
            "model": asked["model"], "served_at": int(time.time()), "key_id": KEY_ID,
            "workload_keyset_digest": self.keyset_digest, "event_log": [
                {"type": "request.received", "body_hash": "sha256:" + sha256(request.content)},
                {"type": "route.selected", "target_route_id": f"{self.upstream[0]}:{asked['model']}"},
                {"type": "upstream.verified", "required": True, "result": "verified", "session_id": session_id,
                 "model_id": asked["model"]},
                {"type": "response.returned", "body_hash": "sha256:" + sha256(sent)}]}
        self.change(receipt)
        signature = self.key.sign(receipts.jcs(receipt)).hex()
        if self.break_signature:
            signature = ("0" if signature[0] != "0" else "1") + signature[1:]
        self.receipts.setdefault(receipt_id, json.dumps({**receipt, "signature": signature}).encode())
        return receipt_id

    def _answer(self, path: str, asked: dict[str, Any]) -> tuple[str, list[bytes]]:
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        if path.endswith("/embeddings"):
            return "application/json", [json.dumps({"object": "list", "model": asked["model"], "data": [
                {"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}], "usage": usage}).encode()]
        chat = path.endswith("/chat/completions")
        common = {"id": f"aci-{len(self.inference) + 1}", "created": 1, "model": asked["model"]}
        if asked.get("stream"):
            parts = [{"delta": {"role": "assistant", "content": word}} if chat else {"text": word} for word in self.words]
            end = {"delta": {}} if chat else {"text": ""}
            events = [*({"index": 0, **part, "finish_reason": None} for part in parts),
                      {"index": 0, **end, "finish_reason": "stop"}]
            kind = "chat.completion.chunk" if chat else "text_completion"
            return "text/event-stream", [b"data: " + json.dumps({**common, "object": kind, "choices": [event]}).encode()
                                         + b"\n\n" for event in events] + [b"data: [DONE]\n\n"]
        said = {"message": {"role": "assistant", "content": ANSWER}} if chat else {"text": ANSWER}
        return "application/json", [json.dumps({**common, "object": "chat.completion" if chat else "text_completion",
                                                "choices": [{"index": 0, "finish_reason": "stop", **said}],
                                                "usage": usage}).encode()]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        assert host in (PHALA, REDPILL), f"a request left for {host}"
        connection = {"network_stream": _Connection(self.served[host][0])}
        await request.aread()
        if request.method == "GET":
            route, _, name = path.removeprefix("/v1/aci/").partition("/")
            self.calls[f"{host} {route}"] += 1
            if route == "attestation":
                nonce = request.url.params["nonce"]
                self.nonces.append(nonce)
                return httpx.Response(200, content=self.attestation(nonce), extensions=connection)
            if route == "receipts":
                assert request.headers["authorization"] == f"Bearer {KEYS[host]}"
                held = self.receipts.get(name) if self.receipt_status == 200 else None
                return httpx.Response(200 if held else (self.receipt_status if self.receipt_status != 200 else 404),
                                      content=held or b"{}", extensions=connection)
            assert route == "sessions" and "authorization" not in request.headers
            held = self.sessions.get(name) if self.session_status == 200 else None
            return httpx.Response(200 if held else 404, content=held or b"{}", extensions=connection)
        self.calls[f"{host} {path}"] += 1
        assert request.headers["authorization"] == f"Bearer {KEYS[host]}"
        if self.fail[host]:
            failure = self.fail[host].pop(0)
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure, json={"error": {"message": "busy"}}, extensions=connection)
        asked = json.loads(request.content)
        kind, chunks = self._answer(path, asked)
        sent = b"".join(chunks)
        receipt_id = self._receipt(request, asked, sent)
        self.inference.append({"host": host, "path": path, "request_sha256": sha256(request.content),
                               "response_sha256": sha256(sent), "receipt_id": receipt_id,
                               "accept_encoding": request.headers.get("accept-encoding")})
        headers = {"content-type": kind, "x-receipt-id": receipt_id, "x-aci-version": "1",
                   "x-aci-keyset-digest": self.keyset_digest, **self.answer_headers}
        return httpx.Response(200, headers={name: value for name, value in headers.items() if value},
                              stream=_Body(chunks), extensions=connection)


def without_hardware(monkeypatch: Any) -> None:
    """The stand-in's quote is a shell: take the quote, its evidence and its release as checked."""
    async def quote(*_: Any) -> receipts.QuoteCheck:
        return QUOTE_OK

    async def consistent(*_: Any) -> receipts.EvidenceCheck:
        return EVIDENCE_OK

    async def signed(*_: Any) -> receipts.ReleaseCheck:
        return RELEASE_OK
    monkeypatch.setattr(receipts, "check_quote", quote)
    monkeypatch.setattr(receipts, "check_evidence", consistent)
    monkeypatch.setattr(receipts, "check_release", signed)


def forget() -> None:
    """Nothing attested and no session read, as after a start."""
    for host in receipts.HOSTS:
        receipts.attestations(host).clear()
        receipts.attestations(host)._lock = None  # it belongs to the event loop of the test before
        receipts.sessions(host).clear()
        kubetee_model_files.records(host).clear()


def install(monkeypatch: Any) -> FakeAci:
    fake = FakeAci()

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        response = await fake(request)
        response.request = request
        return response
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    without_hardware(monkeypatch)
    forget()
    return fake
