# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Test doubles for the Chutes E2EE overlay tests: an instance, the relay with its nonces, and signed evidence.

Everything here follows the layout Chutes documents and implements (see ``kubetee_chutes_e2ee``'s docstring).
The instance side is written apart from the module under test: it opens what the module seals and seals what
the module opens.
"""
from __future__ import annotations

import base64
import datetime
import gzip
import hashlib
import importlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey, MLKEM768PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.x509.oid import NameOID

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))

import kubetee_chutes_evidence as evidence  # noqa: E402

QUOTE_MODULE = "kubetee_tdx_quote"


def _real_quote_module() -> Any:
    """The overlay's shared quote module with its library, where the tree under test has both.

    It arrives with another change than the Chutes modules. Every test here states which of the two cases it
    is about, so the same tests hold in a tree with the module and in a tree without it.
    """
    try:
        module = importlib.import_module(QUOTE_MODULE)
        module.library()
    except Exception:  # noqa: BLE001 -- absent module, or its library is not installed
        return None
    finally:
        sys.modules.pop(QUOTE_MODULE, None)
    return module


REAL_QUOTE_MODULE = _real_quote_module()


def without_quote_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tree without the shared quote module: importing it fails, whether or not its file is there."""
    monkeypatch.setitem(sys.modules, QUOTE_MODULE, None)


def with_real_quote_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The shared quote module of this tree and its library; the test is skipped in a tree without them."""
    if REAL_QUOTE_MODULE is None:
        pytest.skip("the shared quote module (kubetee_tdx_quote) or its library is not in this tree")
    monkeypatch.setitem(sys.modules, QUOTE_MODULE, REAL_QUOTE_MODULE)
    return REAL_QUOTE_MODULE


FIXTURES = Path(__file__).resolve().parent / "fixtures/chutes_e2ee"
MODEL = "unit/Model-TEE"
CHUTE_ID = "11111111-2222-5333-8444-555555555555"
API_KEY = "row-key"
CONFIG_ID = "launch-config-0001"
CHUTE_VERSION = "8c1f0a52-0d0b-5c34-9d4e-2b1c7a3e9f10"  # a chute version, as discovery and the digest list name it
IMAGE_DIGEST = "sha256:" + hashlib.sha256(b"the chute's container image").hexdigest()
# Entries of Chutes' published TDX measurement list (GET /servers/tdx/measurements), verbatim, 2026-12-18.
PUBLISHED = json.loads((FIXTURES / "tdx-measurements.json").read_text())["entries"]


def published(version: str, gpus: str, switches: int | None = None, count: int = 8) -> dict[str, Any]:
    return next(item for item in PUBLISHED if item["version"] == version and item["expected_gpus"] == [gpus]
                and item["nvswitch_count"] == switches and item["gpu_count"] == count)


def registers(entry: dict[str, Any]) -> tuple[str, ...]:
    return (entry["mrtd"], *(entry[f"rtmr{index}"] for index in range(4)))


REFERENCE = published("1.5.0", "b300")  # an eight-GPU Blackwell machine on a VM image that binds no workload
REFERENCE_16 = published("1.6.0", "b300", 0)  # the same host class on VM image 1.6.0: no NVSwitch
REFERENCE_16_SWITCHES = published("1.6.0", "h200", 4)  # an eight-GPU Hopper machine with four NVSwitches
REFERENCE_14 = published("1.4.0", "b300")
REGISTERS = registers(REFERENCE)
REGISTERS_16 = registers(REFERENCE_16)
WORKLOAD = {"image_digest": IMAGE_DIGEST, "chute_id": CHUTE_ID, "config_id": CONFIG_ID}


def allow_platform_only(monkeypatch: pytest.MonkeyPatch, minimum: str = "1.4.0") -> None:
    """The two settings that together admit instances on a VM image before 1.6.0, whose quote names no chute."""
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, minimum)
    monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, "1")


def references(entries: list[dict[str, Any]] | None = None) -> evidence.PublishedList:
    """A published list that answers with these entries (the fixture's when none are given) and counts its fetches."""
    async def fetch() -> bytes:
        return json.dumps(PUBLISHED if entries is None else entries).encode()
    return evidence.PublishedList(fetch=fetch)


def digests(listed: dict[str, dict[str, str]] | None = None) -> evidence.PublishedDigests:
    """Published image digests: this chute's version and digest when none are given."""
    listed = {CHUTE_ID: {CHUTE_VERSION: IMAGE_DIGEST}} if listed is None else listed

    async def fetch(page: int) -> bytes:
        return json.dumps(digest_page(listed)).encode()
    return evidence.PublishedDigests(fetch=fetch)


def digest_page(listed: dict[str, dict[str, str]], limit: int = 1000) -> dict[str, Any]:
    """The answer of GET /chutes/image_digests, in the shape Chutes documents."""
    return {"total": len(listed), "page": 0, "limit": limit, "items": [
        {"chute_id": chute_id, "name": f"chute {index}", "versions": [
            {"version": version, "image_digest": digest} for version, digest in versions.items()]}
        for index, (chute_id, versions) in enumerate(listed.items())]}


def workload_report_data(n: bytes, workload: dict[str, str], gpu_evidence: str, nvswitch_evidence: str) -> bytes:
    """REPORTDATA[0:32] on VM image 1.6.0 or later, from the formula of Chutes' verification guide:
    SHA256(n || d || c || k || g || s). Written apart from the module under test."""
    bound = hashlib.sha256()
    bound.update(n)
    bound.update(bytes.fromhex(workload["image_digest"].split(":", 1)[1]))
    for text in (workload["chute_id"], workload["config_id"], gpu_evidence, nvswitch_evidence):
        bound.update(hashlib.sha256(text.encode("utf-8")).digest())
    return bound.digest()


def time_now() -> float:
    return time.time()


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def derive(shared: bytes, kem_ciphertext: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=kem_ciphertext[:16], info=info).derive(shared)


class FakeInstance:
    """The instance side of the encrypted route."""

    def __init__(self, instance_id: str, seed: bytes | None = None) -> None:
        self.instance_id = instance_id
        self.key = MLKEM768PrivateKey.from_seed_bytes(seed) if seed else MLKEM768PrivateKey.generate()
        self.e2e_pubkey = b64(self.key.public_key().public_bytes_raw())

    def open(self, blob: bytes) -> dict[str, Any]:
        kem_ciphertext = blob[:1088]
        key = derive(self.key.decapsulate(kem_ciphertext), kem_ciphertext, b"e2e-req-v1")
        return json.loads(gzip.decompress(ChaCha20Poly1305(key).decrypt(blob[1088:1100], blob[1100:], None)))

    @staticmethod
    def seal(body: bytes, response_pk: str) -> bytes:
        shared, kem_ciphertext = MLKEM768PublicKey.from_public_bytes(base64.b64decode(response_pk)).encapsulate()
        nonce = os.urandom(12)
        return kem_ciphertext + nonce + ChaCha20Poly1305(derive(shared, kem_ciphertext, b"e2e-resp-v1")).encrypt(
            nonce, gzip.compress(body), None)

    @staticmethod
    def stream(chunks: list[str], response_pk: str, usage_in_clear: bool = True) -> list[bytes]:
        """The relay's event lines for the engine's chunks, as the instance and the relay write them."""
        shared, kem_ciphertext = MLKEM768PublicKey.from_public_bytes(base64.b64decode(response_pk)).encapsulate()
        key = derive(shared, kem_ciphertext, b"e2e-stream-v1")
        lines = [b"data: " + json.dumps({"e2e_init": b64(kem_ciphertext)}).encode() + b"\n\n"]
        for chunk in chunks:
            if usage_in_clear and '"usage"' in chunk and chunk.startswith("data: {"):
                usage = json.loads(chunk[6:]).get("usage")
                # The instance's billing copy; the relay drops a usage-only event unless asked to pass it on.
                lines.append(b"data: " + json.dumps({"usage": usage, "note": "in the clear"}).encode() + b"\n\n")
            nonce = os.urandom(12)
            sealed = nonce + ChaCha20Poly1305(key).encrypt(nonce, chunk.encode(), None)
            lines.append(b"data: " + json.dumps({"e2e": b64(sealed)}).encode() + b"\n\n")
        return lines


# --- TDX quote shells: the registers at their TDX v4 offsets, nothing signed -----------------------------------

def quote_shell(report_data: bytes, registers: tuple[str, ...] = REGISTERS) -> bytes:
    body = bytearray(584)
    body[136:184] = bytes.fromhex(registers[0])
    for index in range(4):
        body[328 + 48 * index:376 + 48 * index] = bytes.fromhex(registers[1 + index])
    body[520:584] = report_data
    return (4).to_bytes(2, "little") + (2).to_bytes(2, "little") + (0x81).to_bytes(4, "little") + bytes(40) + bytes(body)


async def shell_quote_verifier(raw: bytes) -> evidence.Quote:
    """Reads the registers of a quote (a shell, or a real TDX v4 quote) at their offsets. Verifies nothing."""
    body = raw[48:48 + 584]
    if len(body) != 584 or raw[:2] != b"\x04\x00":
        raise evidence.Rejected("quote_invalid", "not a TDX v4 quote")
    return evidence.Quote(
        report_data=bytes(body[520:584]), mrtd=body[136:184].hex(),
        rtmrs=tuple(body[328 + 48 * index:376 + 48 * index].hex() for index in range(4)), tcb_status="UpToDate")


class EvidenceSigner:
    """The attestation service of one instance: an RSA key, its certificate, and signed evidence rows."""

    def __init__(self, bits: int = 2048, not_after: datetime.datetime | None = None) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=bits)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "attestation-service")])
        now = datetime.datetime.now(datetime.timezone.utc)
        self.certificate = (
            x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(self.key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(not_after or now + datetime.timedelta(days=365)).sign(self.key, hashes.SHA256()))
        self.spki_sha256 = hashlib.sha256(self.key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)).digest()

    def report_data(self, nonce: str, e2e_pubkey: str) -> bytes:
        return hashlib.sha256((nonce + e2e_pubkey).encode()).digest() + self.spki_sha256

    def row(self, instance_id: str, nonce: str, e2e_pubkey: str, *, quote_name: str = "tdx_quote",
            report_data: bytes | None = None, registers: tuple[str, ...] = REGISTERS, gpus: Any = "bound",
            body_nonce: str | None = None, workload: dict[str, str] | None = None, switches: Any = None,
            shown_workload: Any = "as bound", **overrides: Any) -> dict[str, Any]:
        """One evidence row, as the guest's attestation service signs it and Chutes' API returns it.

        Without ``workload``: the shape of a VM image before 1.6.0 (REPORTDATA[0:32] is the hash of the nonce
        and the key). With ``workload``: the shape of 1.6.0 (the quote also binds the workload and the GPU and
        NVSwitch evidence strings; ``switches`` is the NVSwitch evidence list). ``shown_workload`` and
        ``overrides`` change what the row shows after the quote was made.
        """
        n = hashlib.sha256((nonce + e2e_pubkey).encode()).digest()
        if gpus == "bound":  # one GPU whose report carries n as its SPDM nonce, on every VM image
            gpus = [{"arch": "BLACKWELL", "certificate": "", "evidence": b64(b"\x11\xe0\x01\xff" + n + bytes(8))}]
        if workload is None:
            data = n + self.spki_sha256 if report_data is None else report_data
            quote = b64(quote_shell(data, registers))
            evidence_body: dict[str, Any] = {quote_name: quote}
            if gpus is not None:
                evidence_body["nvtrust_evidence"] = json.dumps(gpus)
            shown = {"workload": None, "gpu_evidence_raw": json.dumps(gpus if gpus is not None else []),
                     "nvswitch_evidence_raw": ""}
        else:
            gpu_raw = gpus if isinstance(gpus, str) else json.dumps(gpus if gpus is not None else [])
            switch_raw = switches if isinstance(switches, str) else json.dumps(switches if switches is not None else [])
            data = (workload_report_data(n, workload, gpu_raw, switch_raw) + self.spki_sha256
                    if report_data is None else report_data)
            quote = b64(quote_shell(data, registers))
            evidence_body = {quote_name: quote, "gpu_evidence": gpu_raw, "nvswitch_evidence": switch_raw,
                             "workload": workload}
            shown = {"workload": dict(workload), "gpu_evidence_raw": gpu_raw, "nvswitch_evidence_raw": switch_raw}
        if shown_workload != "as bound":
            shown["workload"] = shown_workload
        body = json.dumps({"evidence": evidence_body, "nonce": nonce if body_nonce is None else body_nonce}).encode()
        row = {"tee_type": "tdx", "instance_id": instance_id, "quote": quote, **shown,
               "certificate": b64(self.certificate.public_bytes(serialization.Encoding.DER)),
               "signature": b64(self.key.sign(body, padding.PKCS1v15(), hashes.SHA256())),
               "attested_body": b64(body)}
        row.update(overrides)
        return row


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], fail: Exception | None = None) -> None:
        self.chunks, self.fail, self.closed = chunks, fail, False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.fail is not None:
            raise self.fail

    async def aclose(self) -> None:
        self.closed = True


def pieces(data: bytes, size: int = 97) -> list[bytes]:
    """The same bytes in pieces that do not line up with events."""
    return [data[index:index + size] for index in range(0, len(data), size)]


ANSWER = {"id": "chatcmpl-unit", "object": "chat.completion", "created": 1, "model": MODEL,
          "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": "SECRET-ANSWER"}}],
          "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
TOOL_ANSWER = {"id": "chatcmpl-tool", "object": "chat.completion", "created": 1, "model": MODEL,
               "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                   "role": "assistant", "content": None, "reasoning_content": "SECRET-REASONING",
                   "tool_calls": [{"id": "call_1", "type": "function",
                                   "function": {"name": "lookup", "arguments": "{\"city\":\"Oslo\"}"}}]}}],
               "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29,
                         "prompt_tokens_details": {"cached_tokens": 4}}}


TEXT_ANSWER = {"id": "cmpl-unit", "object": "text_completion", "created": 1, "model": MODEL,
               "choices": [{"index": 0, "finish_reason": "stop", "text": "SECRET-ANSWER", "logprobs": None}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}


def text_chunk(text: str, finish: str | None = None) -> str:
    return "data: " + json.dumps({"id": "cmpl-stream", "object": "text_completion", "created": 1, "model": MODEL,
                                  "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}]}) + "\n\n"


# A text-completion stream, as the engine writes it for /v1/completions.
TEXT_EVENTS = [text_chunk("SECRET"), text_chunk("-ANSWER", finish="stop"), "data: [DONE]", "\n\n"]


def chunk(delta: dict[str, Any] | None, usage: dict[str, int], finish: str | None = None) -> str:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return "data: " + json.dumps({"id": "chatcmpl-stream", "object": "chat.completion.chunk", "created": 1,
                                  "model": MODEL, "choices": choices, "usage": usage}) + "\n\n"


def usage(completion: int) -> dict[str, int]:
    return {"prompt_tokens": 11, "completion_tokens": completion, "total_tokens": 11 + completion}


# The engine's stream as the instance sees it: usage on every chunk, a final usage chunk, then [DONE] and the
# blank line that ends it as a chunk of its own.
EVENTS = [
    chunk({"role": "assistant", "content": ""}, usage(0)),
    chunk({"reasoning_content": "SECRET-REASONING"}, usage(1)),
    chunk({"content": "SECRET"}, usage(2)),
    chunk({"content": "-ANSWER"}, usage(3)),
    chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                           "function": {"name": "lookup", "arguments": "{\"city\":\"Oslo\"}"}}]}, usage(6)),
    chunk({}, usage(7), finish="tool_calls"),
    chunk(None, usage(7)),
    "data: [DONE]",
    "\n\n",
]


def issued_nonce() -> str:
    """A nonce in the shape the deployed API issues: 41 characters, one of them a dot."""
    return f"{secrets.token_urlsafe(24)}.{secrets.token_hex(4)}"


class FakeChutes:
    """llm.chutes.ai and api.chutes.ai: the model list, discovery with nonces, the relay, and evidence."""

    def __init__(self, instances: int = 3, *, model: str = MODEL, chute_id: str = CHUTE_ID, name: str = "instance") -> None:
        self.chute_id = chute_id
        self.instances = [FakeInstance(f"{name}-{index}") for index in range(instances)]
        self.signer = EvidenceSigner()
        self.models = {model: chute_id}
        self.nonces: dict[str, str] = {}  # issued and unused: nonce -> instance id
        self.used: list[str] = []
        self.calls = {"models": 0, "discovery": 0, "invoke": 0, "evidence": 0, "plain": 0, "measurements": 0,
                      "digests": 0, "instance_evidence": 0}
        self.requests: list[httpx.Request] = []
        self.opened: list[dict[str, Any]] = []  # the plaintext each invoke decrypted to
        self.invoked: list[str] = []  # the instance each invoke named
        self.blobs: list[bytes] = []
        self.answer: dict[str, Any] = ANSWER
        self.events: list[str] = EVENTS
        self.text_answer: dict[str, Any] = TEXT_ANSWER  # what the engine answers on /v1/completions
        self.text_events: list[str] = TEXT_EVENTS
        self.plain_headers: dict[str, str] = {}  # response headers the plain route adds
        self.nonce_lifetime = 60
        self.discovery_status: tuple[int, dict[str, str]] | None = None
        self.discovery_sample: list[FakeInstance] | None = None
        self.invoke_errors: dict[str, list[tuple[int, str]]] = {}  # instance id -> statuses to answer first
        self.invoke_any: list[tuple[int, str]] = []
        self.tamper = lambda data: data  # on the encrypted answer bytes
        self.cut_stream_after: int | None = None  # relay lines sent before the stream ends without [DONE]
        self.stream_failure: Exception | None = None
        self.evidence_status: int | tuple[int, dict[str, str]] = 200
        self.evidence_rows: dict[str, dict[str, Any]] = {}  # instance id -> EvidenceSigner.row keyword changes
        self.evidence_missing: set[str] = set()  # left out of the answer without a word
        self.evidence_failed: set[str] = set()  # listed under failed_instance_ids, without a row
        self.evidence_excluded: set[str] = set()  # listed under excluded_instance_ids, without a row
        self.evidence_labels: dict[str, Any] = {}  # instance id -> the instance_id its row shows
        self.evidence_nonces: list[str] = []
        self.evidence_gate: Any = None  # an asyncio.Event the evidence route waits for
        self.config_ids = {instance.instance_id: f"launch-config-{index}" for index, instance in enumerate(self.instances)}
        self.chute_version: str | None = CHUTE_VERSION
        self.vm_16 = True  # every instance runs VM image 1.6.0 and its quote binds its workload; False: 1.5.0
        self.measurements: Any = PUBLISHED  # the answer of GET /servers/tdx/measurements
        self.measurements_status = 200
        self.published_digests: dict[str, dict[str, str]] = {chute_id: {CHUTE_VERSION: IMAGE_DIGEST}}
        self.digests_status = 200
        self.streams: list[Chunks] = []

    def by_id(self, instance_id: str) -> FakeInstance:
        return next(instance for instance in self.instances if instance.instance_id == instance_id)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, path = request.url.host, request.url.path
        if host == "llm.chutes.ai" and request.method == "GET" and path == "/v1/models":
            self.calls["models"] += 1
            return self._json(request, {"object": "list", "data": [
                {"id": name, "chute_id": chute_id, "confidential_compute": True} for name, chute_id in self.models.items()]})
        if host == "llm.chutes.ai":
            self.calls["plain"] += 1
            return await self._plain(request)
        assert host == "api.chutes.ai", f"unexpected host {host}"
        if request.method == "GET" and path == f"/e2e/instances/{self.chute_id}":
            return self._discovery(request)
        if request.method == "POST" and path == "/e2e/invoke":
            return await self._invoke(request)
        if request.method == "GET" and path == f"/chutes/{self.chute_id}/evidence":
            return await self._evidence(request)
        if request.method == "GET" and path == "/servers/tdx/measurements":
            self.calls["measurements"] += 1
            assert "authorization" not in request.headers, "the measurement list is public: no key is sent"
            if self.measurements_status != 200:
                return self._json(request, {"detail": "unavailable"}, self.measurements_status)
            return self._json(request, self.measurements)
        if request.method == "GET" and path == "/chutes/image_digests":
            self.calls["digests"] += 1
            assert "authorization" not in request.headers, "the image digests are public: no key is sent"
            if self.digests_status != 200:
                return self._json(request, {"detail": "Too many requests"}, self.digests_status)
            return self._json(request, digest_page(self.published_digests))
        if path.startswith("/instances/") and path.endswith("/evidence"):
            self.calls["instance_evidence"] += 1  # needs an account key with the admin flag; never asked for
        return self._json(request, {"detail": "Not found"}, 404)

    @staticmethod
    def _json(request: httpx.Request, body: Any, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
        return httpx.Response(status, headers={"content-type": "application/json", **(headers or {})},
                              stream=Chunks([json.dumps(body).encode()]), request=request)

    async def _plain(self, request: httpx.Request) -> httpx.Response:
        """The plain route: the engine's answer as it is."""
        body = json.loads(await request.aread())
        text = request.url.path == "/v1/completions"
        if body.get("stream"):
            events = self.text_events if text else self.events
            return httpx.Response(200, headers={"content-type": "text/event-stream", **self.plain_headers},
                                  request=request, stream=Chunks(pieces("".join(events).encode())))
        return self._json(request, self.text_answer if text else self.answer, headers=self.plain_headers)

    def _discovery(self, request: httpx.Request) -> httpx.Response:
        self.calls["discovery"] += 1
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        if self.discovery_status is not None:
            status, headers = self.discovery_status
            return self._json(request, {"detail": "Too many requests"}, status, headers)
        listed = []
        for instance in (self.discovery_sample or self.instances)[:5]:
            nonces = [issued_nonce() for _ in range(10)]
            self.nonces.update({nonce: instance.instance_id for nonce in nonces})
            listed.append({"instance_id": instance.instance_id, "e2e_pubkey": instance.e2e_pubkey, "nonces": nonces,
                           "config_id": self.config_ids.get(instance.instance_id), "version": self.chute_version})
        return self._json(request, {"instances": listed, "nonce_expires_in": self.nonce_lifetime,
                                    "nonce_expires_at": 0})

    async def _invoke(self, request: httpx.Request) -> httpx.Response:
        self.calls["invoke"] += 1
        headers = request.headers
        assert headers["authorization"] == f"Bearer {API_KEY}" and headers["x-chute-id"] == self.chute_id
        assert headers["content-type"] == "application/octet-stream"
        instance_id, nonce = headers["x-instance-id"], headers["x-e2e-nonce"]
        self.invoked.append(instance_id)
        if self.nonces.pop(nonce, None) != instance_id:
            return self._json(request, {"detail": "Invalid, expired, or already-used nonce"}, 403)
        self.used.append(nonce)
        errors = self.invoke_errors.get(instance_id) or self.invoke_any
        if errors:
            status, detail = errors.pop(0)
            return self._json(request, {"detail": detail}, status)
        blob = await request.aread()
        self.blobs.append(blob)
        payload = self.by_id(instance_id).open(blob)
        self.opened.append(payload)
        response_pk = payload["e2e_response_pk"]
        stream = bool(payload.get("stream"))
        assert headers["x-e2e-stream"] == ("true" if stream else "false")
        text = headers["x-e2e-path"] == "/v1/completions"
        if not stream:
            answer = self.text_answer if text else self.answer
            sealed = self.tamper(FakeInstance.seal(json.dumps(answer).encode(), response_pk))
            return httpx.Response(200, headers={"content-type": "application/octet-stream",
                                                "x-ratelimit-remaining-requests": "41"},
                                  stream=Chunks(pieces(sealed, 1000)), request=request)
        lines = FakeInstance.stream(self.text_events if text else self.events, response_pk)
        if self.cut_stream_after is not None:
            lines = lines[:self.cut_stream_after]
        chunks = Chunks(pieces(self.tamper(b"".join(lines))), self.stream_failure)
        self.streams.append(chunks)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=chunks, request=request)

    def workload_of(self, instance_id: str) -> dict[str, str]:
        return {"image_digest": IMAGE_DIGEST, "chute_id": self.chute_id, "config_id": self.config_ids[instance_id]}

    async def _evidence(self, request: httpx.Request) -> httpx.Response:
        """GET /chutes/{chute_id}/evidence: a row for every instance, over one nonce. Public: no key is sent."""
        self.calls["evidence"] += 1
        assert "authorization" not in request.headers, "the chute's evidence is public: no key is sent"
        assert set(request.url.params) == {"nonce", "include_amd"} and request.url.params["include_amd"] == "false"
        if self.evidence_gate is not None:
            await self.evidence_gate.wait()
        if self.evidence_status != 200:
            status, headers = self.evidence_status if isinstance(self.evidence_status, tuple) else (self.evidence_status, {})
            return self._json(request, {"detail": "Too many requests"}, status, headers)
        nonce = request.url.params["nonce"]
        self.evidence_nonces.append(nonce)
        rows = []
        for instance in reversed(self.instances):  # not in the order discovery lists them
            instance_id = instance.instance_id
            if instance_id in self.evidence_missing | self.evidence_failed | self.evidence_excluded:
                continue
            changes = dict(self.evidence_rows.get(instance_id, {}))
            if self.vm_16:
                changes = {"registers": REGISTERS_16, "workload": self.workload_of(instance_id), **changes}
            # "e2e_pubkey": the key the instance's quote binds, where it is not the one discovery names.
            rows.append(self.signer.row(self.evidence_labels.get(instance_id, instance_id), nonce,
                                        changes.pop("e2e_pubkey", instance.e2e_pubkey), **changes))
        return self._json(request, {"evidence": rows, "failed_instance_ids": sorted(self.evidence_failed),
                                    "excluded_instance_ids": sorted(self.evidence_excluded)})


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
