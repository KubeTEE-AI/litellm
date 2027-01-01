# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A stand-in for NEAR AI: its report, its signed list, its published files, its answers and their receipts.

Not a test file. No test can have a quote of its own that Intel signed, so the stand-in keeps what each of its quotes
states (``FakeNear.quotes``) and answers for the quote library (``FakeNear.verify``). Everything else is made as the real
service makes it: event logs that replay, start files under their hash, signatures of real keys. The real quotes and the
real list, as saved on 2026-12-31, are in ``fixtures/near``.
"""
from __future__ import annotations

import base64
import datetime
import gzip
import hashlib
import json
import struct
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from eth_keys import KeyAPI
from eth_keys.backends.native import NativeECCBackend

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
for folder in (OVERLAY, Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import aci_support  # noqa: E402
import kubetee_near_evidence as near  # noqa: E402
import kubetee_redpill_release as release  # noqa: E402
import kubetee_tdx_quote as tdx  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "near"
GLM = "z-ai/glm-5.3-flash"
ROW_KEY = "near-row-key"
ANSWER = "SECRET-ANSWER"
LIST_FILE_HOST = "release-assets.githubusercontent.com"
COMMIT = "c" * 40
RUNTIME_EVENT = 0x08000001
APP_IDS = {"cloud_api": "a1" * 20, "inference": "b2" * 20}
KMS = "d4" * 32
KEY_SERVICE = "11" * 32
OS_IMAGES = {"cloud_api": "e5" * 32, "inference": "f6" * 32}


def sample(name: str) -> Any:
    return json.loads((FIXTURES / f"near_{name}.json").read_bytes())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_of(name: str) -> str:
    return "sha256:" + sha256(name.encode())


def stamp(at: float) -> str:
    return datetime.datetime.fromtimestamp(at, datetime.timezone.utc).isoformat()


class SigningKey:
    """A secp256k1 key as NEAR AI's machines have one, made from a name."""

    def __init__(self, name: str) -> None:
        self.private = KeyAPI(NativeECCBackend).PrivateKey(hashlib.sha256(name.encode()).digest())
        self.public = self.private.public_key.to_bytes()
        self.address = near.address_of(self.public)

    def sign(self, text: str) -> str:
        from Crypto.Hash import keccak
        message = b"\x19Ethereum Signed Message:\n" + str(len(text.encode())).encode() + text.encode()
        signed = self.private.sign_msg_hash(keccak.new(digest_bits=256, data=message).digest()).to_bytes()
        return "0x" + (signed[:64] + bytes([signed[64] + 27])).hex()


# The images the list has, by the name the files use.
PROXY, MANAGER, ENGINE, SIDECAR, FRONT = (
    f"{name}@{digest_of(name)}" for name in ("nearaidev/proxy", "nearaidev/compose-manager", "docker.io/vllm/vllm-openai:v1",
                                             "alpine:3", "nearaidev/cloud-api"))
START_FILES = {
    "cloud_api": f"services:\n  api:\n    image: {FRONT}\n",
    "inference": f"services:\n  proxy:\n    image: {PROXY}\n  manager:\n    image: ${{MANAGER_IMAGE:-{MANAGER}}}\n"
                 "    environment:\n      - INSTANCE_LABEL=gpu-one\n"}


def start_file(kind: str) -> dict[str, Any]:
    """The application of a machine, as its guest measures it."""
    more = {"pre_launch_script": f"export MANAGER_IMAGE={MANAGER}\n"} if kind == "inference" else {}
    return {"docker_compose_file": START_FILES[kind], "allowed_envs": ["MODEL_KEY"], "name": kind, **more}


KNOWN = near.Known(start_texts={kind: frozenset({near.start_text_sha256(json.dumps(start_file(kind)))}) for kind in START_FILES},
                   key_service=KEY_SERVICE)
WEIGHTS = "unit/GLM-5.3-Flash-FP8@" + "9" * 40


def running_file(model: str = GLM) -> str:
    owner, _, revision = WEIGHTS.replace("/", "--").partition("@")
    return (f"services:\n  model-a:\n    image: {ENGINE}\n    command: >\n"
            f"      serve /cache/hub/models--{owner}/snapshots/{revision} --served-model-name {model} --port 8000\n"
            f"  sidecar:\n    image: {SIDECAR}\n    # image: elsewhere/unused@{digest_of('unused')}\n")


class Machine:
    """One guest: the gateway or a model machine. A test changes its parts before a report is made."""

    def __init__(self, kind: str, key: SigningKey, name: str = "one") -> None:
        self.kind = kind
        self.key = key
        self.instance = sha256(f"{kind}-{name}".encode())[:40]
        self.application = start_file(kind)
        self.key_service = {"name": "kms", "id": KEY_SERVICE}
        self.app_id, self.kms, self.os_image = APP_IDS[kind], KMS, OS_IMAGES[kind]
        self.boot = {index: hashlib.sha384(f"{kind}-boot-{index}".encode()).hexdigest() for index in range(3)}
        self.mrtd = hashlib.sha384(f"{kind}-mrtd".encode()).hexdigest()
        self.config_id: str | None = None  # None: the one of the start file
        self.gpus = 8
        self.actions: list[dict[str, Any]] = []

    def log(self) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """The event log as a report has it, and the registers it replays to."""
        compose_hash = sha256(json.dumps(self.application).encode())
        events = [{"imr": index, "event_type": 1, "digest": digest, "event": "", "event_payload": ""}
                  for index, digest in self.boot.items()]
        provider = json.dumps(self.key_service).encode().hex()
        for name, payload in (("app-id", self.app_id), ("compose-hash", compose_hash), ("instance-id", self.instance),
                              ("mr-kms", self.kms), ("os-image-hash", self.os_image), ("key-provider", provider),
                              ("system-ready", "")):
            events.append({"imr": 3, "event_type": RUNTIME_EVENT, "digest": "", "event": name, "event_payload": payload})
        registers = {}
        for index in range(4):
            value = bytes(48)
            for event in (event for event in events if event["imr"] == index):
                value = hashlib.sha384(value + (bytes.fromhex(event["digest"]) or hashlib.sha384(
                    struct.pack("<I", RUNTIME_EVENT) + b":" + event["event"].encode() + b":"
                    + bytes.fromhex(event["event_payload"])).digest())).digest()
            registers[f"rtmr{index}"] = value.hex()
        return events, {**registers, "mrtd": self.mrtd, "mrconfigid": self.config_id or "01" + compose_hash + "00" * 15}


class FakeNear:
    """What it saw is kept; what it does can be changed by a test."""

    def __init__(self) -> None:
        self.now = time.time
        front, model = SigningKey("gateway"), SigningKey("model")
        self.gateway = Machine("cloud_api", front)
        self.machines = [Machine("inference", model, "one"), Machine("inference", model, "two")]
        self.certificate, self.spki = aci_support.certificate(near.HOST)
        self.named_spki: str | None = None  # what the report says the TLS key is; None: the served one
        self.files = {"prod/glm.yaml": running_file()}
        for machine in self.machines:
            self.started(machine)
        self.quotes: dict[str, tdx.VerifiedQuote | tdx.QuoteRejected] = {}
        self.change_list: Callable[[dict[str, Any]], None] = lambda document: None
        self.change_report: Callable[[dict[str, Any]], None] = lambda report: None
        self.signed_lists: set[str] = set()
        self.list_is_signed = True
        self.reports: list[Any] = []  # the next answers of the report route: a status, an exception or an awaitable's maker
        self.retry_after = "0"  # what a busy report route says
        self.list_down = False
        self.files_down = False
        self.receipt_misses = 0  # that many times "not yet"
        self.receipt_answers: list[Any] = []
        self.signer = "gateway"
        self.change_receipt: Callable[[dict[str, Any]], None] = lambda receipt: None
        self.receipt_text: Callable[[str, str, str], str] | None = None  # (model, request hash, answer hash)
        self.answers: list[Any] = []  # the next answers of the chat route: a status, or an exception
        self.answer_headers: dict[str, str] = {}
        self.compress = False
        self.cut: int | None = None  # a stream breaks after this many events
        self.calls: Counter[str] = Counter()
        self.nonces: list[str] = []
        self.chats: list[dict[str, Any]] = []
        self.receipts: dict[str, dict[str, Any]] = {}

    # --- what runs ---

    def started(self, machine: Machine, path: str = "prod/glm.yaml", *, services: list[str] | None = None,
                sha: str | None = None, action: str = "compose_up", at: float | None = None) -> None:
        entry: dict[str, Any] = {"timestamp": stamp(1_790_000_000 + len(machine.actions) if at is None else at),
                                 "action": action, "file": path, "commit": COMMIT, "tag": "v1"}
        if action == "compose_up":
            entry["file_sha256"] = sha256(self.files[path].encode()) if sha is None else sha
        if services is not None:
            entry["services"] = services
        machine.actions.append(entry)

    # --- the list ---

    def list_document(self) -> dict[str, Any]:
        since = "2026-12-01T00:00:00Z"
        images: dict[str, dict[str, Any]] = {}
        for name in (PROXY, MANAGER, ENGINE, SIDECAR, FRONT):
            for short, digest in near.images_in(name):
                images.setdefault(short, {})[digest] = {"valid_from": since}
        systems = {}
        for machine in (self.gateway, self.machines[0]):
            _, registers = Machine(machine.kind, machine.key).log()
            systems[OS_IMAGES[machine.kind]] = {"id": "os:unit", "kind": machine.kind, "valid_from": since, "shapes": [
                {name: registers[name] for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2")}]}
        document = {
            "schema_version": 1, "environment": "prod", "published_at": "2026-12-30T00:00:00Z", "images": images,
            "compose_files": {sha256(text.encode()): {
                "commit": COMMIT, "path": path, "repo": "https://github.com/nearai/cvm-compose-files", "valid_from": since}
                for path, text in self.files.items()},
            "os_images": systems, "keys": {"app_ids": dict(APP_IDS), "accepted_mr_kms": [KMS]}}
        self.change_list(document)
        return document

    def signed(self) -> near.SignedList:
        body = json.dumps(self.list_document()).encode()
        return near.SignedList(json.loads(body), sha256(body), near._time(json.loads(body)["published_at"]))

    # --- the report ---

    def quote(self, registers: dict[str, str], report_data: bytes) -> str:
        """A quote with these values; ``verify`` knows it."""
        name = sha256(json.dumps([registers, report_data.hex(), len(self.quotes)]).encode())
        self.quotes[name] = tdx.VerifiedQuote(
            report_data=report_data, **registers, td_attributes="0000001000000000", tcb_status="UpToDate", advisory_ids=(),
            tcb_evaluation_data_number=20, fmspc="00", pck_ca="platform", dynamic_platform=None, cached_keys=None,
            smt_enabled=None, collateral_age_s=0.0, quote_sha256=name)
        return name

    async def verify(self, raw: bytes, now: float) -> tdx.VerifiedQuote:
        found = self.quotes[raw.hex()]
        if isinstance(found, tdx.QuoteRejected):
            raise found
        return found

    def _entry(self, machine: Machine, nonce: str, first: bytes) -> dict[str, Any]:
        events, registers = machine.log()
        text = json.dumps(machine.application)
        return {"signing_address": machine.key.address, "signing_algo": "ecdsa", "request_nonce": nonce,
                "intel_quote": self.quote(registers, first + bytes.fromhex(nonce)), "event_log": json.dumps(events),
                "info": {"instance_id": machine.instance, "tcb_info": {"app_compose": text}}}

    def report(self, model: str, nonce: str) -> dict[str, Any]:
        spki = self.named_spki or self.spki
        address = bytes.fromhex(self.gateway.key.address[2:])
        front = {**self._entry(self.gateway, nonce, hashlib.sha256(address + bytes.fromhex(spki)).digest()),
                 "tls_cert_fingerprint": spki}
        entries = []
        for machine in self.machines:
            events, registers = machine.log()
            stated = json.dumps(machine.actions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            log = {"actions": machine.actions, "actions_hash": sha256(stated), "nonce": nonce,
                   "event_log": json.dumps(events),
                   "quote": self.quote(registers, hashlib.sha256(stated).digest() + bytes.fromhex(nonce))}
            own_tls = sha256(f"tls {machine.instance}".encode())
            entries.append({
                **self._entry(machine, nonce, hashlib.sha256(bytes.fromhex(machine.key.address[2:] + own_tls)).digest()),
                "tls_cert_fingerprint": own_tls, "model_name": model,
                "signing_public_key": machine.key.public.hex(), "compose_manager_attestation": log,
                "nvidia_payload": json.dumps({"nonce": nonce, "arch": "BLACKWELL", "evidence_list": [
                    {"certificate": "", "evidence": base64.b64encode(b"\x11\xe0\x01\xff" + bytes.fromhex(nonce) + b"\0" * 9)
                     .decode()}] * machine.gpus})})
        report = json.loads(json.dumps({"gateway_attestation": front, "model_attestations": entries}))
        self.change_report(report)
        return report

    async def fetch(self, model: str, nonce: str) -> tuple[bytes, str]:
        """The report, over a connection with the TLS key it names."""
        self.nonces.append(nonce)
        report = self.report(model, nonce)
        return json.dumps(report).encode(), report.get("gateway_attestation", {}).get("tls_cert_fingerprint", "")

    async def text(self, file: near.RunningFile) -> bytes:
        return self.files[file.path].encode()

    # --- over HTTP ---

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        await request.aread()
        connection = {"network_stream": aci_support._Connection(self.certificate)}
        if host == near.HOST and path == "/v1/attestation/report":
            return await self._report(request, connection)
        if host == near.HOST and path.startswith(near.SIGNATURE_PATH):
            return self._receipt(request, path.removeprefix(near.SIGNATURE_PATH), connection)
        if host == "github.com":
            assert "authorization" not in request.headers
            self.calls["list"] += 1
            return httpx.Response(503 if self.list_down else 302, headers={
                "location": f"https://{LIST_FILE_HOST}/files/{path.rsplit('/', 1)[1]}?signed=1"})
        if host == LIST_FILE_HOST:
            body = json.dumps(self.list_document()).encode()
            if self.list_is_signed:
                self.signed_lists.add(sha256(body))
            return httpx.Response(200, content=body if path.endswith("golden-measurements.json") else
                                  (FIXTURES / "near_golden_measurements.sigstore.json").read_bytes())
        if host == near.FILE_HOST:
            self.calls["file"] += 1
            assert path.startswith(f"/nearai/cvm-compose-files/{COMMIT}/") and "authorization" not in request.headers
            text = self.files.get(path.split(f"/{COMMIT}/", 1)[1])
            return httpx.Response(503 if self.files_down else 200, content=(text or "").encode())
        assert (host, request.method) == (near.HOST, "POST"), f"a request left for {host}{path}"
        return self._chat(request, connection)

    async def _report(self, request: httpx.Request, connection: dict[str, Any]) -> httpx.Response:
        self.calls["report"] += 1
        asked = request.url.params
        assert "authorization" not in request.headers and request.headers["x-no-aliasing"] == "true"
        assert (asked["provider"], asked["signing_algo"], asked["include_tls_fingerprint"]) == ("near", "ecdsa", "true")
        assert len(bytes.fromhex(asked["nonce"])) == 32 and asked["nonce"] not in self.nonces
        next_answer = self.reports.pop(0) if self.reports else 200
        if isinstance(next_answer, Exception):
            raise next_answer
        if callable(next_answer):
            await next_answer()
        elif next_answer != 200:
            return httpx.Response(next_answer, headers={"retry-after": self.retry_after.encode()}, json={"error": {"message": "busy"}})
        body, _ = await self.fetch(asked["model"], asked["nonce"])
        return httpx.Response(200, content=body, extensions=connection)

    def _chat(self, request: httpx.Request, connection: dict[str, Any]) -> httpx.Response:
        asked = json.loads(request.content)
        self.chats.append({"path": request.url.path, "body": asked, "request_sha256": sha256(request.content),
                           "raw": request.content, "headers": dict(request.headers)})
        assert request.headers["authorization"] == f"Bearer {ROW_KEY}" and request.headers["x-no-aliasing"] == "true"
        failure = self.answers.pop(0) if self.answers else None
        if isinstance(failure, Exception):
            raise failure
        wanted = request.headers.get("x-model-pub-key")
        if failure is None and wanted is not None and wanted not in {machine.key.public.hex() for machine in self.machines}:
            failure = 421
        number = len(self.chats)
        headers = {near.ANSWER_HEADER: f"inference-{number}", **self.answer_headers}
        if failure is not None:
            return httpx.Response(failure, json={"error": {"message": "refused"}}, headers=headers, extensions=connection)
        answer_id = f"chatcmpl-{number}"
        common = {"id": answer_id, "created": 1, "model": asked["model"]}
        chat = request.url.path.endswith("/chat/completions")
        if asked.get("stream"):
            events = [b": keep-alive\n\n"] + [b"data: " + json.dumps({
                **common, "object": "chat.completion.chunk" if chat else "text_completion",
                "choices": [{"index": 0, "finish_reason": finish, **part}]}).encode() + b"\n\n" for part, finish in (
                    ({"delta": {"role": "assistant", "content": ANSWER}} if chat else {"text": ANSWER}, None),
                    ({"delta": {}} if chat else {"text": ""}, "stop"))] + [b"data: [DONE]\n\n"]
            kind, body = "text/event-stream", b"".join(events)
        else:
            said = {"message": {"role": "assistant", "content": ANSWER}} if chat else {"text": ANSWER}
            events = [json.dumps({**common, "object": "chat.completion" if chat else "text_completion", "choices": [
                {"index": 0, "finish_reason": "stop", **said}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}).encode()]
            kind, body = "application/json", events[0]
        self._sign(answer_id, asked["model"], sha256(request.content), sha256(body))
        self.chats[-1]["response_sha256"] = sha256(body)
        headers["content-type"] = kind
        if self.compress and "gzip" in request.headers.get("accept-encoding", "") and not asked.get("stream"):
            headers["content-encoding"], events = "gzip", [gzip.compress(body)]
        return httpx.Response(200, headers=headers, stream=_Body(events, self.cut), extensions=connection)

    def _sign(self, answer_id: str, model: str, request_sha256: str, answer_sha256: str) -> None:
        by_model = self.signer == "model"
        key = self.machines[0].key if by_model else self.gateway.key
        text = (self.receipt_text(model, request_sha256, answer_sha256) if self.receipt_text else
                f"{model}:{request_sha256}:{answer_sha256}" if by_model else f"{request_sha256}:{answer_sha256}")
        receipt = {"text": text, "signature": key.sign(text), "signing_address": key.address, "signing_algo": "ecdsa",
                   "signature_kind": "provider_tee" if by_model else "gateway"}
        self.change_receipt(receipt)
        self.receipts[answer_id] = receipt

    def _receipt(self, request: httpx.Request, answer_id: str, connection: dict[str, Any]) -> httpx.Response:
        self.calls["receipt"] += 1
        assert request.headers["authorization"] == f"Bearer {ROW_KEY}" and request.url.params["signing_algo"] == "ecdsa"
        if self.receipt_answers:
            answer = self.receipt_answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, dict):
                return httpx.Response(200, json=answer, extensions=connection)
            return httpx.Response(answer, json={"error": {"message": "refused"}}, extensions=connection)
        if self.receipt_misses > 0 or answer_id not in self.receipts:
            self.receipt_misses -= 1
            return httpx.Response(404, json={"error": {"message": "not found"}}, extensions=connection)
        return httpx.Response(200, json=self.receipts[answer_id], extensions=connection)


class _Body(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], cut: int | None = None) -> None:
        self.chunks = chunks
        self.cut = cut

    async def __aiter__(self):
        for number, chunk in enumerate(self.chunks):
            if number == self.cut:
                raise httpx.ReadError("cut")
            yield chunk


class _Library:
    """In place of Sigstore's verifier: it accepts the lists the stand-in published, for the signer of the real one."""

    def __init__(self, fake: FakeNear) -> None:
        self.fake = fake

    def verify_artifact(self, body: bytes, bundle: Any, policy: Any) -> None:
        from sigstore.errors import VerificationError
        if sha256(body) not in self.fake.signed_lists:
            raise VerificationError("not signed")


def as_the_handshake(fake: FakeNear, transport: Any) -> None:
    """What ``near.checked_tls`` does in a real handshake, for a stand-in without one. A plain context accepts any key."""
    context = transport._pool._ssl_context
    if context is not None and context.sslobject_class is near._CheckedTls and fake.spki not in near._ACCEPTED.get():
        raise httpx.ConnectError("handshake") from near.UnknownTlsKey("the TLS key is not one a check covers")


def install(monkeypatch: Any, mode: str = near.ENFORCE) -> FakeNear:
    """The stand-in behind every httpx transport, with no check made yet."""
    fake = FakeNear()

    async def network(transport: Any, request: httpx.Request) -> httpx.Response:
        as_the_handshake(fake, transport)
        response = await fake(request)
        response.request = request
        return response
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(release, "_verifier", lambda: _Library(fake))
    monkeypatch.setattr(near, "MODE", mode)
    monkeypatch.setattr(near, "KNOWN", KNOWN)
    monkeypatch.setattr(near, "CHECKS", near.Checks(verify=fake.verify))
    near._counts.clear()
    return fake
