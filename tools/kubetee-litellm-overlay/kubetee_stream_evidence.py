# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The evidence of a provider's TEE at the end of a streamed chat completion.

Phala, RedPill and NEAR AI sign a receipt for an answer once its last byte is out, so a stream's headers cannot carry it.
Only with ``KUBETEE_PROVIDER_EVIDENCE=on``, and only for a client that sends ``X-KubeTEE-Stream-Evidence: 1``
together with ``X-KubeTEE-Proof``: the gateway then sends one more chunk right before ``data: [DONE]``. It has the
form of the usage chunk (``choices: []``), which clients of the OpenAI API pass on, and one field of its own,
``kubetee_evidence``:

- ``spec``: ``kubetee.stream-proof.v1``;
- ``attested``: the label, as in ``X-KubeTEE-Backend-Attested``;
- ``evidence``: the envelope (``kubetee.provider-evidence.v1``), base64url without padding, or null;
- ``statement``, ``signature``, ``signature_alg``: the signed statement, by the key of the TLS certificate, as in
  the proof of the headers (``kubetee.proof.v1``, which does not change).

The statement is canonical JSON (RFC 8785):

- ``request_digest`` and ``nonce``: those of the proof in the headers of this answer; ``keyset_digest`` too;
- ``stream_sha256``: SHA-256 of the response body before this chunk: every byte, comments and blank lines included,
  from the first one to the one before the ``d`` of this chunk's ``data:``. Of the body as the client reads it
  after TLS, chunked framing and content coding and, for an encrypted request, after its decryption;
- ``received_sha256``: SHA-256 of the bytes this gateway received from the provider for this answer (null unless
  read whole). They are not the bytes the client gets: LiteLLM writes its own events. ``response_hash`` says how
  they compare with the hash in the provider's receipt: ``match``, ``differs`` or ``not_compared``;
- ``receipt_sha256``: SHA-256 of that receipt in canonical JSON, with its signature; null unless it verified;
- ``evidence_sha256``: SHA-256 of the envelope; ``provider``, ``outcome`` and ``attested``: what it amounts to;
- ``issued_at``.

The text is never held back; only ``[DONE]`` waits for the receipt, ``WAIT_SECONDS`` at most. The chunk then comes
all the same and says that the check did not finish. A stream that failed (an error event), or that ends without
``[DONE]``, gets no chunk. The response header ``X-KubeTEE-Stream-Evidence`` names the spec where the chunk will
come, else ``not available (<why>)``: other routes have no place for it.

The layer is the innermost one: inside client encryption (kubetee_client_e2ee), so that an encrypted request gets
the chunk in its encrypted stream, before the closing record.
"""
from __future__ import annotations

import asyncio
import contextvars
import datetime
import hashlib
import importlib
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final

import kubetee_provider_evidence

VERSION: Final = "kubetee.stream-proof.v1"
PURPOSE: Final = "kubetee.stream-proof"
HEADER: Final = "X-KubeTEE-Stream-Evidence"  # of the request, and of its answer
FIELD: Final = "kubetee_evidence"
STREAM_INPUT: Final = "sha256(response body before the event that carries this statement)"
RECEIPT_INPUT: Final = "sha256(utf8(jcs(receipt)))"
WAIT_SECONDS: float = 5.0
CHAT_SUFFIX: Final = "/chat/completions"

AMBIGUOUS: Final = "answer_not_established"
FAILED: Final = "evidence_check_failed"

_HEADER: Final = HEADER.lower().encode()
_DONE: Final = re.compile(rb"^data:[ ]?\[DONE\][ \r]*$", re.MULTILINE)
_ERROR: Final = re.compile(rb'^data:(.*"error".*)$', re.MULTILINE)
_DATA: Final = re.compile(rb"^data:[ ]*(\{.*)$", re.MULTILINE)
_log: Final = logging.getLogger("kubetee.provider_evidence")

Send = Callable[[dict[str, Any]], Awaitable[None]]


class _Question:
    """One request that asks. The response header hook says which answer it gets (``follow``)."""

    def __init__(self) -> None:
        self.why = ""  # there is no chunk, until an answer is followed
        self.provider = ""
        self.stream: Any = None
        self.proof: Mapping[str, str] = {}
        self.key: Any = None
        self.answers = 0


_question: Final[contextvars.ContextVar[_Question | None]] = contextvars.ContextVar("kubetee_stream_question", default=None)


def follow(provider: str, call_id: object, answer: Mapping[str, str], proof: Mapping[str, str], key: Any) -> None:
    """The answer of the current request, when its client asked for the chunk.

    ``answer``: the provider's response headers. ``proof``: the proof headers this answer gets; ``key``: the key
    that signed them. A long stream ends with the key it began with: the one of the client's TLS connection.
    """
    asked: Final = _question.get()
    if asked is None:
        return
    asked.answers += 1
    module: Final = kubetee_provider_evidence.SOURCES.get(provider)
    holder: Final = None if module is None else importlib.import_module(module)
    source: Final = getattr(holder, "follow_stream", None)
    if source is None or not holder.follows(provider):
        asked.why = f"provider: {provider}; no evidence of it comes at the end of a stream"
        return
    if "X-KubeTEE-Proof-Signature" not in proof:
        asked.why = f"provider: {provider}; no signed proof"
        return
    asked.stream = source(call_id, answer) if isinstance(call_id, str) and call_id else None
    asked.why = f"provider: {provider}; no receipt is known for this answer"
    asked.provider, asked.proof, asked.key = provider, proof, key


def _statement(asked: _Question, stream_sha256: str, found: Any) -> tuple[dict[str, Any], bytes | None]:
    """What is signed, and the envelope it names."""
    import kubetee_redpill_receipts as receipts
    evidence: Final = found.evidence
    document: Final = None if evidence is None else kubetee_provider_evidence.envelope(evidence)
    nonce: Final = asked.proof["X-KubeTEE-Proof-Anchor-Value"]
    return {
        "purpose": PURPOSE, "version": VERSION, "provider": asked.provider,
        "request_digest": asked.proof["X-KubeTEE-Proof-Response-Digest"],
        "request_input": asked.proof["X-KubeTEE-Proof-Response-Input"],
        "nonce": nonce if asked.proof["X-KubeTEE-Proof-Anchor-Kind"] == "nonce" else None,
        "keyset_digest": asked.proof["X-KubeTEE-Proof-Keyset-Digest"],
        "stream_sha256": stream_sha256, "stream_input": STREAM_INPUT,
        "received_sha256": found.received_sha256, "response_hash": found.response_hash,
        "receipt_sha256": None if found.receipt is None else hashlib.sha256(receipts.jcs(found.receipt)).hexdigest(),
        "receipt_input": RECEIPT_INPUT,
        "evidence_sha256": None if document is None else hashlib.sha256(document).hexdigest(),
        "outcome": found.outcome,
        "attested": f"not available (provider: {asked.provider}; {found.outcome})" if evidence is None else
                    kubetee_provider_evidence.attested(evidence),
        "issued_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, document


async def _found(asked: _Question) -> Any:
    import kubetee_aci_evidence as aci
    if asked.answers != 1:
        return aci.StreamFinding(None, AMBIGUOUS)
    try:
        return await asked.stream.finish(time.monotonic() + WAIT_SECONDS)
    except Exception as error:  # noqa: BLE001 -- the stream ends as it does without evidence, and the chunk says so
        _log.error("stream evidence: the check failed for a response of %s: %s", asked.provider, type(error).__name__)
        return aci.StreamFinding(None, FAILED)


async def _gone(receive: Callable[[], Awaitable[Mapping[str, Any]]]) -> None:
    """Returns when the client has hung up."""
    try:
        while (await receive()).get("type") != "http.disconnect":
            await asyncio.sleep(0)
    except Exception:  # noqa: BLE001 -- not known: the wait has its own bound
        await asyncio.Event().wait()


async def _unless_gone(work: Awaitable[Any], receive: Callable[[], Awaitable[Mapping[str, Any]]]) -> Any:
    """The result of ``work``; None, with ``work`` cancelled, once the client has hung up. A server can say so
    without cancelling the request (ASGI 2.4)."""
    working, leaving = asyncio.ensure_future(work), asyncio.ensure_future(_gone(receive))
    try:
        await asyncio.wait({working, leaving}, return_when=asyncio.FIRST_COMPLETED)
        return working.result() if working.done() else None
    finally:
        working.cancel()
        leaving.cancel()


async def _chunk(asked: _Question, stream_sha256: str, first: Mapping[str, Any],
                 receive: Callable[[], Awaitable[Mapping[str, Any]]]) -> bytes:
    """The event before ``[DONE]``; b"" when it cannot be signed. ``first``: the first chunk of this answer."""
    import kubetee_proof
    found: Final = await _unless_gone(_found(asked), receive)
    if found is None:
        return b""
    try:
        said, document = _statement(asked, stream_sha256, found)
        statement: Final = kubetee_proof.jcs_json(said)
        algorithm, signature = kubetee_proof.sign_statement(statement, asked.key)
    except Exception as error:  # noqa: BLE001 -- nothing unsigned is sent
        _log.error("stream evidence: no chunk for a response of %s: %s", asked.provider, type(error).__name__)
        return b""
    return b"data: " + json.dumps({
        "id": first.get("id") or "", "object": "chat.completion.chunk", "created": first.get("created") or 0,
        "model": first.get("model") or "", "choices": [], FIELD: {
            "spec": VERSION, "attested": said["attested"],
            "evidence": None if document is None else kubetee_provider_evidence.encoded(document),
            "statement": statement, "signature": signature, "signature_alg": algorithm},
    }, separators=(",", ":")).encode() + b"\n\n"


def _document(line: bytes) -> Mapping[str, Any]:
    try:
        document: Final = json.loads(line)
    except (ValueError, RecursionError):
        return {}
    return document if isinstance(document, dict) else {}


class _Answer:
    """The ``send`` of a request that asks: passes the answer on, hashes a followed stream, and adds the chunk."""

    def __init__(self, receive: Any, send: Send, asked: _Question, *, chat: bool, proof: bool) -> None:
        self._receive: Final = receive
        self._send: Final = send
        self._asked: Final = asked
        self._chat: Final = chat
        self._proof: Final = proof
        self._following = False
        self._hash: Final = hashlib.sha256()
        self._pending = b""  # the start of a line whose end has not come
        self._first: Mapping[str, Any] = {}

    async def __call__(self, message: dict[str, Any]) -> None:
        kind: Final = message.get("type")
        if kind == "http.response.start":
            message = self._start(message)
        elif kind == "http.response.body" and self._following:
            await self._body(message.get("body", b"") or b"", more=bool(message.get("more_body", False)))
            return
        await self._send(message)

    def _start(self, message: dict[str, Any]) -> dict[str, Any]:
        headers: Final = [(bytes(name), bytes(value)) for name, value in message.get("headers") or []
                          if bytes(name).lower() != _HEADER]
        named: Final = {name.lower(): value.lower() for name, value in headers}
        if named.get(b"content-type", b"").split(b";")[0].strip() != b"text/event-stream" or message["status"] != 200:
            return {**message, "headers": headers}
        self._following = self._chat and self._asked.stream is not None and b"content-encoding" not in named
        why: Final = ("only on chat completion streams" if not self._chat else
                      "send X-KubeTEE-Proof with this header" if not self._proof else
                      self._asked.why or "no evidence of a provider for this answer")
        said: Final = VERSION if self._following else f"not available ({why})"
        if self._following:  # the body gets longer
            headers[:] = [(name, value) for name, value in headers if name.lower() != b"content-length"]
        return {**message, "headers": [*headers, (HEADER.encode(), said.encode("latin-1", "replace"))]}

    async def _pass(self, body: bytes, *, more: bool = True) -> None:
        if body or not more:
            await self._send({"type": "http.response.body", "body": body, "more_body": more})

    async def _body(self, body: bytes, *, more: bool) -> None:
        data: Final = self._pending + body
        cut: Final = data.rfind(b"\n") + 1 if more else len(data)
        lines, self._pending = data[:cut], data[cut:]
        end: Final = _DONE.search(lines)
        text: Final = lines if end is None else lines[:end.start()]
        self._hash.update(text)
        if any(_document(found[1]).get("error") is not None for found in _ERROR.finditer(text)):
            self._following = False  # it failed: what follows goes out as it is
            await self._pass(lines + self._pending, more=more)
            return
        if not self._first and (found := _DATA.search(text)) is not None:
            self._first = _document(found[1])
        if end is None:
            await self._pass(text, more=more)
            return
        self._following = False
        await self._pass(text)
        await self._pass(await _chunk(self._asked, self._hash.hexdigest(), self._first, self._receive))
        await self._pass(lines[end.start():] + self._pending, more=more)


class StreamEvidence:
    """Adds the evidence chunk to the streams of the requests that ask for it; passes every other one untouched."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Send) -> None:
        sent: Final = {bytes(name).lower() for name, value in scope.get("headers") or [] if bytes(value).strip()}
        asked: Final = _Question() if scope.get("type") == "http" and _HEADER in sent else None
        # Set for every request: a server can start a connection's next one in the context of the one before.
        token: Final = _question.set(asked)
        try:
            await self.app(scope, receive, send if asked is None else _Answer(
                receive, send, asked, chat=str(scope.get("path", "")).rstrip("/").endswith(CHAT_SUFFIX),
                proof=b"x-kubetee-proof" in sent))
        finally:
            _question.reset(token)


# --- installation ---------------------------------------------------------------------------------------------

PROXY_MODULE: Final = "litellm.proxy.proxy_server"


def install(app: Any) -> bool:
    """Put the layer innermost on ``app`` when provider evidence is on; True when it is there."""
    if kubetee_provider_evidence.MODE == kubetee_provider_evidence.OFF:
        return False
    if any(middleware.cls is StreamEvidence for middleware in app.user_middleware):
        return True
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the stream evidence layer after the application has started")
    from starlette.middleware import Middleware
    app.user_middleware.append(Middleware(StreamEvidence))
    return True


def install_on_import() -> None:
    """Install once the proxy is imported, after the hooks registered before this one (client encryption's)."""
    from kubetee_import_hooks import after_import_and_hooks
    after_import_and_hooks(PROXY_MODULE, lambda module: install(module.app))


def assert_installed(app: Any) -> str:
    """Fail unless the application matches the setting; returns one line for the start log."""
    classes: Final = [middleware.cls for middleware in app.user_middleware]
    if kubetee_provider_evidence.MODE == kubetee_provider_evidence.OFF:
        if StreamEvidence in classes:
            raise RuntimeError(f"the stream evidence layer is installed although {kubetee_provider_evidence.MODE_ENV} is not on")
        return "stream evidence off"
    if classes.count(StreamEvidence) != 1 or classes[-1] is not StreamEvidence:
        raise RuntimeError("the stream evidence layer must be the innermost one of this application")
    return "stream evidence on"
