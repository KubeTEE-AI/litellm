# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence of Phala's, RedPill's and NEAR AI's TEE for the client that asks for it (``kubetee_provider_evidence``).

Phala and RedPill answer through the same attested service, a TDX guest that speaks ACI (``aci/1``) and signs a
receipt for every answer. This module keeps, for each client call, the exchanges the gateway had with it, has
their receipts checked by ``kubetee_redpill_receipts`` when a client asked, and states the result in an envelope
of kind ``aci-receipt/1``. Only with ``KUBETEE_PROVIDER_EVIDENCE=on``; off, nothing here runs.

NEAR AI is another service, with checks and an envelope of its own (``kubetee_near_evidence``, ``near-receipt/1``).
Its exchanges are kept here too, apart from those of the other two: the envelope of one kind says nothing of an
attempt at the other. With ``KUBETEE_NEAR_EVIDENCE=record`` its receipts are read when a client asks, counted, and not
stated.

Facts of the envelope: ``exchanges``, every request of the call that was, or may have been, sent to one of the
two hosts, in order. Each has:

- ``host``, ``endpoint``, ``sent_at``, ``status`` (null: no answer came) and ``answered``: whether this is the
  exchange the client's answer is made from;
- ``request_sha256`` and ``response_sha256`` (null unless read whole): of the bytes between this gateway and the
  provider. They are not the client's bytes: LiteLLM writes its own request and answer. That these belong to the
  client's request is the gateway's word, signed with the envelope's digest;
- ``tls_spki_sha256``: the key of the TLS connection; ``keyset_digest``: the attested keyset that lists it;
- ``receipt``: the provider's signed receipt, with its signature, and ``receipt_id``; ``session_id``: the public
  record of the upstream it names, ``GET https://<host>/v1/aci/sessions/<session_id>``. Null unless the receipt's
  signature, hashes and connection verified;
- ``upstream``: who ran the model behind the provider's gateway, which verifier the provider used for it, its
  claims (``status:source``) and their ``scope``. This is the provider's statement, read from that record: only the
  record's hash is checked. Some upstreams prove a router in front of the model and not the model's machine
  (``scope`` says so), and some prove nothing by hardware: a strict client refuses by these fields;
- ``model_files``: which model files the machine that answered checked before its server started, read by this gateway
  from that record (``kubetee_model_files``). The files come from the machine's evidence. Which host and which model of
  the machine this is about is what the record says, signed by the provider's attested gateway through the receipt. Null
  without a record. It decides nothing below, and no answer waits for it: the first answer of a session says that the
  check has not finished. The one field that can be missing: a header without room for all of it leaves out this field of
  the attempts before the answer, then that of the answer, then the whole envelope. The last chunk of a stream has it all;
- ``outcome`` and ``verified``.

``verified`` needs the outcome of a pass of ``kubetee_redpill_receipts`` (quote, evidence, signed release and
receipt), a session record that matches its id, and an upstream whose ``tee_attested`` is ``asserted:hardware_proven``.
An exchange that ended in an error status has no receipt: it needs a connection to the attested gateway. The label
says ``provider-evidence`` only where every exchange is verified. An attempt at a provider of another kind is not
listed here. An attempt at one of the two hosts that this module did not see being sent (a route LiteLLM sends with a
client of its own, RedPill with its receipts off, one that still runs) leaves the call without evidence: the list
would not be whole.

The answer waits for these checks, at most ``WAIT_SECONDS``; then the label says that they did not finish, and
they go on. The headers of a stream carry no evidence: its receipt exists only after its last byte, and they go out
before. ``follow_stream`` keeps what the last chunk of a stream says instead (``kubetee_stream_evidence``).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import logging
import time
import weakref
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import kubetee_model_files
import kubetee_near_evidence as near
import kubetee_provider_evidence
import kubetee_redpill_receipts as receipts

KIND: Final = "aci-receipt/1"
PROVIDERS: Final[Mapping[str, str]] = {receipts.HOST: "redpill", receipts.PHALA_HOST: "phala"}  # as in X-KubeTEE-Provider
NEAR: Final = "near"
WAIT_SECONDS: float = 10.0
MAX_CALL_DEPTH: Final = 8  # calls inside calls whose exchanges are still counted for the outer ones
HARDWARE: Final = "asserted:hardware_proven"
TEXT_PATH: Final = "/v1/completions"

NO_ANSWER: Final = "no_answer"  # sent, or partly, and nothing came back that shows to which key
NOT_FINISHED: Final = "check_not_finished"
UPSTREAM_NOT_ATTESTED: Final = "upstream_not_hardware_attested"
# Why a stream has no envelope.
CONTINUED: Final = "answered_more_than_once"
NOT_WHOLE: Final = "attempt_not_captured"
NOT_READ: Final = "answer_not_read_whole"
# What the receipt's hash of the answer says of the bytes this gateway received.
MATCH: Final = "match"
DIFFERS: Final = "differs"
NOT_COMPARED: Final = "not_compared"

_log: Final = logging.getLogger("kubetee.provider_evidence")


# --- the exchanges of one call --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Exchange:
    capture: receipts.Capture
    api_key: str = field(repr=False)  # the row's: its receipt is readable with it only
    own: bool = True  # sent by this call, not by a call made inside it

    @property
    def near(self) -> bool:
        return isinstance(self.capture, near.Exchange)


@dataclass
class _Attempt:
    """One provider call at one of the hosts whose exchanges are kept. ``seen``: the transport had its request."""
    seen: bool = False
    near: bool = False


@dataclass
class _Call:
    exchanges: list[Exchange] = field(default_factory=list)
    attempts: list[_Attempt] = field(default_factory=list)
    complete: bool = True
    made: int = 0  # provider calls of any host

    def whole(self, *, near: bool = False) -> bool:
        """Whether ``exchanges`` has every request that this call sent to NEAR AI, or to one of the two ACI hosts."""
        return self.complete and all(attempt.seen for attempt in self.attempts if attempt.near == near)

    def of(self, *, near: bool) -> tuple[Exchange, ...]:
        return tuple(item for item in self.exchanges if item.near == near)


# As kubetee_chutes_e2ee keeps its own: by the call id the gateway generates (no client can choose it), for as long
# as LiteLLM's logging object, which it makes for the request and passes to every provider call of it.
_calls: Final[weakref.WeakValueDictionary[str, _Call]] = weakref.WeakValueDictionary()
_held: Final[weakref.WeakKeyDictionary[Any, _Call]] = weakref.WeakKeyDictionary()
# The calls being made, outermost first, with the task that made each: an exchange counts for all of them. A server
# can start a connection's next request in the context of the one before, so a call whose task ended is not one.
_Link = tuple[str, "weakref.ref[asyncio.Task[Any]] | None", _Call, "_Attempt | None"]
_chain: Final[contextvars.ContextVar[tuple[_Link, ...]]] = contextvars.ContextVar("kubetee_aci_calls", default=())


def _records() -> bool:
    return kubetee_provider_evidence.MODE != kubetee_provider_evidence.OFF


def _this_task() -> weakref.ref[asyncio.Task[Any]] | None:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # no running loop
        return None
    return None if task is None else weakref.ref(task)


def _runs(link: _Link) -> bool:
    task: Final = None if link[1] is None else link[1]()
    return link[1] is None or (task is not None and not task.done())


_SENT_AS_THEY_ARE: Final = frozenset({"acompletion", "atext_completion", "aembedding"})


def _attempt(kwargs: Mapping[str, Any], call_type: object) -> _Attempt | None:
    """The attempt to be seen by the transport, or None: another provider, or a route LiteLLM turns into a chat
    completion, which comes here as a call of its own."""
    host: Final = _host(kwargs.get("api_base"))
    if host not in PROVIDERS and (host != near.HOST or near.MODE == near.OFF):
        return None
    turned: Final = kwargs.get("use_chat_completions_api") is True and getattr(
        call_type, "value", call_type) not in _SENT_AS_THEY_ARE
    return None if turned else _Attempt(near=host == near.HOST)


def note_call(kwargs: Mapping[str, Any] | None, call_type: object = None) -> None:
    """A provider call is about to be made: which client call it belongs to."""
    if not _records():
        return
    fields: Final = kwargs if isinstance(kwargs, Mapping) else {}
    call_id: Final = fields.get("litellm_call_id")
    request: Final = fields.get("litellm_logging_obj")
    if not isinstance(call_id, str) or not call_id or request is None:
        _chain.set(())  # what it sends is of no call we can name
        return
    call: Final = _calls.get(call_id) or _Call()
    _calls[call_id] = _held[request] = call
    call.made += 1
    around: Final = [link for link in _chain.get() if link[0] != call_id and _runs(link)]
    for link in around[:-(MAX_CALL_DEPTH - 1)]:
        link[2].complete = False
    attempt: Final = _attempt(fields, call_type)
    if attempt is not None:  # as its exchange will, it counts for the calls around this one as well
        for counted in (call, *(link[2] for link in around)):
            counted.attempts.append(attempt)
    _chain.set((*around[-(MAX_CALL_DEPTH - 1):], (call_id, _this_task(), call, attempt)))


def note_exchange(capture: receipts.Capture, api_key: str) -> None:
    """The transport sent a request of the current call to one of the hosts above, or tried to."""
    chain: Final = _chain.get() if _records() else ()
    if chain and chain[-1][3] is not None:
        chain[-1][3].seen = True
    if capture.sent:
        for link in chain:
            link[2].exchanges.append(Exchange(capture, api_key, own=link is chain[-1]))


@contextlib.contextmanager
def apart() -> Iterator[None]:
    """A model call made in here is of no call around it (``kubetee_provider_evidence.apart``)."""
    token: Final = _chain.set(())
    try:
        yield
    finally:
        _chain.reset(token)


def hold_stream(call_id: str) -> bool:  # noqa: ARG001 -- the interface of every source
    """No headers for a stream: what they would have to say is not known when they go out."""
    return False


# --- what is stated -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    """The result for one exchange. ``label``: for the header, when this one decides it."""
    verified: bool
    outcome: str
    label: str
    reason: str
    upstream: Mapping[str, Any] | None = None


def upstream_attested(upstream: Mapping[str, Any] | None) -> bool:
    """Whether the provider states that a hardware quote proves the TEE of what is behind its gateway."""
    return upstream is not None and upstream["claims"].get("tee_attested") == HARDWARE


def _upstream_text(upstream: Mapping[str, Any]) -> str:
    return f"{upstream['verifier_id'] or 'unknown verifier'}, scope {upstream['scope'] or 'not stated'}"


_waiting: Final[set[asyncio.Future[Any]]] = set()


async def _within(until: float, work: Awaitable[Any]) -> Any:
    """The result of ``work``, or None when it does not come by ``until``; it goes on for the next one who asks.
    With a client that hangs up it ends."""
    task: Final = asyncio.ensure_future(work)
    _waiting.add(task)
    task.add_done_callback(_waiting.discard)
    try:
        await asyncio.wait({task}, timeout=max(until - time.monotonic(), 0))
    except asyncio.CancelledError:
        task.cancel()
        raise
    return task.result() if task.done() else None


async def _check(exchange: Exchange, until: float) -> Finding:
    capture: Final = exchange.capture

    def failed(outcome: str, reason: str) -> Finding:
        return Finding(False, outcome, f"receipt check: {outcome}", reason)
    late: Final = failed(NOT_FINISHED, "the checks took longer than the answer may wait")
    if capture.status is None:
        return failed(NO_ANSWER, "the request may have been sent and nothing came back")
    found = await receipts.result(capture, exchange.api_key, until - time.monotonic())
    error_status: Final = found is not None and found[0] == receipts.NOT_APPLICABLE
    if error_status:
        found = await _within(until, receipts.check_connection(capture))
    if found is None:
        return late
    outcome, reason = found
    if outcome not in receipts.PASSES:
        return failed(outcome, reason)
    if error_status:
        return Finding(True, receipts.NOT_APPLICABLE, "", f"status {capture.status}")
    session: Final = await _within(until, receipts.sessions(capture.host).read(str(capture.session_id)))
    if session is None:
        return late
    if session.outcome != receipts.SESSION_MATCHES or session.upstream is None:
        return Finding(False, session.outcome, f"session record: {session.outcome}", session.reason)
    said: Final = _upstream_text(session.upstream)
    if not upstream_attested(session.upstream):
        return Finding(False, UPSTREAM_NOT_ATTESTED,
                       f"model upstream not attested by hardware, as stated by the provider: {said}", said, session.upstream)
    return Finding(True, outcome, said, reason, session.upstream)


def _model_files(exchange: Exchange, finding: Finding) -> dict[str, Any] | None:
    """What is known now of the files behind this exchange; None unless its session record is the one it names."""
    capture: Final = exchange.capture
    if finding.upstream is None or capture.session_id is None:
        return None
    return kubetee_model_files.for_receipt(
        kubetee_model_files.records(capture.host).read(capture.session_id), capture.receipt)


def _facts(exchange: Exchange, finding: Finding, *, answered: bool) -> dict[str, Any]:
    capture: Final = exchange.capture
    verified: Final = capture.receipt is not None  # its signature, hashes and connection
    return {"host": capture.host, "endpoint": capture.endpoint, "sent_at": int(capture.sent_at), "status": capture.status,
            "answered": answered, "request_sha256": capture.request_sha256,
            "response_sha256": capture.response_sha256 if capture.completed else None,
            "tls_spki_sha256": capture.connection_spki_sha256, "keyset_digest": capture.keyset_digest,
            "receipt_id": capture.receipt_id if verified else None, "receipt": capture.receipt,
            "session_id": capture.session_id, "upstream": finding.upstream,
            "outcome": finding.outcome, "verified": finding.verified}


def _served(call: _Call, answer: Mapping[str, str]) -> Exchange | None:
    """The exchange the served answer is made from: the one with its receipt id or, of NEAR AI, its answer id. LiteLLM
    keeps no upstream header of a text completion: then the only one that was answered, if this call sent it as one."""
    answers: Final = [item for item in call.of(near=False) if item.capture.status == 200]
    if answer:
        receipt_id: Final = answer.get("x-receipt-id")
        named: Final = [item for item in answers if receipt_id and item.capture.receipt_id == receipt_id]
        answer_id: Final = answer.get(near.ANSWER_HEADER)
        named.extend(item for item in call.of(near=True)
                     if answer_id and item.capture.status == 200 and item.capture.receipt_id == answer_id)
        return named[0] if len(named) == 1 else None
    only: Final = answers[0] if len(answers) == 1 else None
    return only if only is not None and only.own and only.capture.endpoint == TEXT_PATH else None


async def provider_evidence(call_id: str, answer: Mapping[str, str]) -> kubetee_provider_evidence.ProviderEvidence | None:
    """What was verified about this call; None where no exchange is known to be the one that is served.

    ``answer``: the upstream headers of the answer that is served.
    """
    call: Final = _calls.get(call_id) if _records() else None
    served: Final = None if call is None else _served(call, answer)
    if call is None or served is None or not call.whole(near=served.near):
        return None
    if served.near and near.MODE == near.RECORD:  # counted and logged; the client is told what it is told with off
        receipts._in_background(functools.partial(near.beside, served.capture, served.api_key, WAIT_SECONDS))
        return None
    if not served.capture.completed:
        return None
    return await _stated(call, served, time.monotonic() + WAIT_SECONDS)


async def _stated(call: _Call, served: Exchange, until: float) -> kubetee_provider_evidence.ProviderEvidence | None:
    exchanges: Final = call.of(near=served.near)
    check: Final = _check_near if served.near else _check
    findings: Final = await asyncio.gather(*(check(item, until) for item in exchanges))
    if len(call.of(near=served.near)) != len(exchanges) or not call.whole(near=served.near):
        return None  # the call went on meanwhile: this list would not be whole
    if served.near:
        return _near_evidence(exchanges, findings, served)
    provider: Final = PROVIDERS[served.capture.host]
    files: Final = [_model_files(item, finding) for item, finding in zip(exchanges, findings)]
    failure: Final = next((item for item in findings if not item.verified), None)
    decides: Final = failure or findings[exchanges.index(served)]
    _record(provider, decides.outcome, decides.reason, passed=failure is None)
    if failure is None:
        upstreams: Final = dict.fromkeys(item.label for item in findings if item.upstream is not None)
        label = ("gateway quote, signed release and receipt verified by this gateway; model upstream as stated by the "
                 f"provider: {' and '.join(upstreams)}")
    else:
        label = failure.label
    facts: Final = [_facts(item, finding, answered=item is served) for item, finding in zip(exchanges, findings)]
    answer: Final = exchanges.index(served)
    behind: Final = files[answer]
    checked: Final = "; model files checked by its machine at the start" if (
        failure is None and behind is not None and behind["state"] == kubetee_model_files.CHECKED) else ""
    # Where a header has no room, the files go first: those behind the other attempts, then those behind the answer.
    evidence: kubetee_provider_evidence.ProviderEvidence | None = None
    for kept, more in (((), ""), ((answer,), checked), (range(len(facts)), checked)):
        evidence = kubetee_provider_evidence.ProviderEvidence(
            provider=provider, kind=KIND, tee="tdx", verified=failure is None, label=label + more, outcome=decides.outcome,
            facts={"exchanges": [{**each, "model_files": files[number]} if number in kept else each
                                 for number, each in enumerate(facts)]},
            shorter=evidence)
    return evidence


async def _check_near(exchange: Exchange, until: float) -> near.Finding:
    found: Final = await _within(until + 1, near.finding(exchange.capture, exchange.api_key, until))
    return found or near.Finding(False, NOT_FINISHED, f"receipt check: {NOT_FINISHED}", "the check took too long")


def _near_evidence(exchanges: tuple[Exchange, ...], findings: list[near.Finding],
                   served: Exchange) -> kubetee_provider_evidence.ProviderEvidence:
    failure: Final = next((item for item in findings if not item.verified), None)
    decides: Final = failure or findings[exchanges.index(served)]
    _record(NEAR, decides.outcome, decides.reason, passed=failure is None)
    return kubetee_provider_evidence.ProviderEvidence(
        provider=NEAR, kind=near.KIND, tee="tdx", verified=failure is None, label=decides.label, outcome=decides.outcome,
        facts=near.facts([(item.capture, found) for item, found in zip(exchanges, findings)], served.capture))


# --- streams --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StreamFinding:
    """What is known of a streamed answer at its end. ``evidence`` is None where ``outcome`` says why."""
    evidence: kubetee_provider_evidence.ProviderEvidence | None
    outcome: str
    received_sha256: str | None = None  # of the bytes this gateway received; None unless read whole
    response_hash: str = NOT_COMPARED
    receipt: Mapping[str, Any] | None = None


class FollowedStream:
    """One streamed answer, from its headers to its last byte. It holds the call's record for that long."""

    def __init__(self, call: _Call, served: Exchange) -> None:
        self._call: Final = call
        self._served: Final = served
        self._made: Final = call.made

    async def finish(self, until: float) -> StreamFinding:
        """Called at the end of the stream; answers by ``until``, a ``time.monotonic()``."""
        capture: Final = self._served.capture
        # LiteLLM closes a stream at [DONE]; the last bytes of the body are read after that, off the request path.
        try:
            await asyncio.wait_for(capture.ended.wait(), max(until - time.monotonic(), 0))
        except TimeoutError:
            return self._without(NOT_FINISHED, "the provider did not end its answer in time")
        if not capture.completed:
            return self._without(NOT_READ, "the provider's answer was not read to its end")
        # A provider call after the headers, to any host, can have continued the text.
        if self._call.made != self._made or [item for item in self._call.of(near=self._served.near)
                                             if item.capture.status == 200] != [self._served]:
            return self._without(CONTINUED, "more than one answer was made for this request")
        whole: Final = self._call.whole(near=self._served.near)
        evidence: Final = await _stated(self._call, self._served, until) if whole else None
        if evidence is None:
            return self._without(NOT_WHOLE, "a request of this call was not captured")
        if self._served.near:
            found: Final = capture.found
            return StreamFinding(evidence, evidence.outcome, capture.response_sha256, NOT_COMPARED if found is None else
                                 MATCH if found.verified else DIFFERS if found.reason == near.OTHER_ANSWER else NOT_COMPARED,
                                 None if found is None else found.receipt)
        compared: Final = (MATCH if capture.receipt is not None else DIFFERS if capture.checked is not None
                           and capture.checked[0] == "response_hash_mismatch" else NOT_COMPARED)
        return StreamFinding(evidence, evidence.outcome, capture.response_sha256, compared, capture.receipt)

    def _without(self, outcome: str, reason: str) -> StreamFinding:
        capture: Final = self._served.capture
        _record(NEAR if self._served.near else PROVIDERS[capture.host], outcome, reason, passed=False)
        return StreamFinding(None, outcome, capture.response_sha256 if capture.completed else None)


def follows(provider: str) -> bool:
    """Whether a stream of this provider can end with evidence of it."""
    return provider != NEAR or near.MODE == near.ENFORCE


def follow_stream(call_id: str, answer: Mapping[str, str]) -> FollowedStream | None:
    """The streamed answer with these upstream headers; None where no exchange is known to be the one served."""
    call: Final = _calls.get(call_id) if _records() else None
    served: Final = None if call is None else _served(call, answer)
    return None if call is None or served is None or not call.whole(near=served.near) else FollowedStream(call, served)


# --- the outcome, counted and logged --------------------------------------------------------------------------

_counts: Final[Counter[tuple[str, str]]] = Counter()
_prometheus: Final = receipts._check_counter(
    "kubetee_provider_evidence_outcomes", "Answers of NEAR AI, Phala and RedPill whose evidence a client asked for, by outcome.",
    ("provider", "outcome"))


def _record(provider: str, outcome: str, reason: str, *, passed: bool) -> None:
    _counts[(provider, outcome)] += 1
    if _prometheus is not None:
        try:
            _prometheus.labels(provider=provider, outcome=outcome).inc()
        except Exception:  # noqa: BLE001, S110 -- a metrics failure must not reach the request
            pass
    _log.log(logging.INFO if passed else logging.WARNING, "provider evidence: provider=%s outcome=%s reason=%s",
             provider, outcome, reason)


def outcome_counts() -> dict[tuple[str, str], int]:
    return dict(_counts)


# --- text completions -----------------------------------------------------------------------------------------

TEXT_CLIENT_BUILDER: Final = "build_async_openai_client"
MARK: Final = "_kubetee_aci_evidence"


def _host(api_base: object) -> str | None:
    import httpx
    try:
        return httpx.URL(api_base).host if isinstance(api_base, str) else None
    except httpx.InvalidURL:
        return None


def _is_provider(api_base: object) -> bool:
    return _host(api_base) in PROVIDERS


def install_text_client(build_client: Callable[..., Any]) -> bool:
    """LiteLLM's text-completion handler builds its client itself: for the two hosts it gets the one chat completions
    use (``build_client``), whose transport sees the bytes a receipt signs. Nothing is installed while off."""
    if not _records():
        return False
    from litellm.llms.openai.completion import handler as text
    original: Final = getattr(text, TEXT_CLIENT_BUILDER)
    if getattr(original, MARK, False):
        return True

    @functools.wraps(original)  # kubetee_chutes_e2ee reads its signature
    def guarded_builder(**kwargs: Any) -> Any:
        if not _is_provider(kwargs.get("api_base")):
            return original(**kwargs)
        passed: Final = {name: kwargs[name] for name in ("api_key", "api_base", "timeout", "max_retries", "organization",
                                                         "litellm_params") if kwargs.get(name) is not None}
        return build_client(is_async=True, **passed)
    setattr(guarded_builder, MARK, True)
    setattr(text, TEXT_CLIENT_BUILDER, guarded_builder)
    return True


def assert_installed(build_client: Callable[..., Any]) -> None:
    """The clients of a Phala row, for chat and for text completions, match the setting."""
    row: Final = {"api_base": f"https://{receipts.PHALA_HOST}/v1", "api_key": "assert-installed",
                  "litellm_params": {"model_info": {"tags": ["origin=phala", "tee"]}}}
    clients: Final = {"chat": build_client(is_async=True, **row)}
    if _records():
        from litellm.llms.openai.completion import handler as text
        clients["text completion"] = getattr(text, TEXT_CLIENT_BUILDER)(
            timeout=600, max_retries=0, organization=None, static_key_http_client_factory=lambda **_: None, **row)

    async def close() -> None:
        for client in clients.values():
            await client.close()
    try:
        for name, client in clients.items():
            if isinstance(client._client._transport, receipts.ReceiptCapturingTransport) != _records():
                raise RuntimeError(f"kubetee_aci_evidence: the {name} client of a Phala row does not match "
                                   f"{kubetee_provider_evidence.MODE_ENV}={kubetee_provider_evidence.MODE}")
    finally:
        asyncio.run(close())
