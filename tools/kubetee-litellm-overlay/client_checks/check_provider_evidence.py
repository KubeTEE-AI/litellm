# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Check, as a client, the evidence of a provider's TEE that came with a gateway response.

Sends one short request to a gateway with ``KUBETEE_PROVIDER_EVIDENCE=on``, then checks what came back
with public routes only. Not part of the image. It runs in it, with the overlay's own verification code and the
pinned quote library, from the root of this repository:

    docker run --rm -e KUBETEE_API_KEY -v "$PWD/tools/kubetee-litellm-overlay/client_checks:/check:ro" \\
      --entrypoint /app/.venv/bin/python <image of this release> \\
      /check/check_provider_evidence.py --gateway https://<gateway> --model <a TEE model of Chutes, NEAR AI, Phala or RedPill>

``KUBETEE_API_KEY`` is a key of the gateway; no provider account is used. One run asks Chutes for one chute's
evidence, which makes each of its instances produce a quote, or Phala's or RedPill's gateway for one quote, or NEAR AI
for one report of the model's machines: run it by hand, not in a loop.

What it checks of every envelope:

1. the statement of the proof is signed by the key of the gateway's TLS certificate, that key is in the keyset
   ``GET /v1/attestation`` serves for the nonce of this run, and the statement names the same nonce, the digest
   of that keyset and the digest of the answer received or, streamed, without text or on a route other than chat,
   of the request sent;
2. the envelope's bytes hash to the digest the statement signs.

Then, of the kind ``chutes-e2ee/1``:

3. for every instance the envelope lists: the key hashes to the hash stated; Chutes' public evidence, asked now
   with a nonce made here, has a row whose TDX quote verifies up to Intel's root and binds that nonce and that
   key and, from VM image 1.6.0, the chute, its launch config and its container image; the measurement is on
   Chutes' published list and is the one the envelope states (an instance the gateway had not admitted has none).

Or, of the kind ``aci-receipt/1`` (Phala, RedPill):

3. the provider's gateway, asked now with a nonce made here: its TDX quote verifies up to Intel's root and binds that
   nonce and its keyset, its evidence agrees with the quote, and it runs a release its publisher signed;
4. for every exchange the envelope lists: the TLS key the KubeTEE gateway reached is in that keyset; the receipt is
   signed by a key of that keyset, names the endpoint and the two hashes the envelope states, and is not from before
   this client's request; the public session record hashes to the id the receipt names, and says of the upstream
   what the envelope says; the host that answered is of the provider the response names;
5. that record states that hardware proves the TEE of the upstream and, with ``--upstream-scope``, states this scope
   for it (``model_instance``: the machine that runs the model, and not only a router in front of it).

Or, of the kind ``near-receipt/1`` (NEAR AI):

3. NEAR AI's gateway and the machines of the model, asked now with a nonce made here, pass every check the KubeTEE
   gateway makes before it sends (``kubetee_near_evidence``): the quotes up to Intel's root, the signed list of what
   may run, the start file of each machine and its key service (values in that module: NEAR AI's list has neither), and
   the files each machine runs. The report has to come from the gateway it is about;
4. for every exchange the envelope lists: the TLS key the KubeTEE gateway reached is the one of the check it states and
   the one in that gateway's quote, the running files the envelope names are on the signed list, and the receipt is
   signed by the key of those machines or of that gateway, over the two hashes the envelope states. NEAR AI has more
   than one gateway: where the report comes from another one than the answer did, this could not be checked
   (``tls_key_changed``), and a later run can meet the first again.

With ``--stream``, an answer of NEAR AI, Phala or RedPill has its evidence in one more chunk right before ``data: [DONE]``
(``kubetee_stream_evidence``; Chutes' stays in the headers). Of the raw stream, before points 3 to 5:

- the chunk is there, once, and only ``[DONE]`` follows; its statement is signed by the same key, and names the nonce,
  the request and the keyset of the headers' statement;
- the SHA-256 of every byte before the chunk is the one signed: no chunk was changed, added, dropped or moved;
- the envelope and the receipt hash to what the statement says, and the bytes the gateway received from the provider
  have the hash the provider's receipt signs.

A client that stays on an SDK can read that chunk (``chunk.kubetee_evidence``) and check its signature, the envelope
and the receipt. The hash of the stream needs the raw bytes.

An envelope lists the attempts at providers of its own kind of evidence. An attempt at a provider of another kind, before
the one that answered, is not in it.

What it does not check: the SNP report in the ``/v1/attestation`` answer (a client needs that to know that the
signing key is held by the attested gateway: use the attestation verifier); that the gateway did encrypt to the
key it names (the gateway's word, worth what its own attestation is worth); the GPUs' evidence; which model and
weights the instance runs. For a machine of Phala it prints what the envelope says of the model's files;
``check_model_files.py`` checks that.
An instance that has stopped since cannot be checked any more.

For ``aci-receipt/1`` also: that the hashed bytes are this client's request and answer in the form LiteLLM gave them
(the gateway's word: the client has neither those bytes nor the key that reads the receipt); and the upstream's own
evidence. Point 5 is what the provider's attested gateway says that it verified.

For ``near-receipt/1``: the same of the hashed bytes. A receipt signed by NEAR AI's gateway, which every stream has,
says what that gateway sent, not which of the machines wrote it. The machines are the ones of now; it says so where their
signing key is not the one of the answer any more. Images that a file names without a digest. What a machine ran
more than about seven days ago: its log has only a part of that. The number of GPUs is what NEAR AI states. The start
files were read by KubeTEE: read them yourself (the README has the command that gives their values).

Exit status: 0 verified, 1 refused, 2 could not be checked. ``--negative`` also runs changed copies of the same
response, each of which has to be refused.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import dataclasses
import hashlib
import json
import os
import re
import secrets
import ssl
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import serialization

import kubetee_aci_evidence as aci_evidence
import kubetee_binding
import kubetee_chutes_evidence as evidence
import kubetee_near_evidence as near_evidence
import kubetee_proof
import kubetee_redpill_evidence as redpill_evidence
import kubetee_redpill_receipts as receipts
import kubetee_stream_evidence as stream_evidence

SCHEMA: Final = "kubetee.provider-evidence.v1"
CHUTES: Final = "chutes-e2ee/1"
ACI: Final = "aci-receipt/1"
NEAR: Final = "near-receipt/1"
EVIDENCE: Final = "x-kubetee-backend-evidence"
PROOF: Final = "x-kubetee-proof"
STREAM: Final = "x-kubetee-stream-evidence"
DONE: Final = b"data: [DONE]\n\n"
CHAT: Final = "/v1/chat/completions"
TEXT: Final = "/v1/completions"
EMBEDDINGS: Final = "/v1/embeddings"
ANY_VM_VERSION: Final = (0, 0, 0)  # an older VM image is reported as platform-only, not refused
# Outcomes that say nothing against the instance: the check could not be made.
NOT_CHECKED: Final = evidence.NOT_THE_EVIDENCE | {
    "evidence_missing", "evidence_fetch_failed", "evidence_rate_limited", "evidence_unauthorized",
    "evidence_instance_failed", "evidence_instance_excluded"}
ACI_NOT_CHECKED: Final = {"attestation_failed", receipts.QUOTE_UNCHECKED, receipts.EVIDENCE_UNCHECKED,
                          receipts.RELEASE_NOT_COMPARED, receipts.SESSION_UNCHECKED}
# Outcomes with which the gateway says that it could not check a receipt: it has nothing against it.
GATEWAY_NOT_CHECKED: Final = ACI_NOT_CHECKED | {
    aci_evidence.NOT_FINISHED, near_evidence.UNAVAILABLE, "receipt_fetch_failed", "fetch_queue_full", "verifier_backlog", "verifier_shutdown",
    "verifier_error", "keyset_unknown"}
# Why a stream has a chunk without an envelope: the gateway has nothing against the answer, and nothing for it.
STREAM_NOT_CHECKED: Final = {aci_evidence.NOT_FINISHED, aci_evidence.CONTINUED, aci_evidence.NOT_WHOLE,
                             aci_evidence.NOT_READ, stream_evidence.AMBIGUOUS, stream_evidence.FAILED}
CLOCK_SKEW: Final = receipts.SERVED_AT_SKEW  # seconds, between this machine and the gateway


class Refused(Exception):
    """A check failed."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome: Final = outcome


class Unverified(Refused):
    """A check could not be made. Not a pass."""


@dataclass(frozen=True)
class Asked:
    """One response, with what the client has to know to check it."""
    path: str
    request: Mapping[str, Any]
    headers: Mapping[str, str]  # names in lower case
    body: str
    nonce: str  # sent as X-KubeTEE-Proof, and to /v1/attestation
    certificate: bytes  # DER, of the TLS connection the response came over
    bundle: Mapping[str, Any]  # GET /v1/attestation
    asked_at: float | None = None  # when the request was sent
    raw: bytes = b""  # the body as it came


@dataclass(frozen=True)
class Result:
    instance: evidence.Instance
    outcome: str
    vm_version: str
    tcb_status: str


@dataclass(frozen=True)
class AciResult:
    host: str
    status: int
    receipt_id: str | None  # None: an error answer, which has no receipt
    model: str | None
    upstream: Mapping[str, Any] | None  # what the provider states, from the public record


@dataclass(frozen=True)
class NearResult:
    status: int
    receipt_id: str | None  # None: an error answer, which has no receipt
    signed_by: str | None
    checked: near_evidence.Pass  # what NEAR AI's report showed for a nonce of this run
    same_machines: bool  # whether their signing key is still the one of the check in the envelope


@dataclass
class Outside:
    """The public routes of the providers. One answer is kept per chute, host or session, with the nonce made for it."""
    verify_quote: evidence.QuoteVerifier = evidence.shared_quote_verifier
    listed: evidence.PublishedList = field(default_factory=evidence.PublishedList)
    digests: evidence.PublishedDigests = field(default_factory=evidence.PublishedDigests)
    answers: dict[str, evidence.Answer] = field(default_factory=dict)
    gateways: dict[str, receipts.GatewayAttestation] = field(default_factory=dict)
    records: dict[str, receipts.SessionCheck] = field(default_factory=dict)
    near: near_evidence.Checks = field(default_factory=near_evidence.Checks)

    async def answer(self, chute_id: str) -> evidence.Answer:
        if chute_id not in self.answers:
            nonce, now = secrets.token_hex(32), time.time()
            self.answers[chute_id] = evidence.parse_answer(
                await evidence.fetch_chute_evidence(chute_id, nonce), 1, nonce, now)
        return self.answers[chute_id]

    async def gateway(self, host: str) -> receipts.GatewayAttestation:
        """The attestation of the provider's gateway for a nonce of this run, once every check of it passed."""
        if host not in self.gateways:
            try:
                found = await receipts.AttestationCache(host=host).get()
            except receipts.Rejected as error:
                raise Unverified(error.outcome, error.reason) from error
            if found.check.outcome not in receipts.RELEASE_PASSES:
                raise _aci_failure(found.check.outcome, found.check.reason)
            self.gateways[host] = found
        return self.gateways[host]

    async def record(self, host: str, session_id: str) -> receipts.SessionCheck:
        if session_id not in self.records:
            try:
                status, body = await receipts.fetch_session(session_id, host)
            except httpx.HTTPError as error:
                raise Unverified(receipts.SESSION_UNCHECKED, type(error).__name__) from error
            if status != 200:
                raise Unverified(receipts.SESSION_UNCHECKED, f"the session record answered status {status}")
            self.records[session_id] = receipts.check_session(session_id, body)
        return self.records[session_id]

    async def near_machines(self, model: str) -> near_evidence.Pass:
        """NEAR AI's gateway and the machines of a model, once their report for a nonce of this run passed."""
        try:
            await self.near.look(model)  # one check, seen to its end
            return await self.near.current(model)
        except near_evidence.Refused as error:
            raise (Unverified if error.outcome in near_evidence.TEMPORARY else Refused)(error.outcome, error.reason) from error


def _aci_failure(outcome: str, reason: str) -> Refused:
    return (Unverified if outcome in ACI_NOT_CHECKED else Refused)(outcome, reason)


# --- the gateway's statement ----------------------------------------------------------------------------------

def check_statement(asked: Asked) -> dict[str, Any]:
    """The signed statement of the proof, once its signature, key, nonce and answer are checked."""
    try:
        statement: Final = asked.headers[f"{PROOF}-statement"]
        signature: Final = asked.headers[f"{PROOF}-signature"]
        algorithm: Final = asked.headers[f"{PROOF}-signature-alg"]
    except KeyError:
        raise Refused("proof_missing", asked.headers.get(f"{PROOF}-error", "the response has no signed proof")) from None
    key: Final = x509.load_der_x509_certificate(asked.certificate).public_key()
    if not kubetee_proof.verify_statement(statement, algorithm, signature, key):
        raise Refused("proof_signature_invalid", "the statement is not signed by the key of the TLS certificate")
    signed: Final = json.loads(statement)
    if signed["request_anchor"] != {"kind": "nonce", "value": asked.nonce} or asked.bundle.get("nonce") != asked.nonce:
        raise Refused("nonce_mismatch", "the statement or the attestation is not for this run's nonce")
    # The statement names the keyset without the entries /v1/attestation adds to it for the quote.
    keyset: Final = asked.bundle["keyset"]
    plain: Final = {name: value for name, value in keyset.items() if name != "phase6_key_attestation"}
    spki: Final = hashlib.sha256(key.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    if spki not in [item["spki_sha256"] for item in keyset["tls_public_keys"]]:
        raise Unverified("gateway_key_mismatch", "the attested keyset does not hold the key of the TLS certificate "
                      "(another replica may have answered: run again)")
    if (keyset_digest(keyset) != asked.bundle["bindings"]["keyset_digest"]
            or keyset_digest(plain) != signed["keyset_digest"]):
        raise Refused("keyset_digest_mismatch", "the statement or the attestation names another keyset")
    if signed["response_mode"] == kubetee_proof.MODE_RESPONSE_BOUND:
        answer: Final = json.loads(asked.body)
        content: Final = "".join(choice["message"].get("content") or "" for choice in answer["choices"])
        if kubetee_proof.response_digest(content, answer["model"]) != signed["response_digest"]:
            raise Refused("response_digest_mismatch", "the statement is for another answer")
    elif signed["response_mode"] == kubetee_proof.MODE_REQUEST_BOUND:
        recipe: Final = kubetee_proof.evidence_request_recipe(asked.path)
        own: Final = (kubetee_proof.request_digest(asked.request["messages"], asked.request["model"]) if recipe is None
                      else kubetee_proof.picked_request_digest(asked.request, recipe[0]))
        if own != signed["response_digest"]:
            raise Refused("request_digest_mismatch", "the statement is for another request")
    else:
        raise Refused("proof_mode_unknown", "the statement does not say what it covers")
    return signed


def covered(signed: Mapping[str, Any]) -> str:
    """What the signature covers besides the envelope. The gateway signs an answer it has whole and that has text."""
    return "the answer" if signed["response_mode"] == kubetee_proof.MODE_RESPONSE_BOUND else "the request (not the answer)"


def keyset_digest(keyset: Any) -> str:
    def tuples(value: Any) -> Any:  # JSON arrays, as the canonical form takes them
        if isinstance(value, dict):
            return {name: tuples(item) for name, item in value.items()}
        return tuple(tuples(item) for item in value) if isinstance(value, list) else value
    return kubetee_binding.keyset_digest(tuples(keyset))


def check_gateway(asked: Asked) -> dict[str, Any]:
    """The envelope, once the gateway's signature over exactly these bytes is checked."""
    text: Final = asked.headers.get(EVIDENCE)
    said: Final = asked.headers.get("x-kubetee-backend-attested", "no statement about the provider")
    if text is None and "evidence left out" in said:  # before the statement: some routes have none without it
        raise Unverified("envelope_left_out", f"the gateway sent no evidence for this response: {said}")
    signed: Final = check_statement(asked)
    if text is None or asked.headers.get(f"{EVIDENCE}-schema") != SCHEMA:
        raise Refused("envelope_missing", f"the response has no provider evidence: {said}")
    try:
        raw: Final = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as error:
        raise Refused("envelope_malformed", "the envelope is not base64url") from error
    if hashlib.sha256(raw).hexdigest() != signed["backend_evidence_digest"]:
        raise Refused("envelope_digest_mismatch", "the statement signs another envelope")
    envelope: Final = json.loads(raw)
    if envelope.get("schema") != SCHEMA or envelope.get("kind") not in (CHUTES, ACI, NEAR) or not envelope.get("exchanges"):
        raise Refused("envelope_malformed", "not an envelope of the kind this script reads")
    named: Final = asked.headers.get("x-kubetee-provider", envelope.get("provider"))
    if named != envelope.get("provider"):
        raise Refused("provider_mismatch", f"the response names {named} and its envelope {envelope.get('provider')}")
    return envelope


# --- the end of a stream --------------------------------------------------------------------------------------

def events(raw: bytes) -> list[bytes]:
    """The events of a stream, each with the blank line that ends it."""
    return [part for part in re.split(rb"(?<=\n\n)", raw) if part]


def _data(event: bytes) -> Mapping[str, Any]:
    try:
        document: Final = json.loads(event.removeprefix(b"data:"))
    except ValueError:
        return {}
    return document if event.startswith(b"data:") and isinstance(document, dict) else {}


def check_stream(asked: Asked) -> dict[str, Any]:
    """The envelope of the evidence chunk, once everything the raw stream can show is checked."""
    first: Final = check_statement(asked)
    parts: Final = events(asked.raw)
    documents: Final = [_data(part) for part in parts]
    if any(document.get("error") is not None for document in documents):
        raise Unverified("stream_failed", "the stream ended with an error")
    if not parts or parts[-1] != DONE:
        raise Refused("stream_cut", "the stream does not end with [DONE]")
    where: Final = [index for index, document in enumerate(documents) if stream_evidence.FIELD in document]
    if not where:
        said: Final = asked.headers.get(STREAM, "nothing")
        raise (Unverified("stream_evidence_not_available", f"the gateway says of it: {said}")
               if said != stream_evidence.VERSION else Refused("evidence_chunk_missing", "it was announced"))
    if len(where) > 1:
        raise Refused("evidence_chunk_repeated", "more than one chunk has evidence")
    if where[0] != len(parts) - 2:
        raise Refused("evidence_chunk_not_last", "something came between the evidence and [DONE]")
    chunk: Final = documents[where[0]][stream_evidence.FIELD]
    key: Final = x509.load_der_x509_certificate(asked.certificate).public_key()
    if not kubetee_proof.verify_statement(chunk["statement"], chunk["signature_alg"], chunk["signature"], key):
        raise Refused("stream_proof_signature_invalid", "the statement is not signed by the key of the TLS certificate")
    signed: Final = json.loads(chunk["statement"])
    if (signed["purpose"], signed["version"]) != (stream_evidence.PURPOSE, stream_evidence.VERSION):
        raise Refused("stream_proof_version", "not a statement this script reads")
    if signed["nonce"] != asked.nonce:
        raise Refused("nonce_mismatch", "the statement is not for this run's nonce")
    for name, stated, own in (("request_digest", signed["request_digest"], first["response_digest"]),
                              ("keyset_digest", signed["keyset_digest"], first["keyset_digest"]),
                              ("stream_hash", signed["stream_sha256"],
                               hashlib.sha256(b"".join(parts[:where[0]])).hexdigest()),
                              ("provider", signed["provider"], asked.headers.get("x-kubetee-provider"))):
        if stated != own:
            raise Refused(f"{name}_mismatch", "the statement at the end of the stream is for something else")
    if signed["response_hash"] == aci_evidence.DIFFERS:
        raise Refused("response_hash_mismatch", "the provider's receipt is not for the bytes the gateway received")
    if chunk["evidence"] is None:
        raise (Unverified if signed["outcome"] in STREAM_NOT_CHECKED else Refused)(signed["outcome"], signed["attested"])
    raw: Final = base64.urlsafe_b64decode(chunk["evidence"] + "=" * (-len(chunk["evidence"]) % 4))
    if hashlib.sha256(raw).hexdigest() != signed["evidence_sha256"]:
        raise Refused("envelope_digest_mismatch", "the statement signs another envelope")
    envelope: Final = json.loads(raw)
    if (envelope.get("schema") != SCHEMA or envelope.get("kind") not in (ACI, NEAR)
            or envelope.get("provider") != signed["provider"]):
        raise Refused("envelope_malformed", "not an envelope of the kind this script reads")
    answered: Final = [exchange for exchange in envelope["exchanges"] if exchange["answered"]]
    receipt: Final = answered[0]["receipt"] if len(answered) == 1 else None
    if len(answered) != 1 or (chunk["attested"], answered[0]["response_sha256"], None if receipt is None else (
            hashlib.sha256(receipts.jcs(receipt)).hexdigest())) != (
            signed["attested"], signed["received_sha256"], signed["receipt_sha256"]):
        raise Refused("envelope_differs_from_statement", "the envelope and the statement name different things")
    return envelope


async def negative_stream_runs(asked: Asked, other: Asked, outside: Outside) -> list[tuple[str, str]]:
    """Changed copies of a stream that passed. ``other``: another answer to the same request, for the same nonce."""
    *text, chunk, done = events(asked.raw)
    envelope: Final = check_stream(asked)
    changed: Final = [index for index, part in enumerate(text) if _data(part)]
    first, last = changed[0], changed[-1]
    middle: Final = _data(text[first])
    another: Final = b"data: " + json.dumps({**middle, "id": f"{middle.get('id')}-other"}).encode() + b"\n\n"
    swapped: Final = [*text]
    swapped[first], swapped[last] = text[last], text[first]
    evidence_part: Final = _data(chunk)
    field_: Final = evidence_part[stream_evidence.FIELD]
    forged: Final = b"data: " + json.dumps({**evidence_part, stream_evidence.FIELD: {
        **field_, "statement": field_["statement"].replace('"purpose"', '"purposf"')}}).encode() + b"\n\n"
    another_answer: Final = events(other.raw)[-2]
    results: Final[list[tuple[str, str]]] = []
    for name, copy in (
            ("the evidence chunk missing", [*text, done]),
            ("the evidence chunk of another answer", [*text, another_answer, done]),
            ("one text chunk changed", [*text[:first], another, *text[first + 1:], chunk, done]),
            ("one text chunk dropped", [*text[:first], *text[first + 1:], chunk, done]),
            ("two chunks swapped", [*swapped, chunk, done]),
            ("the end of the stream missing", [*text, chunk]),
            ("one byte of the signed statement changed", [*text, forged, done])):
        try:
            if copy == [*text, chunk, done] or (another_answer in copy and text == events(other.raw)[:-2]):
                results.append((name, "not_applicable"))  # nothing to swap, or two answers with the same bytes
                continue
            check_stream(dataclasses.replace(asked, raw=b"".join(copy)))
            results.append((name, "accepted"))
        except Unverified:
            raise
        except Refused as error:
            results.append((name, error.outcome))
    return results + await _negative_receipts(envelope, outside)


# --- the provider's evidence ----------------------------------------------------------------------------------

async def check_exchange(exchange: Mapping[str, Any], outside: Outside, *, asked_as: str | None = None) -> Result:
    """One instance of the envelope, against evidence asked for with a nonce of this run.

    ``asked_as``: read the answer already fetched for this chute (the negative runs).
    """
    key: Final = exchange["e2e_pubkey"]
    if hashlib.sha256(key.encode()).hexdigest() != exchange["e2e_pubkey_sha256"]:
        raise Refused("key_hash_mismatch", "the instance key does not hash to the value stated")
    instance: Final = evidence.Instance(exchange["chute_id"], exchange["instance_id"], key,
                                        exchange["config_id"], exchange["chute_version"])
    try:
        answer: Final = await outside.answer(asked_as or instance.chute_id)
        first: evidence.Rejected | None = None
        for row in answer.rows_for(instance)[:evidence.MAX_QUOTES_PER_KEY]:
            try:
                checked = await evidence.check_row(row, answer.nonce, time.time(), outside.verify_quote)
                reference, _ = await evidence.admit_row(row, checked, instance, answer.nonce, outside.listed,
                                                        outside.digests, ANY_VM_VERSION)
                break
            except evidence.Rejected as error:
                first = first or error
        else:
            raise first or evidence.Rejected("evidence_missing", "the instance is not in the chute's evidence any more")
    except evidence.Rejected as error:
        raise (Unverified if error.outcome in NOT_CHECKED else Refused)(error.outcome, error.reason) from error
    stated: Final = (exchange.get("check") or {}).get("measurement")
    if stated is not None and stated != {"mrtd": checked.quote.mrtd, "rtmrs": list(checked.quote.rtmrs)}:
        raise Refused("measurement_mismatch", "the envelope states another measurement than the instance's quote")
    platform_only: Final = reference.vm_version < evidence.WORKLOAD_FROM
    return Result(instance, evidence.ADMITTED_PLATFORM_ONLY if platform_only else evidence.ADMITTED,
                  reference.version, checked.quote.tcb_status)


async def check_receipt(exchange: Mapping[str, Any], outside: Outside, *, scope: str | None = None,
                        asked_at: float | None = None) -> AciResult:
    """One exchange with Phala's or RedPill's gateway, against its attestation for a nonce of this run.

    ``asked_at``: when the client sent its request. The receipt has a signed time, near the ``sent_at`` stated.
    """
    host, status = exchange["host"], exchange["status"]
    if host not in receipts.HOSTS:
        raise Refused("host_unknown", "not a host of the attested service this script knows")
    if status is None:
        raise Refused("no_answer", "the request may have been sent, and nothing says to which key")
    if asked_at is not None and exchange["sent_at"] < asked_at - CLOCK_SKEW:
        raise Refused("older_than_the_request", "the exchange was over before this client sent its request")
    gateway: Final = await outside.gateway(host)
    if exchange["tls_spki_sha256"] not in gateway.tls_spki_sha256:
        raise Refused("tls_key_not_attested", "the TLS key the gateway reached is not in the attested keyset")
    if status >= 400:
        return AciResult(host, status, None, None, None)
    receipt: Final = exchange["receipt"]
    if receipt is None:
        raise (Unverified if exchange["outcome"] in GATEWAY_NOT_CHECKED else Refused)(
            exchange["outcome"], "the gateway states no receipt that verified")
    if receipt.get("workload_keyset_digest") != gateway.keyset_digest and (
            exchange["keyset_digest"] == receipt.get("workload_keyset_digest")):
        raise Unverified("keyset_changed", "the provider's gateway has another keyset now than when it answered")
    try:
        verified: Final = receipts.verify_receipt(json.dumps(receipt).encode(), gateway, receipts.Expectation(
            receipt_id=exchange["receipt_id"], endpoint=exchange["endpoint"], model=None,
            request_sha256=exchange["request_sha256"], response_sha256=exchange["response_sha256"],
            connection_spki_sha256=exchange["tls_spki_sha256"], sent_at=exchange["sent_at"], now=time.time()))
    except receipts.Rejected as error:
        raise _aci_failure(error.outcome, error.reason) from error
    if (exchange["keyset_digest"], exchange["session_id"]) != (gateway.keyset_digest, verified.session_id):
        raise Refused("envelope_differs_from_receipt", "the envelope names another keyset or session than the receipt")
    record: Final = await outside.record(host, verified.session_id)
    if record.outcome != receipts.SESSION_MATCHES or record.upstream is None:
        raise _aci_failure(record.outcome, record.reason)
    if exchange["upstream"] is not None and exchange["upstream"] != record.upstream:
        raise Refused("upstream_mismatch", "the envelope says something else of the upstream than the public record")
    if not aci_evidence.upstream_attested(record.upstream):
        raise Refused(aci_evidence.UPSTREAM_NOT_ATTESTED, "the provider states no hardware proof for "
                      f"{record.upstream['name']} ({record.upstream['verifier_id']})")
    if scope is not None and record.upstream["scope"] != scope:
        raise Refused("upstream_scope", f"the provider states the scope {record.upstream['scope'] or 'nothing'}, "
                      f"and {scope} is required")
    return AciResult(host, status, receipt["receipt_id"], receipt.get("model"), record.upstream)


async def check_near(exchange: Mapping[str, Any], checks: Sequence[Mapping[str, Any]], outside: Outside, *,
                     asked_at: float | None = None) -> NearResult:
    """One exchange with NEAR AI, against the report of its machines for a nonce of this run."""
    status: Final = exchange["status"]
    if status is None:
        raise Refused("no_answer", "the request may have been sent, and nothing says to which key")
    if asked_at is not None and exchange["sent_at"] < asked_at - CLOCK_SKEW:
        raise Refused("older_than_the_request", "the exchange was over before this client sent its request")
    if exchange["check"] is None:
        raise Refused("machines_not_checked", "the gateway had no check of the machines when it sent the request")
    stated: Final = checks[exchange["check"]]
    if stated["model"] != exchange["model"]:
        raise Refused("envelope_malformed", "the check is for another model than the request")
    checked: Final = await outside.near_machines(exchange["model"])
    if exchange["tls_spki_sha256"] != stated["tls_spki_sha256"]:
        raise Refused("tls_key_not_attested", "the TLS key the gateway reached is not the one of the check it states")
    if exchange["tls_spki_sha256"] != checked.gateway.tls_spki_sha256:
        raise Unverified("tls_key_changed", "NEAR AI's report now comes from a gateway with another TLS key than the one that answered")
    same: Final = stated["machines"]["signing_address"] == checked.address
    listed: Final = checked.signed.document["compose_files"]
    for file in stated["machines"]["files"]:
        if (listed.get(file["sha256"]) or {}).get("path") != file["path"]:
            raise Refused("not_listed", f"the running file {file['path']} is not on the signed list")
    if status != 200:
        if exchange["outcome"] == near_evidence.OTHER_PROVIDER:
            raise Refused(near_evidence.OTHER_PROVIDER, "another provider answered, and its answer was not used")
        return NearResult(status, None, None, checked, same)
    receipt: Final = exchange["receipt"]
    if receipt is None:
        raise (Unverified if exchange["outcome"] in GATEWAY_NOT_CHECKED else Refused)(
            exchange["outcome"], "the gateway states no receipt that verified")
    keys: Final = {stated["machines"]["signing_address"]: checked.address, stated["gateway"]["signing_address"]: checked.gateway.address}
    try:
        signer: Final = near_evidence.signer_of(receipt["text"], receipt["signature"])
        if keys.get(signer, signer) != signer:
            raise Unverified("signing_key_changed", "NEAR AI signs with another key now than when it answered")
        outcome: Final = near_evidence.read_receipt(receipt, request_sha256=exchange["request_sha256"],
                                                    answer_sha256=exchange["response_sha256"], admitted=checked)
    except near_evidence.Refused as error:
        raise Refused(error.outcome, error.reason) from error
    except (ValueError, receipts.Rejected, redpill_evidence.Contradiction) as error:
        raise Refused(near_evidence.MISMATCH, "the receipt has no readable signature") from error
    if near_evidence.SIGNED_BY[outcome] != receipt["signed_by"]:
        raise Refused("envelope_differs_from_receipt", "the envelope names another signer than the receipt has")
    return NearResult(status, receipt["id"], receipt["signed_by"], checked, same)


async def check_provider(envelope: Mapping[str, Any], outside: Outside, *, scope: str | None = None,
                         asked_at: float | None = None) -> list[Result | AciResult | NearResult]:
    """Every exchange the envelope lists; the first that fails raises."""
    if envelope["kind"] == CHUTES:
        return [await check_exchange(exchange, outside) for exchange in envelope["exchanges"]]
    answered: Final = [exchange for exchange in envelope["exchanges"] if exchange["answered"]]
    if [exchange["status"] for exchange in answered] != [200]:
        raise Refused("envelope_malformed", "the envelope does not say which exchange was answered")
    if envelope["kind"] == NEAR:
        if envelope["provider"] != "near":
            raise Refused("provider_mismatch", f"the envelope names {envelope['provider']} and has receipts of NEAR AI")
        return [await check_near(exchange, envelope["checks"], outside, asked_at=asked_at) for exchange in envelope["exchanges"]]
    if answered[0]["host"] in receipts.HOSTS and aci_evidence.PROVIDERS[answered[0]["host"]] != envelope["provider"]:
        raise Refused("provider_mismatch", f"the envelope names {envelope['provider']} and {answered[0]['host']}")
    return [await check_receipt(exchange, outside, scope=scope, asked_at=asked_at) for exchange in envelope["exchanges"]]


# --- negative runs --------------------------------------------------------------------------------------------

def changed_id(value: str) -> str:
    """The id with another first character, still hexadecimal."""
    return ("0" if value[0] != "0" else "1") + value[1:]


def _changed(text: str, index: int) -> str:
    return text[:index] + ("A" if text[index] != "A" else "B") + text[index + 1:]


async def negative_runs(asked: Asked, outside: Outside) -> list[tuple[str, str]]:
    """Changed copies of a response that passed: what was changed, and the outcome that refused it.

    The outcome ``accepted`` is a fault of the checks. The provider is not asked again. A check that could not
    be made raises ``Unverified``: it refused nothing.
    """
    envelope: Final = check_gateway(asked)
    results: list[tuple[str, str]] = []

    def headers(name: str, value: str) -> Asked:
        return dataclasses.replace(asked, headers={**asked.headers, name: value})
    for name, copy in (
            ("one byte of the envelope changed", headers(EVIDENCE, _changed(asked.headers[EVIDENCE], 40))),
            ("one byte of the signed statement changed", headers(
                f"{PROOF}-statement", asked.headers[f"{PROOF}-statement"].replace('"purpose"', '"purposf"')))):
        try:
            check_gateway(copy)
            results.append((name, "accepted"))
        except Refused as error:
            results.append((name, error.outcome))
    if envelope["kind"] in (ACI, NEAR):
        return results + await _negative_receipts(envelope, outside)
    exchange: Final = envelope["exchanges"][-1]
    key: Final = _changed(exchange["e2e_pubkey"], 100)
    chute: Final = exchange["chute_id"]
    for name, change in (
            ("another hash of the instance key", {"e2e_pubkey_sha256": hashlib.sha256(key.encode()).hexdigest()}),
            ("another instance key with its own hash", {
                "e2e_pubkey": key, "e2e_pubkey_sha256": hashlib.sha256(key.encode()).hexdigest()}),
            ("another chute", {"chute_id": changed_id(chute)})):
        try:
            result = await check_exchange({**exchange, **change}, outside, asked_as=chute)
            # Before VM image 1.6.0 the quote names no chute: there is nothing in it to refuse.
            named = "chute_id" not in change or result.outcome == evidence.ADMITTED
            results.append((name, "accepted" if named else "not_applicable"))
        except Unverified:
            raise
        except Refused as error:
            results.append((name, error.outcome))
    return results


async def _negative_near(envelope: Mapping[str, Any], outside: Outside) -> list[tuple[str, str]]:
    exchange: Final = next(item for item in envelope["exchanges"] if item["answered"])
    receipt: Final = exchange["receipt"]
    stated: Final = envelope["checks"][exchange["check"]]
    unlisted: Final = {**stated, "machines": {**stated["machines"], "files": [
        {**file, "sha256": changed_id(file["sha256"])} for file in stated["machines"]["files"]]}}
    results: list[tuple[str, str]] = []
    for name, change, check in (
            ("the hash of another request", {"request_sha256": changed_id(exchange["request_sha256"])}, stated),
            ("the hash of another answer", {"response_sha256": changed_id(exchange["response_sha256"])}, stated),
            ("another TLS key", {"tls_spki_sha256": changed_id(exchange["tls_spki_sha256"])}, stated),
            ("a receipt with another text", {"receipt": {**receipt, "text": f"other:{receipt['text']}"}}, stated),
            ("a receipt with another signature", {"receipt": {
                **receipt, "signature": "0x" + changed_id(receipt["signature"].removeprefix("0x"))}}, stated),
            ("a running file that is not on the list", {}, unlisted)):
        try:
            await check_near({**exchange, **change, "check": 0}, [check], outside)
            results.append((name, "accepted"))
        except Unverified:
            raise
        except Refused as error:
            results.append((name, error.outcome))
    return results


async def _negative_receipts(envelope: Mapping[str, Any], outside: Outside) -> list[tuple[str, str]]:
    if envelope["kind"] == NEAR:
        return await _negative_near(envelope, outside)
    exchange: Final = next(item for item in envelope["exchanges"] if item["answered"])
    receipt: Final = exchange["receipt"]
    record: Final = await outside.record(exchange["host"], exchange["session_id"])
    another: Final = {**record.upstream, "scope": f"{record.upstream['scope']}-other"}
    results: list[tuple[str, str]] = []
    for name, change in (
            ("the hash of another request", {"request_sha256": changed_id(exchange["request_sha256"])}),
            ("the hash of another answer", {"response_sha256": changed_id(exchange["response_sha256"])}),
            ("another TLS key", {"tls_spki_sha256": changed_id(exchange["tls_spki_sha256"])}),
            ("a receipt for another model", {"receipt": {**receipt, "model": f"{receipt['model']}-other"}}),
            ("another session", {"session_id": changed_id(exchange["session_id"])}),
            ("another scope of the upstream", {"upstream": another})):
        try:
            await check_receipt({**exchange, **change}, outside)
            results.append((name, "accepted"))
        except Unverified:
            raise
        except Refused as error:
            results.append((name, error.outcome))
    return results


# --- one run --------------------------------------------------------------------------------------------------

async def ask(gateway: str, model: str, key: str, stream: bool, path: str = CHAT, nonce: str | None = None) -> Asked:
    """The attestation, then the request, over one connection: both from the same replica."""
    nonce = nonce or secrets.token_hex(32)
    words: Final = "Reply with the word ready."
    request: Final = {"model": model, "input": words} if path == EMBEDDINGS else {
        "model": model, "max_tokens": 16, "stream": stream,
        **({"prompt": words} if path == TEXT else {"messages": [{"role": "user", "content": words}]})}
    async with httpx.AsyncClient(base_url=gateway, timeout=180, verify=ssl.create_default_context(),
                                 limits=httpx.Limits(max_connections=1),
                                 headers={"Authorization": f"Bearer {key}"}) as client:
        attestation: Final = await client.get("/v1/attestation", params={"nonce": nonce})
        attestation.raise_for_status()
        asked_at: Final = time.time()
        async with client.stream("POST", path, json=request, headers={
                "X-KubeTEE-Proof": nonce, **({stream_evidence.HEADER: "1"} if stream else {})}) as response:
            connection: Final = response.extensions["network_stream"].get_extra_info("ssl_object")
            certificate: Final = connection.getpeercert(binary_form=True)
            body: Final = await response.aread()
        if response.status_code != 200:
            raise Unverified("gateway_error", f"the gateway answered {response.status_code}")
    return Asked(path, request, dict(response.headers), body.decode(), nonce, certificate, attestation.json(), asked_at,
                 body)


def _print_receipt(result: AciResult, outside: Outside) -> None:
    print(f"gateway {result.host}: verified with our own nonce: {outside.gateways[result.host].check.reason}")
    if result.receipt_id is None or result.upstream is None:
        print(f"exchange with status {result.status}: sent to that gateway; an error answer has no receipt")
        return
    print(f"receipt {result.receipt_id}: signed by that gateway, for the model {result.model}")
    print(f"upstream {result.upstream['name']}, as stated by the provider and not checked here: "
          f"verifier {result.upstream['verifier_id']}, scope {result.upstream['scope'] or 'not stated'}, "
          + ", ".join(f"{name} {said}" for name, said in result.upstream["claims"].items()))


def _print_files(envelope: Mapping[str, Any]) -> None:
    for exchange in envelope["exchanges"]:
        if exchange["session_id"] is None:
            continue
        stated = exchange.get("model_files") or {"state": "not stated" if "model_files" in exchange else
                                                 "left out, the header had no room for it"}
        more = stated.get("repository") or stated.get("reason")
        print(f"model files behind session {exchange['session_id']}: {stated['state']}{f' ({more})' if more else ''}, as stated "
              "by the gateway and not checked here (check_model_files.py checks it)")


def _print_near(result: NearResult) -> None:
    checked: Final = result.checked
    logs: Final = ", ".join(time.strftime("%Y-%m-%d", time.gmtime(at)) for at in checked.logs_from)
    print(f"NEAR AI's gateway and {checked.machines} machine(s) for {checked.model}: verified with our own nonce: {checked.outcome}")
    print(f"  running {', '.join(f'{file.path} at {file.commit[:12]}' for file in checked.files)}; told to load "
          f"{', '.join(checked.weights) or 'weights the file does not name'}; GPUs {list(checked.gpus)}, as stated by NEAR AI and not checked here")
    if not result.same_machines:
        print("  the machines checked now have another signing key than those of the answer: what is said above is of the machines of now")
    if checked.without_digest:
        print(f"  {checked.without_digest} image(s) in those files are named without a digest: which ones ran is not known")
    print(f"  the oldest entry of each log is from {logs}; {checked.unlisted_before} start(s) in them, from before the list "
          "began, are of files that are on no list")
    for path, digest, service in checked.one_time:
        print(f"  a task that runs once, from a file that is not on the list: {service} of {path} ({digest[:12]})")
    for entries, outcome in checked.others:
        print(f"  not used: {entries} other entries of the report, with another signing key: {outcome}")
    if result.receipt_id is None:
        print(f"exchange with status {result.status}: sent to that gateway; an error answer has no receipt")
        return
    print(f"receipt {result.receipt_id}: signed by the key of {'those machines' if result.signed_by == 'model' else 'that gateway'}")


async def run(arguments: argparse.Namespace) -> int:
    outside: Final = Outside()
    key: Final = os.environ["KUBETEE_API_KEY"]
    try:
        try:
            asked: Final = await ask(arguments.gateway, arguments.model, key, arguments.stream,
                                     getattr(arguments, "path", CHAT))
        except httpx.HTTPError as error:
            raise Unverified("gateway_unreachable", type(error).__name__) from error
        print("gateway says:", asked.headers.get("x-kubetee-backend-attested"))
        at_the_end: Final = arguments.stream and EVIDENCE not in asked.headers
        if at_the_end:
            print("gateway says of the end of the stream:", asked.headers.get(STREAM))
            envelope = check_stream(asked)
            *before, chunk, _done = events(asked.raw)
            compared: Final = json.loads(_data(chunk)[stream_evidence.FIELD]["statement"])["response_hash"]
            print(f"gateway signature: verified over the envelope, the request and all {len(before)} events before it; "
                  + ("the gateway received the bytes the provider's receipt signs" if compared == aci_evidence.MATCH else
                     "the bytes the gateway received were not compared with a receipt of the provider"))
        else:
            envelope = check_gateway(asked)
            signed: Final = check_statement(asked)
            size: Final = len(asked.headers[EVIDENCE])
            print(f"gateway signature: verified over the envelope and {covered(signed)} "
                  f"({size} characters of evidence, {len(envelope['exchanges'])} {'instance' if envelope['kind'] == CHUTES else 'exchange'}(s))")
        for result in await check_provider(envelope, outside, scope=getattr(arguments, "upstream_scope", None),
                                           asked_at=asked.asked_at):
            if isinstance(result, AciResult):
                _print_receipt(result, outside)
                continue
            if isinstance(result, NearResult):
                _print_near(result)
                continue
            print(f"instance {result.instance.instance_id}: verified with our own nonce: {result.outcome}, "
                  f"VM image {result.vm_version}, TCB {result.tcb_status}")
        for exchange in envelope["exchanges"] if envelope["kind"] == CHUTES else ():
            if not (exchange.get("check") or {}).get("measurement"):
                print(f"instance {exchange['instance_id']}: the gateway states no measurement of its own to compare")
        if envelope["kind"] == ACI:
            _print_files(envelope)
        failed = 0
        if arguments.negative:
            runs: Final = await negative_runs(asked, outside) if not at_the_end else await negative_stream_runs(
                asked, await ask(arguments.gateway, arguments.model, key, True, nonce=asked.nonce), outside)
            for name, outcome in runs:
                print(f"negative: {name}: {outcome}")
                failed += outcome == "accepted"
    except Unverified as error:
        print("COULD NOT BE CHECKED:", error)
        return 2
    except Refused as error:
        print("REFUSED:", error)
        return 1
    finally:
        await evidence.aclose()
        await receipts.aclose()
    print("not checked here: the gateway's own SNP report, GPU evidence, the model's weights (check_model_files.py)")
    return 1 if failed else 0


def main() -> int:
    parser: Final = argparse.ArgumentParser(description="Check the provider evidence of one gateway response.")
    parser.add_argument("--gateway", required=True, help="https://<host>")
    parser.add_argument("--model", required=True)
    parser.add_argument("--stream", action="store_true", help="a streamed answer; on chat completions its evidence is "
                                                              "in the last chunk where the headers cannot have it")
    parser.add_argument("--path", choices=(CHAT, TEXT, EMBEDDINGS), default=CHAT)
    parser.add_argument("--upstream-scope", help="refuse a Phala or RedPill answer whose upstream has another scope, "
                                                 "for example model_instance")
    parser.add_argument("--negative", action="store_true", help="also check that changed copies are refused")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
