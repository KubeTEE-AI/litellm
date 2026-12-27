# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Check, as a client, the evidence of a provider's TEE that came with a gateway response.

Sends one short chat completion to a gateway with ``KUBETEE_PROVIDER_EVIDENCE=on``, then checks what came back
with public routes only. Not part of the image. It runs in it, with the overlay's own verification code and the
pinned quote library, from the root of this repository:

    docker run --rm -e KUBETEE_API_KEY -v "$PWD/tools/kubetee-litellm-overlay/client_checks:/check:ro" \\
      --entrypoint /app/.venv/bin/python <image of this release> \\
      /check/check_provider_evidence.py --gateway https://<gateway> --model <a Chutes TEE model>

``KUBETEE_API_KEY`` is a key of the gateway; no provider account is used. One run asks Chutes for one chute's
evidence, which makes each of its instances produce a quote: run it by hand, not in a loop.

What it checks (kind ``chutes-e2ee/1``):

1. the statement of the proof is signed by the key of the gateway's TLS certificate, that key is in the keyset
   ``GET /v1/attestation`` serves for the nonce of this run, and the statement names the same nonce, the digest
   of that keyset and the digest of the answer received or, streamed or without text, of the request sent;
2. the envelope's bytes hash to the digest the statement signs;
3. for every instance the envelope lists: the key hashes to the hash stated; Chutes' public evidence, asked now
   with a nonce made here, has a row whose TDX quote verifies up to Intel's root and binds that nonce and that
   key and, from VM image 1.6.0, the chute, its launch config and its container image; the measurement is on
   Chutes' published list and is the one the envelope states (an instance the gateway had not admitted has none).

What it does not check: the SNP report in the ``/v1/attestation`` answer (a client needs that to know that the
signing key is held by the attested gateway: use the attestation verifier); that the gateway did encrypt to the
key it names (the gateway's word, worth what its own attestation is worth); the GPUs' evidence; which model and
weights the instance runs. An instance that has stopped since cannot be checked any more.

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
import secrets
import ssl
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import serialization

import kubetee_binding
import kubetee_chutes_evidence as evidence
import kubetee_proof

SCHEMA: Final = "kubetee.provider-evidence.v1"
KIND: Final = "chutes-e2ee/1"
EVIDENCE: Final = "x-kubetee-backend-evidence"
PROOF: Final = "x-kubetee-proof"
CHAT: Final = "/v1/chat/completions"
ANY_VM_VERSION: Final = (0, 0, 0)  # an older VM image is reported as platform-only, not refused
# Outcomes that say nothing against the instance: the check could not be made.
NOT_CHECKED: Final = evidence.NOT_THE_EVIDENCE | {
    "evidence_missing", "evidence_fetch_failed", "evidence_rate_limited", "evidence_unauthorized",
    "evidence_instance_failed", "evidence_instance_excluded"}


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


@dataclass(frozen=True)
class Result:
    instance: evidence.Instance
    outcome: str
    vm_version: str
    tcb_status: str


@dataclass
class Outside:
    """The public routes of the provider. One evidence answer is kept per chute, with the nonce made for it."""
    verify_quote: evidence.QuoteVerifier = evidence.shared_quote_verifier
    listed: evidence.PublishedList = field(default_factory=evidence.PublishedList)
    digests: evidence.PublishedDigests = field(default_factory=evidence.PublishedDigests)
    answers: dict[str, evidence.Answer] = field(default_factory=dict)

    async def answer(self, chute_id: str) -> evidence.Answer:
        if chute_id not in self.answers:
            nonce, now = secrets.token_hex(32), time.time()
            self.answers[chute_id] = evidence.parse_answer(
                await evidence.fetch_chute_evidence(chute_id, nonce), 1, nonce, now)
        return self.answers[chute_id]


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
        if kubetee_proof.request_digest(asked.request["messages"], asked.request["model"]) != signed["response_digest"]:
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
    signed: Final = check_statement(asked)
    text: Final = asked.headers.get(EVIDENCE)
    said: Final = asked.headers.get("x-kubetee-backend-attested", "no statement about the provider")
    if text is None and "evidence left out" in said:
        raise Unverified("envelope_left_out", f"the gateway sent no evidence for this response: {said}")
    if text is None or asked.headers.get(f"{EVIDENCE}-schema") != SCHEMA:
        raise Refused("envelope_missing", f"the response has no provider evidence: {said}")
    try:
        raw: Final = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as error:
        raise Refused("envelope_malformed", "the envelope is not base64url") from error
    if hashlib.sha256(raw).hexdigest() != signed["backend_evidence_digest"]:
        raise Refused("envelope_digest_mismatch", "the statement signs another envelope")
    envelope: Final = json.loads(raw)
    if (envelope.get("schema"), envelope.get("kind")) != (SCHEMA, KIND) or not envelope.get("exchanges"):
        raise Refused("envelope_malformed", "not an envelope of the kind this script reads")
    return envelope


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


async def check_provider(envelope: Mapping[str, Any], outside: Outside) -> list[Result]:
    """Every instance the envelope lists; the first that fails raises."""
    return [await check_exchange(exchange, outside) for exchange in envelope["exchanges"]]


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
    exchange: Final = envelope["exchanges"][-1]
    key: Final = _changed(exchange["e2e_pubkey"], 100)
    chute: Final = exchange["chute_id"]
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


# --- one run --------------------------------------------------------------------------------------------------

async def ask(gateway: str, model: str, key: str, stream: bool) -> Asked:
    """The attestation, then the completion, over one connection: both from the same replica."""
    nonce: Final = secrets.token_hex(32)
    request: Final = {"model": model, "messages": [{"role": "user", "content": "Reply with the word ready."}],
                      "max_tokens": 16, "stream": stream}
    async with httpx.AsyncClient(base_url=gateway, timeout=180, verify=ssl.create_default_context(),
                                 limits=httpx.Limits(max_connections=1),
                                 headers={"Authorization": f"Bearer {key}"}) as client:
        attestation: Final = await client.get("/v1/attestation", params={"nonce": nonce})
        attestation.raise_for_status()
        async with client.stream("POST", CHAT, json=request, headers={"X-KubeTEE-Proof": nonce}) as response:
            connection: Final = response.extensions["network_stream"].get_extra_info("ssl_object")
            certificate: Final = connection.getpeercert(binary_form=True)
            body: Final = (await response.aread()).decode()
        if response.status_code != 200:
            raise Unverified("gateway_error", f"the gateway answered {response.status_code}")
    return Asked(CHAT, request, dict(response.headers), body, nonce, certificate, attestation.json())


async def run(arguments: argparse.Namespace) -> int:
    outside: Final = Outside()
    key: Final = os.environ["KUBETEE_API_KEY"]
    try:
        try:
            asked: Final = await ask(arguments.gateway, arguments.model, key, arguments.stream)
        except httpx.HTTPError as error:
            raise Unverified("gateway_unreachable", type(error).__name__) from error
        print("gateway says:", asked.headers.get("x-kubetee-backend-attested"))
        signed: Final = check_statement(asked)
        envelope: Final = check_gateway(asked)
        size: Final = len(asked.headers[EVIDENCE])
        print(f"gateway signature: verified over the envelope and {covered(signed)} "
              f"({size} characters of evidence, {len(envelope['exchanges'])} instance(s))")
        for result in await check_provider(envelope, outside):
            print(f"instance {result.instance.instance_id}: verified with our own nonce: {result.outcome}, "
                  f"VM image {result.vm_version}, TCB {result.tcb_status}")
        for exchange in envelope["exchanges"]:
            if not (exchange.get("check") or {}).get("measurement"):
                print(f"instance {exchange['instance_id']}: the gateway states no measurement of its own to compare")
        failed = 0
        if arguments.negative:
            for name, outcome in await negative_runs(asked, outside):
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
    print("not checked here: the gateway's own SNP report, GPU evidence, the model's weights")
    return 1 if failed else 0


def main() -> int:
    parser: Final = argparse.ArgumentParser(description="Check the provider evidence of one gateway response.")
    parser.add_argument("--gateway", required=True, help="https://<host>")
    parser.add_argument("--model", required=True)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--negative", action="store_true", help="also check that changed copies are refused")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
