# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Receipt-level verification of RedPill (``tee.redpill.ai``) responses, observe mode by default.

What it checks, per request on a RedPill row (chat completions, completions, embeddings; streams too):

1. The gateway's ACI attestation, ``GET /v1/aci/attestation?nonce=<64 hex>`` (public, no key), fetched with a
   fresh nonce and cached for ``GATEWAY_TTL`` seconds, never past the keyset's ``not_after``; a receipt verifies only
   if its request was sent while its keyset was attested as current (``verify_receipt``). The keyset digest
   is ``sha256:`` over the RFC 8785 (JCS) form of ``attestation.workload_keyset``; the TDX quote's REPORTDATA must
   be ``SHA-256({"keyset_digest":…,"nonce":…,"purpose":"aci.report_data.v1"}) || 0^32``, read from the quote
   bytes themselves and from both served copies (``report_data``, ``evidence.quote_report_data``). The keyset must
   list, for ``tee.redpill.ai``, the SHA-256 of the TLS ``SubjectPublicKeyInfo`` of the connection the request
   actually went over.
   With each attestation the quote itself is verified (``check_quote``) by the overlay's shared module
   ``kubetee_tdx_quote`` (the pinned ``dcap-qvl``): its signature, the PCK chain up to the Intel SGX Root CA, the
   Intel collateral, the TD attributes (no DEBUG) and a TCB policy, ``KUBETEE_REDPILL_TCB_POLICY`` (the JSON object
   ``KUBETEE_BACKEND_TCB_POLICY`` takes; unset: ``UpToDate`` only, no grace period). REPORTDATA is compared once
   more as the verified quote states it. The collateral comes from the shared module's source
   (``KUBETEE_BACKEND_PIN_COLLATERAL_URL``, default Intel PCS), into a cache only RedPill's quotes use.
2. The signed receipt, ``GET /v1/aci/receipts/{x-receipt-id}`` with the row's own key, fetched after the response:
   Ed25519 over the JCS of the receipt without ``signature``, under a receipt key of the attested keyset (by
   ``key_id``); ``workload_keyset_digest`` equal to the attested one; the receipt id, method, endpoint and model
   equal to the request's; ``served_at`` within ``SERVED_AT_SKEW`` of the request; the ``request.received`` and
   ``response.returned`` body hashes equal to the SHA-256 of the exact bytes sent and received (a stream: the raw
   bytes as they arrived, hashed incrementally); exactly one ``upstream.verified`` event with ``required: true``,
   ``result: "verified"`` and a SHA-256 ``session_id``.

What it does NOT check, and says so in every recorded outcome:

- Whether the released code is good. After the quote, the rest of the evidence is checked against it
  (``kubetee_redpill_evidence``: event log, compose file, app id, OS image, KMS custody of the receipt key), and what
  it names is compared with the release RedPill signed for that compose file (``kubetee_redpill_release``: a lookup
  at ``api.github.com``, once per new compose hash). A match says that RedPill's release workflow vouches for exactly
  these measurements, not that anyone reviewed them; the on-chain compose allow-list is not read.
- The model machine behind RedPill. Its evidence and what it proves are RedPill's gateway's statement
  (``upstream.verified``), not re-verified here. Only the integrity of the record is checked, apart from the
  request: the receipt signs a ``session_id``, which is the SHA-256 of the JCS form of the session record. After a
  receipt verified, a background task reads that record (``GET /v1/aci/sessions/{id}``, public, no key), once per
  session, and recomputes the id and the digest of the evidence in it (``SessionRecords``). A match says which
  record RedPill committed to, not that its claims are true. The result never changes a request's outcome, in
  enforce either: ``kubetee_redpill_session_record_checks_total{outcome}`` and one log line per check, with
  ``session_record_matches``, ``session_record_mismatch`` or ``session_record_unchecked`` (no statement).

What the checks of the attestation add to the outcome of a request whose receipt passed every check of point 2:

- ``receipt_and_quote_verified_workload_matches_signed_release``: the quote verified, the evidence agrees with it and
  with itself, and one release RedPill signed has every compared value.
- ``receipt_and_quote_verified_workload_matches_signed_release_identity_changed``: the same, for a release whose app
  id, KMS root or OS image is not that of the last accepted one. Enforce lets these two through and nothing else.
- ``workload_differs_from_signed_release``: the compose file is a released one, another value is not that release's.
- ``workload_has_no_signed_release``: RedPill's release workflow signed nothing for the running compose file.
- ``receipt_and_quote_verified_evidence_consistent_workload_not_compared``: the comparison could not be made: GitHub
  not reachable, or a Sigstore key this image does not know. It says nothing about the workload.
- ``evidence_contradictory``: the quote verified, but parts of the evidence cannot both be true.
- ``evidence_unchecked``: the quote verified, but the evidence is incomplete, has a form this module does not know,
  or a library is missing. It says nothing about the evidence.
- ``quote_invalid``: a signature, certificate, attribute (DEBUG included) or REPORTDATA check of the quote failed.
- ``quote_tcb_refused``: a genuine quote from a platform the TCB policy does not accept.
- ``quote_unchecked``: the quote could not be checked: Intel's collateral could not be fetched or had expired, or
  the library is missing. It says nothing about the quote.

``receipt_verified_quote_unverified``, the pass of the images before the quote check, is retired: this module never
emits it, so during a rolling update that label still means what it meant.

Each check of an attestation also increments ``kubetee_redpill_gateway_quote_checks_total{outcome}``, once the quote
verified ``kubetee_redpill_gateway_evidence_checks_total{outcome}``, and once the evidence was consistent
``kubetee_redpill_gateway_release_checks_total{outcome}``, with one log line each; the second names the app id, compose
hash, commit, OS image and KMS root, all public values. An attestation that did not pass all three is replaced by a
new one at the first receipt that needs it ``QUOTE_RETRY_AFTER`` seconds after its checks ended; that receipt
waits for it. An earlier keyset kept for long streams is retried after the same pause, in a background task no request
waits for: the receipt that starts it is judged on the result the keyset had. RedPill chooses the keyset it answers
with, so one it has rotated away from cannot be attested again and keeps that result.
``kubetee_redpill_identity_changes_total{value}`` and one WARNING line report an accepted identity change,
``kubetee_redpill_trust_root_outdated_total`` a check without a verdict because the image is older than Sigstore's
keys.

Modes: one setting, ``KUBETEE_REDPILL_RECEIPTS`` = ``off`` | ``observe`` (default, also when unset or empty) |
``enforce``; any other value, or the removed ``KUBETEE_REDPILL_RECEIPTS_ENFORCE``, stops the gateway at start
(``assert_from_env``, run by kubetee-entrypoint.sh). Health probes of RedPill rows are never captured and never
fetch a receipt, in any mode; a caller's ``/health/test_connection`` is untouched in observe and checked in
enforce, because its answer is returned to the caller.

- Off: the RedPill rows get the plain transport they had before this module: no capture, no receipt fetch, no
  header or body change. The switch that stops the receipt fetches (one more request per call on the row's key)
  without an image rollback.

- Observe (default): requests and responses pass unchanged and undelayed. The response body is hashed as it
  passes; the receipt is fetched in a background task once the body has been read to its end (a non-stream body)
  or the stream has ended. Every outcome increments a counter and writes one log line with model, outcome and
  reason only (no prompt, no response text, no key, no receipt body). The quote is verified in that same
  background task; the library's own work is about a millisecond per attestation (it holds the GIL, so a worker
  thread would not free the event loop). The evidence check is pure Python and runs in a worker thread.
- Enforce: the request asks RedPill for attested serving (``provider.aci_verified: true``). A non-stream answer is
  held until its receipt verifies; a failure becomes a 502 with ``x-should-retry: false`` and a fixed body. A
  stream passes its content events at once but withholds the first event that carries a non-null ``usage``, every
  event after it, and ``[DONE]`` until the receipt verifies; a failure ends the stream with an error instead.
  Once the current attestation is known not to pass, the request is refused before it is sent, so no stream starts
  on a gateway whose answer would be refused; a new attestation that passes ends that.
  Every outcome of a 200 answer other than the two success outcomes above refuses, also a quote, evidence or release
  that could not be checked: fail closed. Collateral already in memory carries a running gateway through an outage
  of its source for up to 7 days (never past Intel's own validity); a gateway that starts during the outage has
  none and refuses every RedPill answer until the source is back. Letting those answers through instead would let
  anyone who can block the collateral source switch the quote check off.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import os
import re
import secrets
import ssl
import time
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Final

import httpx

HOST: Final = "tee.redpill.ai"
ORIGIN: Final = f"https://{HOST}"
# Phala's own name for the same service. Its receipts are read only for the evidence a client asks for
# (kubetee_aci_evidence): no mode of this module applies to them, and none of the RedPill counters counts them.
PHALA_HOST: Final = "inference.phala.com"
HOSTS: Final = (HOST, PHALA_HOST)
API_VERSION: Final = "aci/1"
REPORT_DATA_PURPOSE: Final = "aci.report_data.v1"
COVERED_PATHS: Final = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/embeddings"})
UNKNOWN_KEYSET_REFRESH: Final = 30.0  # a receipt on an unknown keyset re-attests at most this often
GATEWAY_TTL: Final = 300  # seconds an attestation result covers, cut short by the keyset's not_after
MAX_STREAM_SECONDS: Final = 3_600  # the RedPill rows' timeout: the longest a request can run before its receipt
SERVED_AT_SKEW: Final = 60  # clock skew allowed between RedPill and the gateway, seconds
ATTESTATION_RETRY_AFTER: Final = 30  # a failed attestation fetch is not retried for this long
RECEIPT_FETCH_DELAYS: Final = (0.0, 0.25, 1.0)  # a receipt can lag the last byte by a moment
QUOTE_RETRY_AFTER: Final = 60  # an attestation that did not pass all its checks is replaced this long after them
FETCH_TIMEOUT: Final = httpx.Timeout(10.0)
MAX_DOCUMENT_BYTES: Final = 4 * 1024 * 1024
DRAIN_BYTES: Final = 64 * 1024  # what close reads of a stream its consumer left before the end
DRAIN_SECONDS: Final = 2.0
MAX_PENDING: Final = 512  # background verifications in flight; beyond it an outcome is recorded, not run
FETCH_CONCURRENCY: Final = 32  # receipt fetches at once, per host; the pool has room for the attestation and sessions too
SESSION_CONCURRENCY: Final = 2  # session record checks at once: each holds a document of up to MAX_DOCUMENT_BYTES
SESSION_CHECKS_PER_MINUTE: Final = 30  # RedPill chooses the session ids, so their number needs a bound of its own
SESSION_RETRY_AFTER: Final = 300  # a session record that did not match is read again after this long
MAX_SESSIONS: Final = 512  # session results kept; the oldest goes first (73 current sessions on 2026-12-24)
FETCH_QUEUE_SECONDS: Final = 60.0  # a receipt fetch waits this long for a slot, then records fetch_queue_full
SSE_DONE_TAIL: Final = re.compile(rb"(?:^|\n)data: ?\[DONE\]\s*$")  # SSE allows "data:" with or without a space
TDX_QUOTE_V4: Final = 4
TDX_TEE_TYPE: Final = 0x81
TDX_V4_REPORT_DATA: Final = slice(48 + 520, 48 + 584)  # header, then TD report body up to REPORTDATA
RECEIPT_ID: Final = re.compile(r"rcpt-[0-9a-f]{8,64}")
SESSION_ID: Final = re.compile(r"[0-9a-f]{64}")
HEX64: Final = re.compile(r"[0-9a-f]{64}")
MODEL_LABEL: Final = re.compile(r"[A-Za-z0-9._:/@+-]{1,128}")

MODE_ENV: Final = "KUBETEE_REDPILL_RECEIPTS"
MODES: Final = ("off", "observe", "enforce")
DEFAULT_MODE: Final = "observe"
REMOVED_ENV: Final = "KUBETEE_REDPILL_RECEIPTS_ENFORCE"  # never released; refused at start so it cannot mislead
TCB_POLICY_ENV: Final = "KUBETEE_REDPILL_TCB_POLICY"  # same JSON object as kubetee_tdx_quote's policy; unset: its default


def parse_mode(raw: str | None) -> str:
    """The mode a setting value names. Unset or empty is ``observe``; anything else must be a mode."""
    if raw is None or raw == "":
        return DEFAULT_MODE
    if raw not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    return raw


def _mode_from_env() -> str:
    try:
        return parse_mode(os.environ.get(MODE_ENV))
    except ValueError:
        return "off"  # kubetee-entrypoint.sh refuses to start the gateway on an unreadable value


_MODE: str = _mode_from_env()


def mode() -> str:
    return _MODE


def set_mode(value: str) -> None:
    global _MODE
    _MODE = parse_mode(value)


def tcb_policy() -> Any:
    """The TCB policy RedPill's platform is held to; ValueError when the setting does not parse."""
    import kubetee_tdx_quote as shared
    try:
        return shared.parse_policy(os.environ.get(TCB_POLICY_ENV))
    except ValueError as error:  # the shared parser names its own setting
        raise ValueError(str(error).replace(shared.POLICY_ENV, TCB_POLICY_ENV)) from None


def assert_from_env() -> str:
    """Raise unless the settings are readable; run by kubetee-entrypoint.sh before LiteLLM starts.

    Enforce also needs the pinned quote, key custody and release signature libraries and the Sigstore trust root:
    without them every answer would be refused.
    """
    if os.environ.get(REMOVED_ENV) is not None:
        raise RuntimeError(f"{REMOVED_ENV} was replaced by {MODE_ENV}=off|observe|enforce; unset it")
    value = parse_mode(os.environ.get(MODE_ENV))
    if value != "off":
        import kubetee_tdx_quote as shared
        tcb_policy()
        shared.collateral_url()
        if value == "enforce":
            shared.assert_library()
            import kubetee_redpill_evidence
            kubetee_redpill_evidence.assert_library()
            import kubetee_redpill_release
            kubetee_redpill_release.assert_library()
    return f"{MODE_ENV}={value}"


# Set while a health call on a RedPill row runs (redpill_tee). SERVER_PROBE: the background health probe, whose
# answer never reaches a client: it passes the transport untouched in every mode. CALLER_PROBE: a caller's
# /health/test_connection, whose answer is returned to that caller: untouched in observe only; in enforce it is
# checked like any request (provider.aci_verified, receipt verified, uncovered calls refused).
SERVER_PROBE: Final = "server"
CALLER_PROBE: Final = "caller"
PROBE: Final[contextvars.ContextVar[str | None]] = contextvars.ContextVar("kubetee_redpill_receipts_probe", default=None)


def _passes_as_probe(enforce: bool) -> bool:
    kind = PROBE.get()
    return kind == SERVER_PROBE or (kind == CALLER_PROBE and not enforce)

# What the check of a session record found. Never the outcome of a request.
SESSION_MATCHES: Final = "session_record_matches"
SESSION_MISMATCH: Final = "session_record_mismatch"
SESSION_UNCHECKED: Final = "session_record_unchecked"

# Outcomes: one counter each. Only the first two are a pass.
PASSED: Final = "receipt_and_quote_verified_workload_matches_signed_release"
PASSED_NEW_IDENTITY: Final = "receipt_and_quote_verified_workload_matches_signed_release_identity_changed"
PASSES: Final = (PASSED, PASSED_NEW_IDENTITY)
WORKLOAD_NOT_COMPARED: Final = "receipt_and_quote_verified_evidence_consistent_workload_not_compared"
WORKLOAD_DIFFERS: Final = "workload_differs_from_signed_release"
WORKLOAD_UNSIGNED: Final = "workload_has_no_signed_release"
QUOTE_UNCHECKED: Final = "quote_unchecked"  # the quote could not be checked
QUOTE_INVALID: Final = "quote_invalid"
QUOTE_TCB_REFUSED: Final = "quote_tcb_refused"
EVIDENCE_CONTRADICTORY: Final = "evidence_contradictory"
EVIDENCE_UNCHECKED: Final = "evidence_unchecked"  # the quote verified; its evidence could not be checked
NOT_APPLICABLE: Final = "not_applicable_status"  # RedPill answered an error status: no receipt is expected
OUTCOMES: Final = (
    PASSED,
    PASSED_NEW_IDENTITY,
    WORKLOAD_NOT_COMPARED,
    WORKLOAD_DIFFERS,
    WORKLOAD_UNSIGNED,
    QUOTE_UNCHECKED,
    QUOTE_INVALID,
    QUOTE_TCB_REFUSED,
    EVIDENCE_CONTRADICTORY,
    EVIDENCE_UNCHECKED,
    NOT_APPLICABLE,
    "not_covered",  # a request the transport cannot capture (sync client, an endpoint without receipts)
    "unexpected_status",  # a success status other than 200, or a redirect: no receipt is checked for it
    "capture_incomplete",  # the body was not read to its end, or arrived content-encoded
    "receipt_id_missing",
    "receipt_fetch_failed",
    "fetch_queue_full",
    "keyset_unknown",
    "verifier_shutdown",
    "receipt_malformed",
    "attestation_failed",
    "tls_key_not_attested",
    "keyset_mismatch",
    "signature_invalid",
    "receipt_mismatch",  # receipt id, method, endpoint or model differ from the request
    "served_at_out_of_window",
    "request_hash_mismatch",
    "response_hash_mismatch",
    "upstream_not_required",
    "upstream_not_verified",
    "verifier_backlog",
    "verifier_error",
)
# What a check of the gateway's quote, then of its evidence, then of the release it runs, found, and the outcome each
# gives a request whose receipt passed. Each is checked only when the one before it passed.
QUOTE_VERIFIED: Final = "quote_verified_workload_unchecked"
EVIDENCE_CONSISTENT: Final = "evidence_consistent"
RELEASE_MATCHES: Final = "workload_matches_signed_release"
RELEASE_MATCHES_NEW_IDENTITY: Final = "workload_matches_signed_release_identity_changed"
RELEASE_NOT_COMPARED: Final = "workload_not_compared"
RELEASE_PASSES: Final = (RELEASE_MATCHES, RELEASE_MATCHES_NEW_IDENTITY)
_REQUEST_OUTCOMES: Final = {RELEASE_MATCHES: PASSED, RELEASE_MATCHES_NEW_IDENTITY: PASSED_NEW_IDENTITY,
                            RELEASE_NOT_COMPARED: WORKLOAD_NOT_COMPARED, WORKLOAD_DIFFERS: WORKLOAD_DIFFERS,
                            WORKLOAD_UNSIGNED: WORKLOAD_UNSIGNED, EVIDENCE_CONTRADICTORY: EVIDENCE_CONTRADICTORY,
                            EVIDENCE_UNCHECKED: EVIDENCE_UNCHECKED, QUOTE_UNCHECKED: QUOTE_UNCHECKED,
                            QUOTE_INVALID: QUOTE_INVALID, QUOTE_TCB_REFUSED: QUOTE_TCB_REFUSED}

_log: Final = logging.getLogger("kubetee.redpill_receipts")
RECEIPT_PATH: Final = "/v1/aci/receipts/"


class _HideReceiptRequests(logging.Filter):
    """httpx logs each request's URL at INFO; a receipt URL carries the receipt id. Drop those lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        return not any(isinstance(arg, httpx.URL) and arg.host in HOSTS and arg.path.startswith(RECEIPT_PATH)
                       for arg in args)


_HIDE_RECEIPT_REQUESTS: Final = _HideReceiptRequests()
if not any(isinstance(existing, _HideReceiptRequests) for existing in logging.getLogger("httpx").filters):
    logging.getLogger("httpx").addFilter(_HIDE_RECEIPT_REQUESTS)
_counts: Final[Counter[str]] = Counter()
_labels: Final[set[str]] = set()
MAX_MODEL_LABELS: Final = 64


class Rejected(Exception):
    """A check failed. ``outcome`` is one of ``OUTCOMES``; ``reason`` is fixed text, never request content."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason


# --- metrics and the log line -------------------------------------------------------------------------------

def _prometheus_counter() -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    name = "kubetee_redpill_receipt_outcomes"
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    if existing is not None:
        return existing
    return PromCounter(name, "RedPill receipt verification outcomes (observe or enforce).", ("model", "outcome"))


_prometheus: Final = _prometheus_counter()


def record(model: str | None, outcome: str, reason: str) -> None:
    """Count the outcome and write one line: model, outcome and reason only."""
    if outcome not in OUTCOMES:
        outcome, reason = "verifier_error", "unknown outcome"
    _counts[outcome] += 1
    # The model comes from the row (LiteLLM writes the deployment's model into the body); the character set
    # keeps a log line on one line and the metric label printable even so.
    label = model if isinstance(model, str) and MODEL_LABEL.fullmatch(model) else "unknown"
    if label not in _labels:
        # Rows fix the model today; a wildcard row would pass the client's name through, so cap the set.
        if len(_labels) >= MAX_MODEL_LABELS:
            label = "other"
        else:
            _labels.add(label)
    if _prometheus is not None:
        try:
            _prometheus.labels(model=label, outcome=outcome).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass
    level = logging.INFO if outcome in (*PASSES, NOT_APPLICABLE) else logging.WARNING
    _log.log(level, "redpill receipt: model=%s outcome=%s reason=%s mode=%s",
             label, outcome, reason, _MODE)


def outcome_counts() -> dict[str, int]:
    return dict(_counts)


def _check_counter(name: str, text: str, labels: tuple[str, ...] = ("outcome",)) -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    if existing is not None:
        return existing
    return PromCounter(name, text, labels)


_prometheus_quote: Final = _check_counter(
    "kubetee_redpill_gateway_quote_checks", "Checks of the TDX quote in RedPill's gateway attestation, by outcome.")
_prometheus_evidence: Final = _check_counter(
    "kubetee_redpill_gateway_evidence_checks", "Checks of the evidence in RedPill's gateway attestation, by outcome.")
_prometheus_release: Final = _check_counter(
    "kubetee_redpill_gateway_release_checks", "Comparisons of RedPill's gateway with its signed release, by outcome.")
_prometheus_session: Final = _check_counter(
    "kubetee_redpill_session_record_checks", "Checks of the session records RedPill's receipts name, by outcome.")


_prometheus_phala: Final = _check_counter(
    "kubetee_phala_gateway_checks", "Checks of Phala's gateway and of what it serves about its answers, by outcome.",
    ("check", "outcome"))


def _count_phala(what: str, outcome: str) -> None:
    if _prometheus_phala is not None:
        try:
            _prometheus_phala.labels(check=what, outcome=outcome).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass


def _record_check(what: str, counter: Any, check: QuoteCheck | EvidenceCheck | ReleaseCheck | SessionCheck,
                  *good: str, host: str = HOST) -> None:
    level = logging.INFO if check.outcome in good else logging.WARNING
    if host != HOST:
        _count_phala(what, check.outcome)
        _log.log(level, "phala %s: outcome=%s reason=%s", what, check.outcome, check.reason)
        return
    if counter is not None:
        try:
            counter.labels(outcome=check.outcome).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass
    _log.log(level, "redpill %s: outcome=%s reason=%s mode=%s", what, check.outcome, check.reason, _MODE)


# --- strict JSON and RFC 8785 ---------------------------------------------------------------------------------

def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate member")
        result[key] = value
    return result


def _no_constant(_: str) -> Any:
    raise ValueError("NaN or Infinity")


def _loads(body: str | bytes, **hooks: Any) -> Any:
    """``json.loads``, where nesting too deep to parse is malformed input (``ValueError``) like any other."""
    try:
        return json.loads(body, **hooks)
    except RecursionError:
        raise ValueError("nested too deeply") from None


def parse_json(body: bytes) -> Any:
    """Strict JSON: UTF-8, no duplicate members, no NaN/Infinity."""
    return _loads(body.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_no_constant)


_MAX_SAFE_INTEGER: Final = (1 << 53) - 1
_SHORT_ESCAPES: Final = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _jcs_string(text: str) -> str:
    out = ['"']
    for char in text:
        if char in _SHORT_ESCAPES:
            out.append(_SHORT_ESCAPES[char])
        elif ord(char) < 0x20:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def _jcs(value: Any, out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        if abs(value) > _MAX_SAFE_INTEGER:
            raise ValueError("integer outside the JavaScript safe range")
        out.append(str(value))
    elif isinstance(value, float):
        # ACI documents hold integers only; a fraction would need ECMAScript number formatting.
        raise ValueError("non-integer number")
    elif isinstance(value, str):
        out.append(_jcs_string(value))
    elif isinstance(value, list):
        out.append("[")
        for index, item in enumerate(value):
            if index:
                out.append(",")
            _jcs(item, out)
        out.append("]")
    elif isinstance(value, dict):
        out.append("{")
        for index, key in enumerate(sorted(value, key=lambda name: name.encode("utf-16-be"))):
            if index:
                out.append(",")
            out.append(_jcs_string(key))
            out.append(":")
            _jcs(value[key], out)
        out.append("}")
    else:
        raise ValueError(f"cannot canonicalize {type(value).__name__}")


def jcs(value: Any) -> bytes:
    """RFC 8785 canonical JSON of a parsed document (integers only)."""
    out: list[str] = []
    try:
        _jcs(value, out)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    return "".join(out).encode("utf-8")  # a lone surrogate raises: not valid JSON text either


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- gateway attestation --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class QuoteCheck:
    """What checking the gateway's quote found: a ``QUOTE_`` outcome, fixed or library text, and the registers."""

    outcome: str
    reason: str
    registers: dict[str, str] | None = field(default=None, repr=False, compare=False)  # only of a verified quote


@dataclass(frozen=True)
class EvidenceCheck:
    """What checking the evidence against a verified quote found: an ``EVIDENCE_`` outcome and fixed text."""

    outcome: str
    reason: str
    workload: Any = field(default=None, repr=False, compare=False)  # kubetee_redpill_evidence.Workload, if consistent


@dataclass(frozen=True)
class ReleaseCheck:
    """What comparing the workload with RedPill's signed release found: an outcome above and public values."""

    outcome: str
    reason: str


@dataclass(frozen=True)
class SessionCheck:
    """What checking a session record found: a ``SESSION_`` outcome and text without request content."""

    outcome: str
    reason: str
    upstream: dict[str, Any] | None = field(default=None, repr=False, compare=False)  # stated_upstream, if it matches


NOT_YET_CHECKED: Final = QuoteCheck(QUOTE_UNCHECKED, "the TDX quote was not checked")
EVIDENCE_NOT_YET_CHECKED: Final = EvidenceCheck(EVIDENCE_UNCHECKED, "the evidence was not checked")
RELEASE_NOT_YET_CHECKED: Final = ReleaseCheck(RELEASE_NOT_COMPARED, "the workload was not compared")


@dataclass(frozen=True)
class GatewayAttestation:
    keyset_digest: str
    receipt_keys: dict[str, bytes]  # key_id -> raw Ed25519 public key
    tls_spki_sha256: frozenset[str]  # for the host that was asked
    not_after: int
    attested_at: float
    valid_until: float
    raw_quote: bytes = field(default=b"", repr=False)
    report_data: bytes = b""  # what the quote's REPORTDATA must be
    document: dict[str, Any] | None = field(default=None, repr=False, compare=False)  # dropped once it is checked
    quote: QuoteCheck = NOT_YET_CHECKED
    evidence: EvidenceCheck = EVIDENCE_NOT_YET_CHECKED
    release: ReleaseCheck = RELEASE_NOT_YET_CHECKED
    checked_at: float = 0.0  # when the checks that found the three results above ended
    first_attested_at: float | None = None  # earliest fresh attestation of this keyset by this cache

    @property
    def check(self) -> QuoteCheck | EvidenceCheck | ReleaseCheck:
        """What decides a request whose receipt passed: the first of the three checks that did not, or the last."""
        if self.quote.outcome != QUOTE_VERIFIED:
            return self.quote
        return self.release if self.evidence.outcome == EVIDENCE_CONSISTENT else self.evidence

    @property
    def current_since(self) -> float:
        return self.attested_at if self.first_attested_at is None else self.first_attested_at

    @property
    def settled_at(self) -> float:
        """When its checks ended, from which every pause before a new attestation counts."""
        return max(self.attested_at, self.checked_at)

    def retry_due(self, now: float) -> bool:
        """The quote, its evidence or the release comparison did not pass, and long enough ago to try again.

        Counted from the end of the checks: a collateral fetch that failed during it is then past its own retry pause
        (``COLLATERAL_RETRY_S``), so every new attestation also asks for the collateral again.
        """
        return self.check.outcome not in RELEASE_PASSES and now - self.settled_at >= QUOTE_RETRY_AFTER




def report_data(keyset_digest: str, nonce_hex: str) -> bytes:
    statement = (
        f'{{"keyset_digest":"{keyset_digest}","nonce":"{nonce_hex}","purpose":"{REPORT_DATA_PURPOSE}"}}'
    )
    return hashlib.sha256(statement.encode("utf-8")).digest() + bytes(32)


def quote_report_data(quote_hex: str) -> bytes:
    """REPORTDATA read from a TDX v4 quote's TD report body. The quote's signature is not checked here."""
    try:
        raw = bytes.fromhex(quote_hex)
    except (TypeError, ValueError) as error:
        raise Rejected("attestation_failed", "quote is not hex") from error
    if len(raw) < TDX_V4_REPORT_DATA.stop:
        raise Rejected("attestation_failed", "quote too short")
    if int.from_bytes(raw[0:2], "little") != TDX_QUOTE_V4 or int.from_bytes(raw[4:8], "little") != TDX_TEE_TYPE:
        raise Rejected("attestation_failed", "quote is not a TDX v4 quote")
    return raw[TDX_V4_REPORT_DATA]


def _hex_field(value: object, size: int, what: str) -> bytes:
    if not isinstance(value, str) or len(value) != 2 * size:
        raise Rejected("attestation_failed", f"{what} is not {size} hex bytes")
    try:
        return bytes.fromhex(value)
    except ValueError as error:
        raise Rejected("attestation_failed", f"{what} is not {size} hex bytes") from error


def verify_attestation(body: bytes, nonce_hex: str, now: float, host: str = HOST) -> GatewayAttestation:
    """The keyset the quote's REPORTDATA binds to our nonce, and the TLS keys it lists for ``host``.

    Bytes only: ``check_quote`` verifies the quote and compares its REPORTDATA again.
    """
    if not HEX64.fullmatch(nonce_hex):
        raise Rejected("attestation_failed", "nonce is not 32 hex bytes")
    try:
        document = parse_json(body)
        attestation = document["attestation"]
        keyset = attestation["workload_keyset"]
        evidence = attestation["evidence"]
        if not isinstance(keyset, dict) or not isinstance(evidence, dict):
            raise TypeError("keyset or evidence is not an object")
        digest = "sha256:" + sha256_hex(jcs(keyset))
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
        raise Rejected("attestation_failed", "attestation document malformed") from error
    if document.get("api_version") != API_VERSION:
        raise Rejected("attestation_failed", "api_version is not aci/1")
    if attestation.get("tee_type") != "tdx":
        raise Rejected("attestation_failed", "tee_type is not tdx")
    if document.get("workload_keyset_digest") != digest:
        raise Rejected("attestation_failed", "served keyset digest differs from the keyset")
    expected = report_data(digest, nonce_hex)
    if (
        str(attestation.get("report_data", "")).lower() != expected[:32].hex()
        or str(evidence.get("quote_report_data", "")).lower() != expected.hex()
    ):
        raise Rejected("attestation_failed", "report_data does not bind the keyset and nonce")
    if quote_report_data(str(evidence.get("quote", ""))) != expected:
        raise Rejected("attestation_failed", "quote REPORTDATA does not bind the keyset and nonce")
    not_after = keyset.get("not_after")
    if isinstance(not_after, bool) or not isinstance(not_after, int) or not_after <= now:
        raise Rejected("attestation_failed", "keyset expired or has no not_after")
    receipt_keys: dict[str, bytes] = {}
    for key in keyset.get("receipt_signing_keys") or []:
        if not isinstance(key, dict) or key.get("algo") != "ed25519" or not isinstance(key.get("key_id"), str):
            raise Rejected("attestation_failed", "receipt key is not an ed25519 key with a key_id")
        receipt_keys[key["key_id"]] = _hex_field(key.get("public_key"), 32, "receipt public_key")
    if not receipt_keys:
        raise Rejected("attestation_failed", "keyset has no receipt key")
    tls = frozenset(
        str(key.get("spki_sha256", "")).lower()
        for key in keyset.get("tls_public_keys") or []
        if isinstance(key, dict) and key.get("domain") == host and HEX64.fullmatch(str(key.get("spki_sha256", "")).lower())
    )
    if not tls:
        raise Rejected("attestation_failed", f"keyset lists no TLS key for {host}")
    return GatewayAttestation(
        keyset_digest=digest, receipt_keys=receipt_keys, tls_spki_sha256=tls, not_after=not_after,
        attested_at=now, valid_until=min(now + GATEWAY_TTL, float(not_after)),
        raw_quote=bytes.fromhex(evidence["quote"]), report_data=expected, document=attestation,
    )


# How a refusal of kubetee_tdx_quote counts here. The two collateral outcomes say nothing about the quote; an
# outcome not listed is a refusal of the quote.
_SHARED_OUTCOMES: Final = {
    "tcb_policy": QUOTE_TCB_REFUSED, "collateral_unavailable": QUOTE_UNCHECKED, "collateral_expired": QUOTE_UNCHECKED,
}
_collateral: Any = None


def _own_collateral(shared: Any) -> Any:
    """A collateral cache only RedPill's quotes use, apart from the one KubeTEE's own backends are verified with."""
    global _collateral
    if _collateral is None:
        _collateral = shared.CollateralCache()
    return _collateral


async def check_quote(raw_quote: bytes, expected: bytes, now: float, collateral: Any = None) -> QuoteCheck:
    """Verify the gateway's quote and that the verified quote carries ``expected``. Raises only on cancellation."""
    try:
        import kubetee_tdx_quote as shared
        await asyncio.to_thread(shared.library)  # its first import loads a compiled extension from disk
        policy = tcb_policy()
    except ImportError:
        return QuoteCheck(QUOTE_UNCHECKED, "the TDX quote library is not installed")
    except Exception as error:  # noqa: BLE001 -- a policy that does not parse (refused at start) or a broken library
        return QuoteCheck(QUOTE_UNCHECKED, f"quote check not possible ({type(error).__name__})")
    try:
        verified = await shared.verify(raw_quote, now, policy, collateral or _own_collateral(shared))
    except shared.QuoteRejected as refused:
        return QuoteCheck(_SHARED_OUTCOMES.get(refused.outcome, QUOTE_INVALID), f"{refused.outcome}: {refused.reason}")
    except Exception as error:  # noqa: BLE001 -- not a verdict on the quote
        return QuoteCheck(QUOTE_UNCHECKED, f"quote check failed ({type(error).__name__})")
    if verified.report_data != expected:
        return QuoteCheck(QUOTE_INVALID, "REPORTDATA of the verified quote does not bind the keyset and nonce")
    return QuoteCheck(QUOTE_VERIFIED, f"TCB {verified.tcb_status}, evaluation {verified.tcb_evaluation_data_number}, "
                                      f"{len(verified.advisory_ids)} advisories; workload identity not checked",
                      verified.registers())


async def check_evidence(document: dict[str, Any] | None, registers: dict[str, str] | None) -> EvidenceCheck:
    """Check the attestation's evidence against the registers of its verified quote. Raises only on cancellation."""
    if document is None or registers is None:
        return EVIDENCE_NOT_YET_CHECKED
    try:
        import kubetee_redpill_evidence as evidence
        found = await asyncio.to_thread(evidence.check, document, registers)
    except ImportError:
        return EvidenceCheck(EVIDENCE_UNCHECKED, "the evidence module is not installed")
    except evidence.Contradiction as contradiction:
        return EvidenceCheck(EVIDENCE_CONTRADICTORY, str(contradiction))
    except evidence.Incomplete as incomplete:
        return EvidenceCheck(EVIDENCE_UNCHECKED, str(incomplete))
    except Exception as error:  # noqa: BLE001 -- not a verdict on the evidence
        return EvidenceCheck(EVIDENCE_UNCHECKED, f"evidence check failed ({type(error).__name__})")
    return EvidenceCheck(EVIDENCE_CONSISTENT, found.describe(), found)


_releases: Any = None  # for HOST
_other_releases: Final[dict[str, Any]] = {}


def _releases_for(host: str, release: Any) -> Any:
    """What the releases say, per host: a release signs one TLS key for each."""
    global _releases
    if host != HOST:
        return _other_releases.setdefault(host, release.Releases(host))
    if _releases is None:
        _releases = release.Releases(HOST)
    return _releases


async def check_release(workload: Any, registers: dict[str, str] | None, tls_keys: frozenset[str],
                        host: str = HOST) -> ReleaseCheck:
    """Compare what consistent evidence names with the signed release. Raises only on cancellation."""
    if workload is None or registers is None:
        return RELEASE_NOT_YET_CHECKED
    try:
        import kubetee_redpill_release as release
        found = await _releases_for(host, release).check(release.Running(
            compose_hash=workload.compose_hash, app_id=workload.app_id, commit=workload.commit, images=workload.images,
            kms_root=workload.kms_root, kms_ca=workload.kms_ca, os_image_hash=workload.os_image_hash,
            registers=registers, tls_keys=tls_keys))
    except ImportError:
        return ReleaseCheck(RELEASE_NOT_COMPARED, "the release module is not installed")
    except Exception as error:  # noqa: BLE001 -- not a verdict on the workload
        return ReleaseCheck(RELEASE_NOT_COMPARED, f"release check failed ({type(error).__name__})")
    return ReleaseCheck(found.outcome, found.reason)


# --- receipt --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Expectation:
    receipt_id: str
    endpoint: str
    model: str | None
    request_sha256: str
    response_sha256: str
    connection_spki_sha256: str | None
    sent_at: float
    now: float


@dataclass(frozen=True)
class VerifiedReceipt:
    session_id: str
    served_at: int


def _ed25519_ok(public_key: bytes, signature: bytes, message: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True


def _events(receipt: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    log = receipt.get("event_log")
    if not isinstance(log, list):
        raise Rejected("receipt_malformed", "event_log is not a list")
    return [event for event in log if isinstance(event, dict) and event.get("type") == kind]


def _body_hash(receipt: dict[str, Any], kind: str, expected_hex: str, outcome: str) -> None:
    events = _events(receipt, kind)
    if len(events) != 1:
        raise Rejected(outcome, f"receipt must have one {kind} event")
    if events[0].get("body_hash") != f"sha256:{expected_hex}":
        raise Rejected(outcome, f"{kind} body hash differs from the captured bytes")


def verify_receipt(body: bytes, gateway: GatewayAttestation, expected: Expectation) -> VerifiedReceipt:
    connection = expected.connection_spki_sha256
    if connection is None:
        raise Rejected("tls_key_not_attested", "connection TLS key not captured")
    if connection not in gateway.tls_spki_sha256:
        raise Rejected("tls_key_not_attested", "connection TLS key is not in the attested keyset")
    # The request must have been sent while this keyset was attested as current: no later than its last fresh
    # attestation's ``valid_until`` (``GATEWAY_TTL`` after it, never past ``not_after``), so a keyset RedPill has
    # rotated away from stops covering new requests within the TTL. How long the stream then ran does not matter;
    # a request sent before the keyset's first attestation is covered for one row timeout (long streams).
    earliest = gateway.current_since - MAX_STREAM_SECONDS - SERVED_AT_SKEW
    if not earliest <= expected.sent_at < min(gateway.valid_until, gateway.not_after):
        raise Rejected("attestation_failed", "request not sent while this keyset was attested as current")
    try:
        receipt = parse_json(body)
    except (ValueError, UnicodeDecodeError) as error:
        raise Rejected("receipt_malformed", "receipt is not JSON") from error
    if not isinstance(receipt, dict):
        raise Rejected("receipt_malformed", "receipt is not an object")
    signature_hex = receipt.pop("signature", None)
    if not isinstance(signature_hex, str) or not re.fullmatch(r"[0-9a-f]{128}", signature_hex):
        raise Rejected("receipt_malformed", "receipt signature is not 64 hex bytes")
    if receipt.get("workload_keyset_digest") != gateway.keyset_digest:
        raise Rejected("keyset_mismatch", "receipt names another keyset than the attested one")
    key_id = receipt.get("key_id")
    public_key = gateway.receipt_keys.get(key_id) if isinstance(key_id, str) else None
    if public_key is None:
        raise Rejected("signature_invalid", "receipt key is not in the attested keyset")
    try:
        signed = jcs(receipt)
    except (ValueError, UnicodeEncodeError) as error:
        raise Rejected("receipt_malformed", "receipt cannot be canonicalized") from error
    if not _ed25519_ok(public_key, bytes.fromhex(signature_hex), signed):
        raise Rejected("signature_invalid", "receipt signature does not verify")
    if receipt.get("api_version") != API_VERSION:
        raise Rejected("receipt_mismatch", "receipt api_version is not aci/1")
    if receipt.get("receipt_id") != expected.receipt_id:
        raise Rejected("receipt_mismatch", "receipt id differs from the response header")
    if receipt.get("method") != "POST" or receipt.get("endpoint") != expected.endpoint:
        raise Rejected("receipt_mismatch", "receipt method or endpoint differs from the request")
    if expected.model is not None and receipt.get("model") != expected.model:
        raise Rejected("receipt_mismatch", "receipt model differs from the request")
    served_at = receipt.get("served_at")
    if isinstance(served_at, bool) or not isinstance(served_at, int):
        raise Rejected("receipt_malformed", "served_at is not an integer")
    if not expected.sent_at - SERVED_AT_SKEW <= served_at <= expected.now + SERVED_AT_SKEW:
        raise Rejected("served_at_out_of_window", "served_at is not near the request time")
    if served_at >= gateway.not_after:
        raise Rejected("served_at_out_of_window", "served_at is past the keyset's not_after")
    _body_hash(receipt, "request.received", expected.request_sha256, "request_hash_mismatch")
    _body_hash(receipt, "response.returned", expected.response_sha256, "response_hash_mismatch")
    upstream = _events(receipt, "upstream.verified")
    if len(upstream) != 1:
        raise Rejected("upstream_not_verified", "receipt must have one upstream.verified event")
    if upstream[0].get("required") is not True:
        raise Rejected("upstream_not_required", "upstream.verified is not required")
    if upstream[0].get("result") != "verified":
        raise Rejected("upstream_not_verified", "upstream.verified result is not verified")
    session_id = upstream[0].get("session_id")
    if not isinstance(session_id, str) or not SESSION_ID.fullmatch(session_id):
        raise Rejected("upstream_not_verified", "upstream.verified session_id is not a SHA-256 digest")
    return VerifiedReceipt(session_id=session_id, served_at=served_at)


# --- fetching (public attestation; the receipt with the row's own key) ----------------------------------------

def _ssl_context() -> ssl.SSLContext:
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3  # tee.redpill.ai serves TLS 1.3 (checked 2026-12-17)
    return context


# Loaded once at import, not on the event loop per fetch. Used only for the attestation and receipt fetches;
# the TLS key of each request's own connection is read by that request's transport.
_FETCH_SSL: Final = _ssl_context()
@dataclass
class _Fetcher:
    loop: asyncio.AbstractEventLoop
    client: httpx.AsyncClient
    # Receipt fetches, by host: a burst queues here, not in the pool, and one gateway never waits for the other.
    slots: dict[str, asyncio.Semaphore]


_fetcher: _Fetcher | None = None


def _close_replaced(old: _Fetcher) -> None:
    """Close a client left behind by another event loop, on that loop when it still runs."""
    if old.client.is_closed or old.loop.is_closed():
        return  # a closed loop's connections are gone with it
    if old.loop.is_running():
        asyncio.run_coroutine_threadsafe(old.client.aclose(), old.loop)
    # A stopped loop cannot be resumed from inside another running one: its client is dropped unclosed.


_closed = False  # set by shutdown(): no new fetch client after the process began to stop


def _current() -> _Fetcher:
    """One reused client for the fetches, per event loop (a client's connections belong to one loop)."""
    global _fetcher
    if _closed:
        raise Rejected("verifier_shutdown", "the gateway is shutting down")
    loop = asyncio.get_running_loop()
    if _fetcher is None or _fetcher.loop is not loop or _fetcher.client.is_closed:
        if _fetcher is not None and _fetcher.loop is not loop:
            _close_replaced(_fetcher)
        pool = len(HOSTS) * (FETCH_CONCURRENCY + SESSION_CONCURRENCY + 1)
        _fetcher = _Fetcher(loop, httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(
                verify=_FETCH_SSL, limits=httpx.Limits(max_connections=pool, max_keepalive_connections=pool)),
            timeout=FETCH_TIMEOUT, base_url=ORIGIN, follow_redirects=False,
        ), {host: asyncio.Semaphore(FETCH_CONCURRENCY) for host in HOSTS})
    return _fetcher


def _client() -> httpx.AsyncClient:
    return _current().client


async def aclose() -> None:
    """Close the fetch client (process shutdown through the overlay's ASGI lifespan, tests)."""
    global _fetcher
    if _fetcher is not None:
        old, _fetcher = _fetcher, None
        if old.loop is asyncio.get_running_loop():
            await old.client.aclose()
        else:
            _close_replaced(old)


def _at(host: str, path: str) -> str:
    """What to ask ``_get`` for: a path of RedPill's host, or the address on another host of the service."""
    return path if host == HOST else f"https://{host}{path}"


async def _get(path: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    async with _client().stream("GET", path, headers=headers) as response:
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > MAX_DOCUMENT_BYTES:
                raise httpx.ReadError("document larger than the limit")
            chunks.append(chunk)
        return response.status_code, b"".join(chunks)


async def fetch_attestation(nonce_hex: str, host: str = HOST) -> bytes:
    try:
        status, body = await _get(_at(host, f"/v1/aci/attestation?nonce={nonce_hex}"))
    except httpx.HTTPError as error:
        raise Rejected("attestation_failed", f"attestation fetch failed ({type(error).__name__})") from error
    if status != 200:
        raise Rejected("attestation_failed", f"attestation fetch status {status}")
    return body


_fetch_failures: Final[Counter[str]] = Counter()


def _fetch_failure_counter() -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    name = "kubetee_redpill_receipt_fetch_failures"
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    if existing is not None:
        return existing
    return PromCounter(name, "RedPill receipt fetches that failed, by HTTP status or error class "
                       "(429 is the row key's rate limit).", ("status",))


_prometheus_fetch: Final = _fetch_failure_counter()
_refresh_failures: Final[Counter[str]] = Counter()


def _refresh_failure_counter() -> Any:
    name = "kubetee_redpill_attestation_refresh_failures"
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name + "_total")
    if existing is not None:
        return existing
    return PromCounter(name, "RedPill gateway attestation refreshes that failed (fetch or verification).")


_prometheus_refresh: Final = _refresh_failure_counter()


def _refresh_failed(host: str = HOST) -> None:
    if host != HOST:
        _count_phala("gateway attestation", "attestation_failed")
        return
    _refresh_failures["failed"] += 1
    if _prometheus_refresh is not None:
        try:
            _prometheus_refresh.inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass


def refresh_failure_count() -> int:
    return _refresh_failures["failed"]


def _fetch_failed(status: str, host: str = HOST) -> None:
    if host != HOST:
        _count_phala("receipt fetch", status)
        return
    _fetch_failures[status] += 1
    if _prometheus_fetch is not None:
        try:
            _prometheus_fetch.labels(status=status).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass


def fetch_failure_counts() -> dict[str, int]:
    return dict(_fetch_failures)


@contextlib.asynccontextmanager
async def _slot(host: str) -> AsyncIterator[None]:
    """One of the host's ``FETCH_CONCURRENCY`` receipt fetch slots, held for one GET; not free in time is a queue refusal."""
    slots = _current().slots[host]
    try:
        await asyncio.wait_for(slots.acquire(), FETCH_QUEUE_SECONDS)
    except asyncio.TimeoutError as error:
        raise Rejected("fetch_queue_full", "no receipt fetch slot free in time") from error
    try:
        yield
    finally:
        slots.release()


async def fetch_receipt(receipt_id: str, api_key: str, host: str = HOST) -> bytes:
    """The signed receipt; a 404 (not yet written) is retried after a pause spent outside any fetch slot."""
    status = 0
    for delay in RECEIPT_FETCH_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        async with _slot(host):
            status, body = await _fetch_once(receipt_id, api_key, host)
        if status == 200:
            return body
        _fetch_failed(str(status), host)
        if status != 404:
            break
    raise Rejected("receipt_fetch_failed", f"receipt fetch status {status}")


async def _fetch_once(receipt_id: str, api_key: str, host: str) -> tuple[int, bytes]:
    try:
        return await _get(_at(host, f"{RECEIPT_PATH}{receipt_id}"), {"Authorization": f"Bearer {api_key}"})
    except httpx.PoolTimeout as error:  # not a RedPill failure: our own pool had no connection free
        raise Rejected("fetch_queue_full", "fetch connection pool exhausted") from error
    except httpx.HTTPError as error:
        _fetch_failed(type(error).__name__, host)
        raise Rejected("receipt_fetch_failed", f"receipt fetch failed ({type(error).__name__})") from error


class AttestationCache:
    """One verified attestation of ``host``, reused until ``valid_until``; a failure is retried after a pause."""

    def __init__(self, fetch: Callable[[str], Awaitable[bytes]] | None = None,
                 clock: Callable[[], float] = time.time,
                 quote_check: Callable[[bytes, bytes, float], Awaitable[QuoteCheck]] | None = None,
                 host: str = HOST) -> None:
        self._host = host
        self._where = () if host == HOST else (host,)  # HOST is every function's own default
        self._fetch = fetch or functools.partial(fetch_attestation, host=host)
        self._quote_check = quote_check
        self._clock = clock
        self._value: GatewayAttestation | None = None
        self._failure: Rejected | None = None
        self._retry_at = 0.0
        self._lock: asyncio.Lock | None = None
        self._retrying = False  # a background retry of an earlier keyset is running
        self._attested: dict[str, GatewayAttestation] = {}  # last attestation per keyset, while a stream may need it
        self._refused = False  # the last attestation this cache checked did not pass

    def clear(self) -> None:
        self._value, self._failure, self._retry_at = None, None, 0.0
        self._retrying = self._refused = False
        self._attested.clear()

    async def for_keyset(self, digest: object) -> GatewayAttestation:
        """The current attestation, or the last one of ours for ``digest``.

        A long stream's receipt can name the keyset that was current when it was sent, after the cache has moved
        on. That attestation covers only requests sent before its ``valid_until`` (``verify_receipt``), so the
        receipt's choice of keyset cannot stretch an old keyset past the time it was attested as current.
        """
        named = digest if isinstance(digest, str) else None
        earlier = self._retained(named)
        try:
            current = await self.get()
            if named is not None and named != current.keyset_digest and (
                    earlier is None or self._clock() >= earlier.valid_until):
                # A keyset we have not attested, or whose last attestation is past valid_until: RedPill rotated, or
                # replicas behind tee.redpill.ai serve different keysets. Attest again (public endpoint, at most
                # once per UNKNOWN_KEYSET_REFRESH seconds); a fresh attestation of that keyset replaces the kept one.
                current = await self.get(refresh_older_than=UNKNOWN_KEYSET_REFRESH)
                earlier = self._retained(named)
            elif named != current.keyset_digest and earlier is not None and earlier.retry_due(self._clock()):
                # It did not pass all its checks. RedPill may answer with this keyset again (replicas) or no longer
                # have it (a rotation), so an enforced request does not wait for the attempt.
                self._retry_in_background()
        except Rejected:
            # The refresh failed (counted in get). A keyset we attested earlier still covers a request sent while it
            # was current: verify_receipt holds it to valid_until and not_after, as on the success path.
            if earlier is not None:
                return earlier
            raise
        if named is None or named == current.keyset_digest:
            return current
        if earlier is not None:
            return earlier
        raise Rejected("keyset_unknown", "receipt names a keyset this gateway has not attested")

    async def known_refusal(self) -> tuple[str, str] | None:
        """Why the answer to a request sent now would be refused, if that is known already. For enforce.

        While the last checked attestation is one that did not pass, this attests again when that is due: otherwise
        nothing would, once no request is sent. A gateway not checked yet is not a known refusal.
        """
        if not self._refused:
            return None
        try:
            check = (await self.get()).check
        except Rejected as rejected:
            return rejected.outcome, rejected.reason
        outcome = _REQUEST_OUTCOMES[check.outcome]
        return None if outcome in PASSES else (outcome, check.reason)

    def _retry_in_background(self) -> None:
        """One attestation at a time, a pause after the last one ended; its result serves later receipts."""
        if self._retrying or self._usable(QUOTE_RETRY_AFTER) is not None:
            return

        async def attest() -> None:
            try:
                await self.get(refresh_older_than=QUOTE_RETRY_AFTER)
            except Rejected:
                pass  # counted in get
            finally:
                self._retrying = False

        self._retrying = True
        if not _in_background(attest):
            self._retrying = False

    def _usable(self, refresh_older_than: float | None = None) -> GatewayAttestation | None:
        """The current attestation, unless it expired, is due for a retry or is older than the caller accepts."""
        value, now = self._value, self._clock()
        if value is None or now >= value.valid_until or value.retry_due(now) or (
                refresh_older_than is not None and now - value.settled_at >= refresh_older_than):
            return None
        return value

    def _retained(self, digest: str | None) -> GatewayAttestation | None:
        earlier = self._attested.get(digest) if digest is not None else None
        return earlier if earlier is not None and self._clock() < _kept_until(earlier) else None

    async def get(self, refresh_older_than: float | None = None) -> GatewayAttestation:
        # Outside the lock: a request the current attestation covers does not wait for a refresh in progress.
        if (value := self._usable(refresh_older_than)) is not None:
            return value
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if (value := self._usable(refresh_older_than)) is not None:
                return value
            now = self._clock()
            if self._failure is not None and now < self._retry_at:
                raise self._failure
            nonce = secrets.token_hex(32)
            try:
                # Up to 0.3 s of Python for a document of MAX_DOCUMENT_BYTES: not on the event loop.
                value = await asyncio.to_thread(
                    verify_attestation, await self._fetch(nonce), nonce, now, *self._where)
            except Exception as error:  # noqa: BLE001 -- also a member of a form verify_attestation does not foresee
                rejected = error if isinstance(error, Rejected) else Rejected(
                    "attestation_failed", f"attestation check failed ({type(error).__name__})")
                # A current attestation that still covers requests is kept: only the refresh failed.
                self._value, self._failure, self._retry_at = self._usable(), rejected, now + ATTESTATION_RETRY_AFTER
                _refresh_failed(*self._where)
                raise rejected from error.__cause__
            check = await (self._quote_check or check_quote)(value.raw_quote, value.report_data, self._clock())
            _record_check("gateway quote", _prometheus_quote, check, QUOTE_VERIFIED, host=self._host)
            evidence, release = EVIDENCE_NOT_YET_CHECKED, RELEASE_NOT_YET_CHECKED
            if check.outcome == QUOTE_VERIFIED:
                evidence = await check_evidence(value.document, check.registers)
                _record_check("gateway evidence", _prometheus_evidence, evidence, EVIDENCE_CONSISTENT,
                              host=self._host)
            if evidence.outcome == EVIDENCE_CONSISTENT:
                release = await check_release(evidence.workload, check.registers, value.tls_spki_sha256, *self._where)
                _record_check("gateway release", _prometheus_release, release, *RELEASE_PASSES, host=self._host)
            value = replace(value, quote=check, evidence=evidence, release=release, document=None,
                            checked_at=self._clock())
            self._refused = value.check.outcome not in RELEASE_PASSES
            previous = self._attested.get(value.keyset_digest)
            if previous is not None and now < _kept_until(previous):
                value = replace(value, first_attested_at=previous.current_since)
            self._value, self._failure = value, None
            self._attested = {digest: earlier for digest, earlier in self._attested.items() if now < _kept_until(earlier)}
            self._attested[value.keyset_digest] = value
            while len(self._attested) > 8:
                self._attested.pop(next(iter(self._attested)))
            return value


def _kept_until(attestation: GatewayAttestation) -> float:
    """A request sent before ``valid_until`` may run one row timeout, then wait for its receipt."""
    return min(attestation.valid_until + MAX_STREAM_SECONDS + SERVED_AT_SKEW, float(attestation.not_after))


ATTESTATIONS: Final = AttestationCache()  # of HOST
_PHALA_ATTESTATIONS: Final = AttestationCache(host=PHALA_HOST)


def attestations(host: str) -> AttestationCache:
    return ATTESTATIONS if host == HOST else _PHALA_ATTESTATIONS


# --- the session record a receipt names -----------------------------------------------------------------------

async def fetch_session(session_id: str, host: str = HOST) -> tuple[int, bytes]:
    return await _get(_at(host, f"/v1/aci/sessions/{session_id}"))


CLAIMS: Final = ("tee_attested", "tcb_up_to_date", "no_unattested_accelerators", "os_known_good",
                 "serving_software_known_good", "model_weights_provenance")
SCOPES: Final = ("evidence_scope", "trust_boundary")  # each verifier names it its own way


def _stated(value: object) -> str | None:
    return value if isinstance(value, str) and MODEL_LABEL.fullmatch(value) else None


def stated_upstream(document: dict[str, Any]) -> dict[str, Any]:
    """The upstream a session record names, the verifier the provider used for it, and what that verifier claims.

    A claim reads ``status:source``: ``asserted:hardware_proven`` where the provider says a quote proves it,
    ``asserted:verifier_derived`` where its verifier concluded it, ``unknown`` where nobody claims it. ``scope`` is
    what the evidence is about, in the verifier's own word: ``model_instance``, or a router in front of the model.
    """
    claims = document.get("claims")
    claims = claims if isinstance(claims, dict) else {}
    extra = claims.get("extra")
    extra = extra if isinstance(extra, dict) else {}
    stated: dict[str, str] = {}
    for name in CLAIMS:
        claim = claims.get(name)
        if isinstance(claim, dict) and (status := _stated(claim.get("status"))) is not None:
            source = _stated(claim.get("source"))
            stated[name] = status if source is None else f"{status}:{source}"
    return {"name": _stated(document.get("upstream_name")), "verifier_id": _stated(document.get("verifier_id")),
            "scope": next((scope for key in SCOPES if (scope := _stated(extra.get(key))) is not None), None),
            "claims": stated}


def check_session(session_id: str, body: bytes) -> SessionCheck:
    """Whether ``body`` is the record ``session_id`` names, and holds the evidence its digest names."""
    try:
        document = parse_json(body)
        named = sha256_hex(jcs(document))
    except ValueError:
        return SessionCheck(SESSION_UNCHECKED, "the session record is not JSON this gateway can canonicalize")
    if named != session_id:
        return SessionCheck(SESSION_MISMATCH, "the served record is not the one the receipt names")
    try:
        if document["api_version"] != API_VERSION:
            return SessionCheck(SESSION_UNCHECKED, "the session record has another version than aci/1")
        media, marker, data = document["evidence"]["data"].partition(";base64,")
        if not (media.startswith("data:") and marker):
            raise ValueError("not a base64 data URI")
        evidence = base64.b64decode(data, validate=True)
        stated = document["evidence"]["digest"]
    except (LookupError, TypeError, ValueError, AttributeError):
        return SessionCheck(SESSION_UNCHECKED, "the session record's evidence is missing or malformed")
    if stated != "sha256:" + sha256_hex(evidence):
        return SessionCheck(SESSION_MISMATCH, "the record's evidence is not the one its digest names")
    upstream = stated_upstream(document)
    return SessionCheck(SESSION_MATCHES, f"session {session_id}, upstream {upstream['name'] or 'unknown'}, verifier "
                                         f"{upstream['verifier_id'] or 'unknown'}; its claims are the provider's, "
                                         "not checked", upstream)


class SessionRecords:
    """Checks each session record of ``host`` once, in the background, within bounds.

    ``note``: no request waits for it. A session over a bound is not queued: the next receipt that names it starts
    its check. ``read`` is for a client that asked what the record says: it waits for the check.
    """

    def __init__(self, fetch: Callable[[str], Awaitable[tuple[int, bytes]]] | None = None,
                 clock: Callable[[], float] = time.monotonic, host: str = HOST) -> None:
        self._host = host
        self._fetch = fetch or functools.partial(fetch_session, host=host)
        self._clock = clock
        self._found: dict[str, SessionCheck] = {}  # the last result of every session in _retry_at
        self._ended: dict[str, asyncio.Event] = {}  # of every session in _running
        self._retry_at: dict[str, float] = {}  # session id: when it may be checked again (never, once it matched)
        self._running: set[str] = set()
        self._started: deque[float] = deque(maxlen=SESSION_CHECKS_PER_MINUTE)

    def clear(self) -> None:
        for kept in (self._retry_at, self._running, self._started, self._found, self._ended):
            kept.clear()

    def note(self, session_id: str) -> None:
        """A verified receipt names this session: start its check if it is due. Returns at once."""
        now = self._clock()
        if session_id in self._running or now < self._retry_at.get(session_id, now):
            return
        if len(self._running) >= SESSION_CONCURRENCY or (
                len(self._started) == SESSION_CHECKS_PER_MINUTE and now - self._started[0] < 60):
            return
        self._running.add(session_id)
        self._ended[session_id] = asyncio.Event()
        if _in_background(lambda: self._run(session_id)):
            self._started.append(now)
        else:
            self._stopped(session_id)

    def _stopped(self, session_id: str) -> None:
        self._running.discard(session_id)
        if (ended := self._ended.pop(session_id, None)) is not None:
            ended.set()

    async def read(self, session_id: str) -> SessionCheck:
        """The result for this session: the kept one, or that of a check started, or joined, now."""
        while True:
            self.note(session_id)
            ended = self._ended.get(session_id)
            if ended is None and session_id in self._retry_at:
                return self._found[session_id]
            if ended is None and len(self._running) >= SESSION_CONCURRENCY:
                ended = next(iter(self._ended.values()), None)  # a place becomes free
            if ended is None:
                return SessionCheck(SESSION_UNCHECKED, "too many session records were read in the last minute")
            await ended.wait()

    async def _run(self, session_id: str) -> None:
        try:
            check = await self._check(session_id)
            self._retry_at.pop(session_id, None)
            while len(self._retry_at) >= MAX_SESSIONS:
                oldest = next(iter(self._retry_at))
                del self._retry_at[oldest], self._found[oldest]
            self._found[session_id] = check
            # The id is a hash of the record, so a match holds for good.
            matched = check.outcome == SESSION_MATCHES
            self._retry_at[session_id] = float("inf") if matched else self._clock() + SESSION_RETRY_AFTER
            _record_check("session record", _prometheus_session, check, SESSION_MATCHES, host=self._host)
        finally:
            self._stopped(session_id)

    async def _check(self, session_id: str) -> SessionCheck:
        try:
            status, body = await self._fetch(session_id)
            if status != 200:
                return SessionCheck(SESSION_UNCHECKED, f"session record fetch status {status}")
            # Up to tens of milliseconds of pure Python for the largest records: not on the event loop.
            return await asyncio.to_thread(check_session, session_id, body)
        except Exception as error:  # noqa: BLE001 -- not a verdict on the record
            return SessionCheck(SESSION_UNCHECKED, f"session record check failed ({type(error).__name__})")


SESSIONS: Final = SessionRecords()  # of HOST
_PHALA_SESSIONS: Final = SessionRecords(host=PHALA_HOST)


def sessions(host: str) -> SessionRecords:
    return SESSIONS if host == HOST else _PHALA_SESSIONS


# --- capture --------------------------------------------------------------------------------------------------

@dataclass
class Capture:
    endpoint: str
    model: str | None
    stream: bool
    request_sha256: str
    sent_at: float
    status: int | None = None
    receipt_id: str | None = None
    connection_spki_sha256: str | None = None
    content_encoding: str | None = None
    completed: bool = False
    host: str = HOST
    sent: bool = True  # False: no connection was made, so no server had the request
    # What the check of its receipt found (``result``): the last three only of a receipt that verified.
    checked: tuple[str, str] | None = None
    receipt: dict[str, Any] | None = field(default=None, repr=False)
    keyset_digest: str | None = None
    session_id: str | None = None
    checking: asyncio.Task[Any] | None = field(default=None, repr=False)  # the check that sets them
    ended: asyncio.Event = field(default_factory=asyncio.Event, repr=False)  # no more of the body comes
    _hasher: Any = field(default_factory=hashlib.sha256)

    def update(self, chunk: bytes) -> None:
        self._hasher.update(chunk)

    @property
    def response_sha256(self) -> str:
        return self._hasher.hexdigest()


def peer_spki_sha256(response: httpx.Response) -> str | None:
    """SHA-256 of the TLS peer certificate's SubjectPublicKeyInfo, from the connection the response came on."""
    stream = response.extensions.get("network_stream")
    get_extra = getattr(stream, "get_extra_info", None)
    ssl_object = get_extra("ssl_object") if callable(get_extra) else None
    der = ssl_object.getpeercert(binary_form=True) if ssl_object is not None else None
    if not der:
        return None
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    spki = x509.load_der_x509_certificate(der).public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return sha256_hex(spki)


def _request_fields(body: bytes) -> tuple[str | None, bool]:
    """The upstream model and the stream flag; nothing else of the body is kept."""
    try:
        document = _loads(body)
    except (ValueError, UnicodeDecodeError):
        return None, False
    if not isinstance(document, dict):
        return None, False
    model = document.get("model")
    return (model if isinstance(model, str) else None), document.get("stream") is True


def with_aci_verified(body: bytes) -> bytes:
    """Enforce mode: ask RedPill for attested serving only. A body that is not a JSON object is refused."""
    document = json.loads(body)
    if not isinstance(document, dict):
        raise Rejected("verifier_error", "request body is not a JSON object")
    provider = document.get("provider")
    if provider is None:
        provider = {}
    if not isinstance(provider, dict):
        raise Rejected("verifier_error", "request provider field is not an object")
    document["provider"] = {**provider, "aci_verified": True}
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _named_keyset(body: bytes) -> object:
    try:
        document = parse_json(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return document.get("workload_keyset_digest") if isinstance(document, dict) else None


async def verify_capture(capture: Capture, api_key: str, cache: AttestationCache | None = None,
                         receipt_fetch: Callable[[str, str], Awaitable[bytes]] | None = None,
                         clock: Callable[[], float] = time.time) -> tuple[str, str]:
    """(outcome, reason) for a captured exchange. Never raises."""
    try:
        if capture.status is not None and capture.status >= 400:
            return NOT_APPLICABLE, f"status {capture.status}"
        if capture.status != 200:
            return "unexpected_status", f"status {capture.status}"
        if not capture.completed:
            return "capture_incomplete", "response body not read to its end"
        if capture.content_encoding not in (None, "", "identity"):
            return "capture_incomplete", "response arrived content-encoded"
        if not capture.receipt_id:
            return "receipt_id_missing", "no x-receipt-id header"
        if not RECEIPT_ID.fullmatch(capture.receipt_id):
            return "receipt_malformed", "x-receipt-id has an unexpected form"
        if receipt_fetch is None:
            receipt_fetch = fetch_receipt if capture.host == HOST else functools.partial(fetch_receipt, host=capture.host)
        body = await receipt_fetch(capture.receipt_id, api_key)
        gateway = await (cache or attestations(capture.host)).for_keyset(_named_keyset(body))
        receipt = verify_receipt(body, gateway, Expectation(
            receipt_id=capture.receipt_id, endpoint=capture.endpoint, model=capture.model,
            request_sha256=capture.request_sha256, response_sha256=capture.response_sha256,
            connection_spki_sha256=capture.connection_spki_sha256, sent_at=capture.sent_at, now=clock(),
        ))
        capture.receipt, capture.keyset_digest = parse_json(body), gateway.keyset_digest
        capture.session_id = receipt.session_id
        sessions(capture.host).note(receipt.session_id)
    except Rejected as rejected:
        return rejected.outcome, rejected.reason
    except Exception as error:  # noqa: BLE001 -- observe mode never lets the verifier reach the request
        return "verifier_error", type(error).__name__
    return _REQUEST_OUTCOMES[gateway.check.outcome], gateway.check.reason


# --- background verification (observe) -----------------------------------------------------------------------

_pending: Final[set[asyncio.Task[Any]]] = set()


async def _verify_and_keep(capture: Capture, api_key: str) -> None:
    capture.checked = await verify_capture(capture, api_key)


async def _verify_and_record(capture: Capture, api_key: str) -> None:
    try:
        await _verify_and_keep(capture, api_key)
    except asyncio.CancelledError:
        record(capture.model, "verifier_shutdown", "cancelled at shutdown")
        raise
    record(capture.model, *capture.checked)


def _start(work: Callable[[], Awaitable[None]], capture: Capture) -> tuple[str, str] | None:
    """Run the check of a captured exchange as a task; or why it cannot run."""
    if _stopping:
        return "verifier_shutdown", "the gateway is shutting down"
    if len(_pending) >= MAX_PENDING:
        return "verifier_backlog", "too many verifications in flight"
    try:
        capture.checking = task = asyncio.get_running_loop().create_task(work())  # type: ignore[arg-type]
    except RuntimeError:
        return "verifier_error", "no running event loop"
    _pending.add(task)
    task.add_done_callback(_pending.discard)
    return None


def schedule(capture: Capture, api_key: str) -> None:
    """Verify after the client has its answer; the task is never awaited by the request."""
    if (refused := _start(lambda: _verify_and_record(capture, api_key), capture)) is not None:
        capture.checked = refused
        record(capture.model, *refused)


async def result(capture: Capture, api_key: str, seconds: float) -> tuple[str, str] | None:
    """(outcome, reason) of the check of this exchange's receipt, made once: the one that runs already, or one
    started now. None when it does not end in ``seconds``; it goes on. For a client that asked for the evidence:
    a check started here ends with a client that hangs up.
    """
    own = capture.checked is None and capture.checking is None
    if own:
        capture.checked = _start(lambda: _verify_and_keep(capture, api_key), capture)
    if capture.checked is None and capture.checking is not None:
        try:
            await asyncio.wait({capture.checking}, timeout=max(seconds, 0))
        except asyncio.CancelledError:
            if own:
                capture.checking.cancel()
            raise
    return capture.checked


async def check_connection(capture: Capture) -> tuple[str, str]:
    """(outcome, reason) for an exchange without a receipt (an error status): was the request sent to a gateway
    that passes every check, over a TLS key its attested keyset lists?"""
    try:
        gateway = await attestations(capture.host).get()
        if capture.connection_spki_sha256 not in gateway.tls_spki_sha256:
            return "tls_key_not_attested", "connection TLS key is not in the attested keyset"
        if not capture.sent_at < min(gateway.valid_until, gateway.not_after):
            return "attestation_failed", "request not sent while this keyset was attested as current"
    except Rejected as rejected:
        return rejected.outcome, rejected.reason
    return _REQUEST_OUTCOMES[gateway.check.outcome], gateway.check.reason


_closing: Final[set[asyncio.Task[Any]]] = set()  # streams reading their last bytes after the consumer closed them
_stopping = False


def _in_background(work: Callable[[], Awaitable[None]]) -> bool:
    """Run ``work()`` off the request path; False when it cannot (no loop, or the process is stopping)."""
    if _stopping:
        return False
    try:
        task = asyncio.get_running_loop().create_task(work())  # type: ignore[arg-type]
    except RuntimeError:
        return False
    _closing.add(task)
    task.add_done_callback(_closing.discard)
    return True


def _in_flight() -> list[asyncio.Task[Any]]:
    """Background tasks of the running loop; tasks of a loop that has closed can never finish and are dropped."""
    loop = asyncio.get_running_loop()
    for tasks in (_pending, _closing):
        for task in list(tasks):
            if task.get_loop() is not loop and task.get_loop().is_closed():
                tasks.discard(task)
    return [task for task in _pending | _closing if task.get_loop() is loop and not task.done()]


async def drain() -> None:
    """Wait for the background closes and verifications in flight on this loop (tests, shutdown)."""
    while tasks := _in_flight():
        await asyncio.gather(*tasks, return_exceptions=True)


SHUTDOWN_SECONDS: Final = 5.0


async def shutdown() -> None:
    """Process shutdown (the overlay's ASGI lifespan): stop new checks, give those in flight a moment, then cancel
    the rest (recorded ``verifier_shutdown``) and close the fetch client; no client is opened after this."""
    global _stopping, _closed
    _stopping = True
    try:
        await asyncio.wait_for(drain(), SHUTDOWN_SECONDS)
    except asyncio.TimeoutError:
        left = _in_flight()
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
    _closed = True
    await aclose()


def _reopen() -> None:
    """Tests: undo shutdown()."""
    global _stopping, _closed
    _stopping = _closed = False


# --- streams --------------------------------------------------------------------------------------------------

class ObservedStream(httpx.AsyncByteStream):
    """Passes every chunk on at once; hashes it; schedules verification once the body has ended.

    Completeness is decided in the read path, never inferred: the body is complete only when the inner stream
    raised ``StopAsyncIteration``. A read that raised (a broken connection, a cancelled task) marks the capture
    failed for good, and it is recorded ``capture_incomplete`` without any receipt fetch.

    The OpenAI SDK stops reading a stream at ``[DONE]`` and closes the response without reading its end. Only
    then, or when a non-stream body has delivered its whole ``Content-Length``, does close read what is left (at
    most ``DRAIN_BYTES`` within ``DRAIN_SECONDS``: after ``[DONE]`` that is just the end of the body), in a
    background task, so the close returns at once even when RedPill holds the end of the body. A consumer
    that closes in the middle of an answer (a client that went away) gets the connection closed at once, so
    RedPill stops generating, and the capture stays incomplete.
    """

    def __init__(self, inner: httpx.AsyncByteStream, capture: Capture, on_done: Callable[[Capture], None],
                 content_length: int | None = None) -> None:
        self._inner = inner
        self._capture = capture
        self._on_done = on_done
        self._content_length = content_length
        self._iterator: AsyncIterator[bytes] | None = None
        self._read = 0
        self._tail = b""
        self._failed = False
        self._done = False

    def _finish(self) -> None:
        if not self._done:
            self._done = True
            self._capture.ended.set()
            self._on_done(self._capture)

    async def _next(self) -> bytes | None:
        """The next chunk, None at the end of the body; a read that raises marks the capture failed."""
        assert self._iterator is not None
        try:
            chunk = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._capture.completed = not self._failed
            return None
        except BaseException:
            self._failed = True
            raise
        self._capture.update(chunk)
        self._read += len(chunk)
        self._tail = (self._tail + chunk)[-64:]
        return chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self._iterator = self._inner.__aiter__()
        while (chunk := await self._next()) is not None:
            yield chunk
        self._finish()

    def _at_end(self) -> bool:
        """Whether the body has delivered all of its content, so only its end is left to read."""
        if self._content_length is not None:
            return self._read >= self._content_length
        return self._capture.stream and SSE_DONE_TAIL.search(self._tail) is not None

    async def _drain(self) -> None:
        read = 0
        while (chunk := await self._next()) is not None:
            read += len(chunk)
            if read > DRAIN_BYTES:
                self._failed = True
                self._capture.completed = False
                return

    async def aclose(self) -> None:
        if (self._iterator is not None and not self._capture.completed and not self._failed
                and not self._done and self._at_end()):
            # Only the end of the body is left, and RedPill may hold it a moment: read it off the request path.
            if not _in_background(self._drain_then_close):
                await self._drain_then_close()
            return
        await self._close_now()

    async def _drain_then_close(self) -> None:
        try:
            await asyncio.wait_for(self._drain(), DRAIN_SECONDS)
        except asyncio.CancelledError:  # shutdown: not complete
            self._failed = True
            self._capture.completed = False
            raise
        except Exception:  # noqa: BLE001 -- a timeout or a broken read (_next marked it): not complete
            self._failed = True
            self._capture.completed = False
        finally:
            await self._close_now()

    async def _close_now(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._finish()


class ReceiptVerificationFailed(httpx.TransportError):
    """Enforce mode: a stream whose receipt did not verify ends with this instead of its final events."""


def _sse_holds(event: bytes) -> bool:
    """An SSE event to withhold until verification: ``[DONE]``, or a chunk with a non-null ``usage``."""
    for line in event.splitlines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return True
        try:
            document = _loads(payload)
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(document, dict) and document.get("usage") is not None:
            return True
    return False


class EnforcedStream(httpx.AsyncByteStream):
    """Content events pass at once; the usage event, all after it and ``[DONE]`` wait for the receipt."""

    _SEPARATOR = re.compile(rb"\r\n\r\n|\n\n|\r\r")

    def __init__(self, inner: httpx.AsyncByteStream, capture: Capture,
                 verify: Callable[[Capture], Awaitable[tuple[str, str]]]) -> None:
        self._inner = inner
        self._capture = capture
        self._verify = verify
        self._recorded = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        pending = b""
        held: list[bytes] = []
        async for chunk in self._inner:
            self._capture.update(chunk)
            pending += chunk
            while (match := self._SEPARATOR.search(pending)) is not None:
                event, pending = pending[:match.end()], pending[match.end():]
                if held or _sse_holds(event):
                    held.append(event)
                else:
                    yield event
        if pending:
            held.append(pending)
        self._capture.completed = True
        self._capture.ended.set()
        outcome, reason = await self._verify(self._capture)
        self._recorded = True
        record(self._capture.model, outcome, reason)
        if outcome not in PASSES:
            raise ReceiptVerificationFailed("upstream receipt verification failed")
        for event in held:
            yield event

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._capture.ended.set()
            if not self._recorded:
                self._recorded = True
                record(self._capture.model, "capture_incomplete", "stream closed before its end")


# --- transports -----------------------------------------------------------------------------------------------

# Not "could not be verified": to an error with these words LiteLLM adds advice about encrypted content of the Responses API.
_FAILED_BODY: Final = json.dumps({"error": {
    "message": "The upstream provider's signed receipt for this response did not pass this gateway's check.",
    "type": "upstream_attestation_error", "code": "upstream_receipt_unverified",
}}).encode()

_NOT_SENT_BODY: Final = json.dumps({"error": {
    "message": "The upstream provider's attestation did not pass this gateway's check. The request was not sent to it.",
    "type": "upstream_attestation_error", "code": "upstream_attestation_unverified",
}}).encode()


def _refusal(request: httpx.Request, body: bytes = _FAILED_BODY) -> httpx.Response:
    return httpx.Response(502, headers={"content-type": "application/json", "x-should-retry": "false"},
                          content=body, request=request)


def _content_length(response: httpx.Response) -> int | None:
    value = response.headers.get("content-length")
    return int(value) if value is not None and value.isdigit() else None


def _covered(request: httpx.Request) -> bool:
    return request.method == "POST" and request.url.host in HOSTS and request.url.path in COVERED_PATHS


def _uncovered_upstream_call(request: httpx.Request) -> bool:
    """A call to RedPill that carries no checked receipt (anything but listing models)."""
    return request.url.host == HOST and not (request.method == "GET" and request.url.path == "/v1/models")


_NOT_SENT: Final = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class ReceiptCapturingTransport(httpx.AsyncHTTPTransport):
    """The RedPill rows' async transport: captures each covered exchange and verifies its receipt.

    ``on_demand`` (the Phala rows, only with KUBETEE_PROVIDER_EVIDENCE=on): captures, and leaves the receipt until a
    client asks for the evidence. ``note``: told of every covered request, sent or not (``Capture.sent``), with the
    key its receipt is read with (kubetee_aci_evidence).
    """

    def __init__(self, *args: Any, api_key: str | None = None, enforce: bool | None = None, on_demand: bool = False,
                 note: Callable[[Capture, str], None] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._api_key = api_key or ""
        self._on_demand = on_demand
        self._note = note
        self._enforce = _MODE == "enforce" if enforce is None else enforce

    async def _verify(self, capture: Capture) -> tuple[str, str]:
        capture.checked = await verify_capture(capture, self._api_key)
        return capture.checked

    def _known_refusal(self) -> Awaitable[tuple[str, str] | None]:
        return ATTESTATIONS.known_refusal()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if _passes_as_probe(self._enforce):  # a health call: no capture, no receipt fetch, no change
            return await super().handle_async_request(request)
        if not _covered(request):
            if _uncovered_upstream_call(request):
                record(None, "not_covered", "endpoint without a checked receipt")
                if self._enforce:
                    return _refusal(request)
            return await super().handle_async_request(request)
        body = await request.aread()
        if self._enforce:
            refusal = await self._known_refusal()
            if refusal is not None:
                record(_request_fields(body)[0], refusal[0], f"{refusal[1]}; refused before it was sent")
                self._note_not_sent(request, body)
                return _refusal(request, _NOT_SENT_BODY)
            try:
                body = with_aci_verified(body)
            except (Rejected, ValueError, RecursionError):
                model, _ = _request_fields(body)
                record(model, "verifier_error", "request body cannot carry provider.aci_verified")
                self._note_not_sent(request, body)
                return _refusal(request)
            headers = httpx.Headers(request.headers)
            headers.pop("content-length", None)
            request = httpx.Request(request.method, request.url, headers=headers, content=body,
                                    extensions=request.extensions)
        # The receipt hashes the body as RedPill returns it: ask for no content coding.
        request.headers["Accept-Encoding"] = "identity"
        model, stream = _request_fields(body)
        capture = Capture(endpoint=request.url.path, model=model, stream=stream, host=request.url.host,
                          request_sha256=sha256_hex(body), sent_at=time.time())
        try:
            response = await super().handle_async_request(request)
        except BaseException as error:
            capture.sent = not isinstance(error, _NOT_SENT)
            if self._note is not None:
                self._note(capture, self._api_key)  # the request may have reached a server whose key we did not see
            raise
        if self._note is not None:
            self._note(capture, self._api_key)
        capture.status = response.status_code
        capture.receipt_id = response.headers.get("x-receipt-id")
        capture.content_encoding = response.headers.get("content-encoding")
        try:
            capture.connection_spki_sha256 = peer_spki_sha256(response)
        except Exception:  # noqa: BLE001 -- recorded below as an unattested connection
            capture.connection_spki_sha256 = None
        if not self._enforce:
            response.stream = ObservedStream(response.stream, capture, self._captured, _content_length(response))
            return response
        if response.status_code >= 400:
            # An error answer carries no content to vouch for; the client gets the error.
            response.stream = ObservedStream(response.stream, capture, lambda done: record(
                done.model, NOT_APPLICABLE, f"status {done.status}"))
            return response
        if response.status_code != 200:
            await response.aclose()
            record(capture.model, "unexpected_status", f"status {response.status_code}")
            return _refusal(request)
        if stream:
            response.stream = EnforcedStream(response.stream, capture, self._verify)
            return response
        return await self._hold(request, response, capture)

    def _note_not_sent(self, request: httpx.Request, body: bytes) -> None:
        """No server had it: the list of the call's exchanges is whole without it."""
        if self._note is not None:
            model, stream = _request_fields(body)
            self._note(Capture(endpoint=request.url.path, model=model, stream=stream, host=request.url.host,
                               request_sha256=sha256_hex(body), sent_at=time.time(), sent=False), self._api_key)

    def _captured(self, capture: Capture) -> None:
        if not self._on_demand:
            schedule(capture, self._api_key)

    async def _hold(self, request: httpx.Request, response: httpx.Response, capture: Capture) -> httpx.Response:
        chunks: list[bytes] = []
        try:
            async for chunk in response.stream:
                capture.update(chunk)
                chunks.append(chunk)
            capture.completed = True
        finally:
            await response.aclose()
        outcome, reason = await self._verify(capture)
        record(capture.model, outcome, reason)
        if outcome not in PASSES:
            return _refusal(request)
        headers = [(name, value) for name, value in response.headers.multi_items()
                   if name.lower() not in ("content-length", "transfer-encoding")]
        return httpx.Response(response.status_code, headers=headers, content=b"".join(chunks),
                              request=request, extensions={
                                  key: value for key, value in response.extensions.items()
                                  if key in ("http_version", "reason_phrase")})


class UncoveredSyncTransport(httpx.HTTPTransport):
    """The RedPill rows' sync transport. The proxy serves through async clients; a sync call is not covered."""

    def __init__(self, *args: Any, enforce: bool | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._enforce = _MODE == "enforce" if enforce is None else enforce

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if _covered(request) and not _passes_as_probe(self._enforce):
            model, _ = _request_fields(request.read())
            record(model, "not_covered", "sync client: receipt not captured")
            if self._enforce:
                return _refusal(request)
        return super().handle_request(request)


BYPASS_ENV: Final = "EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER"


def assert_installed(build_client: Callable[..., Any], litellm_params: Any) -> None:
    """The RedPill client the guard builds matches the mode (the capturing transport unless off); with enforce on,
    nothing bypasses it."""
    client = build_client(is_async=True, api_base=f"{ORIGIN}/v1", api_key="assert-installed",
                          litellm_params=litellm_params)
    try:
        capturing = isinstance(client._client._transport, ReceiptCapturingTransport)
        if capturing != (_MODE != "off"):
            raise RuntimeError(f"kubetee_redpill_receipts: RedPill client transport does not match {MODE_ENV}={_MODE}")
    finally:
        asyncio.run(client.close())
    bypass = os.environ.get(BYPASS_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    if bypass and _MODE == "enforce":
        raise RuntimeError(f"kubetee_redpill_receipts: {BYPASS_ENV} routes chat around the receipt transport")
    if bypass:
        _log.warning("redpill receipt: %s is set; chat requests bypass receipt capture", BYPASS_ENV)
