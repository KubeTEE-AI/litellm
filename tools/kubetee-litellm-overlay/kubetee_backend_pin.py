# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Backend evidence verification and connection key pinning for KubeTEE-hosted backends.

One setting, ``KUBETEE_BACKEND_PIN`` = ``off`` (default) | ``report`` | ``enforce``.

For every backend under KubeTEE's own inference domain the gateway keeps one verified result per evidence
epoch:

1. the backend's TDX quote is verified against Intel collateral and the TCB policy (``kubetee_tdx_quote``);
2. REPORTDATA of the verified quote equals SHA-256 of the statement the backend served, followed by 32 zero
   bytes (epoch form) or by the nonce that was sent (fresh form);
3. the statement names the digest of the served keyset (SHA-256 of its canonical JSON), and its epoch window
   holds now;
4. the registers of the verified quote pass the gateway's existing measurement checks
   (``kubetee_attestation._verify_backend_evidence``, unchanged): MRCONFIGID is compared with the values
   accepted for the backend, and MRTD and RTMR0-3 with an active record of the signed reference registry
   (or with the five configured register values). With neither a registry record nor all five configured
   values there is nothing to compare the launch registers with, and the evidence does not verify
   (``reference_unavailable``). The ``role`` the same function compares is a field of the document, not
   part of the quote;
5. the TLS public-key hashes of that keyset become the backend's pin set.

Two checks then use the result:

- the request check, in the router's pre-call step, once per attempt: is there a verified, current result
  for this deployment's backend;
- the connection check, on connections built from a TLS context created for the east-west CA file (there
  can be more than one such context; each carries the check): when the handshake completes, and again before application data is written, the
  SHA-256 of the peer certificate's SubjectPublicKeyInfo is compared with the pin set. A connection that
  reaches a backend without passing the request check (a health check, a router call kind without a
  pre-call step) starts the verification itself when one is due.

Not covered by the connection check, and why:

- a call whose parameters carry an ``ssl_verify`` other than the east-west CA file connects on another TLS
  context. The request check sees it on the deployment and ``check_call`` sees it on the merged parameters
  of the provider call, whichever side set it (``ssl_verify_override``): ``report`` records it, ``enforce``
  refuses the deployment (403, the router takes another) or the call (400). The refusal of a call ends the
  request: it is raised as the class the router neither retries nor hands to a fallback group, because
  the parameters travel with the request. ``check_call`` runs for asynchronous calls, which is how the
  gateway calls a provider;
- the gateway's evidence fetches (``kubetee_attestation._fetch_backend_evidence``, inside
  ``evidence_fetch_exemption``): they are how the pin set is built, they carry no request content, and the
  document they return is judged by what it proves, not by the connection it came over.

``report`` records both outcomes and changes nothing: verification runs behind the request, the request is
never held, altered or refused, and the connection check never raises. ``enforce`` waits (bounded) for a
first verification, refuses a deployment with no verified result so the router takes the next one, and
closes a connection whose key is outside the pin set before a request is written to it. Neither check acts
on a read: on HTTP/1.1, where a connection carries one exchange at a time, an answer that is being read is
read to its end. HTTP/2 is off unless ``litellm.http2`` or ``LITELLM_HTTP2`` turns it on; an HTTP/2
connection carries several exchanges, and a refused write closes it for all of them.

A result that cannot be renewed for a reason that says nothing against the backend (evidence or collateral
not reachable, no reference loaded, a document of the epoch that just ended) stays in use until it runs
out. Evidence that fails a check (quote, policy, REPORTDATA, statement, keyset, measurements) withdraws the
pin set at once. An answer that holds no TDX quote, and a verification that ends in an unexpected error,
count as evidence that could not be fetched: the last result stays until it runs out.

The evidence route of a backend is the ``api_base`` of the deployment in use: a row that moves (another
port) is followed at the next verification. A verification that a connection started takes it from the
router's deployment list, and tries the next ``api_base`` the list names for the host when a fetch failed.

Recorded: an in-memory and a Prometheus counter per check, backend host and outcome, and a log line with
the backend host, the outcome and a fixed-text reason. Never a prompt, a response, a key or evidence.

What to settle before ``enforce`` (``report`` gives the numbers):

- Connection settings in a request. ``enforce`` is meant to run with the gateway's refusal of connection
  settings in a request body (``ssl_verify``, client objects; a separate overlay module) in place: that
  refusal answers at the door, for every route. ``check_call`` here is the second line, for calls that
  reach a provider call with such a value.
- One hostname, several keys. A connection whose key is outside the pin set refuses the backend in the
  request check until a new verification, which is due RETRY_S (30 s) after the last attempt. Replicas
  behind one hostname whose keys are not all in the keyset each of them serves would therefore alternate
  between verified and refused. Gate: no ``key_mismatch`` outcome of the connection check in ``report``.
- TCB policy. The default accepts ``UpToDate`` only, and a ``tcb_policy`` refusal withdraws the pin set at
  once. When Intel publishes a TCB recovery, every platform that has not been updated becomes
  ``OutOfDate`` in the same collateral refresh, so every such backend is refused together. The lever is
  the policy, set before that day: ``allow_status`` with ``OutOfDate`` and a ``platform_grace_period_s``
  (the library accepts an out-of-date platform while the date of its TCB level plus the grace period has
  not passed; the QE has its own). The ``tcb_policy`` evidence outcome is the signal to watch. Changing
  the policy or the mode is a configuration change of the gateway, not something done at run time.
- A cold backend. In ``enforce`` a connection that passed no request check (a health check) is refused
  until the verification it started has finished: the first health check of a backend nothing has
  verified yet fails.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import contextvars
import datetime
import functools
import hashlib
import json
import logging
import os
import re
import ssl
import sys
import time
import weakref
from collections.abc import Iterator
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Final

MODE_ENV: Final = "KUBETEE_BACKEND_PIN"
MODES: Final = ("off", "report", "enforce")
STATEMENT_PURPOSE: Final = "kubetee.attestation.v1"

# Request and evidence outcomes.
VERIFIED: Final = "verified"
PENDING: Final = "pending"  # no verification has finished yet
EVIDENCE_OUTCOMES: Final = (
    VERIFIED,
    "evidence_unavailable",  # the evidence could not be fetched, or holds no TDX quote
    "quote_invalid",
    "tcb_policy",
    "td_debug",
    "td_attributes",
    "collateral_expired",
    "collateral_unavailable",
    "report_data_mismatch",
    "statement_invalid",
    "keyset_mismatch",
    "keyset_invalid",
    "nonce_mismatch",
    "epoch_stale",
    "measurement_mismatch",
    "reference_unavailable",  # no registry record and not all five register values to compare the quote with
)
# Connection outcomes.
KEY_PINNED: Final = "key_pinned"
KEY_MISMATCH: Final = "key_mismatch"
KEY_UNVERIFIED: Final = "key_unverified"  # no verified pin set when the connection was checked
NO_PEER_CERTIFICATE: Final = "no_peer_certificate"
CONNECTION_OUTCOMES: Final = (KEY_PINNED, KEY_MISMATCH, KEY_UNVERIFIED, NO_PEER_CERTIFICATE)
SSL_VERIFY_OVERRIDE: Final = "ssl_verify_override"  # the deployment names its own TLS trust: not on the checked context
REQUEST_OUTCOMES: Final = (*EVIDENCE_OUTCOMES, PENDING, KEY_MISMATCH, SSL_VERIFY_OVERRIDE, "check_failed")
# Outcomes that say nothing against the backend: the last verified result stays in use until it runs out,
# and none of them ever creates a pin set.
_UNAVAILABLE: Final = frozenset({"evidence_unavailable", "collateral_unavailable", "reference_unavailable", "epoch_stale"})
_LAUNCH_REGISTERS: Final = ("mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3")

EPOCH_GRACE_S: Final = 300.0  # a verified result is used this long past its epoch, while a refresh is tried
EPOCH_MAX_S: Final = 900.0  # an epoch window longer than this is refused
CLOCK_SKEW_S: Final = 60.0
FRESH_MAX_AGE_S: Final = 120.0  # a nonce-bound statement older than this is refused
RETRY_S: Final = 30.0  # a failed verification is not repeated for this long
EPOCH_RETRY_S: Final = 5.0  # ... except around an epoch change, where the next document is seconds away
VERIFY_TIMEOUT_S: Final = 20.0  # one fetch and verification
ENFORCE_WAIT_S: Final = 10.0  # the longest ``enforce`` holds a request for a first verification
REFUSED_STATUS: Final = 403  # the router retries the request on another deployment and skips this one
CALL_REFUSED_STATUS: Final = 400  # the call's own parameters are refused; no other deployment would differ
_MAX_BACKENDS: Final = 64
_LOG_EVERY_S: Final = 60.0
_METRIC: Final = "kubetee_backend_pin"

_HEX64: Final = re.compile(r"[0-9a-f]{64}\Z")
_NONCE: Final = _HEX64
_KEYSET_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")

_log: Final = logging.getLogger("kubetee.backend_pin")


def parse_mode(raw: str | None) -> str:
    """The mode a setting value names. Unset or empty is ``off``; anything else must be a mode."""
    if raw is None or raw == "":
        return "off"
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


class Rejected(Exception):
    """Evidence did not verify. ``outcome`` is one of EVIDENCE_OUTCOMES; ``reason`` is fixed text."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason


class BackendNotVerified(Exception):
    """``enforce``: the deployment's backend has no verified, current evidence. The router takes another."""

    def __init__(self, backend: str, outcome: str) -> None:
        super().__init__(f"backend {backend} is not verified ({outcome})")
        self.status_code = REFUSED_STATUS
        self.backend = backend
        self.outcome = outcome


class CallNotChecked(BackendNotVerified):
    """``enforce``: the parameters of this call select another TLS context than the checked one. The call's
    own parameters are at fault, so the status says a bad request: another deployment would get the same.

    ``check_call`` raises it as ``_call_refusal`` builds it, so that the refusal ends the request."""

    def __init__(self, backend: str, outcome: str) -> None:
        super().__init__(backend, outcome)
        self.status_code = CALL_REFUSED_STATUS


_FINAL_REFUSAL: type[CallNotChecked] | None = None


def _call_refusal(backend: str, outcome: str) -> CallNotChecked:
    """CallNotChecked in the one form the router ends a request on.

    The router hands a failed attempt to the group's retries and then to its fallback groups by the class
    of the error. A deliberate block (LiteLLM's ``GuardrailRaisedException``) is the class it does neither
    for, with or without ``fallbacks`` / ``default_fallbacks``: the parameters at fault travel with the
    request, so every other deployment and group would get them too. LiteLLM is imported here, on the
    first refusal, because this module loads before it.
    """
    global _FINAL_REFUSAL  # noqa: PLW0603 -- built once, on the first refusal
    if _FINAL_REFUSAL is None:
        from litellm.exceptions import GuardrailRaisedException

        class _CallRefused(CallNotChecked, GuardrailRaisedException):
            def __init__(self, backend: str, outcome: str) -> None:
                GuardrailRaisedException.__init__(
                    self,
                    guardrail_name="kubetee-backend-pin",
                    message=f"backend {backend} is not verified ({outcome})",
                    should_wrap_with_default_message=False,
                    status_code=CALL_REFUSED_STATUS,
                )
                self.backend = backend
                self.outcome = outcome

        _CallRefused.__name__ = _CallRefused.__qualname__ = CallNotChecked.__name__
        _FINAL_REFUSAL = _CallRefused
    return _FINAL_REFUSAL(backend, outcome)


class BackendKeyRefused(ssl.SSLCertVerificationError):
    """``enforce``: the connection's peer key is outside the backend's verified pin set."""


# --- lazy collaborators --------------------------------------------------------------------------------------

def _attestation() -> Any:
    import kubetee_attestation

    return kubetee_attestation


def _quotes() -> Any:
    import kubetee_tdx_quote

    return kubetee_tdx_quote


def _now() -> float:
    return time.time()


def own_backend(host: Any) -> bool:
    """True for a host under KubeTEE's own inference domain (the gateway's existing rule)."""
    return bool(host) and _attestation()._on_kubetee_inference_domain(host)  # noqa: SLF001 -- the shared rule


# --- recording -----------------------------------------------------------------------------------------------

_COUNTS: Final[Counter[tuple[str, str, str]]] = Counter()
_LOGGED: Final[dict[tuple[str, str, str], float]] = {}
_TIMING: Final[dict[str, float]] = {"request_checks": 0.0, "request_check_s": 0.0, "request_check_max_s": 0.0}
_prometheus_counter: Any = None


def _prometheus() -> Any:
    global _prometheus_counter
    if _prometheus_counter is None:
        try:
            from prometheus_client import REGISTRY
            from prometheus_client import Counter as PrometheusCounter

            found = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{_METRIC}_total")
            _prometheus_counter = found or PrometheusCounter(
                _METRIC,
                "Backend evidence and connection key checks, by check, backend host and outcome.",
                ["check", "backend", "outcome"],
            )
        except Exception:  # noqa: BLE001 -- no metrics library in this process: the in-memory counter stays
            _prometheus_counter = False
    return _prometheus_counter or None


def record(check: str, backend: str, outcome: str, reason: str = "") -> None:
    """Count one outcome and log it: the backend host, the outcome and a fixed-text reason, nothing else."""
    _COUNTS[(check, backend, outcome)] += 1
    counter: Final = _prometheus()
    if counter is not None:
        try:
            counter.labels(check=check, backend=backend, outcome=outcome).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure never reaches a request
            pass
    key: Final = (check, backend, outcome)
    at: Final = time.monotonic()
    last: Final = _LOGGED.get(key)
    if last is not None and at - last < _LOG_EVERY_S:
        return
    if len(_LOGGED) > 4 * _MAX_BACKENDS * len(REQUEST_OUTCOMES):
        _LOGGED.clear()
    _LOGGED[key] = at
    passed: Final = outcome in (VERIFIED, KEY_PINNED)
    _log.log(
        logging.INFO if passed else logging.WARNING,
        "kubetee backend pin: check=%s backend=%s outcome=%s reason=%s mode=%s",
        check,
        backend,
        outcome,
        reason or "-",
        _MODE,
    )


def outcome_counts() -> dict[tuple[str, str, str], int]:
    """(check, backend host, outcome) -> count, since the process started."""
    return dict(_COUNTS)


def timing() -> dict[str, float]:
    """Time the request check itself took, in seconds: count, total and maximum."""
    return dict(_TIMING)


# --- evidence verification -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Verified:
    """A verified evidence document: the pin set it carries and how long it stands."""

    pins: frozenset[str]
    epoch_id: str
    issued_at: float
    valid_until: float | None  # None for the fresh form, which names no window
    fresh: bool
    keyset_digest: str
    tcb: dict[str, Any] = field(default_factory=dict)
    # What the launch registers were compared with: "registry" (a record of the signed registry),
    # "registry-unsigned" (a record, with no registry key configured) or "configured" (the five values).
    reference: str = "registry"


class _DuplicateKey(ValueError):
    pass


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _tree(value: Any) -> Any:
    """The JSON value in the shape the gateway's canonical JSON takes (arrays as tuples)."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {key: _tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_tree(item) for item in value)
    raise TypeError(type(value).__name__)


def keyset_digest(keyset: Any) -> str:
    """``sha256:`` + SHA-256 of the keyset's canonical JSON, or Rejected when it has no canonical form."""
    import kubetee_binding

    try:
        canonical = kubetee_binding.jcs(_tree(keyset))
    except (TypeError, AttributeError, UnicodeError):
        raise Rejected("keyset_mismatch", "the keyset has no canonical form") from None
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.timestamp()


def _raw_quote(evidence: dict[str, Any]) -> bytes:
    quote: Final = evidence.get("quote")
    if evidence.get("tee") != "tdx" or not isinstance(quote, str) or not quote:
        raise Rejected("evidence_unavailable", "the evidence holds no TDX quote")
    try:
        return base64.b64decode(quote + "=" * (-len(quote) % 4), validate=True)
    except (binascii.Error, ValueError):
        raise Rejected("quote_invalid", "the quote is not base64") from None


def _statement(evidence: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    served: Final = evidence.get("report_data_statement")
    if not isinstance(served, str) or not served:
        raise Rejected("statement_invalid", "the evidence serves no statement")
    try:
        document = json.loads(served, object_pairs_hook=_object)
    except (ValueError, RecursionError):
        raise Rejected("statement_invalid", "the statement is not a JSON object without repeated keys") from None
    if not isinstance(document, dict):
        raise Rejected("statement_invalid", "the statement is not a JSON object")
    if document.get("purpose") != STATEMENT_PURPOSE:
        raise Rejected("statement_invalid", "the statement names another purpose")
    digest: Final = document.get("keyset_digest")
    if not isinstance(digest, str) or not _KEYSET_DIGEST.match(digest):
        raise Rejected("statement_invalid", "the statement names no keyset digest")
    return served.encode("utf-8"), document


def _pins(keyset: Any, now: float) -> frozenset[str]:
    if not isinstance(keyset, dict):
        raise Rejected("keyset_invalid", "the evidence serves no keyset")
    not_after: Final = _timestamp(keyset.get("not_after"))
    if not_after is None or not_after <= now:
        raise Rejected("keyset_invalid", "the keyset is past its validity")
    entries: Final = keyset.get("tls_public_keys")
    pins: Final = set()
    for entry in entries if isinstance(entries, list) else ():
        value = entry.get("spki_sha256") if isinstance(entry, dict) else None
        if not isinstance(value, str) or not _HEX64.match(value):
            raise Rejected("keyset_invalid", "a TLS key entry is not a SHA-256 hex digest")
        pins.add(value)
    if not pins:
        raise Rejected("keyset_invalid", "the keyset lists no TLS key")
    return frozenset(pins)


async def verify_evidence(
    evidence: dict[str, Any],
    *,
    nonce: str | None = None,
    now: float | None = None,
    registry: dict[str, Any] | None = None,
    policy: Any = None,
    collateral: Any = None,
) -> Verified:
    """Verify one normalized backend evidence document; raise Rejected otherwise.

    ``nonce`` selects the form: None is the epoch form, a 64-hex nonce is the fresh form that was requested
    with it. ``registry`` is the gateway's verified reference registry, as its loader returns it.
    """
    at: Final = _now() if now is None else now
    if nonce is not None and not _NONCE.match(nonce):
        raise Rejected("nonce_mismatch", "the nonce sent is not 64 lowercase hex characters")
    raw: Final = _raw_quote(evidence)
    quotes: Final = _quotes()
    try:
        quote = await quotes.verify(raw, at, policy if policy is not None else quotes.policy_from_env(), collateral)
    except quotes.QuoteRejected as rejected:
        raise Rejected(rejected.outcome, rejected.reason) from None

    served, statement = _statement(evidence)
    tail: Final = bytes(32) if nonce is None else bytes.fromhex(nonce)
    if quote.report_data[:32] != hashlib.sha256(served).digest():
        raise Rejected("report_data_mismatch", "REPORTDATA is not the hash of the served statement")
    if quote.report_data[32:] != tail:
        if nonce is None:
            raise Rejected("report_data_mismatch", "REPORTDATA does not end in 32 zero bytes")
        raise Rejected("nonce_mismatch", "REPORTDATA does not carry the nonce sent")
    declared: Final = evidence.get("report_data")
    if isinstance(declared, str) and declared:
        try:
            same = base64.b64decode(declared + "=" * (-len(declared) % 4)) == quote.report_data
        except (binascii.Error, ValueError):
            same = False
        if not same:
            raise Rejected("report_data_mismatch", "the report data served beside the quote is not the quote's")

    if nonce is None:
        if "nonce" in statement:
            raise Rejected("nonce_mismatch", "an epoch statement names a nonce")
    elif statement.get("nonce") != nonce:
        raise Rejected("nonce_mismatch", "the statement does not name the nonce sent")

    digest: Final = keyset_digest(evidence.get("keyset"))
    if digest != statement["keyset_digest"]:
        raise Rejected("keyset_mismatch", "the keyset is not the one the statement names")
    beside: Final = evidence.get("keyset_digest")
    if isinstance(beside, str) and beside and beside != digest:
        raise Rejected("keyset_mismatch", "the keyset digest served beside the statement differs")

    issued_at: Final = _timestamp(statement.get("issued_at"))
    if issued_at is None:
        raise Rejected("statement_invalid", "the statement names no issue time")
    if issued_at > at + CLOCK_SKEW_S:
        raise Rejected("epoch_stale", "the statement is issued in the future")
    valid_until: float | None = None
    if nonce is None:
        valid_until = _timestamp(statement.get("valid_until"))
        if valid_until is None:
            raise Rejected("statement_invalid", "the epoch statement names no end")
        if valid_until - issued_at > EPOCH_MAX_S or valid_until < issued_at:
            raise Rejected("statement_invalid", "the epoch window is not one the gateway accepts")
        if valid_until + CLOCK_SKEW_S <= at:
            raise Rejected("epoch_stale", "the epoch has ended")
    elif at - issued_at > FRESH_MAX_AGE_S:
        raise Rejected("epoch_stale", "the nonce-bound statement is older than accepted")

    pins: Final = _pins(evidence.get("keyset"), at)

    # The gateway's own role, MRCONFIGID and reference registry checks, on the quote that was just verified
    # and nothing else of the document: the registers are read from the quote bytes.
    attestation: Final = _attestation()
    measured: Final = {
        "tee": "tdx",
        "quote": evidence.get("quote"),
        "role": evidence.get("role"),
        "api_base": evidence.get("api_base"),
        "epoch": {"id": str(statement.get("epoch_id") or ""), "valid_until": ""},
    }
    # The reference the reused function compares MRTD and RTMR0-3 with: the registry it is given (or the
    # one the gateway holds), else the five configured values. It compares a register only where a
    # reference names one, so with no record and not all five values it would pass any launch
    # measurement: that is no verification, and it is refused here as its own outcome.
    reference: Final = registry if registry is not None else attestation._registry_cache  # noqa: SLF001 -- as the function reads it
    records: Final = attestation._registry_records(reference) if reference else []  # noqa: SLF001 -- reused
    trips, _gaps = attestation._verify_backend_evidence(measured, reference)  # noqa: SLF001 -- reused, not copied
    if trips:
        raise Rejected("measurement_mismatch", str(trips[0]).split(":", 1)[0][:48])
    if records:
        compared_with = "registry" if attestation._REGISTRY_PUBLIC_KEY_B64 else "registry-unsigned"  # noqa: SLF001
    elif all(attestation._EXPECTED_BACKEND.get(name) for name in _LAUNCH_REGISTERS):  # noqa: SLF001 -- its settings
        compared_with = "configured"
    else:
        raise Rejected("reference_unavailable", "no reference for the launch measurements is loaded")
    return Verified(
        pins=pins,
        epoch_id=str(statement.get("epoch_id") or ""),
        issued_at=issued_at,
        valid_until=valid_until,
        fresh=nonce is not None,
        keyset_digest=digest,
        tcb=quote.tcb(),
        reference=compared_with,
    )


# --- per-backend state ---------------------------------------------------------------------------------------

@dataclass(eq=False)
class _Backend:
    host: str
    api_base: str | None = None
    pins: frozenset[str] = frozenset()
    usable_until: float = 0.0  # the pin set is used until this time
    refresh_at: float = 0.0  # a new verification is due from this time
    outcome: str = PENDING  # of the last verification that finished
    reason: str = ""
    attempted_at: float | None = None
    pinned_at: float = 0.0
    mismatch_at: float | None = None  # the last connection whose key was outside the pin set
    generation: int = 0  # changes whenever the pin set or its standing changes
    task: asyncio.Task[None] | None = None
    verify_s: float = 0.0  # how long the last verification took
    reference: str = ""  # what the launch registers of the current result were compared with
    unreachable_api_base: str | None = None  # the api_base whose evidence fetch failed last
    connections: weakref.WeakSet[Any] = field(default_factory=weakref.WeakSet)

    def standing(self, now: float) -> tuple[str, str]:
        """(outcome, reason) of this backend's evidence now."""
        if self.pins and now <= self.usable_until:
            return VERIFIED, ""
        if self.outcome == VERIFIED or (self.pins and self.outcome in _UNAVAILABLE):
            return "epoch_stale", "the verified result ran out and no newer one verified"
        return self.outcome, self.reason

    def key_mismatch(self) -> bool:
        """A connection presented a key outside the pin set since that pin set was verified."""
        return self.mismatch_at is not None and self.mismatch_at >= self.pinned_at

    def verification_due(self, now: float) -> bool:
        if self.task is not None and not self.task.done():
            return False
        if self.attempted_at is None:
            return True
        since: Final = now - self.attempted_at
        if self.outcome == VERIFIED:
            # At the epoch end; or earlier when a connection presented another key, since the backend
            # may have a new keyset (a restart): then after the usual pause between attempts.
            return now >= self.refresh_at or (self.key_mismatch() and since >= RETRY_S)
        if self.outcome == "epoch_stale":
            return since >= EPOCH_RETRY_S  # the backend's next epoch document is seconds away
        return since >= RETRY_S


_BACKENDS: Final[dict[str, _Backend]] = {}
_OWN_TRUST_REASON: Final = "the deployment sets ssl_verify; the checked TLS context is the gateway's own"
_EVIDENCE_FETCH: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar("kubetee_backend_pin_evidence_fetch", default=False)


@contextlib.contextmanager
def evidence_fetch_exemption() -> Iterator[None]:
    """The one deliberate exemption from the connection check: the gateway's backend evidence fetch.

    A TLS context created inside it is not attached. ``kubetee_attestation._fetch_backend_evidence`` builds
    its client inside it, for every evidence fetch (this module's, the one for a client's nonce, the epoch
    one). The fetch is how a backend's pin set is built, so it has to reach a backend that has none yet; it
    sends a role and a nonce and no request content; and the document it returns is trusted for what it
    proves (the quote, the statement REPORTDATA binds, the keyset the statement names), not for the
    connection it came over. Nothing else uses it: every other connection built from the east-west context
    is checked.
    """
    token: Final = _EVIDENCE_FETCH.set(True)
    try:
        yield
    finally:
        _EVIDENCE_FETCH.reset(token)


def _backend(host: str, api_base: str | None = None) -> _Backend:
    state = _BACKENDS.get(host)
    if state is None:
        if len(_BACKENDS) >= _MAX_BACKENDS:
            _BACKENDS.pop(next(iter(_BACKENDS)))
        state = _BACKENDS[host] = _Backend(host)
    if api_base and state.api_base != api_base:
        state.api_base = api_base  # the deployment in use names the evidence route: a row that moves is followed
    return state


def reset() -> None:
    """Forget every backend and count (tests)."""
    for state in _BACKENDS.values():
        if state.task is not None and not state.task.done():
            try:
                state.task.cancel()
            except RuntimeError:  # its loop is closed
                pass
    _BACKENDS.clear()
    _COUNTS.clear()
    _LOGGED.clear()
    for key in _TIMING:
        _TIMING[key] = 0.0


def _apply(state: _Backend, verified: Verified | None, outcome: str, reason: str, now: float) -> None:
    state.attempted_at = now
    before: Final = (state.pins, state.standing(now)[0])
    if verified is not None:
        end: Final = verified.valid_until if verified.valid_until is not None else now
        state.pins = verified.pins
        state.usable_until = end + EPOCH_GRACE_S
        state.refresh_at = max(now + EPOCH_RETRY_S, end)
        state.pinned_at = now
        state.reference = verified.reference
    elif outcome not in _UNAVAILABLE:
        state.pins = frozenset()  # the evidence failed a check: the last result is withdrawn
        state.usable_until = 0.0
        state.reference = ""
    state.outcome = outcome
    state.reason = reason
    if before != (state.pins, state.standing(now)[0]):
        state.generation += 1
    record("evidence", state.host, outcome, reason)


async def _fetch_evidence(api_base: str) -> dict[str, Any]:
    """The backend's epoch evidence, normalized, over the gateway's existing evidence client."""
    attestation: Final = _attestation()
    with evidence_fetch_exemption():
        raw = await attestation._fetch_backend_evidence(attestation._backend_attest_url(api_base))  # noqa: SLF001
    evidence: Final = attestation._normalize_backend_evidence(raw, api_base)  # noqa: SLF001 -- reused, not copied
    if evidence is None:
        raise Rejected("evidence_unavailable", "the evidence holds no TDX quote")
    return evidence


async def _fetch_and_verify(api_base: str) -> Verified:
    try:
        evidence = await _fetch_evidence(api_base)
    except Rejected:
        raise
    except Exception as error:  # noqa: BLE001 -- any transport or decoding failure is the same outcome
        raise Rejected("evidence_unavailable", f"the evidence fetch failed ({type(error).__name__})") from None
    registry: Final = await _attestation()._load_registry()  # noqa: SLF001 -- the gateway's verified registry
    return await verify_evidence(evidence, registry=registry)


async def _verify_backend(state: _Backend) -> None:
    started: Final = time.monotonic()
    verified: Verified | None = None
    outcome, reason = VERIFIED, ""
    api_base: str | None = state.api_base
    try:
        if not api_base or api_base == state.unreachable_api_base:
            # Nothing names the evidence route yet (a connection started this), or the last fetch from it
            # failed: the deployment list is asked, and the next api_base it names for this host is tried.
            api_base = _deployment_api_base(state.host, after=api_base) or api_base
        if not api_base:
            raise Rejected("evidence_unavailable", "no deployment names this backend")
        state.api_base = api_base
        verified = await asyncio.wait_for(_fetch_and_verify(api_base), VERIFY_TIMEOUT_S)
    except Rejected as rejected:
        outcome, reason = rejected.outcome, rejected.reason
    except asyncio.TimeoutError:
        outcome, reason = "evidence_unavailable", "verification timed out"
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 -- never let a verification failure escape its task
        outcome, reason = "evidence_unavailable", f"verification failed ({type(error).__name__})"
    state.verify_s = time.monotonic() - started
    state.unreachable_api_base = api_base if outcome == "evidence_unavailable" else None
    _apply(state, verified, outcome, reason, _now())


def _start_verification(state: _Backend) -> asyncio.Task[None] | None:
    """Start one verification for the backend unless one runs; None outside an event loop."""
    if state.task is not None and not state.task.done():
        try:
            if not state.task.get_loop().is_closed():
                return state.task
        except RuntimeError:
            pass
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    state.attempted_at = _now()
    state.task = loop.create_task(_verify_backend(state))
    return state.task


def _refresh(state: _Backend, now: float) -> None:
    """Start a verification from the connection path when one is due (callers outside the request check)."""
    if state.verification_due(now):
        _start_verification(state)


# --- the request check ---------------------------------------------------------------------------------------

def _east_west_ca() -> str | None:
    """The CA file whose TLS context carries the connection check (sitecustomize's keying)."""
    return getattr(sys.modules.get("sitecustomize"), "_CA", None)


def _deployment_backend(deployment: Any) -> tuple[str, str, bool] | None:
    """(backend host, api_base, own TLS trust) for a deployment of an own backend, else None.

    The third value is True when the deployment's ``litellm_params`` carry an ``ssl_verify`` other than the
    east-west CA file: its connections are then built from another TLS context than the checked one.
    """
    params: Final = deployment.get("litellm_params") if isinstance(deployment, dict) else None
    api_base: Final = params.get("api_base") if isinstance(params, dict) else None
    if not isinstance(api_base, str) or not api_base:
        return None
    host: Final = _attestation()._backend_host(api_base)  # noqa: SLF001 -- the gateway's own host rule
    if not host or not own_backend(host):
        return None
    trust: Final = params.get("ssl_verify") if isinstance(params, dict) else None
    return host.lower(), api_base, trust is not None and trust != _east_west_ca()


def _deployment_api_base(host: str, after: str | None = None) -> str | None:
    """An api_base the running router's deployment list names for this backend host, if any.

    A connection knows its server name and nothing of the deployment; this is how a verification that a
    connection starts finds the evidence route, and how it follows a row that moved. The list can name
    several for one host: the one after ``after`` is returned (the first when ``after`` is not among them),
    so a route whose fetch failed is not the only one ever tried.
    """
    named: Final[list[str]] = []
    try:
        router = getattr(sys.modules.get("litellm.proxy.proxy_server"), "llm_router", None)
        for row in router.registry().all() if router is not None else ():
            target = _deployment_backend(row)
            if target is not None and target[0] == host and target[1] not in named:
                named.append(target[1])
    except Exception:  # noqa: BLE001 -- no readable deployment list: the backend keeps what it has
        _log.exception("kubetee backend pin: deployment list not readable")
    if not named:
        return None
    return named[(named.index(after) + 1) % len(named)] if after in named else named[0]


def _request_outcome(state: _Backend, now: float) -> tuple[str, str]:
    outcome, reason = state.standing(now)
    if outcome == VERIFIED and state.key_mismatch():
        return KEY_MISMATCH, "a connection presented a key outside the verified keyset"
    return outcome, reason


def _timed(started: float) -> None:
    spent: Final = time.perf_counter() - started
    _TIMING["request_checks"] += 1
    _TIMING["request_check_s"] += spent
    _TIMING["request_check_max_s"] = max(_TIMING["request_check_max_s"], spent)


async def check_deployment(deployment: Any) -> None:
    """The router's pre-call step for one attempt on one deployment.

    ``report``: start a verification when one is due, record where the backend stands, return at once.
    ``enforce``: also wait (bounded) for a first verification and raise BackendNotVerified when the backend
    has no verified, current result, or when the deployment names its own ``ssl_verify`` (its connections
    would not be built from the checked TLS context).
    """
    current: Final = _MODE
    if current == "off":
        return
    started: Final = time.perf_counter()
    try:
        target = _deployment_backend(deployment)
    except Exception:  # noqa: BLE001 -- an unreadable deployment is not an own backend; the check stays out of the way
        _log.exception("kubetee backend pin: deployment not readable; request check skipped")
        return
    if target is None:
        return
    host, api_base, own_trust = target
    try:
        state: Final = _backend(host, api_base)
        now: Final = _now()
        task: Final = _start_verification(state) if state.verification_due(now) else state.task
        outcome, reason = _request_outcome(state, now)
        if own_trust:
            outcome, reason = SSL_VERIFY_OVERRIDE, _OWN_TRUST_REASON
            _timed(started)
        elif current == "enforce" and outcome != VERIFIED and task is not None and not task.done():
            _timed(started)  # the wait below is the evidence fetch, not the check
            try:
                await asyncio.wait_for(asyncio.shield(task), ENFORCE_WAIT_S)
            except asyncio.TimeoutError:
                pass
            outcome, reason = _request_outcome(state, _now())
        else:
            _timed(started)
        record("request", host, outcome, reason)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 -- a failure of the check itself: report stays out of the way, enforce refuses
        _log.exception("kubetee backend pin: request check failed")
        if current == "enforce":
            raise BackendNotVerified(host, "check_failed") from None
        return
    if current == "enforce" and outcome != VERIFIED:
        raise BackendNotVerified(host, outcome)


def check_deployment_sync(deployment: Any) -> None:
    """The same check on the router's synchronous path: it reads the standing and starts nothing."""
    current: Final = _MODE
    if current == "off":
        return
    try:
        target = _deployment_backend(deployment)
    except Exception:  # noqa: BLE001 -- see check_deployment
        return
    if target is None:
        return
    host, api_base, own_trust = target
    try:
        outcome, reason = _request_outcome(_backend(host, api_base), _now())
        if own_trust:
            outcome, reason = SSL_VERIFY_OVERRIDE, _OWN_TRUST_REASON
        record("request", host, outcome, reason)
    except Exception:  # noqa: BLE001 -- see check_deployment
        _log.exception("kubetee backend pin: request check failed")
        if current == "enforce":
            raise BackendNotVerified(host, "check_failed") from None
        return
    if current == "enforce" and outcome != VERIFIED:
        raise BackendNotVerified(host, outcome)


def check_call(kwargs: Any) -> None:
    """The parameters of one provider call, after the deployment's and the request's were merged.

    This is the value the HTTP client is built from. An ``ssl_verify`` other than the east-west CA file,
    on a call to an own backend, builds a TLS context the connection check is not attached to, whichever
    side it came from: the outcome is ``ssl_verify_override``, recorded in ``report`` and refused in
    ``enforce`` (CallNotChecked, which ends the request: no retry, no fallback group). Run from
    ``async_pre_call_deployment_hook``, so asynchronous calls only.
    """
    current: Final = _MODE
    if current == "off" or not isinstance(kwargs, dict):
        return
    trust: Final = kwargs.get("ssl_verify")
    if trust is None:
        return
    try:
        api_base = kwargs.get("api_base") or kwargs.get("base_url")
        host = _attestation()._backend_host(api_base) if isinstance(api_base, str) and api_base else None  # noqa: SLF001
        if not host or not own_backend(host) or trust == _east_west_ca():
            return
    except Exception:  # noqa: BLE001 -- unreadable parameters name no own backend; the check stays out of the way
        _log.exception("kubetee backend pin: call parameters not readable; call check skipped")
        return
    record("request", host.lower(), SSL_VERIFY_OVERRIDE, "the call sets ssl_verify; the checked TLS context is the gateway's own")
    if current == "enforce":
        raise _call_refusal(host.lower(), SSL_VERIFY_OVERRIDE)


def observe_fresh(api_base: Any, evidence: Any, nonce: Any) -> None:
    """Verify a nonce-bound evidence document the gateway fetched for a client, behind the request.

    Records the outcome only: the fresh form names no window, so it never replaces the epoch result.
    """
    if _MODE == "off" or not isinstance(evidence, dict) or not isinstance(nonce, str):
        return
    try:
        host = _attestation()._backend_host(api_base)  # noqa: SLF001 -- the gateway's own host rule
        if not host or not own_backend(host):
            return
        loop = asyncio.get_running_loop()
    except Exception:  # noqa: BLE001 -- nothing to observe outside a loop or for an unreadable backend
        return
    document: Final = dict(evidence)
    sent: Final = nonce.lower()

    async def run() -> None:
        outcome, reason = VERIFIED, ""
        try:
            registry = await _attestation()._load_registry()  # noqa: SLF001 -- the gateway's verified registry
            await asyncio.wait_for(verify_evidence(document, nonce=sent, registry=registry), VERIFY_TIMEOUT_S)
        except Rejected as rejected:
            outcome, reason = rejected.outcome, rejected.reason
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 -- recorded, never raised
            outcome, reason = "evidence_unavailable", f"verification failed ({type(error).__name__})"
        record("fresh_evidence", str(host).lower(), outcome, reason)

    task: Final = loop.create_task(run())
    _OBSERVERS.add(task)
    task.add_done_callback(_OBSERVERS.discard)


_OBSERVERS: Final[set[asyncio.Task[None]]] = set()


# --- the connection check ------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=256)
def spki_sha256(certificate_der: bytes) -> str:
    """SHA-256 of the DER SubjectPublicKeyInfo of a DER certificate, lowercase hex."""
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    public_key: Final = x509.load_der_x509_certificate(certificate_der).public_key()
    return hashlib.sha256(public_key.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)).hexdigest()


def _peer_key(connection: Any) -> str | None:
    try:
        certificate = connection.getpeercert(binary_form=True)
        return spki_sha256(certificate) if certificate else None
    except Exception:  # noqa: BLE001 -- an unreadable certificate is no certificate
        return None


def _judge(connection: Any, state: _Backend, when: str) -> None:
    """Compare the connection's peer key with the backend's pin set; record a change; refuse in ``enforce``."""
    now: Final = _now()
    key: Final = connection.__dict__.get("_kubetee_pin_key")
    standing, _reason = state.standing(now)
    if key is None:
        outcome, reason = NO_PEER_CERTIFICATE, "the peer presented no certificate"
    elif standing != VERIFIED:
        outcome, reason = KEY_UNVERIFIED, f"no verified keyset ({standing})"
    elif key in state.pins:
        outcome, reason = KEY_PINNED, ""
    else:
        outcome, reason = KEY_MISMATCH, "the peer key is outside the verified keyset"
    values: Final = connection.__dict__
    changed: Final = values.get("_kubetee_pin_outcome") != outcome
    values["_kubetee_pin_outcome"] = outcome
    values["_kubetee_pin_generation"] = state.generation
    values["_kubetee_pin_until"] = state.usable_until if outcome == KEY_PINNED else 0.0
    if changed:
        record("connection", state.host, outcome, f"{reason or '-'} at {when}")
    if outcome == KEY_MISMATCH:
        state.mismatch_at = now
    if outcome in (KEY_MISMATCH, KEY_UNVERIFIED):
        # The backend may have a new keyset, or this connection did not come through the request check
        # (a health check, a call kind without a pre-call step): the verification starts here when due.
        _refresh(state, now)
    if _MODE == "enforce" and outcome != KEY_PINNED:
        raise BackendKeyRefused(1, f"backend {state.host}: {outcome}")


def _after_handshake(connection: Any) -> None:
    values: Final = connection.__dict__
    if "_kubetee_pin_state" in values:
        return
    host: Final = connection.server_hostname
    if _MODE == "off" or not isinstance(host, str) or not own_backend(host):
        values["_kubetee_pin_state"] = None
        return
    state: Final = _backend(host.lower())
    values["_kubetee_pin_state"] = state
    values["_kubetee_pin_key"] = _peer_key(connection)
    state.connections.add(connection)
    _judge(connection, state, "handshake")


def _before_write(connection: Any) -> None:
    values: Final = connection.__dict__
    if "_kubetee_pin_state" not in values:
        raise RuntimeError("a write on a connection the handshake check never judged")
    state: Final = values["_kubetee_pin_state"]
    if state is None:
        return
    now: Final = _now()
    until: Final = values.get("_kubetee_pin_until", 0.0)
    if values.get("_kubetee_pin_generation") == state.generation and (until == 0.0 or now <= until):
        if now >= state.refresh_at:
            _refresh(state, now)  # keeps the result current for a backend only such connections reach
        if _MODE == "enforce" and values["_kubetee_pin_outcome"] != KEY_PINNED:
            raise BackendKeyRefused(1, f"backend {state.host}: {values['_kubetee_pin_outcome']}")
        return
    _judge(connection, state, "write")


def _checked(check: Any, connection: Any) -> None:
    """Run a connection check. A failure of the check itself never reaches a connection in ``report``; in
    ``enforce`` it closes a connection to an own backend, and one whose peer cannot be told."""
    try:
        check(connection)
    except BackendKeyRefused:
        raise
    except Exception:  # noqa: BLE001 -- the check failed, not the connection
        _log.exception("kubetee backend pin: connection check failed")
        if _MODE != "enforce":
            connection.__dict__.setdefault("_kubetee_pin_state", None)  # report: this connection is left alone
            return
        try:
            own = own_backend(connection.server_hostname)
        except Exception:  # noqa: BLE001 -- the peer cannot be told: refuse
            own = True
        if own:
            raise BackendKeyRefused(1, "the connection check failed") from None


# A write can be the first call on a connection (the handshake left to OpenSSL inside the first write). The
# classes below then complete the handshake first, through their own ``do_handshake``, so the handshake
# check has judged the peer before any application data is written. A handshake that is not finished
# raises what the write itself would have raised (for example ``ssl.SSLWantReadError``).

class PinnedSSLObject(ssl.SSLObject):
    """The TLS object asyncio and uvloop connections use, with the key check after the handshake and before a write."""

    def do_handshake(self) -> None:
        super().do_handshake()
        _checked(_after_handshake, self)

    def write(self, data: Any) -> int:
        if "_kubetee_pin_state" not in self.__dict__:
            self.do_handshake()
        _checked(_before_write, self)
        return super().write(data)


class PinnedSSLSocket(ssl.SSLSocket):
    """The same checks for blocking sockets."""

    def do_handshake(self, block: bool = False) -> None:
        super().do_handshake(block)
        _checked(_after_handshake, self)

    def send(self, data: Any, flags: int = 0) -> int:
        if "_kubetee_pin_state" not in self.__dict__:
            self.do_handshake()
        _checked(_before_write, self)
        return super().send(data, flags)

    def write(self, data: Any) -> int:
        if "_kubetee_pin_state" not in self.__dict__:
            self.do_handshake()
        _checked(_before_write, self)
        return super().write(data)


def attach(context: ssl.SSLContext) -> ssl.SSLContext:
    """Make connections built from this context run the key check. Called for the east-west context only.

    Not inside ``evidence_fetch_exemption`` (this module's own evidence fetch), and not when the mode is off.
    """
    if _MODE == "off" or _EVIDENCE_FETCH.get():
        return context
    context.sslobject_class = PinnedSSLObject
    context.sslsocket_class = PinnedSSLSocket
    return context


def attached(context: ssl.SSLContext) -> bool:
    return context.sslobject_class is PinnedSSLObject and context.sslsocket_class is PinnedSSLSocket


def peer_keys(host: str) -> dict[str, str]:
    """Peer key hash -> last outcome, for the backend's open connections (tests and diagnostics)."""
    state: Final = _BACKENDS.get(host.lower())
    if state is None:
        return {}
    return {
        str(c.__dict__.get("_kubetee_pin_key")): str(c.__dict__.get("_kubetee_pin_outcome")) for c in list(state.connections)
    }


def standing(host: str) -> dict[str, Any]:
    """Where a backend stands now: outcome, reason, pin count and timings. No key and no evidence."""
    state: Final = _BACKENDS.get(host.lower())
    if state is None:
        return {"outcome": PENDING, "reason": "", "pins": 0}
    outcome, reason = _request_outcome(state, _now())
    return {
        "outcome": outcome,
        "reason": reason,
        "pins": len(state.pins),
        "reference": state.reference,
        "usable_until": state.usable_until,
        "refresh_at": state.refresh_at,
        "verify_s": state.verify_s,
    }


def set_verified(host: str, verified: Verified, api_base: str | None = None) -> None:
    """Install a verified result for a backend (tests: a local server's key cannot be in a hardware quote)."""
    _apply(_backend(host.lower(), api_base), verified, VERIFIED, "", _now())


def set_rejected(host: str, outcome: str, reason: str = "", api_base: str | None = None) -> None:
    """Install a failed verification for a backend (tests)."""
    _apply(_backend(host.lower(), api_base), None, outcome, reason, _now())


# --- start-up assertion --------------------------------------------------------------------------------------

def assert_from_env() -> str:
    """Raise unless the setting is readable and, when it is not ``off``, everything it needs is in place.

    Run by kubetee-entrypoint.sh before LiteLLM starts, after the east-west material is in place. Returns a
    one-line summary.
    """
    current: Final = parse_mode(os.environ.get(MODE_ENV))
    if current == "off":
        return f"{MODE_ENV}=off"
    quotes: Final = _quotes()
    version: Final = quotes.assert_library()
    policy: Final = quotes.policy_from_env()
    url: Final = quotes.collateral_url()
    attestation: Final = _attestation()
    if getattr(attestation, "_BACKEND_PIN", None) is not sys.modules[__name__]:
        raise RuntimeError("the router pre-call step does not run the backend check")
    signed: Final = bool(attestation._REGISTRY_PUBLIC_KEY_B64)  # noqa: SLF001 -- the gateway's registry key setting
    if current == "enforce" and not signed:
        raise RuntimeError(
            "enforce needs KUBETEE_REGISTRY_PUBLIC_KEY: without it the reference registry's signature is not checked"
        )
    # The connection check, through the call the gateway's HTTP clients make for the east-west CA file.
    if _MODE != current:
        raise RuntimeError("the module read another mode than the environment names")
    if getattr(ssl.create_default_context, "__module__", "") != "sitecustomize":
        raise RuntimeError("the east-west TLS context hook is not installed; connections would not be checked")
    ca: Final = _east_west_ca()
    if not ca or not os.path.isfile(ca):
        raise RuntimeError("the east-west CA file is not in place; no connection to a backend could be checked")
    if _EVIDENCE_FETCH.get():
        raise RuntimeError("the evidence fetch exemption is active outside an evidence fetch")
    if not attached(ssl.create_default_context(cafile=ca)):
        raise RuntimeError("the connection key check did not attach to the east-west TLS context")
    if attached(ssl.create_default_context()):
        raise RuntimeError("the connection key check attached to a TLS context other than the east-west one")
    return (
        f"{MODE_ENV}={current}; {quotes.LIBRARY} {version}; collateral {url}; "
        f"TCB policy {json.dumps(policy.describe(), separators=(',', ':'), sort_keys=True)}; "
        f"reference registry signature {'checked' if signed else 'not checked (no key configured)'}"
    )
