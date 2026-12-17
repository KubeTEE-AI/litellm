"""Evidence check of the key a Chutes instance publishes, before the gateway encrypts a request to it.

Used by ``kubetee_chutes_e2ee`` (``KUBETEE_CHUTES_E2EE``): in the ``record`` state the result is counted and
logged, in the ``enforce`` state a key that did not pass is not used.

What a pass states: a TDX guest whose launch measurements are on Chutes' published list produced a quote over
the gateway's nonce and this key, and signed the evidence with a key the same quote binds. What it does not
state: the signed body names no chute, instance, deployment or model, and the published measurements are per
image version, not per chute. Which chute, and which code inside the guest, holds the key rests on Chutes'
own admission of workloads into those guests.

What is checked, per chute, on the answer of ``GET https://api.chutes.ai/chutes/{chute_id}/evidence?nonce=<64 hex>``
(public for public chutes; fetched without a key, with a fresh nonce of the gateway's own):

1. The row is Intel TDX evidence (``tee_type`` ``tdx``).
2. The row's ``signature`` is RSA PKCS#1 v1.5 with SHA-256 over the exact bytes of ``attested_body``, under the
   key of the row's ``certificate`` (RSA of 2048 bits or more, inside its validity window).
3. The signed body carries the gateway's nonce and the row's quote (``evidence.tdx_quote``; newer instances
   name it ``evidence.quote``; exactly one of the two).
4. The TDX quote verifies: signature, PCK chain, Intel collateral and TCB policy, through the overlay's shared
   quote module ``kubetee_tdx_quote`` (the pinned ``dcap-qvl``). This module holds no quote cryptography. Where
   that module is not installed the outcome is ``quote_verifier_unavailable`` and nothing is admitted.
5. REPORTDATA binds the evidence signing key: bytes 32..64 equal the SHA-256 of the certificate's DER
   ``SubjectPublicKeyInfo``.
6. MRTD and RTMR0..RTMR3 equal one entry of Chutes' published list, shipped as ``kubetee_chutes_measurements.json``
   (the verbatim answer of ``GET https://api.chutes.ai/servers/tee/measurements``) and pinned by SHA-256
   (``MEASUREMENTS_SHA256``). ``KUBETEE_CHUTES_MEASUREMENTS_SHA256``, when set, must equal that built-in digest:
   it lets a rollout state the list it expects and never replaces it. The list changes only with a new image.
7. REPORTDATA binds the key the request is encrypted to: bytes 0..32 equal
   ``SHA-256(UTF-8(nonce hex + e2e_pubkey base64))``, with the key exactly as discovery returned it. This is
   evaluated per instance key, when discovery names the key.

Supplemental, recorded and never part of the decision: the GPU evidence inside the signed body (count within
the reference's ``gpu_count``, architecture of the reference's GPU model, and the SPDM request nonce of each
device equal to REPORTDATA bytes 0..32). The GPU's own signature, certificate chain and reference measurements
are not verified here.

One evidence answer covers every instance of the chute and is kept for ``ADMISSION_TTL`` seconds (15 minutes),
never past the evidence certificate's ``notAfter``; it is fetched again in the background from ``REFRESH_AFTER``.
The evidence route is rate limited for all of its callers together, so a chute is asked at most once per
``MIN_REFRESH_INTERVAL``.

Log lines and metrics hold an instance id, an outcome and a fixed reason. Never a prompt, an answer, a key or
an evidence body.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import ssl
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

API_HOST: Final = "api.chutes.ai"
API_ORIGIN: Final = f"https://{API_HOST}"
ADMISSION_TTL: Final = 900.0  # seconds one evidence answer admits instances
REFRESH_AFTER: Final = 600.0  # from this age a use starts a background refresh
MIN_REFRESH_INTERVAL: Final = 60.0  # one evidence request per chute at most this often, after success or failure
EVIDENCE_WAIT: Final = 45.0  # the longest a request waits for an evidence check (enforce)
FETCH_TIMEOUT: Final = httpx.Timeout(40.0, connect=10.0)  # the evidence of a chute is large and slow to gather
MAX_EVIDENCE_BYTES: Final = 16 * 1024 * 1024
MAX_ROWS: Final = 256  # instances of one chute in one evidence answer
MAX_CERTIFICATE_BYTES: Final = 16 * 1024
MAX_BODY_BYTES: Final = 2 * 1024 * 1024
MAX_QUOTE_BYTES: Final = 64 * 1024
CLOCK_SKEW: Final = 300.0
MAX_CHUTES: Final = 256  # chute states kept; rows fix the models, so this is far above what is used

MEASUREMENTS_FILE: Final = "kubetee_chutes_measurements.json"
MEASUREMENTS_SOURCE: Final = f"{API_ORIGIN}/servers/tee/measurements"
MEASUREMENTS_RETRIEVED: Final = "2026-12-17"
MEASUREMENTS_SHA256: Final = "357da437f4c4fd43e515b7c96cd8bd6011e2eb0897b2c34c7e5d727fd1537fd3"
MEASUREMENTS_SHA256_ENV: Final = "KUBETEE_CHUTES_MEASUREMENTS_SHA256"
TCB_POLICY_ENV: Final = "KUBETEE_CHUTES_TCB_POLICY"  # same JSON object as kubetee_tdx_quote's policy; unset: its default

CHUTE_ID: Final = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
INSTANCE_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")
HEX64: Final = re.compile(r"[0-9a-f]{64}")
_REASON: Final = re.compile(r"[^A-Za-z0-9 ._:,()\[\]/-]")
# NVIDIA architecture of each GPU model name the published list uses.
GPU_ARCH: Final = {"h100": "HOPPER", "h200": "HOPPER", "h20": "HOPPER",
                   "b200": "BLACKWELL", "b300": "BLACKWELL", "pro_6000": "BLACKWELL", "rtx_pro_6000": "BLACKWELL"}
SPDM_GET_MEASUREMENTS: Final = b"\x11\xe0"  # SPDM 1.1 GET_MEASUREMENTS; the 32-byte nonce follows two parameters

ADMITTED: Final = "admitted"
PENDING: Final = "evidence_pending"
OUTCOMES: Final = (
    ADMITTED,
    PENDING,  # no result for this instance yet (a check is running, or was not started in time)
    "evidence_fetch_failed",
    "evidence_rate_limited",
    "evidence_malformed",
    "evidence_missing",  # the chute's evidence has no row for this instance
    "tee_type_unsupported",
    "certificate_invalid",
    "signature_invalid",
    "nonce_mismatch",
    "quote_mismatch",  # the signed body does not carry the row's quote
    "quote_invalid",
    "quote_verifier_unavailable",
    "collateral_unavailable",
    "tcb_policy",
    "td_debug",
    "td_attributes",
    "report_data_cert_mismatch",
    "report_data_key_mismatch",
    "measurement_not_listed",
    "measurements_unavailable",  # the shipped list is missing or is not the pinned one
    "verifier_error",
)
GPU_OUTCOMES: Final = ("gpu_nonce_bound", "gpu_absent", "gpu_malformed", "gpu_count_out_of_range",
                       "gpu_arch_mismatch", "gpu_nonce_mismatch", "gpu_not_checked")
GPU_NOT_VERIFIED: Final = "GPU signature, certificate chain and reference measurements not verified"

_log: Final = logging.getLogger("kubetee.chutes_evidence")
_counts: Final[Counter[str]] = Counter()
_gpu_counts: Final[Counter[str]] = Counter()


class Rejected(Exception):
    """A check failed. ``outcome`` is one of ``OUTCOMES``; ``reason`` is fixed or library text, never content."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason


@dataclass(frozen=True)
class Admission:
    ok: bool
    outcome: str
    reason: str


# --- metrics and the log line -------------------------------------------------------------------------------

def _prometheus_counter(name: str, text: str) -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    if existing is not None:
        return existing
    return PromCounter(name, text, ("outcome",))


_prometheus: Final = _prometheus_counter(
    "kubetee_chutes_evidence_outcomes", "Chutes instance evidence checks by outcome (record or enforce).")
_prometheus_gpu: Final = _prometheus_counter(
    "kubetee_chutes_gpu_evidence_outcomes", "Chutes GPU evidence, supplemental checks by outcome.")


def _text(value: object, limit: int = 160) -> str:
    return _REASON.sub("?", str(value))[:limit]


def record(instance_id: str, outcome: str, reason: str, gpu: str = "gpu_not_checked") -> None:
    """Count one evidence check and write one line: instance id, outcome and reason only."""
    if outcome not in OUTCOMES:
        outcome, reason = "verifier_error", "unknown outcome"
    if gpu not in GPU_OUTCOMES:
        gpu = "gpu_malformed"
    _counts[outcome] += 1
    _gpu_counts[gpu] += 1
    for counter, label in ((_prometheus, outcome), (_prometheus_gpu, gpu)):
        if counter is not None:
            try:
                counter.labels(outcome=label).inc()
            except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
                pass
    instance = instance_id if INSTANCE_ID.fullmatch(instance_id) else "-"
    level = logging.INFO if outcome in (ADMITTED, PENDING) else logging.WARNING
    _log.log(level, "chutes evidence: instance=%s outcome=%s reason=%s gpu=%s", instance, outcome, _text(reason), gpu)


def outcome_counts() -> dict[str, int]:
    return dict(_counts)


def gpu_outcome_counts() -> dict[str, int]:
    return dict(_gpu_counts)


# --- strict JSON ----------------------------------------------------------------------------------------------

def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate member")
        out[key] = value
    return out


def _no_constant(_: str) -> Any:
    raise ValueError("non-finite number")


def parse_json(body: bytes | str, what: str) -> Any:
    try:
        return json.loads(body, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (ValueError, UnicodeDecodeError, RecursionError) as error:
        raise Rejected("evidence_malformed", f"{what} is not strict JSON") from error


def _b64(value: object, what: str, maximum: int) -> bytes:
    if not isinstance(value, str) or len(value) > maximum * 4 // 3 + 4:
        raise Rejected("evidence_malformed", f"{what} is not base64 text within its size limit")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise Rejected("evidence_malformed", f"{what} is not base64") from error


# --- the published measurement list ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    version: str
    gpu_count: int
    expected_gpus: tuple[str, ...]


def pinned_measurements_sha256() -> str:
    """The digest the shipped list must have: the one this module was built with.

    ``KUBETEE_CHUTES_MEASUREMENTS_SHA256`` never replaces it. Set, it must name the same digest, or nothing
    is admitted (and ``record``/``enforce`` do not start).
    """
    stated: Final = (os.environ.get(MEASUREMENTS_SHA256_ENV) or "").strip().lower()
    if stated and not hmac.compare_digest(stated.encode(), MEASUREMENTS_SHA256.encode()):
        raise Rejected("measurements_unavailable",
                       f"{MEASUREMENTS_SHA256_ENV} does not name the measurement list this image was built with")
    return MEASUREMENTS_SHA256


class References:
    """Chutes' published measurements: MRTD and the four runtime RTMRs of each accepted image."""

    def __init__(self, entries: Mapping[tuple[str, ...], Reference], sha256: str) -> None:
        self._entries: Final = dict(entries)
        self.sha256: Final = sha256

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def parse(cls, body: bytes) -> References:
        digest: Final = hashlib.sha256(body).hexdigest()
        try:
            listed = json.loads(body)
            entries: dict[tuple[str, ...], Reference] = {}
            for item in listed:
                registers = item["runtime_rtmrs"]
                key = tuple(_register(value) for value in (
                    item["mrtd"], registers["RTMR0"], registers["RTMR1"], registers["RTMR2"], registers["RTMR3"]))
                gpus = tuple(sorted({name for name in item.get("expected_gpus") or () if isinstance(name, str)}))
                count = item.get("gpu_count")
                reference = Reference(_text(item.get("version"), 32), count if type(count) is int else 0, gpus)
                known = entries.get(key)
                if known is not None:  # one image listed for two machine shapes: the wider of the two
                    reference = Reference(known.version, max(known.gpu_count, reference.gpu_count),
                                          tuple(sorted({*known.expected_gpus, *reference.expected_gpus})))
                entries[key] = reference
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise Rejected("measurements_unavailable", "the measurement list does not parse") from error
        if not entries:
            raise Rejected("measurements_unavailable", "the measurement list is empty")
        return cls(entries, digest)

    @classmethod
    def load(cls, path: Path | None = None, expected_sha256: str | None = None) -> References:
        """The shipped list, refused unless its SHA-256 is the pinned one."""
        expected: Final = pinned_measurements_sha256() if expected_sha256 is None else expected_sha256
        try:
            body = (path or Path(__file__).with_name(MEASUREMENTS_FILE)).read_bytes()
        except OSError as error:
            raise Rejected("measurements_unavailable", "the measurement list is not installed") from error
        if not hmac.compare_digest(hashlib.sha256(body).hexdigest(), expected):
            raise Rejected("measurements_unavailable", "the measurement list is not the pinned one")
        return cls.parse(body)

    def match(self, mrtd: str, rtmrs: tuple[str, str, str, str]) -> Reference | None:
        return self._entries.get((mrtd.lower(), *(value.lower() for value in rtmrs)))


def _register(value: object) -> str:
    if not isinstance(value, str) or len(value) != 96:
        raise ValueError("register is not 48 bytes of hex")
    bytes.fromhex(value)
    return value.lower()


_references: References | Rejected | None = None


def references() -> References:
    """The pinned list, loaded once. A list that is missing or not the pinned one admits nothing."""
    global _references
    if _references is None:
        try:
            _references = References.load()
        except Rejected as error:
            _references = error
    if isinstance(_references, Rejected):
        raise Rejected(_references.outcome, _references.reason)
    return _references


# --- the quote, through the shared library --------------------------------------------------------------------

@dataclass(frozen=True)
class Quote:
    """What the evidence check reads from a verified TDX quote."""
    report_data: bytes
    mrtd: str
    rtmrs: tuple[str, str, str, str]
    tcb_status: str = ""


QuoteVerifier = Callable[[bytes], Awaitable[Quote]]
_QUOTE_OUTCOMES: Final = {
    "quote_invalid": "quote_invalid", "collateral_unavailable": "collateral_unavailable",
    "collateral_expired": "collateral_unavailable", "tcb_policy": "tcb_policy", "td_debug": "td_debug",
    "td_attributes": "td_attributes",
}
# The names this module uses of the shared quote module, and nothing else of it.
_SHARED_NAMES: Final = ("verify", "QuoteRejected", "parse_policy", "library", "CollateralCache")
_collateral: tuple[Any, Any] | None = None  # (the shared module, this module's own collateral cache of its class)


def _own_collateral(shared: Any) -> Any:
    """A collateral cache of the shared module's class that only Chutes quotes use.

    Collateral fetched for Chutes' platforms, its failures and its eviction stay apart from the cache the
    gateway's own backends are verified with.
    """
    global _collateral
    if _collateral is None or _collateral[0] is not shared:
        _collateral = (shared, shared.CollateralCache())
    return _collateral[1]


async def shared_quote_verifier(raw_quote: bytes) -> Quote:
    """Verify a TDX quote with the overlay's shared quote module (``kubetee_tdx_quote``, the pinned dcap-qvl)."""
    try:
        import kubetee_tdx_quote as shared
    except ImportError as error:
        raise Rejected("quote_verifier_unavailable", "the shared TDX quote module is not installed") from error
    try:
        raw_policy: Final = os.environ.get(TCB_POLICY_ENV)
        policy = shared.parse_policy(raw_policy) if raw_policy else None
        verified = await shared.verify(raw_quote, policy=policy, collateral=_own_collateral(shared))
    except shared.QuoteRejected as error:
        raise Rejected(_QUOTE_OUTCOMES.get(error.outcome, "quote_invalid"), _text(error.reason)) from error
    except ImportError as error:
        raise Rejected("quote_verifier_unavailable", "the TDX quote library is not installed") from error
    except AttributeError as error:
        raise Rejected("quote_verifier_unavailable", "the shared TDX quote module lacks a name this check uses") from error
    except ValueError as error:  # a TCB policy setting that does not parse
        raise Rejected("tcb_policy", "the TCB policy setting does not parse") from error
    return Quote(report_data=bytes(verified.report_data), mrtd=verified.mrtd,
                 rtmrs=(verified.rtmr0, verified.rtmr1, verified.rtmr2, verified.rtmr3),
                 tcb_status=verified.tcb_status)


def quote_verifier_available() -> bool:
    """True when the shared quote module has the names used here and its library imports (nothing is verified)."""
    try:
        import kubetee_tdx_quote as shared

        for name in _SHARED_NAMES:
            getattr(shared, name)
        shared.library()
    except Exception:  # noqa: BLE001 -- absent module, a missing name, absent or broken library
        return False
    return True


def assert_tcb_policy() -> None:
    """Raise ValueError when the TCB policy setting is set and the shared module cannot read it."""
    raw_policy: Final = os.environ.get(TCB_POLICY_ENV)
    if not raw_policy:
        return
    import kubetee_tdx_quote as shared

    try:
        shared.parse_policy(raw_policy)
    except ValueError as error:
        raise ValueError(f"{TCB_POLICY_ENV} does not parse as a TCB policy") from error


# --- one evidence row -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckedRow:
    """A row that passed every check but the binding of the E2EE key, which needs the key discovery names."""
    key_binding: bytes  # REPORTDATA[0:32]
    not_after: float  # the evidence certificate's notAfter
    version: str  # the matched reference's version
    gpu: str  # the supplemental GPU outcome


def gpu_supplemental(nvtrust: object, binding: bytes, reference: Reference) -> str:
    """What can be read from the signed GPU evidence without NVIDIA's verifier. Never part of the decision."""
    if nvtrust is None:
        return "gpu_absent"
    try:
        devices = json.loads(nvtrust) if isinstance(nvtrust, str) else nvtrust
    except (ValueError, RecursionError):
        return "gpu_malformed"
    if devices == []:
        return "gpu_absent"
    if not isinstance(devices, list):
        return "gpu_malformed"
    if not 1 <= len(devices) <= reference.gpu_count:
        return "gpu_count_out_of_range"
    architectures: Final = {GPU_ARCH.get(name) for name in reference.expected_gpus}
    for device in devices:
        if not isinstance(device, dict):
            return "gpu_malformed"
        if device.get("arch") not in architectures:
            return "gpu_arch_mismatch"
        try:
            blob = base64.b64decode(device.get("evidence"), validate=True)
        except (binascii.Error, ValueError, TypeError):
            return "gpu_malformed"
        if len(blob) < 36 or blob[:2] != SPDM_GET_MEASUREMENTS:
            return "gpu_malformed"
        if not hmac.compare_digest(blob[4:36], binding):
            return "gpu_nonce_mismatch"
    return "gpu_nonce_bound"


async def check_row(row: Mapping[str, Any], nonce_hex: str, now: float, verify_quote: QuoteVerifier,
                    listed: References) -> CheckedRow:
    """Checks 1 to 6 of the module docstring on one evidence row; raises ``Rejected``."""
    if row.get("tee_type") != "tdx":
        raise Rejected("tee_type_unsupported", "the evidence is not Intel TDX")
    try:
        certificate = x509.load_der_x509_certificate(_b64(row.get("certificate"), "certificate", MAX_CERTIFICATE_BYTES))
        public_key = certificate.public_key()
        not_before = certificate.not_valid_before_utc.timestamp()
        not_after = certificate.not_valid_after_utc.timestamp()
    except ValueError as error:
        raise Rejected("certificate_invalid", "the evidence certificate does not parse") from error
    if not isinstance(public_key, rsa.RSAPublicKey) or public_key.key_size < 2048:
        raise Rejected("certificate_invalid", "the evidence key is not RSA of 2048 bits or more")
    if not not_before - CLOCK_SKEW <= now <= not_after:
        raise Rejected("certificate_invalid", "the evidence certificate is outside its validity window")
    body: Final = _b64(row.get("attested_body"), "attested_body", MAX_BODY_BYTES)
    try:
        public_key.verify(_b64(row.get("signature"), "signature", 1024), body, padding.PKCS1v15(), hashes.SHA256())
    except InvalidSignature as error:
        raise Rejected("signature_invalid", "the evidence signature does not verify") from error
    signed: Final = parse_json(body, "attested_body")
    evidence: Final = signed.get("evidence") if isinstance(signed, dict) else None
    if not isinstance(evidence, dict):
        raise Rejected("evidence_malformed", "the signed body has no evidence object")
    if signed.get("nonce") != nonce_hex:
        raise Rejected("nonce_mismatch", "the signed body does not carry the gateway's nonce")
    quotes: Final = [evidence[name] for name in ("tdx_quote", "quote") if name in evidence]
    quote_text: Final = row.get("quote")
    if len(quotes) != 1 or not isinstance(quote_text, str) or quotes[0] != quote_text:
        raise Rejected("quote_mismatch", "the signed body does not carry the row's quote")
    quote: Final = await verify_quote(_b64(quote_text, "quote", MAX_QUOTE_BYTES))
    if len(quote.report_data) != 64:
        raise Rejected("quote_invalid", "REPORTDATA is not 64 bytes")
    spki: Final = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    if not hmac.compare_digest(quote.report_data[32:], hashlib.sha256(spki).digest()):
        raise Rejected("report_data_cert_mismatch", "REPORTDATA does not bind the evidence signing key")
    reference: Final = listed.match(quote.mrtd, quote.rtmrs)
    if reference is None:
        raise Rejected("measurement_not_listed", "MRTD and RTMRs are not in the pinned measurement list")
    binding: Final = quote.report_data[:32]
    return CheckedRow(key_binding=binding, not_after=not_after, version=reference.version,
                      gpu=gpu_supplemental(evidence.get("nvtrust_evidence"), binding, reference))


def key_binding(nonce_hex: str, e2e_pubkey: str) -> bytes:
    """REPORTDATA[0:32] of an instance that holds ``e2e_pubkey``, for the nonce the evidence was asked with."""
    return hashlib.sha256((nonce_hex + e2e_pubkey).encode()).digest()


# --- fetching -------------------------------------------------------------------------------------------------

def tls_context() -> ssl.SSLContext:
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3  # api.chutes.ai and llm.chutes.ai serve TLS 1.3 (2026-12-17)
    return context


# Loaded once at import, not on the event loop per request.
TLS: Final = tls_context()


@dataclass
class _Fetcher:
    loop: asyncio.AbstractEventLoop
    client: httpx.AsyncClient


_fetcher: _Fetcher | None = None


def client() -> httpx.AsyncClient:
    """One reused client for discovery, the model list and evidence, per event loop."""
    global _fetcher
    loop = asyncio.get_running_loop()
    if _fetcher is None or _fetcher.loop is not loop or _fetcher.client.is_closed:
        old = _fetcher
        _fetcher = _Fetcher(loop, httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(verify=TLS, limits=httpx.Limits(max_connections=16)),
            timeout=FETCH_TIMEOUT, follow_redirects=False))
        if old is not None and not old.client.is_closed and old.loop.is_running():
            asyncio.run_coroutine_threadsafe(old.client.aclose(), old.loop)
    return _fetcher.client


async def aclose() -> None:
    global _fetcher
    if _fetcher is not None:
        old, _fetcher = _fetcher, None
        if old.loop is asyncio.get_running_loop():
            await old.client.aclose()


async def get(url: str, headers: Mapping[str, str] | None = None, limit: int = MAX_EVIDENCE_BYTES,
              timeout: httpx.Timeout | None = None) -> tuple[int, httpx.Headers, bytes]:
    """GET with a size limit. Raises ``httpx.HTTPError``."""
    async with client().stream("GET", url, headers={"accept-encoding": "identity", **(headers or {})},
                               timeout=timeout or FETCH_TIMEOUT) as response:
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > limit:
                raise httpx.ReadError("document larger than the limit")
            chunks.append(chunk)
        return response.status_code, response.headers, b"".join(chunks)


async def fetch_evidence(chute_id: str, nonce_hex: str) -> bytes:
    if not CHUTE_ID.fullmatch(chute_id) or not HEX64.fullmatch(nonce_hex):
        raise Rejected("verifier_error", "chute id or nonce is not well formed")
    try:
        status, _, body = await get(f"{API_ORIGIN}/chutes/{chute_id}/evidence?nonce={nonce_hex}",
                                    limit=MAX_EVIDENCE_BYTES)
    except httpx.HTTPError as error:
        raise Rejected("evidence_fetch_failed", f"evidence fetch failed ({type(error).__name__})") from error
    if status == 429:
        raise Rejected("evidence_rate_limited", "the evidence route is rate limited")
    if status != 200:
        raise Rejected("evidence_fetch_failed", f"evidence fetch status {status}")
    return body


# --- admissions -----------------------------------------------------------------------------------------------

Fetch = Callable[[str, str], Awaitable[bytes]]


@dataclass
class _Chute:
    nonce: str = ""
    checked_at: float | None = None  # when the nonce of the kept answer was issued
    rows: dict[str, CheckedRow | Rejected] = field(default_factory=dict)
    failure: Rejected | None = None  # the last refresh did not produce an answer
    next_refresh: float = 0.0
    task: asyncio.Task[None] | None = None
    recorded: set[tuple[str, str, str]] = field(default_factory=set)


class Admissions:
    """Per chute: one checked evidence answer, and from it the admission of each instance key."""

    def __init__(self, fetch: Fetch = fetch_evidence, verify_quote: QuoteVerifier = shared_quote_verifier,
                 clock: Callable[[], float] = time.time, listed: Callable[[], References] = references,
                 ttl: float = ADMISSION_TTL, refresh_after: float = REFRESH_AFTER,
                 wait: float = EVIDENCE_WAIT) -> None:
        self._fetch: Final = fetch
        self._verify_quote: Final = verify_quote
        self._clock: Final = clock
        self._listed: Final = listed
        self._ttl: Final = ttl
        self._refresh_after: Final = refresh_after
        self._wait: Final = wait
        self._chutes: Final[dict[str, _Chute]] = {}

    def clear(self) -> None:
        self._chutes.clear()

    def _chute(self, chute_id: str) -> _Chute:
        state = self._chutes.get(chute_id)
        if state is None:
            if len(self._chutes) >= MAX_CHUTES:
                self._chutes.pop(next(iter(self._chutes)))
            state = self._chutes[chute_id] = _Chute()
        return state

    def _fresh(self, state: _Chute, now: float) -> bool:
        return state.checked_at is not None and 0 <= now - state.checked_at < self._ttl

    async def check(self, chute_id: str, instance_id: str, e2e_pubkey: str, *, wait: bool) -> Admission:
        """The admission of one instance key. ``wait``: hold for a running or needed check, up to the limit."""
        state: Final = self._chute(chute_id)
        now: Final = self._clock()
        if not (self._fresh(state, now) and instance_id in state.rows):
            task = self._refresh(chute_id, state)
            if task is not None and wait:
                await asyncio.wait({task}, timeout=self._wait)
        elif now - (state.checked_at or 0.0) >= self._refresh_after:
            self._refresh(chute_id, state)
        admission: Final = self._evaluate(state, instance_id, e2e_pubkey)
        self._record_once(state, instance_id, e2e_pubkey, admission)
        return admission

    def _refresh(self, chute_id: str, state: _Chute) -> asyncio.Task[None] | None:
        """The running check of this chute, a new one when one may start, else None."""
        loop: Final = asyncio.get_running_loop()
        if state.task is not None and not state.task.done() and state.task.get_loop() is loop:
            return state.task
        if self._clock() < state.next_refresh:
            return None
        state.next_refresh = self._clock() + MIN_REFRESH_INTERVAL
        state.task = loop.create_task(self._run(chute_id, state))
        return state.task

    async def _run(self, chute_id: str, state: _Chute) -> None:
        nonce: Final = secrets.token_hex(32)
        issued: Final = self._clock()
        try:
            rows = await self._check_all(await self._fetch(chute_id, nonce), nonce)
        except Rejected as error:
            failure = error
        except Exception as error:  # noqa: BLE001 -- a check never raises into a request
            failure = Rejected("verifier_error", type(error).__name__)
        else:
            state.nonce, state.rows, state.checked_at, state.failure = nonce, rows, issued, None
            state.recorded.clear()
            return
        state.failure = failure
        record("-", failure.outcome, failure.reason)

    async def _check_all(self, body: bytes, nonce: str) -> dict[str, CheckedRow | Rejected]:
        answer: Final = parse_json(body, "the evidence answer")
        listed_rows: Final = answer.get("evidence") if isinstance(answer, dict) else None
        if not isinstance(listed_rows, list) or len(listed_rows) > MAX_ROWS:
            raise Rejected("evidence_malformed", "the evidence answer has no list of rows within the limit")
        listed: Final = self._listed()
        rows: dict[str, CheckedRow | Rejected] = {}
        for row in listed_rows:
            instance_id = row.get("instance_id") if isinstance(row, dict) else None
            if not isinstance(instance_id, str) or not INSTANCE_ID.fullmatch(instance_id):
                continue
            if instance_id in rows:
                rows[instance_id] = Rejected("evidence_malformed", "two evidence rows name this instance")
                continue
            try:
                rows[instance_id] = await check_row(row, nonce, self._clock(), self._verify_quote, listed)
            except Rejected as error:
                rows[instance_id] = error
            except Exception as error:  # noqa: BLE001 -- one row never fails the others
                rows[instance_id] = Rejected("verifier_error", type(error).__name__)
            await asyncio.sleep(0)  # a chute has a handful of rows; let requests run between them
        return rows

    def _evaluate(self, state: _Chute, instance_id: str, e2e_pubkey: str) -> Admission:
        now: Final = self._clock()
        if not self._fresh(state, now):
            running: Final = state.task is not None and not state.task.done()
            if state.failure is not None and not running:
                return Admission(False, state.failure.outcome, state.failure.reason)
            return Admission(False, PENDING, "no evidence result for this chute yet")
        row: Final = state.rows.get(instance_id)
        if row is None:
            return Admission(False, "evidence_missing", "the chute's evidence has no row for this instance")
        if isinstance(row, Rejected):
            return Admission(False, row.outcome, row.reason)
        if now > row.not_after:
            return Admission(False, "certificate_invalid", "the evidence certificate has expired")
        if not hmac.compare_digest(key_binding(state.nonce, e2e_pubkey), row.key_binding):
            return Admission(False, "report_data_key_mismatch", "REPORTDATA does not bind the instance key")
        return Admission(True, ADMITTED, f"measurement {row.version}")

    def _record_once(self, state: _Chute, instance_id: str, e2e_pubkey: str, admission: Admission) -> None:
        """One line per instance key and outcome for each evidence answer, not one per request."""
        key: Final = (instance_id, hashlib.sha256(e2e_pubkey.encode()).hexdigest()[:16], admission.outcome)
        if key in state.recorded:
            return
        if len(state.recorded) >= 4 * MAX_ROWS:
            state.recorded.clear()
        state.recorded.add(key)
        row: Final = state.rows.get(instance_id)
        gpu: Final = row.gpu if isinstance(row, CheckedRow) and self._fresh(state, self._clock()) else "gpu_not_checked"
        record(instance_id, admission.outcome, admission.reason, gpu)


ADMISSIONS: Final = Admissions()
