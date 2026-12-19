# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence check of the key a Chutes instance publishes, before the gateway encrypts a request to it.

Used by ``kubetee_chutes_e2ee`` (``KUBETEE_CHUTES_E2EE``): in the ``record`` state the result is counted and
logged, in the ``enforce`` state a key that did not pass is not used. With the setting off nothing here runs
and nothing is fetched.

It follows Chutes' verification guide (``chutesai/sek8s`` ``docs/tee-verification.md`` and
``tools/tee-verify/verify_chute.py`` at tag ``v1.6.0``).

Where the reference values come from. The measurement list (``GET /servers/tdx/measurements``) and the image
digests (``GET /chutes/image_digests``) are fetched from ``api.chutes.ai`` at run time, over TLS 1.3 with the
public CA roots. They are Chutes' statement of what it has released; they are trusted from Chutes' API and are
**not** part of what the gateway image measures. What the gateway image does fix is the minimum VM image
version it accepts (``KUBETEE_CHUTES_MIN_VM_VERSION``, default ``DEFAULT_MIN_VM_VERSION``, 1.6.0), so an
image below it is refused even while Chutes lists it.

The minimum is 1.6.0 because that is the first VM image whose quote names the workload. Below it the quote
names no chute, and only discovery says which chute an instance serves; Chutes' own ``verify_chute.py``
accepts such an instance ("platform-only") only with ``--allow-platform-only``. Here a minimum below 1.6.0
is refused at start unless ``KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY=1`` is also set. That setting is off by
default, is logged at start, and each instance admitted under it is counted and logged as
``admitted_platform_only``. With the defaults an instance not yet upgraded to 1.6.0 is refused
(``vm_version_below_minimum``).

What a pass states: a TDX guest whose launch measurements are on Chutes' list, at or above the minimum VM
image version, produced a quote over the gateway's nonce and this key, and signed the evidence with a key the
same quote binds; and the same quote binds the pod's workload: the chute asked for, the launch config
discovery lists for the instance, and the registry digest of the container image, which equals the one Chutes
publishes for the instance's chute version. What it does not state: what that container image does (Chutes'
images are not reproducible and a chute's code is delivered at start). A platform-only admission states the
first sentence only, not which chute or model the guest serves.

What is checked, per instance, on the answer of
``GET https://api.chutes.ai/instances/{instance_id}/evidence?nonce=<64 hex>`` (with the row's key, as discovery
is; a fresh nonce of the gateway's own):

1. The row is Intel TDX evidence (``tee_type`` ``tdx``). AMD rows are only returned with ``include_amd=true``,
   which is not passed; an AMD instance is refused.
2. The row's ``signature`` is RSA PKCS#1 v1.5 with SHA-256 over the exact bytes of ``attested_body``, under the
   key of the row's ``certificate`` (RSA of 2048 bits or more, inside its validity window).
3. The signed body carries the gateway's nonce and the row's quote.
4. The TDX quote verifies: signature, PCK chain, Intel collateral and TCB policy, through the overlay's shared
   quote module ``kubetee_tdx_quote`` (the pinned ``dcap-qvl``). This module holds no quote cryptography. Where
   that module is not installed the outcome is ``quote_verifier_unavailable`` and nothing is admitted. With no
   ``KUBETEE_CHUTES_TCB_POLICY`` the status must be ``UpToDate`` with no Intel advisory.
5. REPORTDATA binds the evidence signing key: bytes 32..64 equal the SHA-256 of the certificate's DER
   ``SubjectPublicKeyInfo``.
6. MRTD and RTMR0..RTMR3 equal one entry of the published list, in a copy no older than
   ``KUBETEE_CHUTES_MEASUREMENTS_MAX_AGE_SECONDS`` (default 900). The list is kept in memory and fetched again
   when the copy reaches that age, ahead of it (from half of it) while requests come in, and when a quote
   matches no entry of the copy held; in every case at most once per ``REFERENCE_REFETCH`` seconds. A list
   that cannot be fetched, or does not parse, admits nothing once the copy held has reached the limit.
7. The matched entry's VM image version is at or above the minimum. The version is taken from the matched
   entry, which the hardware signed for, never from the shape of the evidence.
8. REPORTDATA bytes 0..32. With ``n = SHA-256(UTF-8(nonce hex + e2e_pubkey base64))``, the key exactly as
   discovery returned it:
   - VM image below 1.6.0 (platform-only, admitted only with the setting above): the bytes equal ``n``, and
     the row carries no ``workload``.
   - VM image 1.6.0 or later: the row carries ``workload``, and the bytes equal
     ``SHA-256(n || d || c || k || g || s)`` with ``d`` the 32 bytes of ``workload.image_digest``,
     ``c = SHA-256(workload.chute_id)``, ``k = SHA-256(workload.config_id)``,
     ``g = SHA-256(gpu_evidence_raw)`` and ``s = SHA-256(nvswitch_evidence_raw)``, the strings as given.
9. VM image 1.6.0 or later only: ``workload.chute_id`` is the chute asked for; ``workload.config_id`` is the
   launch config discovery lists for the instance; ``workload.image_digest`` is the digest published for the
   instance's chute version (the digest list is fetched once and kept, fetched again at most once per
   ``REFERENCE_REFETCH`` seconds when a digest does not match); and the NVSwitch evidence has exactly the
   matched entry's ``nvswitch_count`` devices (an entry without that count is refused).

Supplemental, recorded and never part of the decision: the GPU evidence (count within the entry's
``gpu_count``, architecture of the entry's GPU model, and the SPDM request nonce of each device equal to
``n``). The GPU's and the NVSwitch's own signatures, certificate chains and reference measurements are not
verified here.

An instance's evidence is requested once. Its key is created inside the guest at start and does not change,
so an admission of (instance, key) is kept (the least recently used leave beyond ``MAX_INSTANCES``) and its
evidence is not requested again: each evidence request makes the guest produce a fresh quote. An instance that
comes back with another key is checked as new. A failed check is repeated on a later use, with a growing
delay. Evidence requests are bounded per process (``EVIDENCE_PER_MINUTE``, ``EVIDENCE_CONCURRENCY``) and stop
for the stated delay when Chutes rate-limits them.

A use that waits for evidence checks (``enforce``) also waits for a list that is due, up to ``LIST_WAIT``; a
use that does not (``record``) starts the fetch and is answered from what is held, so the request that finds
the list past its limit is counted as not admitted and the next one is not.

An admission lasts only while its measurement is published. Every admitted instance is held to each
measurement list fetched after its admission, without a new evidence request: if its MRTD and RTMRs are no
longer listed, or the entry is now below the minimum, the admission is dropped (``measurement_withdrawn``) and
the instance must pass a new evidence check, which a withdrawn measurement fails. And an admission counts
only while the list it was last held to is within the age limit: if no newer list can be fetched, admitted
instances answer ``measurements_unavailable`` from that age on, and count again, without new evidence, as soon
as a list is fetched that still has their measurement. So an image Chutes withdraws stops being used within
one age limit of requests, and an outage of the list stops admissions rather than extending them.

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
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

API_HOST: Final = "api.chutes.ai"
API_ORIGIN: Final = f"https://{API_HOST}"
EVIDENCE_WAIT: Final = 45.0  # the longest a request waits for an evidence check (enforce)
FETCH_TIMEOUT: Final = httpx.Timeout(40.0, connect=10.0)  # the guest takes up to 30 s to gather its evidence
REFERENCE_TIMEOUT: Final = httpx.Timeout(20.0, connect=10.0)
MAX_EVIDENCE_BYTES: Final = 8 * 1024 * 1024  # one instance's evidence; an eight-GPU row is about 350 KiB
MAX_CERTIFICATE_BYTES: Final = 16 * 1024
MAX_BODY_BYTES: Final = 4 * 1024 * 1024
MAX_QUOTE_BYTES: Final = 64 * 1024
MAX_DEVICE_EVIDENCE_BYTES: Final = 4 * 1024 * 1024  # gpu_evidence_raw, nvswitch_evidence_raw
MAX_ID_BYTES: Final = 256  # workload.chute_id, workload.config_id, a chute version
CLOCK_SKEW: Final = 300.0
MAX_CHUTES: Final = 256  # chute states kept by discovery; rows fix the models, so this is far above what is used
MAX_INSTANCES: Final = 4096  # (instance, key) states kept
RETRY_FIRST: Final = 60.0  # a failed check of an instance is not repeated sooner; doubles per failure
RETRY_MAX: Final = 900.0
EVIDENCE_PER_MINUTE: Final = 10  # evidence requests this process starts in any 60 seconds
EVIDENCE_CONCURRENCY: Final = 4
RATE_LIMIT_PAUSE: Final = 60.0  # after a rate-limited evidence request that names no delay
MAX_PAUSE: Final = 300.0

MEASUREMENTS_URL: Final = f"{API_ORIGIN}/servers/tdx/measurements"
MAX_MEASUREMENTS_BYTES: Final = 4 * 1024 * 1024  # 50 KiB on 2026-12-18
MAX_MEASUREMENT_ENTRIES: Final = 4096
DIGESTS_URL: Final = f"{API_ORIGIN}/chutes/image_digests"
DIGESTS_PAGE: Final = 1000
MAX_DIGEST_PAGES: Final = 8
MAX_DIGESTS_BYTES: Final = 8 * 1024 * 1024  # one page
REFERENCE_REFETCH: Final = 60.0  # a published list is fetched again at most this often
LIST_MAX_AGE_ENV: Final = "KUBETEE_CHUTES_MEASUREMENTS_MAX_AGE_SECONDS"
DEFAULT_LIST_MAX_AGE: Final = 900.0  # an instance is admitted, and stays admitted, on a list no older than this
MIN_LIST_MAX_AGE: Final = 2 * REFERENCE_REFETCH  # room for the fetch ahead of the limit and one more
MAX_LIST_MAX_AGE: Final = 86400.0
LIST_WAIT: Final = 30.0  # the longest one use waits for a fetch of the measurement list; the fetch itself goes on
MIN_VM_VERSION_ENV: Final = "KUBETEE_CHUTES_MIN_VM_VERSION"
DEFAULT_MIN_VM_VERSION: Final = "1.6.0"  # the first VM image whose quote names the chute and its container image
PLATFORM_ONLY_ENV: Final = "KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY"  # off: no minimum below WORKLOAD_FROM is accepted
WORKLOAD_FROM: Final = (1, 6, 0)  # from this VM image the quote binds the workload
TCB_POLICY_ENV: Final = "KUBETEE_CHUTES_TCB_POLICY"  # same JSON object as kubetee_tdx_quote's policy; unset: its default

CHUTE_ID: Final = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
INSTANCE_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")
HEX64: Final = re.compile(r"[0-9a-f]{64}")
IMAGE_DIGEST: Final = re.compile(r"sha256:([0-9a-f]{64})")
VM_VERSION: Final = re.compile(r"(\d{1,4})\.(\d{1,4})\.(\d{1,4})(?:-[A-Za-z0-9.]{1,32})?")
_MIN_VERSION: Final = re.compile(r"(\d{1,4})\.(\d{1,4})\.(\d{1,4})")
_REASON: Final = re.compile(r"[^A-Za-z0-9 ._:,()\[\]/-]")
# NVIDIA architecture of each GPU model name the published list uses.
GPU_ARCH: Final = {"h100": "HOPPER", "h200": "HOPPER", "h20": "HOPPER",
                   "b200": "BLACKWELL", "b300": "BLACKWELL", "pro_6000": "BLACKWELL", "rtx_pro_6000": "BLACKWELL"}
SPDM_GET_MEASUREMENTS: Final = b"\x11\xe0"  # SPDM 1.1 GET_MEASUREMENTS; the 32-byte nonce follows two parameters

ADMITTED: Final = "admitted"
ADMITTED_PLATFORM_ONLY: Final = "admitted_platform_only"  # on a VM image below 1.6.0: the quote names no chute
PENDING: Final = "evidence_pending"
OUTCOMES: Final = (
    ADMITTED,
    ADMITTED_PLATFORM_ONLY,
    PENDING,  # no result for this instance yet (a check is running, or may not start yet)
    "evidence_fetch_failed",
    "evidence_rate_limited",
    "evidence_malformed",
    "evidence_missing",  # the evidence route does not know the instance, or answered for another one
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
    "report_data_key_mismatch",  # below VM image 1.6.0: REPORTDATA is not the nonce and this key
    "report_data_binding_mismatch",  # from 1.6.0: REPORTDATA is not the nonce, this key, the workload and the evidence
    "measurement_not_listed",
    "measurements_unavailable",  # no published list within the age limit: not fetched, or it does not parse
    "measurement_withdrawn",  # an admitted instance whose measurement is no longer on the published list
    "vm_version_below_minimum",
    "workload_missing",  # VM image 1.6.0 or later without a workload
    "workload_unexpected",  # a workload on a VM image that binds none
    "workload_chute_mismatch",
    "workload_config_mismatch",
    "image_digest_mismatch",
    "image_digests_unavailable",  # the published digests could not be fetched or do not parse
    "nvswitch_count_mismatch",
    "nvswitch_count_unlisted",  # the matched entry does not say how many NVSwitches the host class has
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
    level = logging.INFO if outcome in (ADMITTED, PENDING) else logging.WARNING  # platform-only: a warning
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


# --- one lock per running loop --------------------------------------------------------------------------------

class LoopLock:
    """An asyncio lock per running loop (a lock belongs to the loop that first waits on it)."""

    def __init__(self) -> None:
        self._locks: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}

    def get(self) -> asyncio.Lock:
        loop: Final = asyncio.get_running_loop()
        held: Final = self._locks.get(id(loop))
        if held is None or held[0] is not loop:
            self._locks = {key: value for key, value in self._locks.items() if not value[0].is_closed()}
            self._locks[id(loop)] = (loop, asyncio.Lock())
        return self._locks[id(loop)][1]


# --- the minimum VM image version -----------------------------------------------------------------------------

def vm_version(text: object) -> tuple[int, int, int] | None:
    """The X.Y.Z of a published VM image version, ignoring a suffix; None when it is not one."""
    match: Final = VM_VERSION.fullmatch(text) if isinstance(text, str) else None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3))) if match else None


def allow_platform_only() -> bool:
    """Whether instances on a VM image below 1.6.0 may be admitted. Off unless the setting says ``1`` or ``true``."""
    raw: Final = (os.environ.get(PLATFORM_ONLY_ENV) or "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw in ("1", "true"):
        return True
    raise ValueError(f"{PLATFORM_ONLY_ENV} must be 1 or 0")


def minimum_vm_version() -> tuple[int, int, int]:
    """The lowest VM image version admitted: the setting, else the default. Raises ValueError on a bad setting.

    A value below 1.6.0 is a bad setting unless ``KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY`` is on: the quote of such
    an instance names no chute, so only discovery says which chute it serves.
    """
    raw: Final = (os.environ.get(MIN_VM_VERSION_ENV) or "").strip() or DEFAULT_MIN_VM_VERSION
    match: Final = _MIN_VERSION.fullmatch(raw)
    if match is None:
        raise ValueError(f"{MIN_VM_VERSION_ENV} is not a version of the form 1.6.0")
    minimum: Final = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if minimum < WORKLOAD_FROM and not allow_platform_only():
        raise ValueError(f"{MIN_VM_VERSION_ENV} is below 1.6.0, where the quote binds no workload; "
                         f"{PLATFORM_ONLY_ENV}=1 is needed to admit such instances")
    return minimum


def list_max_age() -> float:
    """Seconds a fetched measurement list may be used: the setting, else the default. ValueError on a bad one."""
    raw: Final = (os.environ.get(LIST_MAX_AGE_ENV) or "").strip()
    if raw == "":
        return DEFAULT_LIST_MAX_AGE
    if not re.fullmatch(r"\d{1,6}", raw) or not MIN_LIST_MAX_AGE <= int(raw) <= MAX_LIST_MAX_AGE:
        raise ValueError(f"{LIST_MAX_AGE_ENV} must be whole seconds from {int(MIN_LIST_MAX_AGE)} to {int(MAX_LIST_MAX_AGE)}")
    return float(raw)


# --- the published measurement list ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    """One published (VM image, measurement): what the evidence check reads of it."""
    version: str
    vm_version: tuple[int, int, int]
    gpu_count: int
    nvswitch_count: int | None  # None: the entry does not record it
    expected_gpus: tuple[str, ...]


def _register(value: object) -> str:
    if not isinstance(value, str) or len(value) != 96:
        raise ValueError("register is not 48 bytes of hex")
    bytes.fromhex(value)
    return value.lower()


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 4096 else None


class References:
    """Chutes' published TDX measurements: MRTD and RTMR0..RTMR3 of each accepted VM image and host class."""

    def __init__(self, entries: Mapping[tuple[str, ...], Reference], skipped: int = 0) -> None:
        self._entries: Final = dict(entries)
        self.skipped: Final = skipped  # entries that could not be read, and register sets listed for two versions

    def __len__(self) -> int:
        return len(self._entries)

    @classmethod
    def parse(cls, body: bytes) -> References:
        """The answer of ``GET /servers/tdx/measurements``. An entry that cannot be read matches nothing."""
        try:
            listed = parse_json(body, "the measurement list")
        except Rejected as error:
            raise Rejected("measurements_unavailable", "the measurement list does not parse") from error
        if not isinstance(listed, list) or len(listed) > MAX_MEASUREMENT_ENTRIES:
            raise Rejected("measurements_unavailable", "the measurement list is not a list within the limit")
        entries: dict[tuple[str, ...], Reference] = {}
        conflicting: set[tuple[str, ...]] = set()
        skipped = 0
        for item in listed:
            try:
                key = tuple(_register(item[name]) for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3"))
                version = vm_version(item["version"])
                if version is None:
                    raise ValueError("version")
                gpus = tuple(sorted({name for name in item.get("expected_gpus") or () if isinstance(name, str)}))
                reference = Reference(item["version"], version, _count(item.get("gpu_count")) or 0,
                                      _count(item.get("nvswitch_count")), gpus)
            except (ValueError, KeyError, TypeError, AttributeError):
                skipped += 1
                continue
            known = entries.get(key)
            if key in conflicting or (known is not None and known.vm_version != version):
                conflicting.add(key)  # one register set listed for two VM image versions: neither is taken
                entries.pop(key, None)
                skipped += 1
                continue
            if known is not None:  # one image listed for two host classes that measure the same
                reference = Reference(
                    known.version, version, max(known.gpu_count, reference.gpu_count),
                    known.nvswitch_count if known.nvswitch_count == reference.nvswitch_count else None,
                    tuple(sorted({*known.expected_gpus, *reference.expected_gpus})))
            entries[key] = reference
        if not entries:
            raise Rejected("measurements_unavailable", "the measurement list has no readable entry")
        return cls(entries, skipped)

    def match(self, mrtd: str, rtmrs: tuple[str, str, str, str]) -> Reference | None:
        return self._entries.get((mrtd.lower(), *(value.lower() for value in rtmrs)))


async def fetch_measurements() -> bytes:
    """The published TDX measurement list. Public; no key is sent."""
    try:
        status, _, body = await get(MEASUREMENTS_URL, limit=MAX_MEASUREMENTS_BYTES, timeout=REFERENCE_TIMEOUT)
    except httpx.HTTPError as error:
        raise Rejected("measurements_unavailable", f"measurement list fetch failed ({type(error).__name__})") from error
    if status != 200:
        raise Rejected("measurements_unavailable", f"measurement list fetch status {status}")
    return body


class PublishedList:
    """The measurement list, fetched at run time and used for at most ``max_age`` seconds.

    Fetched when none is held or the copy held is older than the limit; ahead of the limit, from half of it,
    while requests come in; and when a quote matches no entry of the copy held. In every case at most once per
    ``REFERENCE_REFETCH`` seconds, and one fetch at a time. A list that cannot be fetched, or does not parse,
    replaces nothing: the copy held serves until it reaches the limit, and from then on nothing is admitted.
    """

    def __init__(self, fetch: Callable[[], Awaitable[bytes]] = fetch_measurements,
                 clock: Callable[[], float] = time.monotonic,
                 max_age: Callable[[], float] = list_max_age) -> None:
        self._fetch: Final = fetch
        self._clock: Final = clock
        self._max_age: Final = max_age
        self.clear()

    def clear(self) -> None:
        self._held: References | None = None
        self._fetched_at = float("-inf")
        self._attempted_at = float("-inf")
        self._failure: Rejected | None = None
        self._task: asyncio.Task[None] | None = None
        self.fetches = 0
        self.serial = 0  # the number of the copy held: one more with every list fetched

    def in_force(self, fetched_at: float) -> bool:
        """Whether a list fetched at that time is within the age limit. A limit that does not parse: never."""
        try:
            return self._clock() - fetched_at <= self._max_age()
        except ValueError:
            return False

    @property
    def fresh(self) -> bool:
        return self._held is not None and self.in_force(self._fetched_at)

    def snapshot(self) -> tuple[References | None, int, float]:
        """The copy held, its number and when it was fetched."""
        return self._held, self.serial, self._fetched_at

    def refresh(self) -> asyncio.Task[None] | None:
        """The fetch running on this loop, a new one where one may start, else None."""
        loop: Final = asyncio.get_running_loop()
        task: Final = self._task
        if task is not None and not task.done() and not task.get_loop().is_closed():
            return task if task.get_loop() is loop else None
        if self._clock() - self._attempted_at < REFERENCE_REFETCH:
            return None
        self._attempted_at = self._clock()
        self._task = loop.create_task(self._refetch())
        return self._task

    async def _refetch(self) -> None:
        """One fetch. It does not raise: a failure is kept for those who asked."""
        self.fetches += 1
        try:
            held = References.parse(await self._fetch())
        except Rejected as error:
            self._failure = Rejected("measurements_unavailable", error.reason)
        except Exception as error:  # noqa: BLE001 -- a fetch that fails in any way admits nothing
            self._failure = Rejected("measurements_unavailable", type(error).__name__)
        else:
            self._held, self._fetched_at, self._failure = held, self._clock(), None
            self.serial += 1
            _log.info("chutes evidence: measurement list fetched: entries=%d unreadable=%d", len(held), held.skipped)
            return
        _log.warning("chutes evidence: measurement list not fetched: reason=%s", _text(self._failure.reason))

    async def _refreshed(self) -> None:
        """Wait for one fetch, where one runs or may start, up to ``LIST_WAIT``.

        The fetch is a task of its own: it goes on when the one waiting gives up or is cancelled.
        """
        task: Final = self.refresh()
        if task is not None:
            await asyncio.wait({task}, timeout=LIST_WAIT)

    async def current(self) -> References:
        """The list, no older than the limit. ``measurements_unavailable`` when there is none."""
        if not self.fresh:
            await self._refreshed()
        held: Final = self._held
        if held is None or not self.in_force(self._fetched_at):
            raise Rejected("measurements_unavailable", self._failure.reason if self._failure is not None else (
                "no measurement list yet" if held is None else "the measurement list held is older than the limit"))
        try:
            if self._clock() - self._fetched_at > self._max_age() / 2:
                self.refresh()  # ahead of the limit, so that one failed fetch does not stop admissions
        except ValueError:
            pass
        return held

    async def ensure(self) -> None:
        """Hold a list before an instance is asked for evidence: without one its quote could not be judged."""
        await self.current()

    async def match(self, mrtd: str, rtmrs: tuple[str, str, str, str]) -> Reference:
        held: Final = await self.current()
        reference = held.match(mrtd, rtmrs)
        if reference is None:
            await self._refreshed()  # the entry may have been published after the copy held was fetched
            newer: Final = self._held
            if newer is not None and newer is not held and self.in_force(self._fetched_at):
                reference = newer.match(mrtd, rtmrs)
        if reference is None:
            if self._failure is not None:
                raise Rejected("measurements_unavailable", self._failure.reason)
            raise Rejected("measurement_not_listed", "MRTD and RTMRs are not in the published measurement list")
        return reference


# --- the published image digests ------------------------------------------------------------------------------

async def fetch_digest_page(page: int) -> bytes:
    """One page of the published image digests. Public; no key is sent."""
    try:
        status, _, body = await get(f"{DIGESTS_URL}?page={page}&limit={DIGESTS_PAGE}", limit=MAX_DIGESTS_BYTES,
                                    timeout=REFERENCE_TIMEOUT)
    except httpx.HTTPError as error:
        raise Rejected("image_digests_unavailable", f"image digest fetch failed ({type(error).__name__})") from error
    if status != 200:
        raise Rejected("image_digests_unavailable", f"image digest fetch status {status}")
    return body


def parse_digest_page(body: bytes) -> tuple[dict[str, dict[str, str]], int, int]:
    """One page: chute id -> chute version -> image digest, with the page size and the total the page states."""
    try:
        page = parse_json(body, "the image digest list")
        items, limit, total = page["items"], page["limit"], page["total"]
        if not isinstance(items, list) or type(limit) is not int or type(total) is not int or limit < 1 or total < 0:
            raise ValueError("page")
    except (Rejected, ValueError, KeyError, TypeError) as error:
        raise Rejected("image_digests_unavailable", "the image digest list does not parse") from error
    digests: dict[str, dict[str, str]] = {}
    for item in items:
        try:
            chute_id, versions = item["chute_id"], item["versions"]
            if not isinstance(chute_id, str) or not CHUTE_ID.fullmatch(chute_id) or not isinstance(versions, list):
                continue
            for listed in versions:
                version, digest = listed["version"], listed["image_digest"]
                if (isinstance(version, str) and 0 < len(version) <= MAX_ID_BYTES and isinstance(digest, str)
                        and IMAGE_DIGEST.fullmatch(digest)):
                    digests.setdefault(chute_id, {})[version] = digest
        except (KeyError, TypeError):
            continue  # an item that cannot be read publishes nothing
    return digests, limit, total


class PublishedDigests:
    """The image digest Chutes publishes per chute and chute version, fetched once and kept.

    Fetched again only when a digest does not match the copy held, at most once per ``REFERENCE_REFETCH``
    seconds (the route is rate limited per client address). A fetch that fails admits nothing.
    """

    def __init__(self, fetch: Callable[[int], Awaitable[bytes]] = fetch_digest_page,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._fetch: Final = fetch
        self._clock: Final = clock
        self._lock: Final = LoopLock()
        self.clear()

    def clear(self) -> None:
        self._held: dict[str, dict[str, str]] | None = None
        self._attempted_at = float("-inf")
        self._failure: Rejected | None = None
        self.fetches = 0

    def _matches(self, chute_id: str, version: str, digest: str) -> bool:
        published: Final = (self._held or {}).get(chute_id, {}).get(version)
        return published is not None and hmac.compare_digest(published.encode(), digest.encode())

    async def _load(self) -> dict[str, dict[str, str]]:
        digests: dict[str, dict[str, str]] = {}
        for page in range(MAX_DIGEST_PAGES):
            listed, limit, total = parse_digest_page(await self._fetch(page))
            for chute_id, versions in listed.items():
                digests.setdefault(chute_id, {}).update(versions)
            if (page + 1) * limit >= total:
                return digests
        raise Rejected("image_digests_unavailable", "the image digest list has more pages than the limit")

    async def check(self, chute_id: str, version: str, digest: str) -> None:
        """Raise ``Rejected`` unless ``digest`` is the one published for this version of the chute."""
        if self._matches(chute_id, version, digest):
            return
        held: Final = self._held
        async with self._lock.get():
            if self._held is not held and self._matches(chute_id, version, digest):
                return
            if self._clock() - self._attempted_at < REFERENCE_REFETCH:
                if self._held is None or self._failure is not None:
                    failure: Final = self._failure or Rejected("image_digests_unavailable", "no image digest list yet")
                    raise Rejected("image_digests_unavailable", failure.reason)
                raise Rejected("image_digest_mismatch", "the image is not the one published for the instance's chute version")
            self._attempted_at = self._clock()
            self.fetches += 1
            try:
                self._held = await self._load()
            except Rejected as error:
                self._failure = error
                raise Rejected("image_digests_unavailable", error.reason) from error
            except Exception as error:  # noqa: BLE001 -- a fetch that fails in any way admits nothing
                self._failure = Rejected("image_digests_unavailable", type(error).__name__)
                raise Rejected("image_digests_unavailable", type(error).__name__) from error
            self._failure = None
            _log.info("chutes evidence: image digest list fetched: chutes=%d", len(self._held))
        if not self._matches(chute_id, version, digest):
            raise Rejected("image_digest_mismatch", "the image is not the one published for the instance's chute version")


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
    if policy is None and tuple(getattr(verified, "advisory_ids", None) or ()):
        # Chutes' rule for its own hosts, and the guide's for a verifier: UpToDate with no Intel advisory. A TCB
        # policy setting replaces this rule with its own list of advisories to refuse.
        raise Rejected("tcb_policy", "Intel advisories apply to the platform")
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
class Instance:
    """What discovery states about the instance a request would be encrypted to."""
    chute_id: str
    instance_id: str
    e2e_pubkey: str
    config_id: str | None = None  # its launch config
    version: str | None = None  # the chute version it runs


@dataclass(frozen=True)
class CheckedRow:
    """A row that passed checks 1 to 5: what the remaining checks read."""
    quote: Quote
    signed_evidence: Mapping[str, Any]  # the evidence object of the signed body


@dataclass(frozen=True)
class Workload:
    image_digest: str  # "sha256:" and 64 hex characters
    chute_id: str
    config_id: str


def gpu_supplemental(devices_json: object, binding: bytes, reference: Reference) -> str:
    """What can be read from the GPU evidence without NVIDIA's verifier. Never part of the decision.

    ``binding`` is ``n``, the hash of the nonce and the key: the GPU evidence carries it on every VM image.
    """
    if devices_json is None or devices_json == "":
        return "gpu_absent"
    try:
        devices = json.loads(devices_json) if isinstance(devices_json, str) else devices_json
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


async def check_row(row: Mapping[str, Any], nonce_hex: str, now: float, verify_quote: QuoteVerifier) -> CheckedRow:
    """Checks 1 to 5 of the module docstring on one evidence row; raises ``Rejected``."""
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
    return CheckedRow(quote=quote, signed_evidence=evidence)


def key_binding(nonce_hex: str, e2e_pubkey: str) -> bytes:
    """``n``: the hash of the nonce the evidence was asked with and the key, both as text."""
    return hashlib.sha256((nonce_hex + e2e_pubkey).encode()).digest()


def parse_workload(value: object) -> Workload:
    """The row's ``workload``: three strings, the digest in its registry form."""
    if not isinstance(value, dict):
        raise Rejected("evidence_malformed", "the workload is not an object")
    digest, chute_id, config_id = value.get("image_digest"), value.get("chute_id"), value.get("config_id")
    if not isinstance(digest, str) or not IMAGE_DIGEST.fullmatch(digest):
        raise Rejected("evidence_malformed", "the workload's image digest is not a sha256 digest")
    for text in (chute_id, config_id):
        if not isinstance(text, str) or not 0 < len(text.encode()) <= MAX_ID_BYTES:
            raise Rejected("evidence_malformed", "the workload's chute or launch config id is not text within its limit")
    return Workload(digest, chute_id, config_id)  # type: ignore[arg-type]  -- both checked to be str above


def workload_binding(n: bytes, workload: Workload, gpu_evidence_raw: str, nvswitch_evidence_raw: str) -> bytes:
    """REPORTDATA[0:32] of a quote issued to a pod on VM image 1.6.0 or later (192 bytes hashed)."""
    return hashlib.sha256(
        n + bytes.fromhex(workload.image_digest.removeprefix("sha256:"))
        + hashlib.sha256(workload.chute_id.encode()).digest() + hashlib.sha256(workload.config_id.encode()).digest()
        + hashlib.sha256(gpu_evidence_raw.encode()).digest() + hashlib.sha256(nvswitch_evidence_raw.encode()).digest()
    ).digest()


def _device_evidence(row: Mapping[str, Any], name: str) -> str:
    value: Final = row.get(name)
    if not isinstance(value, str) or len(value) > MAX_DEVICE_EVIDENCE_BYTES:
        raise Rejected("evidence_malformed", f"{name} is not text within its size limit")
    return value


async def admit_row(row: Mapping[str, Any], checked: CheckedRow, instance: Instance, nonce_hex: str,
                    listed: PublishedList, digests: PublishedDigests, minimum: tuple[int, int, int]) -> tuple[Reference, str]:
    """Checks 6 to 9 of the module docstring; returns the matched entry and the supplemental GPU outcome."""
    quote: Final = checked.quote
    reference: Final = await listed.match(quote.mrtd, quote.rtmrs)
    if reference.vm_version < minimum:
        raise Rejected("vm_version_below_minimum", f"VM image {_text(reference.version, 32)} is below the minimum")
    n: Final = key_binding(nonce_hex, instance.e2e_pubkey)
    workload_field: Final = row.get("workload")
    if reference.vm_version < WORKLOAD_FROM:
        # Before 1.6.0 the guest binds no workload: one on such a row was not computed by the guest.
        if workload_field is not None:
            raise Rejected("workload_unexpected", "a workload on a VM image that binds none")
        if not hmac.compare_digest(quote.report_data[:32], n):
            raise Rejected("report_data_key_mismatch", "REPORTDATA does not bind the instance key")
        signed: Final = checked.signed_evidence
        return reference, gpu_supplemental(signed.get("gpu_evidence", signed.get("nvtrust_evidence")), n, reference)
    # From 1.6.0 the guest always binds the workload of the pod it answers for.
    if workload_field is None:
        raise Rejected("workload_missing", "VM image 1.6.0 or later without a workload")
    workload: Final = parse_workload(workload_field)
    gpu_raw: Final = _device_evidence(row, "gpu_evidence_raw")
    switch_raw: Final = _device_evidence(row, "nvswitch_evidence_raw")
    if not hmac.compare_digest(quote.report_data[:32], workload_binding(n, workload, gpu_raw, switch_raw)):
        raise Rejected("report_data_binding_mismatch",
                       "REPORTDATA does not bind the instance key, the workload and the evidence returned")
    if workload.chute_id != instance.chute_id:
        raise Rejected("workload_chute_mismatch", "the quote is for another chute")
    if not instance.config_id or workload.config_id != instance.config_id:
        raise Rejected("workload_config_mismatch", "the quote is not for the launch config discovery lists for the instance")
    if reference.nvswitch_count is None:
        raise Rejected("nvswitch_count_unlisted", "the matched measurement does not record its NVSwitches")
    try:
        switches = parse_json(switch_raw or "[]", "nvswitch_evidence_raw")
    except Rejected as error:
        raise Rejected("evidence_malformed", "nvswitch_evidence_raw is not strict JSON") from error
    if not isinstance(switches, list):
        raise Rejected("evidence_malformed", "nvswitch_evidence_raw is not a list")
    if len(switches) != reference.nvswitch_count:
        raise Rejected("nvswitch_count_mismatch", f"{len(switches)} NVSwitches attested, {reference.nvswitch_count} expected")
    if not instance.version:
        raise Rejected("image_digest_mismatch", "discovery lists no chute version for the instance")
    await digests.check(instance.chute_id, instance.version, workload.image_digest)
    return reference, gpu_supplemental(gpu_raw, n, reference)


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


def retry_after(headers: Mapping[str, str], default: float, maximum: float) -> float:
    value: Final = (headers.get("retry-after") or "").strip()
    return min(float(value), maximum) if value.isdigit() else default


async def fetch_evidence(instance_id: str, nonce_hex: str, api_key: str) -> bytes:
    """The evidence of one instance, for this nonce. The route takes the row's key, as discovery does."""
    if not INSTANCE_ID.fullmatch(instance_id) or not HEX64.fullmatch(nonce_hex):
        raise Rejected("verifier_error", "instance id or nonce is not well formed")
    try:
        status, headers, body = await get(f"{API_ORIGIN}/instances/{instance_id}/evidence?nonce={nonce_hex}",
                                          headers={"Authorization": f"Bearer {api_key}"}, limit=MAX_EVIDENCE_BYTES)
    except httpx.HTTPError as error:
        raise Rejected("evidence_fetch_failed", f"evidence fetch failed ({type(error).__name__})") from error
    if status == 200:
        return body
    if status == 429:
        limited: Final = Rejected("evidence_rate_limited", "the evidence route is rate limited")
        limited.retry_after = retry_after(headers, RATE_LIMIT_PAUSE, MAX_PAUSE)  # type: ignore[attr-defined]
        raise limited
    if status == 404:
        raise Rejected("evidence_missing", "the evidence route does not know the instance")
    if status == 409:  # an AMD SEV-SNP instance, which the route leaves out unless asked with include_amd
        raise Rejected("tee_type_unsupported", "the instance is not Intel TDX")
    raise Rejected("evidence_fetch_failed", f"evidence fetch status {status}")


# --- admissions -----------------------------------------------------------------------------------------------

Fetch = Callable[[str, str, str], Awaitable[bytes]]


@dataclass
class _State:
    admission: Admission | None = None  # the result of the last finished check
    task: asyncio.Task[None] | None = None
    retry_at: float = 0.0  # a failed check is not repeated before
    failures: int = 0
    measurement: tuple[str, tuple[str, str, str, str]] | None = None  # MRTD and RTMRs of the admitted quote
    serial: int = 0  # the measurement list the admission was last held to
    listed_at: float = float("-inf")  # when that list was fetched


class Admissions:
    """Per (chute, instance, key): one evidence check, and its result for as long as its measurement is listed.

    The evidence of an admitted (instance, key) is not requested a second time. Its admission is held to every
    measurement list fetched after it: while the measurement is on the list, at or above the minimum VM image
    version, the admission stands; once it is not, the admission is dropped (``measurement_withdrawn``) and the
    instance is checked as new. An admission counts only while the list it was last held to is within the age
    limit: when no newer list can be fetched it answers ``measurements_unavailable`` until one is.
    """

    def __init__(self, fetch: Fetch = fetch_evidence, verify_quote: QuoteVerifier = shared_quote_verifier,
                 clock: Callable[[], float] = time.time, listed: PublishedList | None = None,
                 digests: PublishedDigests | None = None, wait: float = EVIDENCE_WAIT,
                 minimum: Callable[[], tuple[int, int, int]] = minimum_vm_version,
                 per_minute: int = EVIDENCE_PER_MINUTE) -> None:
        self._fetch: Final = fetch
        self._verify_quote: Final = verify_quote
        self._clock: Final = clock
        self.listed: Final = PublishedList() if listed is None else listed
        self.digests: Final = PublishedDigests() if digests is None else digests
        self._wait: Final = wait
        self._minimum: Final = minimum
        self._per_minute: Final = per_minute
        self._states: Final[dict[tuple[str, str, str], _State]] = {}
        self._starts: Final[deque[float]] = deque()  # when the evidence requests of the last minute started
        self._tasks: set[asyncio.Task[None]] = set()  # the checks in flight
        self._paused_until = 0.0

    def clear(self) -> None:
        self._states.clear()
        self._starts.clear()
        self._tasks = set()
        self._paused_until = 0.0
        self.listed.clear()
        self.digests.clear()

    def _state(self, instance: Instance) -> _State:
        key: Final = (instance.chute_id, instance.instance_id, hashlib.sha256(instance.e2e_pubkey.encode()).hexdigest())
        state = self._states.pop(key, None)  # taken out and put back: the order is least recently used first
        if state is None:
            state = _State()
            for old in list(self._states):
                if len(self._states) < MAX_INSTANCES:
                    break
                task = self._states[old].task
                if task is None or task.done():
                    del self._states[old]
        self._states[key] = state
        return state

    def _listed_now(self, state: _State, minimum: tuple[int, int, int]) -> bool:
        """Hold an admission to the list held now; False when its measurement is not on it or is below the minimum."""
        held, serial, fetched_at = self.listed.snapshot()
        reference: Final = held.match(*state.measurement) if held is not None and state.measurement is not None else None
        if reference is None or reference.vm_version < minimum:
            return False
        state.serial, state.listed_at = serial, fetched_at
        return True

    async def _hold_to_list(self, states: Mapping[str, _State], wait: bool) -> None:
        """Hold the admitted ones to the list in force; drop those whose measurement left it."""
        admitted: Final = {instance_id: state for instance_id, state in states.items()
                           if state.admission is not None and state.admission.ok}
        if not admitted:
            return
        if not wait and not self.listed.fresh:
            self.listed.refresh()  # a request that does not wait for checks does not wait for the list either
            return
        try:
            await self.listed.current()
            minimum = self._minimum()
        except (Rejected, ValueError):
            return  # nothing to hold them to: each one answers for as long as its own list is within the limit
        serial: Final = self.listed.serial
        for instance_id, state in admitted.items():
            if state.serial == serial or self._listed_now(state, minimum):
                continue
            state.admission, state.measurement, state.failures, state.retry_at = None, None, 0, 0.0
            record(instance_id, "measurement_withdrawn", "the measurement is no longer on the published list")

    def _result(self, state: _State) -> Admission:
        if state.admission is not None and state.admission.ok:
            if self.listed.in_force(state.listed_at):
                return state.admission
            return Admission(False, "measurements_unavailable",
                             "admitted on a measurement list older than the limit; no newer one could be fetched")
        if state.task is not None and not state.task.done():
            return Admission(False, PENDING, "the evidence check of this instance is running")
        if state.admission is not None:
            return state.admission
        return Admission(False, PENDING, "the evidence check of this instance has not started")

    async def check_many(self, instances: list[Instance], *, api_key: str = "", wait: bool) -> dict[str, Admission]:
        """The admission of each instance key, by instance id.

        An instance key that passed is answered from memory, once held to the measurement list in force: its
        evidence is not asked for again. For every other one a check is started where one may start. ``wait``:
        hold for a measurement list that is due, and, with none admitted, until the first check passes, every
        started check has ended, or the limit is reached.
        """
        states: Final = {instance.instance_id: self._state(instance) for instance in instances}
        await self._hold_to_list(states, wait)
        tasks: set[asyncio.Task[None]] = set()
        for instance in instances:
            state = states[instance.instance_id]
            if state.admission is None or not state.admission.ok:
                task = self._start(state, instance, api_key)
                if task is not None:
                    tasks.add(task)
        if wait:
            loop: Final = asyncio.get_running_loop()
            deadline: Final = loop.time() + self._wait
            while tasks and not any(self._result(state).ok for state in states.values()):
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                _, tasks = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        return {instance_id: self._result(state) for instance_id, state in states.items()}

    async def check(self, instance: Instance, *, api_key: str = "", wait: bool) -> Admission:
        """The admission of one instance key. ``wait``: hold for its check, up to the limit."""
        return (await self.check_many([instance], api_key=api_key, wait=wait))[instance.instance_id]

    def _start(self, state: _State, instance: Instance, api_key: str) -> asyncio.Task[None] | None:
        """The running check of this instance key, a new one when one may start, else None."""
        loop: Final = asyncio.get_running_loop()
        if state.task is not None and not state.task.done() and state.task.get_loop() is loop:
            return state.task
        now: Final = self._clock()
        while self._starts and now - self._starts[0] >= 60.0:
            self._starts.popleft()
        # A check of a loop that has closed will never end: it is not counted as in flight.
        self._tasks = {task for task in self._tasks if not task.done() and not task.get_loop().is_closed()}
        if (now < state.retry_at or now < self._paused_until or len(self._tasks) >= EVIDENCE_CONCURRENCY
                or len(self._starts) >= self._per_minute):
            return None
        self._starts.append(now)
        state.task = loop.create_task(self._run(state, instance, api_key))
        self._tasks.add(state.task)
        return state.task

    async def _run(self, state: _State, instance: Instance, api_key: str) -> None:
        nonce: Final = secrets.token_hex(32)
        try:
            reference, gpu, state.measurement, minimum = await self._check(instance, nonce, api_key)
            if not self._listed_now(state, minimum):  # a list fetched while the rest of the check ran
                raise Rejected("measurement_withdrawn", "the measurement is no longer on the published list")
        except Rejected as error:
            failure = error
        except Exception as error:  # noqa: BLE001 -- a check never raises into a request
            failure = Rejected("verifier_error", type(error).__name__)
        else:
            outcome: Final = ADMITTED if reference.vm_version >= WORKLOAD_FROM else ADMITTED_PLATFORM_ONLY
            state.admission, state.failures = Admission(True, outcome, f"VM image {_text(reference.version, 32)}"), 0
            record(instance.instance_id, outcome, state.admission.reason, gpu)
            return
        state.failures += 1
        state.retry_at = self._clock() + min(RETRY_FIRST * 2 ** min(state.failures - 1, 8), RETRY_MAX)
        if failure.outcome == "evidence_rate_limited":
            self._paused_until = self._clock() + getattr(failure, "retry_after", RATE_LIMIT_PAUSE)
        state.admission = Admission(False, failure.outcome, failure.reason)
        record(instance.instance_id, failure.outcome, failure.reason)

    async def _check(self, instance: Instance, nonce: str, api_key: str
                     ) -> tuple[Reference, str, tuple[str, tuple[str, str, str, str]], tuple[int, int, int]]:
        try:
            minimum = self._minimum()
        except ValueError as error:
            raise Rejected("verifier_error", "the minimum VM image version setting is not accepted") from error
        await self.listed.ensure()  # no guest is asked for a quote that could not be judged
        row: Final = parse_json(await self._fetch(instance.instance_id, nonce, api_key), "the evidence answer")
        if not isinstance(row, dict):
            raise Rejected("evidence_malformed", "the evidence answer is not an object")
        if row.get("instance_id") != instance.instance_id:
            raise Rejected("evidence_missing", "the evidence answer is not for this instance")
        checked: Final = await check_row(row, nonce, self._clock(), self._verify_quote)
        reference, gpu = await admit_row(row, checked, instance, nonce, self.listed, self.digests, minimum)
        return reference, gpu, (checked.quote.mrtd, checked.quote.rtmrs), minimum


ADMISSIONS: Final = Admissions()
