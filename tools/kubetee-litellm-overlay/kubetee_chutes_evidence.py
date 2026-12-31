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

Where the evidence comes from: the chute's own route,
``GET https://api.chutes.ai/chutes/{chute_id}/evidence?nonce=<64 hex>&include_amd=false``. It is public for a
public chute, so **no key is sent**: the answer is not trusted for where it came from, only for what the checks
below prove about it. One call makes every instance of the chute produce a quote over the same nonce, a fresh
one of the gateway's own for each call. The per-instance route is not used: in Chutes' published source it
passes only an account key with the admin flag.

Which row belongs to an instance is decided by the binding in the quote, not by the row's ``instance_id`` or
its place in the list: the row whose REPORTDATA is the one check 8 computes from the gateway's nonce and the
exact ``e2e_pubkey`` discovery returned. That first look reads the quote without verifying it and only picks
the row; every check then runs on it. Where several rows claim the key, each is checked until one passes, those
that carry the instance's id first, with at most ``MAX_QUOTES_PER_KEY`` quote verifications. The id only sets
the order: a junk row beside the genuine one refuses nothing, unless as many junk rows as that limit carry the
id too. A row that merely carries the instance's id is checked too when no row binds the key, so that the
refusal says why (its key binding cannot pass). An instance the answer lists as failed
(``evidence_instance_failed``) or excluded (``evidence_instance_excluded``), or leaves out
(``evidence_missing``), is not admitted.

What is checked, per instance:

1. The row is Intel TDX evidence (``tee_type`` ``tdx``). AMD instances are left out of the answer
   (``include_amd=false``, stated because Chutes has announced that the default will change); an AMD row is
   refused.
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
   when the copy reaches that age, ahead of it (from half of it) while it is in use, and when a quote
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

No request asks for evidence where an instance that passed is known: ``kubetee_chutes_e2ee`` looks at the
instances of every model beside the requests (``Ahead``), and this module says what it may ask and when.
Evidence is asked for as rarely as the checks allow, because each call makes every guest of the chute produce a
quote. An instance's key is created inside the guest at start and does not change, so an admission of
(instance, key) is kept (the least recently used leave beyond ``MAX_INSTANCES``) and asks for nothing more. An
instance that comes back with another key is checked as new. Per process and chute there is one call in flight
at a time, shared by every instance and request that waits for it. The next call for that chute starts at least
``EVIDENCE_FLOOR`` seconds after the last one started, also where that one failed or never connected: a call
that got no answer may still have made the guests produce quotes. Only a 429 says that no guest was asked: then
the next call waits for the delay Chutes states, held between ``MIN_PAUSE`` and ``MAX_PAUSE``. A call that
failed is held against no instance: each is checked on the next answer, whenever the chute may be asked again.

An answer is held up to ``ANSWER_KEPT`` seconds, and at most ``MAX_ANSWERS`` are held; what is past either
limit is let go on the next use of any chute. An instance discovery names later is checked from the answer held
where a row binds its key (where none does, the answer is older than the key's first sighting and says nothing
about it: the check waits for the next one). A failed check is repeated on a later use with a growing delay
(``RETRY_FIRST`` to ``RETRY_MAX``; ``RETRY_SETTLED`` for a VM image below the minimum, which the same key cannot
change) and needs a newer answer, unless what failed was not the evidence but something it is judged with
(``NOT_THE_EVIDENCE``: the quote's collateral, a published list): then the answer held is used again after
``RETRY_FIRST``. The checks of one answer verify one quote per turn of the event loop. All calls
of a process are bounded too (``EVIDENCE_PER_MINUTE``, ``EVIDENCE_CONCURRENCY``). So, per process and chute: no
calls while every listed instance is admitted; about one per hour while the only refused ones run an image
below the minimum; about one per ``RETRY_MAX`` for other lasting refusals. Chutes itself answers an address
without a key once per chute and minute. Processes behind one address share that: after a start they get their
first answer one after the other, and a call that is turned away (``evidence_rate_limited``) is not held
against the instance.

A use that waits for evidence checks (``enforce``, with no admitted instance known) also waits for a list that
is due, within the same limit; a use that does not starts the fetch and is answered from what is held, so the one
that finds the list past its limit is counted as not admitted and the next one is not. The looks beside the
requests keep the list ahead of its limit.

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
import http.cookiejar
import json
import logging
import os
import re
import secrets
import ssl
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from kubetee_checks_ahead import LoopLock

API_HOST: Final = "api.chutes.ai"
API_ORIGIN: Final = f"https://{API_HOST}"
EVIDENCE_WAIT: Final = 45.0  # the longest a request waits for an evidence check (enforce, no other provider)
FETCH_TIMEOUT: Final = httpx.Timeout(40.0, connect=10.0)
EVIDENCE_TIMEOUT: Final = httpx.Timeout(130.0, connect=10.0)  # Chutes gathers every instance's evidence for up to 120 s
EVIDENCE_DEADLINE: Final = 150.0  # one call, from its start to its last byte
REFERENCE_TIMEOUT: Final = httpx.Timeout(20.0, connect=10.0)
# One chute's evidence, and its rows: the limits of Chutes' own verifier. An eight-GPU row is up to about 350 KiB.
MAX_EVIDENCE_BYTES: Final = 32 * 1024 * 1024
MAX_EVIDENCE_ROWS: Final = 128
OFF_LOOP_FROM: Final = 256 * 1024  # an answer or a row's signed body of this size or more is read in a worker thread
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
RETRY_SETTLED: Final = 3600.0  # after a refusal the same guest and key cannot get out of (SETTLED)
# Between two evidence calls for one chute, unless the first got a 429 (then the delay it states, MIN_PAUSE to
# MAX_PAUSE). Chutes' own limit is one per 60 s.
EVIDENCE_FLOOR: Final = 120.0
MAX_QUOTES_PER_KEY: Final = 4  # quote verifications one check of an instance key may cost; one row is the rule
ANSWER_KEPT: Final = 900.0  # an evidence answer is held this long for instances discovery names later
MAX_ANSWERS: Final = 8  # evidence answers held, one per chute
EVIDENCE_PER_MINUTE: Final = 20  # evidence calls this process starts in any 60 seconds, all chutes together
EVIDENCE_CONCURRENCY: Final = 8  # evidence calls in flight, one per chute
KNOWN_FOR: Final = 600.0  # an admitted instance counts as one that serves this long after discovery last named it
LEARN_FOR: Final = 180.0  # after an answer: how long discovery is asked more often for instances only the answer names
RATE_LIMIT_PAUSE: Final = 60.0  # after a rate-limited evidence call that names no delay
MIN_PAUSE: Final = 10.0  # the delay a 429 states is held between these two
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
    "evidence_unauthorized",  # 401 or 403: the evidence route asks for a key, and none is sent
    "evidence_instance_failed",  # the answer lists the instance as one whose evidence could not be gathered
    "evidence_instance_excluded",  # the answer lists the instance as left out by its TEE type (AMD)
    "evidence_missing",  # the answer leaves the instance out, or the route does not know the chute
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
SETTLED: Final = frozenset({"vm_version_below_minimum"})  # the hardware signed for the image; a new image has a new key
# What failed is not the evidence but something it is judged with: the same answer may still pass later.
NOT_THE_EVIDENCE: Final = frozenset({"collateral_unavailable", "image_digests_unavailable", "measurements_unavailable",
                                     "quote_verifier_unavailable"})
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
class Check:
    """The evidence an admission was decided on. The fields after the first two are of a check that passed."""
    nonce: str  # the gateway's own, 64 hex characters
    asked_at: float  # when the evidence was asked for with it (Unix time)
    quote_sha256: str | None = None
    measurement: tuple[str, tuple[str, str, str, str]] | None = None  # MRTD and RTMR0..RTMR3
    vm_version: str | None = None  # the VM image of the published entry they matched


@dataclass(frozen=True)
class Admission:
    ok: bool
    outcome: str
    reason: str
    check: Check | None = field(default=None, compare=False)  # None: no evidence answer was judged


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
    quote_sha256: str = ""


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


async def _sized(size: int, work: Callable[..., Any], *args: Any) -> Any:
    """``work(*args)``, in a worker thread where ``size`` bytes of input would hold the event loop."""
    return await asyncio.to_thread(work, *args) if size >= OFF_LOOP_FROM else work(*args)


def _open_row(row: Mapping[str, Any], nonce_hex: str, now: float) -> tuple[bytes, bytes, Mapping[str, Any]]:
    """What a row's own signature vouches for: its quote, the hash of the signing key, the signed evidence."""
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
    spki: Final = public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return _b64(quote_text, "quote", MAX_QUOTE_BYTES), hashlib.sha256(spki).digest(), evidence


async def check_row(row: Mapping[str, Any], nonce_hex: str, now: float, verify_quote: QuoteVerifier) -> CheckedRow:
    """Checks 1 to 5 of the module docstring on one evidence row; raises ``Rejected``."""
    signed: Final = row.get("attested_body")
    raw, key_hash, evidence = await _sized(len(signed) if isinstance(signed, str) else 0, _open_row, row, nonce_hex, now)
    quote: Final = await verify_quote(raw)
    if len(quote.report_data) != 64:
        raise Rejected("quote_invalid", "REPORTDATA is not 64 bytes")
    if not hmac.compare_digest(quote.report_data[32:], key_hash):
        raise Rejected("report_data_cert_mismatch", "REPORTDATA does not bind the evidence signing key")
    return CheckedRow(quote=quote, signed_evidence=evidence, quote_sha256=hashlib.sha256(raw).hexdigest())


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


def _workload_part(workload: Workload, gpu_evidence_raw: str, nvswitch_evidence_raw: str) -> bytes:
    """``d || c || k || g || s``: what the binding of 1.6.0 hashes after ``n``."""
    return (bytes.fromhex(workload.image_digest.removeprefix("sha256:"))
            + hashlib.sha256(workload.chute_id.encode()).digest() + hashlib.sha256(workload.config_id.encode()).digest()
            + hashlib.sha256(gpu_evidence_raw.encode()).digest() + hashlib.sha256(nvswitch_evidence_raw.encode()).digest())


def workload_binding(n: bytes, workload: Workload, gpu_evidence_raw: str, nvswitch_evidence_raw: str) -> bytes:
    """REPORTDATA[0:32] of a quote issued to a pod on VM image 1.6.0 or later (192 bytes hashed)."""
    return hashlib.sha256(n + _workload_part(workload, gpu_evidence_raw, nvswitch_evidence_raw)).digest()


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


def no_cookies() -> http.cookiejar.CookieJar:
    """A jar that takes no cookie and sends none, from or to any host."""
    return http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))


def client() -> httpx.AsyncClient:
    """One reused client for discovery, the model list and evidence, per event loop.

    Discovery carries the row's key and evidence carries none: the client keeps no cookie, so nothing Chutes sets
    on the one is sent on the other.
    """
    global _fetcher
    loop = asyncio.get_running_loop()
    if _fetcher is None or _fetcher.loop is not loop or _fetcher.client.is_closed:
        old = _fetcher
        _fetcher = _Fetcher(loop, httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(verify=TLS, limits=httpx.Limits(max_connections=16)),
            timeout=FETCH_TIMEOUT, follow_redirects=False, cookies=no_cookies()))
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


async def fetch_chute_evidence(chute_id: str, nonce_hex: str) -> bytes:
    """The evidence of every instance of one chute, for this nonce. Public; no key is sent.

    A key would not help: Chutes refuses one that lacks the scope even on this public route.
    """
    if not CHUTE_ID.fullmatch(chute_id) or not HEX64.fullmatch(nonce_hex):
        raise Rejected("verifier_error", "chute id or nonce is not well formed")
    try:
        async with asyncio.timeout(EVIDENCE_DEADLINE):
            status, headers, body = await get(
                f"{API_ORIGIN}/chutes/{chute_id}/evidence?nonce={nonce_hex}&include_amd=false",
                limit=MAX_EVIDENCE_BYTES, timeout=EVIDENCE_TIMEOUT)
    except (httpx.HTTPError, TimeoutError) as error:
        raise Rejected("evidence_fetch_failed", f"evidence fetch failed ({type(error).__name__})") from error
    if status == 200:
        return body
    if status == 429:
        limited: Final = Rejected("evidence_rate_limited", "the evidence route is rate limited")
        limited.retry_after = retry_after(headers, RATE_LIMIT_PAUSE, MAX_PAUSE)  # type: ignore[attr-defined]
        raise limited
    if status in (401, 403):
        raise Rejected("evidence_unauthorized", f"the evidence route refuses a call without a key (status {status})")
    if status == 404:
        raise Rejected("evidence_missing", "the evidence route does not know the chute")
    raise Rejected("evidence_fetch_failed", f"evidence fetch status {status}")


# --- one answer of the evidence route -------------------------------------------------------------------------

def _claimed_report_data(quote_text: object) -> bytes:
    """REPORTDATA[0:32] as a TDX quote (v4 or v5) states it, **not verified**: it only picks the row to check."""
    try:
        raw: Final = _b64(quote_text, "quote", MAX_QUOTE_BYTES)
    except Rejected:
        return b""
    # A 48-byte header, in v5 the body's type and size (6 bytes), then the TD report with REPORTDATA at 520.
    start: Final = {b"\x04\x00": 48 + 520, b"\x05\x00": 48 + 6 + 520}.get(raw[:2])
    return raw[start:start + 32] if start is not None and len(raw) >= start + 64 else b""


@dataclass(frozen=True)
class EvidenceRow:
    """One row as Chutes returned it, with what tells whose key its quote claims to bind."""
    row: Mapping[str, Any]
    claimed: bytes  # REPORTDATA[0:32], unverified; empty where it cannot be read
    workload_part: bytes | None  # what the binding of 1.6.0 hashes after n; None where the row has none

    @classmethod
    def read(cls, row: Mapping[str, Any]) -> EvidenceRow:
        part: bytes | None = None
        if row.get("workload") is not None:
            try:
                part = _workload_part(parse_workload(row["workload"]), _device_evidence(row, "gpu_evidence_raw"),
                                      _device_evidence(row, "nvswitch_evidence_raw"))
            except (Rejected, ValueError):  # ValueError: text that has no UTF-8 form
                part = None
        return cls(row, _claimed_report_data(row.get("quote")), part)

    def claims(self, n: bytes) -> bool:
        """Whether the quote claims to bind this nonce and key, alone or with the row's workload."""
        return self.claimed != b"" and (hmac.compare_digest(self.claimed, n) or (
            self.workload_part is not None
            and hmac.compare_digest(self.claimed, hashlib.sha256(n + self.workload_part).digest())))


@dataclass(frozen=True)
class Answer:
    """One finished evidence call of a chute: its rows, or why there are none."""
    number: int  # 1 for the first call of the chute, then one more with each
    nonce: str
    asked_at: float
    rows: tuple[EvidenceRow, ...] = ()
    failed: frozenset[str] = frozenset()  # instance ids whose evidence Chutes could not gather
    excluded: frozenset[str] = frozenset()  # instance ids left out by their TEE type
    failure: Rejected | None = None
    size: int = 0  # bytes of the answer as received

    def rows_for(self, instance: Instance) -> list[Mapping[str, Any]]:
        """The rows to check for this instance key; none when the answer leaves the instance out."""
        if instance.instance_id in self.excluded:
            raise Rejected("evidence_instance_excluded", "Chutes left the instance out of the answer by its TEE type")
        if instance.instance_id in self.failed:
            raise Rejected("evidence_instance_failed", "Chutes could not gather the instance's evidence")
        n: Final = key_binding(self.nonce, instance.e2e_pubkey)
        claiming: Final = [item.row for item in self.rows if item.claims(n)]
        if claiming:  # the id is a label anyone can write: it says which row to try first, not which one is genuine
            return sorted(claiming, key=lambda row: row.get("instance_id") != instance.instance_id)
        # A row that names the instance binds another key: the check of it says what is wrong with it.
        return [item.row for item in self.rows if item.row.get("instance_id") == instance.instance_id][:1]

    def judges(self, instance: Instance, seen_at: float) -> bool:
        """Whether this answer can say anything about an instance key discovery first named at ``seen_at``.

        One asked for later can. One asked for before can only confirm the key: where no row binds it, the
        instance may have started, or restarted with this key, after Chutes gathered the evidence.
        """
        if self.asked_at >= seen_at:
            return True
        n: Final = key_binding(self.nonce, instance.e2e_pubkey)
        return any(item.claims(n) for item in self.rows)


def _listed_ids(value: object) -> frozenset[str]:
    if value is None:
        return frozenset()
    if not isinstance(value, list):
        raise Rejected("evidence_malformed", "the evidence answer's lists of instance ids are not lists")
    return frozenset(item for item in value if isinstance(item, str))


def parse_answer(body: bytes, number: int, nonce: str, asked_at: float) -> Answer:
    """The answer of the chute's evidence route. A row that is not an object is skipped; the others stay."""
    answer: Final = parse_json(body, "the evidence answer")
    rows: Final = answer.get("evidence") if isinstance(answer, dict) else None
    if not isinstance(rows, list) or len(rows) > MAX_EVIDENCE_ROWS:
        raise Rejected("evidence_malformed", "the evidence answer has no list of rows within the limit")
    return Answer(number, nonce, asked_at, tuple(EvidenceRow.read(row) for row in rows if isinstance(row, dict)),
                  _listed_ids(answer.get("failed_instance_ids")), _listed_ids(answer.get("excluded_instance_ids")),
                  size=len(body))


# --- admissions -----------------------------------------------------------------------------------------------

Fetch = Callable[[str, str], Awaitable[bytes]]  # chute id, nonce


@dataclass
class _State:
    seen_at: float  # when discovery first named this instance key here
    named_at: float = 0.0  # when it was last asked about: discovery had named it within a nonce's lifetime
    admission: Admission | None = None  # the result of the last finished check
    task: asyncio.Task[None] | None = None
    retry_at: float = 0.0  # a failed check is not repeated before
    failures: int = 0
    answered: int = 0  # the number of the evidence answer it was last checked on; the next check needs a newer one
    measurement: tuple[str, tuple[str, str, str, str]] | None = None  # MRTD and RTMRs of the admitted quote
    serial: int = 0  # the measurement list the admission was last held to
    listed_at: float = float("-inf")  # when that list was fetched


@dataclass
class _Chute:
    answer: Answer | None = None  # the last evidence answer with rows
    task: asyncio.Task[Answer] | None = None  # the evidence call in flight
    calls: int = 0
    next_at: float = 0.0  # no evidence call before


class Admissions:
    """Per (chute, instance, key): one evidence check, and its result for as long as its measurement is listed.

    Evidence is asked for per chute: one call at a time, ``EVIDENCE_FLOOR`` seconds apart, whose answer serves
    every instance that needs one. An admitted (instance, key) needs none. Its admission is held to every
    measurement list fetched after it: while the measurement is on the list, at or above the minimum VM image
    version, the admission stands; once it is not, the admission is dropped (``measurement_withdrawn``) and the
    instance is checked as new. An admission counts only while the list it was last held to is within the age
    limit: when no newer list can be fetched it answers ``measurements_unavailable`` until one is.
    """

    def __init__(self, fetch: Fetch = fetch_chute_evidence, verify_quote: QuoteVerifier = shared_quote_verifier,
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
        self._chutes: Final[dict[str, _Chute]] = {}
        self._starts: Final[deque[float]] = deque()  # when the evidence calls of the last minute started
        self._calls: set[asyncio.Task[Answer]] = set()  # the evidence calls in flight
        self._held_to = 0  # the number of the measurement list every admission was last held to
        self._turn: Final = LoopLock()

    @property
    def limit(self) -> float:
        """The longest a use waits for evidence checks, in seconds."""
        return self._wait

    def clear(self) -> None:
        self._states.clear()
        self._chutes.clear()
        self._starts.clear()
        self._calls = set()
        self._held_to = 0
        self.listed.clear()
        self.digests.clear()

    @staticmethod
    def _key(instance: Instance) -> tuple[str, str, str]:
        return instance.chute_id, instance.instance_id, hashlib.sha256(instance.e2e_pubkey.encode()).hexdigest()

    def _state(self, instance: Instance) -> _State:
        key: Final = self._key(instance)
        state = self._states.pop(key, None)  # taken out and put back: the order is least recently used first
        if state is None:
            state = _State(seen_at=self._clock())
            for old in list(self._states):
                if len(self._states) < MAX_INSTANCES:
                    break
                task = self._states[old].task
                if task is None or task.done():
                    del self._states[old]
        self._states[key] = state
        state.named_at = self._clock()
        return state

    def _listed_now(self, state: _State, minimum: tuple[int, int, int]) -> bool:
        """Hold an admission to the list held now; False when its measurement is not on it or is below the minimum."""
        held, serial, fetched_at = self.listed.snapshot()
        reference: Final = held.match(*state.measurement) if held is not None and state.measurement is not None else None
        if reference is None or reference.vm_version < minimum:
            return False
        state.serial, state.listed_at = serial, fetched_at
        return True

    async def _hold_to_list(self, states: Iterable[_State], wait: float) -> None:
        """With one of these admitted: hold every admission to the list in force; drop those whose measurement left it."""
        if not any(state.admission is not None and state.admission.ok for state in states):
            return
        fresh: Final = self.listed.fresh
        if wait <= 0 and not fresh:
            self.listed.refresh()  # a use that does not wait for checks does not wait for the list either
            return
        try:
            async with asyncio.timeout(None if fresh else wait):
                await self.listed.current()
            minimum = self._minimum()
        except (Rejected, ValueError, TimeoutError):
            return  # nothing to hold them to: each one answers for as long as its own list is within the limit
        serial: Final = self.listed.serial
        if serial == self._held_to:
            return
        self._held_to = serial
        for (_, instance_id, _), state in self._states.items():
            if (state.admission is None or not state.admission.ok or state.serial == serial
                    or self._listed_now(state, minimum)):
                continue
            state.admission, state.measurement, state.failures, state.retry_at = None, None, 0, 0.0
            record(instance_id, "measurement_withdrawn", "the measurement is no longer on the published list")

    def _result(self, state: _State) -> Admission:
        if state.admission is not None and state.admission.ok:
            if self.listed.in_force(state.listed_at):
                return state.admission
            return Admission(False, "measurements_unavailable",
                             "admitted on a measurement list older than the limit; no newer one could be fetched",
                             state.admission.check)
        if state.task is not None and not state.task.done():
            return Admission(False, PENDING, "the evidence check of this instance is running")
        if state.admission is not None:
            return state.admission
        return Admission(False, PENDING, "the evidence check of this instance has not started")

    def admitted(self, instance: Instance) -> bool:
        """Whether this instance key is admitted now, from memory. Nothing is started."""
        state: Final = self._states.get(self._key(instance))
        return state is not None and self._result(state).ok

    def serves(self, chute_id: str) -> bool:
        """Whether an admitted instance of this chute is known that discovery named within ``KNOWN_FOR``."""
        now: Final = self._clock()
        return any(key[0] == chute_id and now - state.named_at <= KNOWN_FOR and self._result(state).ok
                   for key, state in self._states.items())

    def _running(self, chute_id: str) -> bool:
        return any(key[0] == chute_id and state.task is not None and not state.task.done()
                   for key, state in self._states.items())

    def settled(self, chute_id: str) -> bool:
        """Whether waiting longer brings nothing new: an instance is admitted, or an answer has refused them all."""
        chute: Final = self._chutes.get(chute_id)
        return self.serves(chute_id) or (
            chute is not None and chute.answer is not None and not self._running(chute_id)
            and not any(key[0] == chute_id and state.admission is not None and state.admission.outcome in NOT_THE_EVIDENCE
                        for key, state in self._states.items()))

    def learning(self, chute_id: str) -> bool:
        """Whether an evidence call is running or waits for its first turn, or its answer names instances whose key
        discovery has not named yet."""
        chute: Final = self._chutes.get(chute_id)
        if chute is None:
            return False
        if not chute.calls or (chute.task is not None and not chute.task.done()):
            return True
        if chute.answer is None or self._clock() - chute.answer.asked_at > LEARN_FOR:
            return False
        known: Final = {key[1] for key in self._states if key[0] == chute_id}
        return any(item.row.get("instance_id") not in known for item in chute.answer.rows)

    def next_call_in(self, chute_id: str) -> float:
        """Seconds until the chute may be asked for evidence again."""
        chute: Final = self._chutes.get(chute_id)
        return 0.0 if chute is None else max(0.0, chute.next_at - self._clock())

    async def stop(self) -> None:
        """End the calls and checks that run on this loop: the process stops."""
        loop: Final = asyncio.get_running_loop()
        running: Final = {item.task for item in (*self._chutes.values(), *self._states.values())
                          if item.task is not None and not item.task.done() and item.task.get_loop() is loop}
        for task in running:
            task.cancel()
        if running:
            await asyncio.wait(running, timeout=5.0)

    async def check_many(self, instances: list[Instance], *, wait: bool | float) -> dict[str, Admission]:
        """The admission of each instance key, by instance id.

        An instance key that passed is answered from memory, once held to the measurement list in force: its
        evidence is not asked for again. For every other one a check is started where one may start. ``wait``:
        seconds (True: ``limit``) to hold for a measurement list that is due, and, with none admitted, until the
        first check passes, every started check has ended, or that time is over.
        """
        self._let_go()
        loop: Final = asyncio.get_running_loop()
        limit: Final = self._wait if wait is True else float(wait)
        deadline: Final = loop.time() + limit
        states: Final = {instance.instance_id: self._state(instance) for instance in instances}
        await self._hold_to_list(states.values(), limit)
        tasks: set[asyncio.Task[None]] = set()
        for instance in instances:
            state = states[instance.instance_id]
            if state.admission is None or not state.admission.ok:
                task = self._start(state, instance)
                if task is not None:
                    tasks.add(task)
        while limit > 0 and tasks and not any(self._result(state).ok for state in states.values()):
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            _, tasks = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
        return {instance_id: self._result(state) for instance_id, state in states.items()}

    async def check(self, instance: Instance, *, wait: bool | float) -> Admission:
        """The admission of one instance key. ``wait``: hold for its check, up to the limit."""
        return (await self.check_many([instance], wait=wait))[instance.instance_id]

    def _start(self, state: _State, instance: Instance) -> asyncio.Task[None] | None:
        """The running check of this instance key, a new one when one may start, else None."""
        loop: Final = asyncio.get_running_loop()
        if state.task is not None and not state.task.done() and state.task.get_loop() is loop:
            return state.task
        if self._clock() < state.retry_at:
            return None
        source: Final = self._evidence_for(state, instance)
        if source is None:
            return None
        state.task = loop.create_task(self._run(state, instance, source))
        return state.task

    def _chute(self, chute_id: str) -> _Chute:
        chute = self._chutes.pop(chute_id, None)  # taken out and put back: least recently used first
        if chute is None:
            chute = _Chute()
            for old in list(self._chutes):
                if len(self._chutes) < MAX_CHUTES:
                    break
                task = self._chutes[old].task
                if task is None or task.done():
                    del self._chutes[old]
        self._chutes[chute_id] = chute
        return chute

    def _let_go(self) -> None:
        """Drop the answers past their age, of every chute."""
        now: Final = self._clock()
        for chute in self._chutes.values():
            if chute.answer is not None and now - chute.answer.asked_at > ANSWER_KEPT:
                chute.answer = None

    def _evidence_for(self, state: _State, instance: Instance) -> Answer | asyncio.Task[Answer] | None:
        """The answer to check this instance on: one held, the call in flight, a new call where one may start."""
        loop: Final = asyncio.get_running_loop()
        now: Final = self._clock()
        chute: Final = self._chute(instance.chute_id)
        held: Final = chute.answer
        if held is not None and held.number > state.answered and held.judges(instance, state.seen_at):
            return held
        if chute.task is not None and not chute.task.done() and not chute.task.get_loop().is_closed():
            return chute.task if chute.task.get_loop() is loop else None
        while self._starts and now - self._starts[0] >= 60.0:
            self._starts.popleft()
        # A call of a loop that has closed will never end: it is not counted as in flight.
        self._calls = {task for task in self._calls if not task.done() and not task.get_loop().is_closed()}
        if now < chute.next_at or len(self._calls) >= EVIDENCE_CONCURRENCY or len(self._starts) >= self._per_minute:
            return None
        self._starts.append(now)
        chute.calls += 1
        chute.task = loop.create_task(self._ask(chute, instance.chute_id, chute.calls, now))
        self._calls.add(chute.task)
        return chute.task

    def _accepted_minimum(self) -> tuple[int, int, int]:
        try:
            return self._minimum()
        except ValueError as error:
            raise Rejected("verifier_error", "the minimum VM image version setting is not accepted") from error

    def _give_back(self, start: float) -> None:
        """Take a start out of the minute's count: the call was not made, or is counted from when it was."""
        if start in self._starts:
            self._starts.remove(start)

    async def _ask(self, chute: _Chute, chute_id: str, number: int, start: float) -> Answer:
        """One evidence call for a chute, with a nonce of its own. It does not raise: a failure is an answer.

        ``start`` is its place in the minute's count, given back when no request is made.
        """
        nonce: Final = secrets.token_hex(32)
        asked_at = self._clock()
        try:
            try:
                self._accepted_minimum()
                await self.listed.ensure()  # no guest is asked for a quote that could not be judged
            finally:
                self._give_back(start)
            asked_at = self._clock()
            self._starts.append(asked_at)
            chute.next_at = asked_at + EVIDENCE_FLOOR
            body: Final = await self._fetch(chute_id, nonce)
            answer = await _sized(len(body), parse_answer, body, number, nonce, asked_at)
        except Rejected as error:
            failure = error.with_traceback(None)  # which holds this frame, and with it the body that was read
        except Exception as error:  # noqa: BLE001 -- a call never raises into a check
            failure = Rejected("verifier_error", type(error).__name__)
        else:
            chute.answer = answer
            held: Final = [other for other in self._chutes.values() if other.answer is not None and other is not chute]
            for other in held[:max(0, len(held) + 1 - MAX_ANSWERS)]:
                other.answer = None
            _log.info("chutes evidence: answer: chute=%s rows=%d failed=%d excluded=%d", _text(chute_id, 64),
                      len(answer.rows), len(answer.failed), len(answer.excluded))
            return answer
        finally:
            # A finished task keeps its result: without this the answer would live on after it is let go.
            chute.task = None
            self._calls.discard(asyncio.current_task())  # type: ignore[arg-type]
        if failure.outcome == "evidence_rate_limited":  # no guest was asked: the delay Chutes states, not the floor
            chute.next_at = self._clock() + max(MIN_PAUSE, getattr(failure, "retry_after", RATE_LIMIT_PAUSE))
        else:
            chute.next_at = max(chute.next_at, self._clock() + RETRY_FIRST)
        _log.warning("chutes evidence: no answer: chute=%s outcome=%s reason=%s", _text(chute_id, 64), failure.outcome,
                     _text(failure.reason))
        # A new exception: the cause of the one caught may hold the body too.
        return Answer(number, nonce, asked_at, failure=Rejected(failure.outcome, failure.reason))

    async def _check_rows(self, rows: list[Mapping[str, Any]], instance: Instance, nonce: str,
                          minimum: tuple[int, int, int]) -> tuple[CheckedRow, Reference, str]:
        """The first of the rows that passes every check. With none, the failure that says most is raised: one that
        is not the evidence's, then one of a row whose quote verified, then the first."""
        spent = 0

        async def counted(raw: bytes) -> Quote:
            nonlocal spent
            spent += 1
            async with self._turn.get():  # the checks of one answer all start together: other requests run between two
                await asyncio.sleep(0)
            return await self._verify_quote(raw)
        worst: tuple[int, str, str] | None = None
        for index, row in enumerate(rows):
            if spent >= MAX_QUOTES_PER_KEY:
                break
            if index:
                await asyncio.sleep(0)  # a row that fails early never waits: let other requests run between two
            checked: CheckedRow | None = None
            try:
                checked = await check_row(row, nonce, self._clock(), counted)
                reference, gpu = await admit_row(row, checked, instance, nonce, self.listed, self.digests, minimum)
                return checked, reference, gpu
            except Rejected as error:
                outcome, reason = error.outcome, error.reason
            except Exception as error:  # noqa: BLE001 -- a row that breaks a check does not stop the next one
                outcome, reason = "verifier_error", type(error).__name__
            weight = 2 if outcome in NOT_THE_EVIDENCE else 1 if checked is not None else 0
            if worst is None or weight > worst[0]:
                worst = (weight, outcome, reason)
        if worst is None:
            raise Rejected("evidence_missing", "the evidence answer leaves the instance out")
        raise Rejected(worst[1], worst[2])

    async def _run(self, state: _State, instance: Instance, source: Answer | asyncio.Task[Answer]) -> None:
        check: Check | None = None
        try:
            answer: Final = source if isinstance(source, Answer) else await asyncio.shield(source)
            before: Final = state.answered
            state.answered = answer.number
            if answer.failure is not None:
                # The call failed: it says nothing about this instance, and the chute's next call is not delayed by it.
                state.admission = Admission(False, answer.failure.outcome, answer.failure.reason)
                record(instance.instance_id, answer.failure.outcome, answer.failure.reason)
                return
            if not await _sized(answer.size, answer.judges, instance, state.seen_at):
                return  # it stays pending: the next answer will say
            check = Check(answer.nonce, answer.asked_at)
            rows: Final = await _sized(answer.size, answer.rows_for, instance)
            minimum: Final = self._accepted_minimum()
            try:
                checked, reference, gpu = await self._check_rows(rows, instance, answer.nonce, minimum)
            except Rejected as error:
                if error.outcome in NOT_THE_EVIDENCE:
                    state.answered = before  # this answer may be used again
                raise
            state.measurement = (checked.quote.mrtd, checked.quote.rtmrs)
            if not self._listed_now(state, minimum):  # a list fetched while the rest of the check ran
                raise Rejected("measurement_withdrawn", "the measurement is no longer on the published list")
        except Rejected as error:
            failure = error.with_traceback(None)  # which holds this frame, and with it the answer
        except Exception as error:  # noqa: BLE001 -- a check never raises into a request
            failure = Rejected("verifier_error", type(error).__name__)
        else:
            outcome: Final = ADMITTED if reference.vm_version >= WORKLOAD_FROM else ADMITTED_PLATFORM_ONLY
            version: Final = _text(reference.version, 32)
            passed: Final = Check(answer.nonce, answer.asked_at, checked.quote_sha256, state.measurement, version)
            state.admission, state.failures = Admission(True, outcome, f"VM image {version}", passed), 0
            record(instance.instance_id, outcome, state.admission.reason, gpu)
            return
        if failure.outcome in NOT_THE_EVIDENCE:  # nor the instance: the same answer is looked at again soon
            state.retry_at = self._clock() + RETRY_FIRST
        else:
            state.failures += 1
            state.retry_at = self._clock() + (RETRY_SETTLED if failure.outcome in SETTLED else min(
                RETRY_FIRST * 2 ** min(state.failures - 1, 8), RETRY_MAX))
        state.admission = Admission(False, failure.outcome, failure.reason, check)
        record(instance.instance_id, failure.outcome, failure.reason)


ADMISSIONS: Final = Admissions()
