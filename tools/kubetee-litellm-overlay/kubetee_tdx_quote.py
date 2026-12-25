# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Intel TDX quote verification for the gateway overlay, through the pinned ``dcap-qvl`` library.

What ``verify`` checks, all of it inside ``dcap-qvl`` (this module holds no quote or certificate
cryptography of its own):

- the quote's ECDSA signature, the QE report and the PCK certificate chain embedded in the quote, up to the
  Intel SGX Root CA the library carries, with the PCK and root CRLs of the collateral;
- the collateral itself (TCB info and QE identity signatures and issuer chains, validity window);
- the TD attributes: a TD with the DEBUG attribute, with profiling, with migration or with other attributes
  the library does not accept is refused (outcomes ``td_debug`` and ``td_attributes``);
- the TCB policy below.

On top of the library's verdict this module requires a TDX quote (not SGX), states the DEBUG-off requirement
again on the report the library returned, and returns the registers and REPORTDATA of the verified quote.

TCB policy (``KUBETEE_BACKEND_TCB_POLICY``, a JSON object; every key optional; unknown keys are refused):

    {"allow_status": ["UpToDate"],            # TCB statuses accepted, for the platform and the QE
     "reject_advisories": [],                 # Intel advisory ids that reject a quote that lists them
     "min_tcb_evaluation_data_number": 0,     # lowest TCB evaluation data number accepted (0: no floor)
     "platform_grace_period_s": 0,            # seconds an out-of-date platform TCB stays accepted, see below
     "qe_grace_period_s": 0,                  # the same for the quoting enclave
     "allow_dynamic_platform": true,          # PCK platform configuration flags that may be set
     "allow_cached_keys": true,
     "allow_smt": true}

The default is the object above: ``UpToDate`` only, no grace period, and the three platform configuration
flags accepted. ``Revoked`` can never be allowed.

A grace period only matters with ``OutOfDate`` in ``allow_status``. The library counts it from Intel's date of the
TCB level the platform matches (``tcbDate``), not from the day that level became out of date, and the setting takes
at most 366 days: a platform whose level is older than that when it becomes out of date is refused under every
policy this setting can state.

Collateral (``KUBETEE_BACKEND_PIN_COLLATERAL_URL``, default Intel PCS) is fetched by the library, kept in memory
per FMSPC and PCK CA without the platform's own PCK chain (so every quote is verified with the chain it
embeds), refreshed in the background after ``COLLATERAL_REFRESH_S`` and used for at most
``COLLATERAL_MAX_AGE_S`` (never past its own expiry, which the library enforces). A failed refresh keeps the
cached collateral; with nothing cached the quote cannot be verified and ``verify`` raises
``QuoteRejected("collateral_unavailable", …)``, which is a different outcome from an invalid quote.

``dcap_qvl`` is imported on first use, so the module imports where the package is absent.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Final

LIBRARY: Final = "dcap-qvl"
LIBRARY_VERSION: Final = "0.7.1"
POLICY_ENV: Final = "KUBETEE_BACKEND_TCB_POLICY"
COLLATERAL_URL_ENV: Final = "KUBETEE_BACKEND_PIN_COLLATERAL_URL"
INTEL_PCS_URL: Final = "https://api.trustedservices.intel.com"

COLLATERAL_REFRESH_S: Final = 3_600.0  # a cached collateral older than this is refreshed in the background
COLLATERAL_MAX_AGE_S: Final = 7 * 86_400.0  # and is not used past this age (its own expiry may come first)
COLLATERAL_RETRY_S: Final = 60.0  # a failed fetch is not repeated for this long
COLLATERAL_FETCH_TIMEOUT_S: Final = 10.0
COLLATERAL_MAX_ENTRIES: Final = 16  # one per FMSPC and PCK CA; the fleet has a handful

TDX_TEE_TYPE: Final = 0x81
TD_ATTRIBUTE_DEBUG: Final = 0x01  # TDX module ATTRIBUTES bit 0

STATUSES: Final = (
    "UpToDate",
    "SWHardeningNeeded",
    "ConfigurationNeeded",
    "ConfigurationAndSWHardeningNeeded",
    "OutOfDate",
    "OutOfDateConfigurationNeeded",
)
_ADVISORY_RE: Final = re.compile(r"INTEL-SA-[0-9]{5}\Z")
_REASON_RE: Final = re.compile(r"[^A-Za-z0-9 ._:,()\[\]/-]")
_MAX_GRACE_S: Final = 366 * 86_400

_log: Final = logging.getLogger("kubetee.tdx_quote")


class QuoteRejected(Exception):
    """The quote was not verified. ``outcome`` is a fixed word; ``reason`` is library or module text only."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason


@dataclass(frozen=True)
class TcbPolicy:
    allow_status: tuple[str, ...] = ("UpToDate",)
    reject_advisories: tuple[str, ...] = ()
    min_tcb_evaluation_data_number: int = 0
    platform_grace_period_s: int = 0
    qe_grace_period_s: int = 0
    allow_dynamic_platform: bool = True
    allow_cached_keys: bool = True
    allow_smt: bool = True

    def describe(self) -> dict[str, Any]:
        return {
            "allow_status": list(self.allow_status),
            "reject_advisories": list(self.reject_advisories),
            "min_tcb_evaluation_data_number": self.min_tcb_evaluation_data_number,
            "platform_grace_period_s": self.platform_grace_period_s,
            "qe_grace_period_s": self.qe_grace_period_s,
            "allow_dynamic_platform": self.allow_dynamic_platform,
            "allow_cached_keys": self.allow_cached_keys,
            "allow_smt": self.allow_smt,
        }


class _DuplicateKey(ValueError):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(f"{POLICY_ENV}: {key!r} is set twice")
        out[key] = value
    return out


def _strings(name: str, value: Any, allowed: Callable[[str], bool], what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{POLICY_ENV}: {name} must be a list of strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{POLICY_ENV}: {name} lists a value twice")
    for item in value:
        if not allowed(item):
            raise ValueError(f"{POLICY_ENV}: {name} has an entry that is not {what}")
    return tuple(value)


def _count(name: str, value: Any, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ValueError(f"{POLICY_ENV}: {name} must be an integer from 0 to {maximum}")
    return value


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{POLICY_ENV}: {name} must be true or false")
    return value


def parse_policy(raw: str | None) -> TcbPolicy:
    """The policy a JSON object states. Unset or blank is the default; anything malformed raises ValueError."""
    if raw is None or not raw.strip():
        return TcbPolicy()
    try:
        parsed = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except _DuplicateKey:
        raise
    except ValueError:
        raise ValueError(f"{POLICY_ENV} is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{POLICY_ENV} must be a JSON object")
    default: Final = TcbPolicy()
    unknown: Final = sorted(set(parsed) - set(default.describe()))
    if unknown:
        raise ValueError(f"{POLICY_ENV}: unknown key {unknown[0]!r}")
    statuses = default.allow_status
    if "allow_status" in parsed:
        statuses = _strings("allow_status", parsed["allow_status"], lambda s: s in STATUSES, "a TCB status that can be allowed")
        if not statuses:
            raise ValueError(f"{POLICY_ENV}: allow_status must name at least one status")
    advisories = default.reject_advisories
    if "reject_advisories" in parsed:
        advisories = _strings(
            "reject_advisories", parsed["reject_advisories"], lambda s: bool(_ADVISORY_RE.match(s)), "an INTEL-SA-NNNNN id"
        )
    return TcbPolicy(
        allow_status=statuses,
        reject_advisories=advisories,
        min_tcb_evaluation_data_number=_count(
            "min_tcb_evaluation_data_number", parsed.get("min_tcb_evaluation_data_number", 0), 1_000_000
        ),
        platform_grace_period_s=_count("platform_grace_period_s", parsed.get("platform_grace_period_s", 0), _MAX_GRACE_S),
        qe_grace_period_s=_count("qe_grace_period_s", parsed.get("qe_grace_period_s", 0), _MAX_GRACE_S),
        allow_dynamic_platform=_flag("allow_dynamic_platform", parsed.get("allow_dynamic_platform", True)),
        allow_cached_keys=_flag("allow_cached_keys", parsed.get("allow_cached_keys", True)),
        allow_smt=_flag("allow_smt", parsed.get("allow_smt", True)),
    )


def policy_from_env() -> TcbPolicy:
    return parse_policy(os.environ.get(POLICY_ENV))


def collateral_url() -> str:
    url: Final = (os.environ.get(COLLATERAL_URL_ENV) or INTEL_PCS_URL).strip().rstrip("/")
    if not url.startswith("https://") or len(url) > 256 or any(c.isspace() for c in url):
        raise ValueError(f"{COLLATERAL_URL_ENV} must be an https URL")
    return url


def library() -> Any:
    """The pinned verification library, imported on first use."""
    import dcap_qvl

    return dcap_qvl


def assert_library() -> str:
    """Raise unless the pinned library version is installed; returns the version."""
    from importlib.metadata import version

    library()
    found: Final = version(LIBRARY)
    if found != LIBRARY_VERSION:
        raise RuntimeError(f"{LIBRARY} {found} is installed; this overlay is pinned to {LIBRARY_VERSION}")
    return found


def _reason(error: BaseException) -> str:
    """Library error text, one line, bounded, printable. It never holds request content."""
    text = str(error).removeprefix("Verification failed: ")
    return _REASON_RE.sub("?", text)[:160] or type(error).__name__


# --- collateral ----------------------------------------------------------------------------------------------

Fetch = Callable[[bytes], Awaitable[str]]


async def fetch_collateral(raw_quote: bytes) -> str:
    """The collateral for this quote's platform as the library's JSON, fetched by the library."""
    collateral = await library().get_collateral(collateral_url(), raw_quote)
    return collateral.to_json()


def _platform_independent(collateral_json: str) -> str:
    """Drop the fetched platform's PCK chain: each quote is then verified with the chain it embeds."""
    document = json.loads(collateral_json)
    if not isinstance(document, dict):
        raise ValueError("collateral is not a JSON object")
    document.pop("pck_certificate_chain", None)
    return json.dumps(document, separators=(",", ":"), sort_keys=True)


@dataclass
class _Collateral:
    document: str
    parsed: Any
    fetched_at: float


class CollateralCache:
    """Collateral per (FMSPC, PCK CA), single-flight fetches, bounded age, stale-while-refresh."""

    def __init__(self, fetch: Fetch | None = None, clock: Callable[[], float] = time.time) -> None:
        self._fetch: Final = fetch or fetch_collateral
        self._clock: Final = clock
        self._entries: Final[dict[tuple[str, str], _Collateral]] = {}
        self._inflight: Final[dict[tuple[str, str], asyncio.Task[_Collateral]]] = {}
        self._failed_at: Final[dict[tuple[str, str], float]] = {}
        self.fetches = 0
        self.failures = 0

    def age(self, key: tuple[str, str]) -> float | None:
        entry: Final = self._entries.get(key)
        return None if entry is None else max(0.0, self._clock() - entry.fetched_at)

    def drop(self, key: tuple[str, str]) -> None:
        self._entries.pop(key, None)

    async def _load(self, key: tuple[str, str], raw_quote: bytes) -> _Collateral:
        self.fetches += 1
        try:
            document = _platform_independent(await asyncio.wait_for(self._fetch(raw_quote), COLLATERAL_FETCH_TIMEOUT_S))
            entry = _Collateral(document, library().QuoteCollateralV3.from_json(document), self._clock())
        except Exception:
            self.failures += 1
            self._failed_at.pop(key, None)
            while len(self._failed_at) >= COLLATERAL_MAX_ENTRIES:  # the key is what an unverified quote names
                self._failed_at.pop(next(iter(self._failed_at)))
            self._failed_at[key] = self._clock()
            raise
        self._failed_at.pop(key, None)
        self._entries.pop(key, None)
        while len(self._entries) >= COLLATERAL_MAX_ENTRIES:
            self._entries.pop(next(iter(self._entries)))
        self._entries[key] = entry
        return entry

    def _start(self, key: tuple[str, str], raw_quote: bytes) -> asyncio.Task[_Collateral]:
        task = self._inflight.get(key)
        if task is None or task.done():
            task = asyncio.get_running_loop().create_task(self._load(key, raw_quote))
            self._inflight[key] = task
            task.add_done_callback(lambda done: self._finished(key, done))
        return task

    def _finished(self, key: tuple[str, str], task: asyncio.Task[_Collateral]) -> None:
        if self._inflight.get(key) is task:
            del self._inflight[key]
        if not task.cancelled() and task.exception() is not None:
            _log.warning("tdx collateral: fetch failed (%s)", type(task.exception()).__name__)

    def _retry_allowed(self, key: tuple[str, str]) -> bool:
        failed_at: Final = self._failed_at.get(key)
        return failed_at is None or self._clock() - failed_at >= COLLATERAL_RETRY_S

    async def get(self, key: tuple[str, str], raw_quote: bytes) -> tuple[Any, float]:
        """(collateral, age in seconds). Raises QuoteRejected("collateral_unavailable") with nothing usable."""
        entry = self._entries.get(key)
        if entry is not None and self._clock() - entry.fetched_at > COLLATERAL_MAX_AGE_S:
            self.drop(key)
            entry = None
        if entry is not None:
            age: Final = max(0.0, self._clock() - entry.fetched_at)
            if age > COLLATERAL_REFRESH_S and self._retry_allowed(key):
                self._start(key, raw_quote)  # refresh behind the request; the cached collateral answers now
            return entry.parsed, age
        if not self._retry_allowed(key) and key not in self._inflight:
            raise QuoteRejected("collateral_unavailable", "collateral fetch failed recently and nothing is cached")
        try:
            entry = await asyncio.shield(self._start(key, raw_quote))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 -- any fetch or parse failure is the same outcome
            raise QuoteRejected("collateral_unavailable", f"collateral fetch failed ({type(error).__name__})") from None
        return entry.parsed, 0.0


COLLATERAL: Final = CollateralCache()


# --- verification --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VerifiedQuote:
    """What a verified TDX quote states. Registers are lowercase hex, as the quote stores them."""

    report_data: bytes
    mrtd: str
    rtmr0: str
    rtmr1: str
    rtmr2: str
    rtmr3: str
    mrconfigid: str
    td_attributes: str
    tcb_status: str
    advisory_ids: tuple[str, ...]
    tcb_evaluation_data_number: int | None
    fmspc: str
    pck_ca: str
    dynamic_platform: str | None
    cached_keys: str | None
    smt_enabled: str | None
    collateral_age_s: float
    quote_sha256: str

    def registers(self) -> dict[str, str]:
        return {
            "mrtd": self.mrtd,
            "rtmr0": self.rtmr0,
            "rtmr1": self.rtmr1,
            "rtmr2": self.rtmr2,
            "rtmr3": self.rtmr3,
            "mrconfigid": self.mrconfigid,
        }

    def tcb(self) -> dict[str, Any]:
        """The platform facts a TCB policy is written against (no identifiers of the machine)."""
        return {
            "tcb_status": self.tcb_status,
            "advisory_ids": list(self.advisory_ids),
            "tcb_evaluation_data_number": self.tcb_evaluation_data_number,
            "fmspc": self.fmspc,
            "pck_ca": self.pck_ca,
            "dynamic_platform": self.dynamic_platform,
            "cached_keys": self.cached_keys,
            "smt_enabled": self.smt_enabled,
            "td_attributes": self.td_attributes,
        }


def _library_policy(policy: TcbPolicy, now: int) -> Any:
    built = library().QuotePolicy.strict(now)
    for status in policy.allow_status:
        if status != "UpToDate":
            built = built.allow_status(status)
    if policy.reject_advisories:
        built = built.reject_advisories(list(policy.reject_advisories))
    if policy.min_tcb_evaluation_data_number:
        built = built.min_tcb_eval_data_number(policy.min_tcb_evaluation_data_number)
    if policy.platform_grace_period_s:
        built = built.platform_grace_period(policy.platform_grace_period_s)
    if policy.qe_grace_period_s:
        built = built.qe_grace_period(policy.qe_grace_period_s)
    return (
        built.allow_dynamic_platform(policy.allow_dynamic_platform)
        .allow_cached_keys(policy.allow_cached_keys)
        .allow_smt(policy.allow_smt)
    )


def _rejection(error: BaseException) -> QuoteRejected:
    reason: Final = _reason(error)
    lowered: Final = reason.lower()
    # The library checks the TD attributes itself, after the signatures, and refuses with fixed text.
    if "debug mode is enabled" in lowered or "td profiling is enabled" in lowered:
        return QuoteRejected("td_debug", reason)
    if any(text in lowered for text in _TD_ATTRIBUTE_REFUSALS):
        return QuoteRejected("td_attributes", reason)
    if "expired" in lowered or "in the future" in lowered:
        return QuoteRejected("collateral_expired", reason)
    if any(text in lowered for text in _TCB_REFUSALS):
        return QuoteRejected("tcb_policy", reason)
    return QuoteRejected("quote_invalid", reason)


# The library's refusals of a platform, TDX module or quoting enclave for its TCB (dcap-qvl 0.7.1, policy/simple.rs and
# verify.rs). It reports only the outer text of a nested error, so the two TDX module texts stand for whatever failed
# inside them: a TCB level that is not met, or a module version Intel's TCB info does not rate.
_TCB_REFUSALS: Final = (
    "policy",  # "TCB status … is not acceptable by policy", the advisory list, the platform flags
    "tcb status",
    "below minimum",
    "not in accepted",
    "platform tcb too old",  # out of date, and past the grace period
    "qe tcb too old",
    "no matching tcb level found",
    "tdx module tcb level check",
    "failed to evaluate the current tdx tcb",  # the current TCB of a TD 1.5
)

# The library's other refusals of a TD's attributes (dcap-qvl 0.7.1, verify.rs ``validate_attrs``).
_TD_ATTRIBUTE_REFUSALS: Final = (
    "td attributes",
    "td migration is enabled",
    "servtd_ext is enabled",
    "sept_ve_disable is not enabled",
    "invalid mr service td",
)


def _flag_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value in ("True", "False", "Undefined") else None


async def verify(
    raw_quote: bytes,
    now: float | None = None,
    policy: TcbPolicy | None = None,
    collateral: CollateralCache | None = None,
) -> VerifiedQuote:
    """Verify a raw TDX quote against Intel collateral and the TCB policy; raise QuoteRejected otherwise."""
    lib: Final = library()
    at: Final = int(time.time() if now is None else now)
    cache: Final = COLLATERAL if collateral is None else collateral
    try:
        quote = lib.parse_quote(raw_quote)
        is_tdx = quote.is_tdx() and quote.header.tee_type == TDX_TEE_TYPE
        key = (quote.fmspc(), quote.ca())
    except Exception as error:  # noqa: BLE001 -- the library reports a malformed quote as ValueError
        raise QuoteRejected("quote_invalid", _reason(error)) from None
    if not is_tdx:
        raise QuoteRejected("quote_invalid", "not a TDX quote")

    material, age = await cache.get(key, raw_quote)
    try:
        claims = json.loads(
            lib.QuoteVerifier().verify_with_policy(raw_quote, material, at, _library_policy(policy or TcbPolicy(), at)).to_json()
        )
    except Exception as error:  # noqa: BLE001 -- every library refusal is a ValueError with fixed text
        rejection: Final = _rejection(error)
        if rejection.outcome == "collateral_expired":
            cache.drop(key)  # the next verification fetches it again
        raise rejection from None

    report: Final = quote.report
    attributes: Final = bytes(report.td_attributes)
    if attributes[0] & TD_ATTRIBUTE_DEBUG:
        # The library refuses a debug TD above ("Debug mode is enabled"); this states the requirement here
        # too, on the report it returned, and does not depend on the library's default.
        raise QuoteRejected("td_debug", "the TD runs with the DEBUG attribute")
    tcb: Final = claims.get("tcb") if isinstance(claims.get("tcb"), dict) else {}
    platform: Final = claims.get("platform") if isinstance(claims.get("platform"), dict) else {}
    pck: Final = platform.get("pck") if isinstance(platform.get("pck"), dict) else {}
    number: Final = tcb.get("eval_data_number")
    return VerifiedQuote(
        report_data=bytes(report.report_data),
        mrtd=bytes(report.mr_td).hex(),
        rtmr0=bytes(report.rt_mr0).hex(),
        rtmr1=bytes(report.rt_mr1).hex(),
        rtmr2=bytes(report.rt_mr2).hex(),
        rtmr3=bytes(report.rt_mr3).hex(),
        mrconfigid=bytes(report.mr_config_id).hex(),
        td_attributes=attributes.hex(),
        tcb_status=str(tcb.get("status") or ""),
        advisory_ids=tuple(a for a in tcb.get("advisory_ids") or () if isinstance(a, str)),
        tcb_evaluation_data_number=number if isinstance(number, int) and not isinstance(number, bool) else None,
        fmspc=key[0],
        pck_ca=key[1],
        dynamic_platform=_flag_text(pck.get("dynamic_platform")),
        cached_keys=_flag_text(pck.get("cached_keys")),
        smt_enabled=_flag_text(pck.get("smt_enabled")),
        collateral_age_s=age,
        quote_sha256=hashlib.sha256(raw_quote).hexdigest(),
    )
