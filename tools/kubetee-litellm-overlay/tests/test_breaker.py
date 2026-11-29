#!/usr/bin/env python3
"""Offline regression for the gateway measurement-drift circuit breaker.

Run from anywhere; needs no cluster, no Trustee, no backend. Stubs the
`litellm` package (only the CustomLogger base class is touched at import) and
exercises the pure verification + state-machine logic in kubetee_attestation:

  * the seven TRIP conditions (role/initdata/mrtd/rtmr0-3/ovmf drift)
  * the DEGRADE-not-trip path (freshness gaps never block)
  * the None-expectation guard (not-yet-captured registers cannot trip)
  * the CLOSED -> OPEN -> (no auto-clear) lifecycle
  * enforce-on auto-block + alert dispatch (monkeypatched, no network)

Exit 0 = all pass. This mirrors nim/eastwest/verify-resource-policy.py.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import os
import sys
import time
import types

# --- minimal litellm stub (import surface only) -----------------------------
def _stub_litellm() -> None:
    if "litellm" in sys.modules:
        return
    litellm_mod = types.ModuleType("litellm")
    integrations = types.ModuleType("litellm.integrations")
    custom_logger = types.ModuleType("litellm.integrations.custom_logger")

    class CustomLogger:  # noqa: D401 - stub base class
        pass

    custom_logger.CustomLogger = CustomLogger
    logging_mod = types.ModuleType("litellm._logging")

    class _L:
        def error(self, *a, **k):
            pass

        def info(self, *a, **k):
            pass

    logging_mod.verbose_proxy_logger = _L()
    sys.modules["litellm"] = litellm_mod
    sys.modules["litellm.integrations"] = integrations
    sys.modules["litellm.integrations.custom_logger"] = custom_logger
    sys.modules["litellm._logging"] = logging_mod


_stub_litellm()
HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.dirname(HERE)
sys.path.insert(0, OVERLAY)

import kubetee_attestation as ka  # noqa: E402


def _b64(buf: bytes) -> str:
    return base64.b64encode(buf).decode("ascii").rstrip("=")


def _tdx_body(mrtd, cfg, r0, r1, r2, r3) -> bytes:
    """AUTHORITATIVE TDReport10 body (584 bytes), the only register source.

    Field offsets (body-relative) match dcap-qvl's ``TDReport10`` — the struct
    the validated gm-miner/attestd ``kubetee_verify`` reads. Each non-register
    field gets a distinct filler byte so a wrong-offset read cannot alias a
    register (the earlier wrong-offset extractor slipped through because this
    builder mirrored its layout). report_data lands at quote-absolute 568,
    matching kubetee_binding.py's documented REPORTDATA offset.
    """

    def fill(n, b):
        return bytes([b]) * n

    return (
        fill(16, 0x10)                    # tee_tcb_svn      [  0: 16]
        + fill(48, 0x20)                  # mr_seam          [ 16: 64]
        + fill(48, 0x30)                  # mr_signer_seam   [ 64:112]
        + fill(8, 0x40)                   # seam_attributes  [112:120]
        + fill(8, 0x50)                   # td_attributes    [120:128]
        + fill(8, 0x60)                   # xfam             [128:136]
        + bytes.fromhex(mrtd)             # mr_td            [136:184]
        + bytes.fromhex(cfg)              # mr_config_id     [184:232]
        + fill(48, 0x70)                  # mr_owner         [232:280]
        + fill(48, 0x80)                  # mr_owner_config  [280:328]
        + bytes.fromhex(r0)               # rt_mr0           [328:376]
        + bytes.fromhex(r1)               # rt_mr1           [376:424]
        + bytes.fromhex(r2)               # rt_mr2           [424:472]
        + bytes.fromhex(r3)               # rt_mr3           [472:520]
        + fill(64, 0x90)                  # report_data      [520:584]
    )


def _quote(*, version: int = 4, tee_type: int = 0x81, **over) -> str:
    """A TDX quote: 48-byte header (version, key type, TEE type) + TDReport10.

    Registers reach the verifier only through these bytes, so drift is
    expressed here and nowhere else.
    """
    regs = {
        "mrtd": "aa" * 48,
        "cfg": ka._EXPECTED_BACKEND["mrconfigid"],
        "r0": "11" * 48,
        "r1": "22" * 48,
        "r2": "33" * 48,
        "r3": "44" * 48,
    }
    regs.update(over)
    header = version.to_bytes(2, "little") + (2).to_bytes(2, "little") + tee_type.to_bytes(4, "little") + bytes(40)
    return _b64(header + _tdx_body(**regs))


def _good_evidence(**over):
    """A healthy TDX backend envelope matching every pinned expectation."""
    ev = {
        "subject": "nim-terminator",
        "tee": "tdx",
        "role": "image-gen",
        "runtime_class": "kata-qemu-nvidia-gpu-tdx-runtime-rs",
        "quote": _quote(),
        "quote_sha256": "d" * 64,
        "epoch": {
            "id": "epoch-abc",
            "issued_at": "2099-01-01T00:00:00Z",
            "valid_until": "2099-01-01T00:05:00Z",
        },
    }
    ev.update(over)
    return ev


def _approved_claims():
    """Parsed claims a backend might relay next to its quote (never trusted)."""
    return {"claims": {"quote": {"body": {
        "mr_td": "aa" * 48,
        "mr_config_id": ka._EXPECTED_BACKEND["mrconfigid"],
        "rtmr_0": "11" * 48,
        "rtmr_1": "22" * 48,
        "rtmr_2": "33" * 48,
        "rtmr_3": "44" * 48,
    }}}}


def _good_registry(*, measurements=None):
    return {
        "records": [{
            "id": "synthetic-lux-record",
            "tee": "tdx",
            "status": "active",
            "valid_until": "2099-01-01T00:00:00Z",
            "measurements": measurements or {
                "mrtd": "aa" * 48,
                "mrconfigid": ka._EXPECTED_BACKEND["mrconfigid"],
                "rtmr0": "11" * 48,
                "rtmr1": "22" * 48,
                "rtmr2": "33" * 48,
                "rtmr3": "44" * 48,
            },
            "machine_identity": {
                "schema": "kubetee.tdx-instance-identities/1",
                "policy": "required",
                "active": [{"type": "intel-tdx-platform-instance-id", "platform_instance_id": "5eed" * 8}],
                "revoked": [],
                "capture": {
                    "captured_at": "2026-11-01T00:00:00Z",
                    "source": "verified-intel-pck-collateral",
                    "pck_ca": "platform-ca",
                    "quote_sha256": "sha256:" + "00" * 32,
                    "verifier": "intel-dcap",
                },
            },
            "machine_custody": {
                "custodian": "synthetic-test-custodian",
                "inventory_ref": "https://inventory.example.test/lux/test",
            },
        }]
    }


def _cache_registry(registry) -> None:
    """Install `registry` as the process cache the way `_load_registry` does:
    the document together with the time it was verified."""
    ka._registry_cache = registry
    ka._registry_cache_monotonic = time.monotonic()


_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


def expect_trips(ev, want_substr, label):
    trips, gaps = ka._verify_backend_evidence(ev)
    ok = any(want_substr in t for t in trips)
    check(label, ok, f"trips={trips}")


def expect_no_trips(ev, label):
    trips, _ = ka._verify_backend_evidence(ev)
    check(label, trips == [], f"trips={trips}")


def main() -> int:
    print("== measurement-drift circuit breaker ==")
    _cache_registry(_good_registry())

    # 1. healthy envelope -> no trips, no gaps
    trips, gaps = ka._verify_backend_evidence(_good_evidence())
    check("healthy -> no trip, no gap", trips == [] and gaps == [], f"trips={trips} gaps={gaps}")

    # 2. role mismatch -> trip
    expect_trips(_good_evidence(role="llm-gen"), "role-mismatch", "(1) role-mismatch trips")

    # 3. initdata (mrconfigid) drift -> trip
    drifted = _good_evidence(quote=_quote(cfg="ee" * 48))
    expect_trips(drifted, "mrconfigid-drift", "(2) mrconfigid drift trips")

    # 4..8 + 10: each changed register makes the complete signed record no
    # longer match. The generic no-match trip replaces the retired env-pin
    # per-register fallback.

    expect_trips(_good_evidence(quote=_quote(mrtd="ee" * 48)), "registry-no-match", "(3) mrtd drift trips")

    # 5-8. rtmr0..3 drift -> trip
    for i in range(4):
        expect_trips(
            _good_evidence(quote=_quote(**{f"r{i}": "ee" * 48})),
            "registry-no-match",
            f"({4 + i}) rtmr{i} drift trips",
        )

    # 10. relayed claims are unauthenticated JSON: a backend whose quote has
    # drifted cannot hide it by also relaying claims that name approved registers.
    disguised = _good_evidence(quote=_quote(mrtd="ee" * 48), **_approved_claims())
    expect_trips(disguised, "registry-no-match", "(10) relayed claims cannot hide a drifted quote")
    check(
        "(10) registers are read from the quote, not relayed claims",
        ka._extract_registers(disguised)["mrtd"] == "ee" * 48,
    )

    # 9. ovmf drift -> trip
    expect_trips(
        _good_evidence(ovmf_fd_sha256="f" * 64),
        "ovmf-drift",
        "(9) ovmf drift trips",
    )

    # 11. TDX evidence whose quote is not a readable v4 TDX quote -> trip
    # (fail closed, opaque guest). A v5 quote shifts the report by 6 bytes, so
    # it is refused rather than read at the v4 offsets.
    for label, opaque_quote in (
        ("version 5", _quote(version=5)),
        ("non-TDX TEE type", _quote(tee_type=0)),
        ("truncated", _quote()[:-8]),
    ):
        expect_trips(_good_evidence(quote=opaque_quote), "mrconfigid-absent", f"(11) opaque TDX guest trips: {label}")

    # 12. freshness gap -> DEGRADE, never trip
    stale = _good_evidence(
        epoch={"id": "e", "issued_at": "2020-01-01T00:00:00Z", "valid_until": "2020-01-01T00:05:00Z"}
    )
    trips, gaps = ka._verify_backend_evidence(stale)
    check("expired epoch degrades, does not trip", trips == [] and any("epoch-expired" in g for g in gaps), f"trips={trips} gaps={gaps}")

    no_epoch = _good_evidence(epoch={})
    trips, gaps = ka._verify_backend_evidence(no_epoch)
    check("absent epoch degrades, does not trip", trips == [] and any("epoch-absent" in g for g in gaps), f"gaps={gaps}")

    # 13. An undeclared registry expectation cannot trip.
    _cache_registry(_good_registry(
        measurements={"mrconfigid": ka._EXPECTED_BACKEND["mrconfigid"]}
    ))
    expect_no_trips(_good_evidence(quote=_quote(mrtd="ee" * 48)), "(13) undeclared mrtd expectation cannot trip")
    _cache_registry(_good_registry())

    # 14. SNP evidence -> register trip conditions cannot fire (by design)
    snp_ev = {
        "tee": "snp",
        "role": "image-gen",
        "snp": {"measurement": "aa" * 64},
        "epoch": {"id": "e", "valid_until": "2099-01-01T00:05:00Z"},
    }
    _cache_registry(None)
    expect_no_trips(snp_ev, "(14) SNP guest never trips on TDX registers")
    _cache_registry(_good_registry())

    # --- state machine + enforce (monkeypatched, no network) ----------------
    print("== breaker state machine + enforcement ==")
    posted: list[str] = []

    async def fake_block_alert(reason):
        posted.append(reason)

    async def _run_state_machine() -> None:
        async with ka._breaker_lock:
            ka._breakers.clear()
            ka._breaker_notified.clear()

        # Hermetic signed reference fixture; no network. Healthy samples match
        # the same identity-bearing record while drifted samples do not.
        async def _registry():
            return _good_registry()

        ka._load_registry = _registry

        ev = _good_evidence(quote=_quote(cfg="ee" * 48))
        await ka._observe_backend_evidence("ep1", ev)

        # a healthy observation after a trip must NOT auto-clear (no auto-reset)
        await ka._observe_backend_evidence("ep1", _good_evidence())

        # freshness gap -> DEGRADED headers, still not blocked
        await ka._observe_backend_evidence("ep2", stale)

        # enforce path: monkeypatch the dispatcher, ensure one trip -> one call
        ka._post_block_and_alert = fake_block_alert
        ka._BREAKER_ENFORCE = True
        await ka._observe_backend_evidence("ep3", ev)
        await ka._observe_backend_evidence("ep3", ev)  # dedup

    asyncio.run(_run_state_machine())

    st = ka.breaker_state("ep1")
    check("drift -> OPEN + trip recorded", st["state"] == "OPEN" and st["open"] and st["trips"] == 1, str(st["state"]))

    guard = ka.breaker_guard("ep1")
    check(
        "OPEN -> 503 auto-block headers",
        guard is not None and guard.get("X-KubeTEE-Breaker-State") == "OPEN" and "auto-block" in guard.get("X-KubeTEE-Breaker-Action", ""),
        str(guard),
    )

    check("healthy after trip does NOT auto-clear", ka.breaker_state("ep1")["state"] == "OPEN")

    guard2 = ka.breaker_guard("ep2")
    check(
        "freshness gap -> DEGRADED (not blocked)",
        guard2 is not None and guard2.get("X-KubeTEE-Breaker-State") == "DEGRADED" and "Action" not in guard2,
        str(guard2),
    )

    check("enforce dispatches once per distinct trip", len(posted) == 1, f"calls={len(posted)}")

    failed = [r for r in _results if not r[1]]
    print(f"\n{_results and len(_results) - len(failed)}/{len(_results)} passed")
    if failed:
        print("FAILED:")
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
