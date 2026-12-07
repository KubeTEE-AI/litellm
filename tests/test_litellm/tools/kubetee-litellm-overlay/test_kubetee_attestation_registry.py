"""CI-enforced gates for the SIGNED reference-registry matcher + path fix.

These are the security-critical behaviors of ``kubetee_attestation`` that the
measured-release gate must never let regress:

  * ``any-active-record`` matching (a live register pair approves iff it matches
    some *active*, *unexpired* record).
  * expired / deprecated / revoked record REJECTION (the 90-day lifecycle).
  * tampered-registry SIGNATURE rejection (Ed25519 over RFC 8785 JCS of the
    document minus the ``signature`` block).
  * ROLE gating (a record for a different role cannot approve this backend).
  * ``_backend_attest_url`` ``/v1`` path fix (the backend evidence route is at
    the root of its strict-mTLS listener, not under ``/v1``).

The rich, standalone runners live beside the overlay in
``tools/kubetee-litellm-overlay/tests/{test_registry_matcher,test_breaker}.py``;
this file pins the same gates in the pytest suite CI actually collects so a
measured release cannot ship a regression unnoticed. Network-free; no cluster,
no Trustee.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Final

import pytest

_OVERLAY_DIR: Final = (
    Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
)


def _ensure_litellm() -> None:
    """Register minimal ``litellm`` stubs only when the real package is absent.

    Under CI the packaged ``litellm`` is importable and wins. The standalone
    runner needs the stub because it is executed with a bare interpreter; we
    mirror that safety net here so the gate is runnable either way.
    """
    try:  # pragma: no cover - trivial import probe
        import litellm.integrations.custom_logger  # noqa: F401

        return
    except Exception:
        pass

    litellm_mod = types.ModuleType("litellm")
    integrations = types.ModuleType("litellm.integrations")
    custom_logger = types.ModuleType("litellm.integrations.custom_logger")

    class CustomLogger:  # noqa: D401 - stub base class
        pass

    custom_logger.CustomLogger = CustomLogger
    logging_mod = types.ModuleType("litellm._logging")

    class _L:
        def error(self, *a: Any, **k: Any) -> None:
            pass

        def info(self, *a: Any, **k: Any) -> None:
            pass

    logging_mod.verbose_proxy_logger = _L()
    sys.modules["litellm"] = litellm_mod
    sys.modules["litellm.integrations"] = integrations
    sys.modules["litellm.integrations.custom_logger"] = custom_logger
    sys.modules["litellm._logging"] = logging_mod


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"cannot load {name}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ensure_litellm()
sys.path.insert(0, str(_OVERLAY_DIR))  # intra-overlay imports (kubetee_binding, ...)
ka: Final = _load("kubetee_attestation")

_CFG: Final = (
    "0484a58e5927efd31bf871c74bcc9f1768f4335bb92340176989b3c5b320f934"
    "1d772b9e3e9c4fe4d824613cc19e6e0b"
)
_GOOD: Final = {
    "mrtd": "aa" * 48,
    "mrconfigid": _CFG,
    "rtmr0": "11" * 48,
    "rtmr1": "22" * 48,
    "rtmr2": "33" * 48,
    "rtmr3": "44" * 48,
}


def _identity(piid: str = "5eed" * 8) -> dict:
    return {
        "schema": "kubetee.tdx-instance-identities/1",
        "policy": "required",
        "active": [{"type": "intel-tdx-platform-instance-id", "platform_instance_id": piid}],
        "revoked": [],
        "capture": {
            "captured_at": "2026-11-01T00:00:00Z",
            "source": "verified-intel-pck-collateral",
            "pck_ca": "platform-ca",
            "quote_sha256": "sha256:" + "00" * 32,
            "verifier": "intel-dcap",
        },
    }


def _record(
    rec_id: str,
    *,
    status: str = "active",
    valid_until: str = "2099-01-01T00:00:00Z",
    role: str = "image-gen",
    meas: dict | None = None,
    with_identity: bool = True,
) -> dict:
    record = {
        "id": rec_id,
        "model": "xiaomi/mimo-v2.6-pro",
        "role": role,
        "tee": "tdx",
        "status": status,
        "valid_until": valid_until,
        "measurements": dict(meas or _GOOD),
    }
    if with_identity:
        record["machine_identity"] = _identity()
        record["machine_custody"] = {
            "custodian": "synthetic-test-custodian",
            "inventory_ref": "https://inventory.example.test/lux/test",
        }
    return record


def _registry(records: list[dict]) -> dict:
    return {"schema": "kubetee.tee-measurements-registry/1", "records": records}


def _quote(regs: dict[str, str] | None = None, *, version: int = 4, tee_type: int = 0x81) -> str:
    """A synthetic Intel TDX quote: 48-byte header then a TDReport10 body.

    Non-register fields get distinct filler bytes so a wrong-offset read cannot
    alias a register.
    """
    r = dict(_GOOD if regs is None else regs)
    header = version.to_bytes(2, "little") + (2).to_bytes(2, "little") + tee_type.to_bytes(4, "little") + bytes(40)
    body = (
        bytes([0x10]) * 16
        + bytes([0x20]) * 48
        + bytes([0x30]) * 48
        + bytes([0x40]) * 8
        + bytes([0x50]) * 8
        + bytes([0x60]) * 8
        + bytes.fromhex(r["mrtd"])
        + bytes.fromhex(r["mrconfigid"])
        + bytes([0x70]) * 48
        + bytes([0x80]) * 48
        + bytes.fromhex(r["rtmr0"])
        + bytes.fromhex(r["rtmr1"])
        + bytes.fromhex(r["rtmr2"])
        + bytes.fromhex(r["rtmr3"])
        + bytes([0x90]) * 64
    )
    assert len(header) == 48 and len(body) == 584
    return base64.b64encode(header + body).decode("ascii")


def _claims(regs: dict[str, str]) -> dict:
    return {
        "quote": {
            "body": {
                "mr_td": regs["mrtd"],
                "mr_config_id": regs["mrconfigid"],
                "rtmr_0": regs["rtmr0"],
                "rtmr_1": regs["rtmr1"],
                "rtmr_2": regs["rtmr2"],
                "rtmr_3": regs["rtmr3"],
            }
        }
    }


def _tdx_evidence(regs: dict[str, str] | None = None) -> dict:
    return {
        "tee": "tdx",
        "role": "image-gen",
        "quote": _quote(regs),
        "epoch": {"id": "e", "valid_until": "2099-01-01T00:05:00Z"},
    }


def test_registers_come_from_the_raw_quote_not_relayed_claims() -> None:
    # The quote a client verifies carries an unapproved MRTD; the backend also
    # relays parsed claims that name the approved registers.
    unapproved = dict(_GOOD, mrtd="ee" * 48)
    evidence = _tdx_evidence(unapproved)
    evidence["claims"] = _claims(_GOOD)

    assert ka._extract_registers(evidence) == unapproved
    trips, _gaps = ka._verify_backend_evidence(evidence, registry=_registry([_record("approved")]))
    assert len(trips) == 1 and "registry-no-match" in trips[0], trips


def test_relayed_claims_that_equal_the_raw_quote_do_not_trip() -> None:
    evidence = _tdx_evidence()
    evidence["claims"] = _claims(_GOOD)
    trips, gaps = ka._verify_backend_evidence(evidence, registry=_registry([_record("approved")]))
    assert trips == [] and gaps == []


@pytest.mark.parametrize(
    ("version", "tee_type"),
    [(5, 0x81), (3, 0x81), (4, 0x00)],
)
def test_only_a_v4_tdx_quote_yields_registers(version: int, tee_type: int) -> None:
    evidence = _tdx_evidence()
    evidence["quote"] = _quote(version=version, tee_type=tee_type)
    assert set(ka._extract_registers(evidence).values()) == {None}
    trips, _gaps = ka._verify_backend_evidence(evidence, registry=_registry([_record("approved")]))
    assert any("mrconfigid-absent" in trip for trip in trips), trips


def test_truncated_quote_yields_no_registers() -> None:
    evidence = _tdx_evidence()
    raw = base64.b64decode(evidence["quote"])
    evidence["quote"] = base64.b64encode(raw[:-1]).decode("ascii")
    assert set(ka._extract_registers(evidence).values()) == {None}


def test_quote_that_is_not_strict_base64_yields_no_registers() -> None:
    # A lenient decoder drops foreign characters and would read registers from
    # bytes that no strict client decoder accepts.
    evidence = _tdx_evidence()
    quote = evidence["quote"]
    for foreign in ("!", "\n", " ", "-"):
        evidence["quote"] = quote[:100] + foreign + quote[100:]
        assert set(ka._extract_registers(evidence).values()) == {None}, repr(foreign)


def test_a_declared_name_the_gateway_cannot_observe_never_matches() -> None:
    # A typo ("rtmr_0") or a register this gateway does not read ("mrseam")
    # must make the record unmatchable, never a silently skipped expectation.
    for name in ("mrseam", "rtmr_0", "MRTD"):
        record = _record("extra", meas=dict(_GOOD, **{name: "ab" * 48}))
        ok, reason = ka._match_registry_record(dict(_GOOD), [record])
        assert not ok and "registry-no-match" in reason, (name, reason)


def test_expectation_prefix_is_stripped_exactly_once() -> None:
    once = _record("once", meas=dict(_GOOD, mrtd="hex:" + _GOOD["mrtd"].upper()))
    ok, rid = ka._match_registry_record(dict(_GOOD), [once])
    assert ok and rid == "once"

    for malformed in ("hex:hex:" + _GOOD["mrtd"], _GOOD["mrtd"][:48] + "hex:" + _GOOD["mrtd"][48:]):
        record = _record("twice", meas=dict(_GOOD, mrtd=malformed))
        ok, reason = ka._match_registry_record(dict(_GOOD), [record])
        assert not ok and "registry-no-match" in reason, (malformed, reason)


def test_signed_registry_with_no_records_approves_nothing() -> None:
    trips, _gaps = ka._verify_backend_evidence(_tdx_evidence(), registry=_registry([]))
    assert len(trips) == 1 and "registry-no-active-record" in trips[0], trips


def test_registry_served_past_the_stale_limit_is_reported_as_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    cached = _registry([_record("approved")])
    monkeypatch.setattr(ka, "_registry_cache", cached)
    monkeypatch.setattr(ka, "_registry_cache_monotonic", ka.time.monotonic() - ka._REGISTRY_MAX_STALE_S - 5)

    trips, gaps = ka._verify_backend_evidence(_tdx_evidence())
    assert trips == []  # the last verified allowlist still selects
    assert len(gaps) == 1 and gaps[0].startswith("registry-stale"), gaps

    # Drift is still a trip while the cache is stale: staleness never softens it.
    trips, gaps = ka._verify_backend_evidence(_tdx_evidence(dict(_GOOD, rtmr2="ee" * 48)))
    assert len(trips) == 1 and "registry-no-match" in trips[0], trips
    assert any(gap.startswith("registry-stale") for gap in gaps), gaps


def test_recently_verified_or_directly_supplied_registry_is_not_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    cached = _registry([_record("approved")])
    monkeypatch.setattr(ka, "_registry_cache", cached)
    monkeypatch.setattr(ka, "_registry_cache_monotonic", ka.time.monotonic() - ka._REGISTRY_MAX_STALE_S + 60)
    assert ka._verify_backend_evidence(_tdx_evidence()) == ([], [])

    monkeypatch.setattr(ka, "_registry_cache_monotonic", ka.time.monotonic() - ka._REGISTRY_MAX_STALE_S - 5)
    supplied = _registry([_record("approved")])
    assert ka._verify_backend_evidence(_tdx_evidence(), registry=supplied) == ([], [])


def test_metadata_keys_in_measurements_are_not_expectations() -> None:
    record = _record("noted", meas=dict(_GOOD, _capture="synthetic capture note"))
    ok, rid = ka._match_registry_record(dict(_GOOD), [record])
    assert ok and rid == "noted"


def test_piid_cannot_be_active_and_revoked_at_once() -> None:
    record = _record("overlap")
    piid = record["machine_identity"]["active"][0]["platform_instance_id"]
    record["machine_identity"]["revoked"] = [
        {
            "type": "intel-tdx-platform-instance-id",
            "platform_instance_id": piid,
            "revoked_at": "2026-11-02T00:00:00Z",
            "reason": "synthetic overlap",
        }
    ]
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "tdx-identity-malformed" in reason and "revoked" in reason


def test_directly_supplied_registry_with_a_non_object_record_is_a_gap() -> None:
    registry = _registry([_record("approved"), "not-a-record"])
    trips, gaps = ka._verify_backend_evidence(_tdx_evidence(), registry=registry)
    assert trips == []
    assert any("registry-unavailable" in gap and "registry-record-malformed" in gap for gap in gaps), gaps


def test_healthy_observation_clears_an_earlier_degrade(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[dict | None] = [None, _registry([_record("approved")])]

    async def _registry_then_recovers():
        return served.pop(0)

    monkeypatch.setattr(ka, "_load_registry", _registry_then_recovers)
    ka._breakers.clear()
    asyncio.run(ka._observe_backend_evidence("ep-recovers", _tdx_evidence()))
    assert "registry-unavailable" in ka.breaker_state("ep-recovers")["last_degrade_reason"]
    assert ka.breaker_guard("ep-recovers")["X-KubeTEE-Breaker-State"] == "DEGRADED"

    asyncio.run(ka._observe_backend_evidence("ep-recovers", _tdx_evidence()))
    assert ka.breaker_state("ep-recovers")["last_degrade_reason"] is None
    assert ka.breaker_guard("ep-recovers") is None


def test_unavailable_registry_degrades_without_env_measurement_fallback() -> None:
    previous_cache = ka._registry_cache
    ka._registry_cache = None
    try:
        trips, gaps = ka._verify_backend_evidence(_tdx_evidence(), registry=None)
    finally:
        ka._registry_cache = previous_cache
    assert trips == []
    assert any("registry-unavailable" in gap for gap in gaps)


def test_malformed_identity_bearing_registry_degrades_not_identity_trip() -> None:
    registry = _registry([_record("legacy", with_identity=False)])
    trips, gaps = ka._verify_backend_evidence(_tdx_evidence(), registry=registry)
    assert trips == []
    assert any("registry-unavailable" in gap and "tdx-identity-required" in gap for gap in gaps)


def test_structural_metadata_presence_is_not_piid_verification() -> None:
    # A complete signed metadata shape is enough for measurement selection, but
    # this API has no PIID-verification result or Intel-verifier hook at all.
    registry = _registry([_record("typed")])
    trips, gaps = ka._verify_backend_evidence(_tdx_evidence(), registry=registry)
    assert trips == [] and gaps == []
    assert not any("piid" in name.lower() and "verified" in name.lower() for name in dir(ka))


def test_any_active_record_match() -> None:
    ok, rid = ka._match_registry_record(dict(_GOOD), [_record("mimo-1")])
    assert ok and rid == "mimo-1"


def test_active_legacy_record_without_identity_is_rejected() -> None:
    ok, reason = ka._match_registry_record(dict(_GOOD), [_record("legacy", with_identity=False)])
    assert not ok and "identity-required" in reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "kubetee.tdx-instance-identities/0"),
        ("policy", "optional"),
        ("active", []),
        ("active", [{"type": "intel-tdx-platform-instance-id", "platform_instance_id": ""}]),
        ("active", [{"type": "wrong", "platform_instance_id": "5eed" * 8}]),
        ("unexpected", True),
    ],
)
def test_active_identity_requires_typed_required_nonempty_active_piid(field: str, value: Any) -> None:
    record = _record("bad")
    record["machine_identity"][field] = value
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "tdx-identity" in reason


def test_obsolete_nested_identity_is_rejected_even_with_direct_pair() -> None:
    record = _record("bad")
    record["attestation"] = {"machine_identity": copy.deepcopy(record["machine_identity"])}
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "identity-required" in reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("captured_at", "not-a-timestamp"),
        ("source", "unverified-json"),
        ("pck_ca", "processor-ca"),
        ("quote_sha256", "sha256:" + "AA" * 32),
        ("verifier", "metadata-parser"),
        ("unexpected", True),
    ],
)
def test_active_identity_capture_is_typed_verified_pck_metadata(field: str, value: Any) -> None:
    record = _record("bad")
    record["machine_identity"]["capture"][field] = value
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "tdx-identity" in reason


@pytest.mark.parametrize(
    ("collection", "bad_entry"),
    [
        ("revoked", {"type": "intel-tdx-platform-instance-id", "platform_instance_id": "5eed" * 8}),
        ("revoked", {"type": "intel-tdx-platform-instance-id", "platform_instance_id": "5eed" * 8, "revoked_at": "bad", "reason": "test"}),
        ("revoked", {"type": "intel-tdx-platform-instance-id", "platform_instance_id": "5eed" * 8, "revoked_at": "2026-11-01T00:00:00Z", "reason": " "}),
    ],
)
def test_revoked_identity_entries_are_strict(collection: str, bad_entry: dict[str, Any]) -> None:
    record = _record("bad")
    record["machine_identity"][collection] = [bad_entry]
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "tdx-identity" in reason


@pytest.mark.parametrize("custody", [{"custodian": " ", "inventory_ref": "https://inventory.example.test/x"}, {"custodian": "test", "inventory_ref": "relative/path"}, {"custodian": "test", "inventory_ref": "https://inventory.example.test/x", "extra": True}])
def test_machine_custody_is_typed_and_nonempty(custody: dict[str, Any]) -> None:
    record = _record("bad")
    record["machine_custody"] = custody
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "tdx-custody" in reason


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""),
        ("tee", "snp"),
        ("status", "future"),
        ("measurements", {}),
        ("measurements", {"mrtd": ""}),
        ("valid_until", "not-a-timestamp"),
    ],
)
def test_selection_bearing_record_shape_is_strict(field: str, value: Any) -> None:
    record = _record("bad")
    record[field] = value
    ok, reason = ka._match_registry_record(dict(_GOOD), [record])
    assert not ok and "registry-record" in reason


def test_historical_capture_quote_digest_is_not_a_current_quote_equality_gate() -> None:
    record = _record("fresh")
    assert record["machine_identity"]["capture"]["quote_sha256"] == "sha256:" + "00" * 32
    ok, rid = ka._match_registry_record(dict(_GOOD), [record])
    assert ok and rid == "fresh"


def test_any_active_record_matches_second() -> None:
    drifted = dict(_GOOD, rtmr2="ee" * 48)
    rec_a = _record("A")
    rec_b = _record("B", meas=dict(_GOOD, rtmr2="ee" * 48))
    ok, rid = ka._match_registry_record(drifted, [rec_a, rec_b])
    assert ok and rid == "B"


def test_later_legacy_active_record_cannot_be_hidden_by_valid_match() -> None:
    records = [_record("valid"), _record("legacy", with_identity=False)]
    ok, reason = ka._match_registry_record(dict(_GOOD), records)
    assert not ok and "tdx-identity-required" in reason
    ok, reason = ka._match_registry_record(dict(_GOOD), list(reversed(records)))
    assert not ok and "tdx-identity-required" in reason


def test_matching_records_with_different_identity_metadata_are_ambiguous() -> None:
    first = _record("A")
    second = _record("B")
    second["machine_identity"]["active"][0]["platform_instance_id"] = "badd" * 8
    ok, reason = ka._match_registry_record(dict(_GOOD), [first, second])
    assert not ok and "registry-ambiguous-match" in reason
    ok, reason = ka._match_registry_record(dict(_GOOD), [second, first])
    assert not ok and "registry-ambiguous-match" in reason


def test_identical_matching_metadata_duplicates_are_accepted() -> None:
    ok, rid = ka._match_registry_record(dict(_GOOD), [_record("A"), _record("B")])
    assert ok and rid == "A"


def test_undeclared_register_cannot_trip() -> None:
    partial = _record("partial", meas={"mrtd": "aa" * 48})
    ok, rid = ka._match_registry_record(dict(_GOOD, rtmr0="zz" * 48), [partial])
    assert ok and rid == "partial"


def test_no_matching_record_rejected() -> None:
    ok, reason = ka._match_registry_record(dict(_GOOD, rtmr2="ee" * 48), [_record("A")])
    assert not ok and "registry-no-match" in reason


def test_expired_record_rejected() -> None:
    expired = _record("old", valid_until="2020-01-01T00:00:00Z")
    ok, reason = ka._match_registry_record(dict(_GOOD), [expired])
    assert not ok and "no-active-record" in reason


@pytest.mark.parametrize("status", ["deprecated", "revoked", "retired"])
def test_non_active_status_rejected(status: str) -> None:
    ok, reason = ka._match_registry_record(dict(_GOOD), [_record(f"dep-{status}", status=status)])
    assert not ok and "no-active-record" in reason


def test_retired_legacy_record_is_audit_only_not_selected() -> None:
    retired = _record("retired-legacy", status="retired", with_identity=False)
    assert ka._validate_registry_document(_registry([retired])) is None
    ok, reason = ka._match_registry_record(dict(_GOOD), [retired])
    assert not ok and "no-active-record" in reason


def test_expired_cannot_rescue_non_matching_active() -> None:
    expired = _record("old", valid_until="2020-01-01T00:00:00Z")
    ok, reason = ka._match_registry_record(
        dict(_GOOD), [expired, _record("A", meas=dict(_GOOD, rtmr2="ee" * 48))]
    )
    assert not ok and "registry-no-match" in reason


def test_signature_verify_and_tamper_reject() -> None:
    ed25519 = pytest.importorskip(
        "cryptography.hazmat.primitives.asymmetric.ed25519"
    )
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key().public_bytes_raw()

    def signed(records: list[dict]) -> dict:
        reg = _registry(records)
        sig = priv.sign(ka._jcs({k: v for k, v in reg.items() if k != "signature"}))
        reg["signature"] = {"alg": "ed25519", "sig": base64.b64encode(sig).decode("ascii")}
        return reg

    saved_key = ka._REGISTRY_PUBLIC_KEY_B64
    try:
        ka._REGISTRY_PUBLIC_KEY_B64 = base64.b64encode(pub).decode("ascii")
        good = signed([_record("mimo-1")])
        assert ka._verify_registry_signature(good)

        wrong_alg = signed([_record("mimo-1")])
        wrong_alg["signature"]["alg"] = "rsa"
        assert not ka._verify_registry_signature(wrong_alg), "algorithm confusion must be rejected"

        tampered = signed([_record("mimo-1")])
        tampered["records"][0]["measurements"]["mrtd"] = "ee" * 48
        assert not ka._verify_registry_signature(tampered)

        other = ed25519.Ed25519PrivateKey.generate()
        ka._REGISTRY_PUBLIC_KEY_B64 = base64.b64encode(
            other.public_key().public_bytes_raw()
        ).decode("ascii")
        assert not ka._verify_registry_signature(good)

        ka._REGISTRY_PUBLIC_KEY_B64 = ""
        assert not ka._verify_registry_signature(good), "no pinned key must not skip signature verification"
    finally:
        ka._REGISTRY_PUBLIC_KEY_B64 = saved_key


def test_wrong_role_trips_verifier() -> None:
    trips, _ = ka._verify_backend_evidence(
        dict(_tdx_evidence(), role="llm-gen"), registry=_registry([_record("approved")])
    )
    assert len(trips) == 1 and "role-mismatch" in trips[0], trips


def test_registry_match_keeps_breaker_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _reg():
        return _registry([_record("mimo-1")])

    monkeypatch.setattr(ka, "_load_registry", _reg)
    ka._breakers.clear()
    asyncio.run(ka._observe_backend_evidence("ep-reg", _tdx_evidence()))
    state = ka.breaker_state("ep-reg")
    assert not state["open"] and state["last_degrade_reason"] is None


def test_registry_mismatch_opens_the_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _reg():
        return _registry([_record("mimo-1")])

    monkeypatch.setattr(ka, "_load_registry", _reg)
    monkeypatch.setattr(ka, "_BREAKER_ENFORCE", False)
    ka._breakers.clear()
    asyncio.run(ka._observe_backend_evidence("ep-drift", _tdx_evidence(dict(_GOOD, rtmr0="ee" * 48))))
    state = ka.breaker_state("ep-drift")
    assert state["open"] and "registry-no-match" in state["last_reason"]
    assert ka.breaker_guard("ep-drift")["X-KubeTEE-Breaker-State"] == "OPEN"


def test_first_registry_failure_degrades_without_opening_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _unavailable():
        return None

    monkeypatch.setattr(ka, "_load_registry", _unavailable)
    ka._breakers.clear()
    asyncio.run(ka._observe_backend_evidence("ep-unavailable", _tdx_evidence()))
    state = ka.breaker_state("ep-unavailable")
    assert not state["open"]
    assert "registry-unavailable" in state["last_degrade_reason"]


def test_backend_attest_url_strips_v1() -> None:
    assert (
        ka._backend_attest_url("https://mimo-svc.nemo.svc.cluster.local:8443/v1")
        == "https://mimo-svc.nemo.svc.cluster.local:8443/kubetee/evidence"
    )
    assert (
        ka._backend_attest_url("https://mimo-svc.nemo.svc.cluster.local:8443")
        == "https://mimo-svc.nemo.svc.cluster.local:8443/kubetee/evidence"
    )
    assert (
        ka._backend_attest_url("https://mimo-svc:8443/v1/")
        == "https://mimo-svc:8443/kubetee/evidence"
    )
