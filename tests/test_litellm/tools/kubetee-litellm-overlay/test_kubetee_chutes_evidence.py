"""The evidence check of a Chutes instance key (kubetee_chutes_evidence).

Real fixtures: two rows of Chutes' public evidence route, fetched without a key on 2026-12-17 with a known
nonce (one per name the signed body gives the quote), and the published measurement list the module pins.
They hold public attestation evidence and no key, request or answer. The real rows prove everything but the
instance-key binding, which needs a discovery answer (a keyed call); synthetic rows (a test RSA key and a TDX
v4 quote shell carrying the registers) cover that and every refusal.

The quote itself is verified by the overlay's shared quote module, which is not in this test image: the tests
inject a reader of the quote's registers in its place, and test the adapter against a stand-in module.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import json
import logging
import ssl
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import CHUTE_ID, REGISTERS, Clock, EvidenceSigner, FakeChutes, FakeInstance  # noqa: E402

evidence = support.evidence
REAL = json.loads((support.FIXTURES / "evidence-rows.json").read_text())
LISTED = evidence.References.load()
NONCE = "ab" * 32
NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    evidence._counts.clear()
    evidence._gpu_counts.clear()
    monkeypatch.delenv(evidence.MEASUREMENTS_SHA256_ENV, raising=False)
    monkeypatch.delenv(evidence.TCB_POLICY_ENV, raising=False)
    monkeypatch.setattr(evidence, "_references", None)
    monkeypatch.delitem(sys.modules, "kubetee_tdx_quote", raising=False)


async def check(row: dict[str, Any], nonce: str = NONCE, now: float | None = None, verify=support.shell_quote_verifier):
    return await evidence.check_row(row, nonce, support.time_now() if now is None else now, verify, LISTED)


async def outcome(row: dict[str, Any], **kwargs: Any) -> str:
    with pytest.raises(evidence.Rejected) as raised:
        await check(row, **kwargs)
    return raised.value.outcome


# --- the pinned measurement list ------------------------------------------------------------------------------

def test_the_shipped_measurement_list_is_the_pinned_one():
    body = (support.OVERLAY / evidence.MEASUREMENTS_FILE).read_bytes()
    assert hashlib.sha256(body).hexdigest() == evidence.MEASUREMENTS_SHA256 == LISTED.sha256
    assert len(json.loads(body)) == 49 and len(LISTED) == 44  # 49 published entries, 44 distinct images
    reference = LISTED.match(REGISTERS[0].lower(), tuple(REGISTERS[1:]))  # the file is upper case; a quote is not
    assert reference is not None and reference.gpu_count == 8 and reference.expected_gpus == ("b300",)
    assert LISTED.match("00" * 48, tuple(REGISTERS[1:])) is None


def test_a_list_that_is_not_the_pinned_one_admits_nothing(tmp_path, monkeypatch):
    changed = tmp_path / "list.json"
    changed.write_bytes((support.OVERLAY / evidence.MEASUREMENTS_FILE).read_bytes().replace(b"1.5.0", b"1.5.1", 1))
    with pytest.raises(evidence.Rejected) as raised:
        evidence.References.load(changed)
    assert raised.value.outcome == "measurements_unavailable"
    with pytest.raises(evidence.Rejected):
        evidence.References.load(tmp_path / "absent.json")


def test_the_digest_setting_must_equal_the_built_in_digest_and_never_replaces_it(tmp_path, monkeypatch):
    changed = tmp_path / "list.json"
    changed.write_bytes((support.OVERLAY / evidence.MEASUREMENTS_FILE).read_bytes().replace(b"1.5.0", b"1.5.1", 1))
    # A digest that is not the built-in one refuses the shipped file ...
    monkeypatch.setenv(evidence.MEASUREMENTS_SHA256_ENV, "00" * 32)
    with pytest.raises(evidence.Rejected) as raised:
        evidence.references()
    assert raised.value.outcome == "measurements_unavailable" and "does not name" in raised.value.reason
    # ... and the digest of another list does not make that list acceptable.
    monkeypatch.setenv(evidence.MEASUREMENTS_SHA256_ENV, hashlib.sha256(changed.read_bytes()).hexdigest())
    for path in (changed, None):
        with pytest.raises(evidence.Rejected) as raised:
            evidence.References.load(path)
        assert raised.value.outcome == "measurements_unavailable" and "does not name" in raised.value.reason
    # Set to the built-in digest, in any case and with spaces around it, it changes nothing.
    monkeypatch.setenv(evidence.MEASUREMENTS_SHA256_ENV, f" {evidence.MEASUREMENTS_SHA256.upper()} ")
    monkeypatch.setattr(evidence, "_references", None)
    assert len(evidence.references()) == 44 and evidence.pinned_measurements_sha256() == evidence.MEASUREMENTS_SHA256
    with pytest.raises(evidence.Rejected):
        evidence.References.load(changed)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'[{"mrtd": "00"}]', b'{"a": 1}'])
def test_a_list_that_does_not_parse_is_refused(body):
    with pytest.raises(evidence.Rejected) as raised:
        evidence.References.parse(body)
    assert raised.value.outcome == "measurements_unavailable"


# --- real rows of the public evidence route -------------------------------------------------------------------

def signed_body(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(base64.b64decode(row["attested_body"]))


def test_the_real_fixture_covers_both_names_of_the_quote_and_holds_only_evidence():
    names = [next(name for name in ("tdx_quote", "quote") if name in signed_body(row)["evidence"]) for row in REAL["evidence"]]
    assert sorted(names) == ["quote", "tdx_quote"]
    for row in REAL["evidence"]:
        assert set(row) == {"tee_type", "instance_id", "quote", "certificate", "signature", "attested_body"}
        assert set(signed_body(row)) == {"evidence", "nonce"}
        assert set(signed_body(row)["evidence"]) <= {"tdx_quote", "quote", "nvtrust_evidence"}


@pytest.mark.parametrize("row", REAL["evidence"], ids=lambda row: row["instance_id"][:8])
async def test_real_evidence_rows_pass_every_check_before_the_key_binding(row):
    checked = await check(row, REAL["nonce"], REAL["fetched_at"])
    assert checked.version in {"1.4.1", "1.5.0"}  # the images Chutes published for these machines
    assert checked.gpu == "gpu_nonce_bound"  # each GPU report carries REPORTDATA[0:32] as its SPDM nonce
    assert len(checked.key_binding) == 32
    # The real row is bound to the nonce it was asked with, and to nothing else.
    assert await outcome(row, nonce=NONCE, now=REAL["fetched_at"]) == "nonce_mismatch"
    # Outside the evidence certificate's validity it is refused.
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"] + 3 * 365 * 86400) == "certificate_invalid"
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"] - 3 * 365 * 86400) == "certificate_invalid"


async def test_a_real_row_with_one_changed_byte_fails_its_signature():
    row = dict(REAL["evidence"][0])
    body = bytearray(base64.b64decode(row["attested_body"]))
    body[body.index(b'"nonce"') + 12] ^= 1
    row["attested_body"] = base64.b64encode(bytes(body)).decode()
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"]) == "signature_invalid"


async def test_a_real_row_signed_by_another_key_fails_the_report_data_binding():
    """The signature must come from the key REPORTDATA[32:64] names: a copy re-signed by another key is refused."""
    row = dict(REAL["evidence"][0])
    other = EvidenceSigner()
    body = base64.b64decode(row["attested_body"])
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    row["certificate"] = base64.b64encode(other.certificate.public_bytes(serialization.Encoding.DER)).decode()
    row["signature"] = base64.b64encode(other.key.sign(body, padding.PKCS1v15(), hashes.SHA256())).decode()
    assert await outcome(row, nonce=REAL["nonce"]) == "report_data_cert_mismatch"


# --- synthetic rows: every refusal ----------------------------------------------------------------------------

SIGNER = EvidenceSigner()
INSTANCE = FakeInstance("instance-a")


def row(**changes: Any) -> dict[str, Any]:
    return SIGNER.row(INSTANCE.instance_id, NONCE, INSTANCE.e2e_pubkey, **changes)


async def test_a_well_formed_row_passes_and_binds_the_instance_key():
    for name in ("tdx_quote", "quote"):
        checked = await check(row(quote_name=name))
        assert checked.key_binding == evidence.key_binding(NONCE, INSTANCE.e2e_pubkey)
        assert checked.key_binding != evidence.key_binding(NONCE, FakeInstance("other").e2e_pubkey)
        assert checked.gpu == "gpu_nonce_bound" and checked.version == support.REFERENCE["version"]


async def rejecting(outcome_name: str):
    async def verify(_: bytes) -> evidence.Quote:
        raise evidence.Rejected(outcome_name, "from the quote library")
    return verify


@pytest.mark.parametrize(("changes", "expected"), [
    ({"tee_type": "sev-snp"}, "tee_type_unsupported"),
    ({"tee_type": None}, "tee_type_unsupported"),
    ({"certificate": "AAAA"}, "certificate_invalid"),
    ({"certificate": "not base64!"}, "evidence_malformed"),
    ({"signature": base64.b64encode(bytes(256)).decode()}, "signature_invalid"),
    ({"attested_body": base64.b64encode(b'{"evidence": {}, "nonce": "x"}').decode()}, "signature_invalid"),
    ({"body_nonce": "cd" * 32}, "nonce_mismatch"),
    ({"quote": base64.b64encode(support.quote_shell(bytes(64))).decode()}, "quote_mismatch"),  # not the signed quote
    ({"quote": None}, "quote_mismatch"),
    ({"report_data": bytes(64)}, "report_data_cert_mismatch"),
    ({"report_data": hashlib.sha256(b"x").digest() + hashlib.sha256(b"another key").digest()}, "report_data_cert_mismatch"),
    ({"registers": ("00" * 48, *REGISTERS[1:])}, "measurement_not_listed"),
    ({"registers": (*REGISTERS[:4], "11" * 48)}, "measurement_not_listed"),
], ids=lambda value: value if isinstance(value, str) else None)
async def test_a_row_that_fails_one_check_is_refused_with_that_outcome(changes, expected):
    assert await outcome(row(**changes)) == expected


async def test_a_body_that_names_the_quote_twice_is_refused():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    base = row()
    quote = base["quote"]
    for body in (json.dumps({"evidence": {"tdx_quote": quote, "quote": quote}, "nonce": NONCE}).encode(),
                 b'{"evidence": {"tdx_quote": "%s"}, "nonce": "%s", "nonce": "%s"}' % (quote.encode(), b"00" * 32, NONCE.encode())):
        base["attested_body"] = base64.b64encode(body).decode()
        base["signature"] = base64.b64encode(SIGNER.key.sign(body, padding.PKCS1v15(), hashes.SHA256())).decode()
        assert await outcome(base) in {"quote_mismatch", "evidence_malformed"}


@pytest.mark.parametrize("name", ["quote_invalid", "collateral_unavailable", "tcb_policy", "td_debug", "td_attributes"])
async def test_a_quote_the_library_rejects_is_refused_with_its_outcome(name):
    assert await outcome(row(), verify=await rejecting(name)) == name


async def test_a_weak_or_expired_evidence_key_is_refused():
    weak = EvidenceSigner(bits=1024)
    assert await outcome(weak.row("i", NONCE, INSTANCE.e2e_pubkey)) == "certificate_invalid"
    expired = EvidenceSigner(not_after=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1))
    assert await outcome(expired.row("i", NONCE, INSTANCE.e2e_pubkey)) == "certificate_invalid"


def gpu(arch: str = "BLACKWELL", head: bytes = b"\x11\xe0\x01\xff", nonce: bytes | None = None) -> dict[str, str]:
    binding = evidence.key_binding(NONCE, INSTANCE.e2e_pubkey) if nonce is None else nonce
    return {"arch": arch, "certificate": "", "evidence": base64.b64encode(head + binding + bytes(8)).decode()}


@pytest.mark.parametrize(("gpus", "expected"), [
    ([gpu()] * 8, "gpu_nonce_bound"),
    (None, "gpu_absent"),
    ([], "gpu_absent"),
    ([gpu()] * 9, "gpu_count_out_of_range"),  # the matched image is for eight GPUs
    ([gpu(arch="HOPPER")], "gpu_arch_mismatch"),
    ([gpu(nonce=bytes(32))], "gpu_nonce_mismatch"),
    ([gpu(head=b"\x11\x60\x01\xff")], "gpu_malformed"),
    ([{"arch": "BLACKWELL", "evidence": "!"}], "gpu_malformed"),
    ({"not": "a list"}, "gpu_malformed"),
    (["text"], "gpu_malformed"),
], ids=lambda value: value if isinstance(value, str) else None)
async def test_gpu_evidence_is_read_as_a_supplement_and_never_decides(gpus, expected):
    checked = await check(row(gpus=gpus))  # the row passes whatever the GPU evidence says
    assert checked.gpu == expected


# --- the adapter to the shared quote module -------------------------------------------------------------------

async def test_without_the_shared_quote_module_no_quote_verifies():
    assert not evidence.quote_verifier_available()
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"\x04\x00")
    assert raised.value.outcome == "quote_verifier_unavailable"
    assert await outcome(row(), verify=evidence.shared_quote_verifier) == "quote_verifier_unavailable"


def stand_in_quote_module(monkeypatch, result: Any = None, rejected: tuple[str, str] | None = None) -> types.ModuleType:
    """A module with the interface the shared quote module gives its callers."""
    module = types.ModuleType("kubetee_tdx_quote")

    class QuoteRejected(Exception):
        def __init__(self, outcome: str, reason: str) -> None:
            super().__init__(reason)
            self.outcome, self.reason = outcome, reason

    class CollateralCache:
        """Stands for the shared module's cache class; ``COLLATERAL`` is the one its other callers use."""

    async def verify(raw_quote: bytes, now: float | None = None, policy: Any = None, collateral: Any = None) -> Any:
        module.calls.append((raw_quote, policy))
        module.collaterals.append(collateral)
        if rejected:
            raise QuoteRejected(*rejected)
        return result

    module.calls, module.collaterals = [], []
    module.QuoteRejected, module.verify = QuoteRejected, verify
    module.CollateralCache, module.COLLATERAL = CollateralCache, CollateralCache()
    module.parse_policy = lambda raw: {"parsed": json.loads(raw)}
    module.library = lambda: object()
    monkeypatch.setitem(sys.modules, "kubetee_tdx_quote", module)
    return module


async def test_the_adapter_reads_report_data_and_registers_from_the_shared_module(monkeypatch):
    verified = types.SimpleNamespace(report_data=bytearray(range(64)), mrtd="aa" * 48, rtmr0="00" * 48, rtmr1="01" * 48,
                                     rtmr2="02" * 48, rtmr3="03" * 48, tcb_status="UpToDate")
    module = stand_in_quote_module(monkeypatch, verified)
    assert evidence.quote_verifier_available()
    quote = await evidence.shared_quote_verifier(b"raw quote")
    assert quote == evidence.Quote(bytes(range(64)), "aa" * 48, ("00" * 48, "01" * 48, "02" * 48, "03" * 48), "UpToDate")
    assert module.calls == [(b"raw quote", None)]  # no setting: the shared module's own default policy
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allowed_tcb_statuses": ["UpToDate"]}')
    await evidence.shared_quote_verifier(b"raw quote")
    assert module.calls[-1][1] == {"parsed": {"allowed_tcb_statuses": ["UpToDate"]}}


VERIFIED = types.SimpleNamespace(report_data=bytes(64), mrtd="aa" * 48, rtmr0="00" * 48, rtmr1="01" * 48,
                                 rtmr2="02" * 48, rtmr3="03" * 48, tcb_status="UpToDate")


async def test_chutes_quotes_are_verified_with_a_collateral_cache_of_their_own(monkeypatch):
    module = stand_in_quote_module(monkeypatch, VERIFIED)
    await evidence.shared_quote_verifier(b"one")
    await evidence.shared_quote_verifier(b"two")
    first, second = module.collaterals
    # One cache for every Chutes quote, of the shared module's class, and not the one its other callers use.
    assert first is second and type(first) is module.CollateralCache and first is not module.COLLATERAL
    other = stand_in_quote_module(monkeypatch, VERIFIED)  # the shared module, loaded anew: a cache of its class
    await evidence.shared_quote_verifier(b"three")
    assert type(other.collaterals[0]) is other.CollateralCache and other.collaterals[0] is not first


@pytest.mark.parametrize("name", ["verify", "QuoteRejected", "parse_policy", "library", "CollateralCache"])
async def test_a_shared_module_without_a_name_this_check_uses_is_unavailable(monkeypatch, name):
    module = stand_in_quote_module(monkeypatch, VERIFIED)
    assert evidence.quote_verifier_available() and evidence._SHARED_NAMES == (
        "verify", "QuoteRejected", "parse_policy", "library", "CollateralCache")
    delattr(module, name)
    assert not evidence.quote_verifier_available()
    if name == "CollateralCache":
        with pytest.raises(evidence.Rejected) as raised:
            await evidence.shared_quote_verifier(b"raw quote")
        assert raised.value.outcome == "quote_verifier_unavailable"


@pytest.mark.parametrize(("shared", "expected"), [
    ("quote_invalid", "quote_invalid"), ("collateral_unavailable", "collateral_unavailable"),
    ("collateral_expired", "collateral_unavailable"), ("tcb_policy", "tcb_policy"), ("td_debug", "td_debug"),
    ("td_attributes", "td_attributes"), ("something new", "quote_invalid"),
])
async def test_the_adapter_maps_the_shared_modules_refusals(monkeypatch, shared, expected):
    stand_in_quote_module(monkeypatch, rejected=(shared, "reason from the library"))
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"raw quote")
    assert raised.value.outcome == expected


async def test_a_quote_library_that_is_missing_under_the_shared_module_is_unavailable(monkeypatch):
    module = stand_in_quote_module(monkeypatch)

    async def verify(*_: Any, **__: Any) -> Any:
        raise ImportError("dcap_qvl")

    module.verify = verify
    module.library = verify  # raises when called
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"raw quote")
    assert raised.value.outcome == "quote_verifier_unavailable"


# --- admissions -----------------------------------------------------------------------------------------------

class Evidence:
    """The evidence route of one chute: signed rows for its instances, asked with the caller's nonce."""

    def __init__(self) -> None:
        self.instances = [FakeInstance(f"instance-{index}") for index in range(3)]
        self.signer = EvidenceSigner()
        self.nonces: list[str] = []
        self.changes: dict[str, dict[str, Any]] = {}
        self.missing: set[str] = set()
        self.failure: evidence.Rejected | None = None
        self.gate: asyncio.Event | None = None
        self.extra_rows: list[dict[str, Any]] = []

    async def __call__(self, chute_id: str, nonce: str) -> bytes:
        assert chute_id == CHUTE_ID
        self.nonces.append(nonce)
        if self.gate is not None:
            await self.gate.wait()
        if self.failure is not None:
            raise self.failure
        rows = [self.signer.row(instance.instance_id, nonce, instance.e2e_pubkey, **self.changes.get(instance.instance_id, {}))
                for instance in self.instances if instance.instance_id not in self.missing]
        return json.dumps({"evidence": rows + self.extra_rows, "failed_instance_ids": [], "excluded_instance_ids": []}).encode()


@pytest.fixture
def chute():
    source = Evidence()
    clock = Clock(support.time_now())
    admissions = evidence.Admissions(fetch=source, verify_quote=support.shell_quote_verifier, clock=clock,
                                     listed=lambda: LISTED, wait=5.0)
    return source, clock, admissions


async def admit(admissions: evidence.Admissions, instance: FakeInstance, wait: bool = True) -> evidence.Admission:
    return await admissions.check(CHUTE_ID, instance.instance_id, instance.e2e_pubkey, wait=wait)


async def settle(admissions: evidence.Admissions) -> None:
    task = admissions._chutes[CHUTE_ID].task
    if task is not None:
        await task


async def test_an_instance_key_is_admitted_with_a_fresh_nonce_per_evidence_request(chute):
    source, clock, admissions = chute
    first = await admit(admissions, source.instances[0])
    assert first == evidence.Admission(True, "admitted", f"measurement {support.REFERENCE['version']}")
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert len(source.nonces) == 1 and evidence.HEX64.fullmatch(source.nonces[0])  # one answer covers the chute
    clock.advance(evidence.ADMISSION_TTL + 1)
    assert (await admit(admissions, source.instances[0])).ok
    assert len(source.nonces) == 2 and source.nonces[0] != source.nonces[1]


async def test_a_key_that_is_not_the_one_in_the_quote_is_not_admitted(chute):
    source, _, admissions = chute
    impostor = FakeInstance(source.instances[0].instance_id)  # the same instance id, another key
    admission = await admit(admissions, impostor)
    assert (admission.ok, admission.outcome) == (False, "report_data_key_mismatch")
    assert (await admit(admissions, source.instances[0])).ok  # the key the quote binds is admitted
    assert evidence.outcome_counts() == {"report_data_key_mismatch": 1, "admitted": 1}


@pytest.mark.parametrize(("changes", "expected"), [
    ({"report_data": bytes(64)}, "report_data_cert_mismatch"),
    ({"registers": ("00" * 48, *REGISTERS[1:])}, "measurement_not_listed"),
    ({"body_nonce": "cd" * 32}, "nonce_mismatch"),
    ({"tee_type": "sev"}, "tee_type_unsupported"),
])
async def test_one_failing_row_refuses_that_instance_and_no_other(chute, changes, expected):
    source, _, admissions = chute
    source.changes["instance-1"] = changes
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["admitted", expected, "admitted"]


async def test_a_quote_that_fails_verification_admits_nothing():
    source = Evidence()
    admissions = evidence.Admissions(fetch=source, verify_quote=await rejecting("quote_invalid"), listed=lambda: LISTED)
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["quote_invalid"] * 3
    default = evidence.Admissions(fetch=source, listed=lambda: LISTED)  # the shared module is not installed here
    assert (await admit(default, source.instances[0])).outcome == "quote_verifier_unavailable"


async def test_an_admission_lasts_fifteen_minutes_and_is_renewed_ahead(chute):
    source, clock, admissions = chute
    assert (await admit(admissions, source.instances[0])).ok
    clock.advance(evidence.REFRESH_AFTER - 1)
    assert (await admit(admissions, source.instances[0])).ok and len(source.nonces) == 1
    clock.advance(2)  # past the refresh point: the use starts a check in the background and does not wait for it
    assert (await admit(admissions, source.instances[0], wait=False)).ok
    await settle(admissions)
    assert len(source.nonces) == 2
    # The renewed answer counts from its own time.
    clock.advance(evidence.ADMISSION_TTL - 1)
    source.failure = evidence.Rejected("evidence_fetch_failed", "status 500")
    assert (await admit(admissions, source.instances[0], wait=False)).ok
    await settle(admissions)
    clock.advance(2)  # past fifteen minutes with no new answer
    admission = await admit(admissions, source.instances[0])
    assert (admission.ok, admission.outcome) == (False, "evidence_fetch_failed")


async def test_evidence_is_requested_at_most_once_a_minute_per_chute(chute):
    source, clock, admissions = chute
    source.failure = evidence.Rejected("evidence_rate_limited", "the evidence route is rate limited")
    for _ in range(5):
        assert (await admit(admissions, source.instances[0])).outcome == "evidence_rate_limited"
    assert len(source.nonces) == 1
    clock.advance(evidence.MIN_REFRESH_INTERVAL + 1)
    source.failure = None
    assert (await admit(admissions, source.instances[0])).ok and len(source.nonces) == 2
    # An instance the answer does not name asks again, but not within the minute.
    newcomer = FakeInstance("instance-new")
    assert (await admit(admissions, newcomer)).outcome == "evidence_missing" and len(source.nonces) == 2
    source.instances.append(newcomer)
    clock.advance(evidence.MIN_REFRESH_INTERVAL + 1)
    assert (await admit(admissions, newcomer)).ok and len(source.nonces) == 3


async def test_concurrent_uses_share_one_evidence_request(chute):
    source, _, admissions = chute
    source.gate = asyncio.Event()
    waiting = [asyncio.create_task(admit(admissions, instance)) for instance in source.instances for _ in range(4)]
    await asyncio.sleep(0.01)
    # Without waiting, the result is "pending" while the check runs.
    assert (await admit(admissions, source.instances[0], wait=False)).outcome == "evidence_pending"
    source.gate.set()
    assert all(admission.ok for admission in await asyncio.gather(*waiting))
    assert len(source.nonces) == 1


async def test_a_use_does_not_wait_longer_than_the_limit():
    source = Evidence()
    source.gate = asyncio.Event()  # never set: the evidence route does not answer
    admissions = evidence.Admissions(fetch=source, verify_quote=support.shell_quote_verifier, listed=lambda: LISTED, wait=0.05)
    assert (await admit(admissions, source.instances[0])).outcome == "evidence_pending"
    admissions._chutes[CHUTE_ID].task.cancel()
    await asyncio.sleep(0)


async def test_missing_duplicate_and_unreadable_answers(chute):
    source, clock, admissions = chute
    source.missing = {"instance-2"}
    source.extra_rows = [source.signer.row("instance-1", NONCE, source.instances[1].e2e_pubkey)]  # a second row for it
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == [
        "admitted", "evidence_malformed", "evidence_missing"]
    for body in (b"not json", b'{"evidence": {}}', json.dumps({"evidence": [{}] * (evidence.MAX_ROWS + 1)}).encode()):
        async def fetch(_: str, __: str, body: bytes = body) -> bytes:
            return body
        broken = evidence.Admissions(fetch=fetch, verify_quote=support.shell_quote_verifier, listed=lambda: LISTED)
        assert (await admit(broken, source.instances[0])).outcome == "evidence_malformed"

    async def crash(_: str, __: str) -> bytes:
        raise RuntimeError("SECRET-DETAIL")
    crashed = evidence.Admissions(fetch=crash, verify_quote=support.shell_quote_verifier, listed=lambda: LISTED)
    admission = await admit(crashed, source.instances[0])
    assert (admission.outcome, admission.reason) == ("verifier_error", "RuntimeError")


async def test_an_evidence_certificate_that_expires_ends_the_admission():
    source = Evidence()
    clock = Clock(support.time_now())
    source.signer = EvidenceSigner(not_after=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5))
    admissions = evidence.Admissions(fetch=source, verify_quote=support.shell_quote_verifier, clock=clock, listed=lambda: LISTED)
    assert (await admit(admissions, source.instances[0])).ok
    clock.advance(301)
    assert (await admit(admissions, source.instances[0], wait=False)).outcome == "certificate_invalid"


async def test_a_list_that_is_not_the_pinned_one_admits_no_instance(chute, monkeypatch):
    source, _, _ = chute
    monkeypatch.setenv(evidence.MEASUREMENTS_SHA256_ENV, "00" * 32)
    admissions = evidence.Admissions(fetch=source, verify_quote=support.shell_quote_verifier)  # the module's own list
    assert (await admit(admissions, source.instances[0])).outcome == "measurements_unavailable"


async def test_one_log_line_per_instance_and_outcome_with_nothing_but_id_outcome_and_reason(chute, caplog):
    source, _, admissions = chute
    source.changes["instance-1"] = {"registers": ("00" * 48, *REGISTERS[1:])}
    source.changes["instance-2"] = {"gpus": [gpu(arch="HOPPER")]}
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        for _ in range(4):
            for instance in source.instances:
                await admit(admissions, instance)
    lines = [record.getMessage() for record in caplog.records]
    assert sorted(lines) == sorted([
        f"chutes evidence: instance=instance-0 outcome=admitted reason=measurement {support.REFERENCE['version']} gpu=gpu_nonce_bound",
        "chutes evidence: instance=instance-1 outcome=measurement_not_listed reason=MRTD and RTMRs are not in the pinned measurement list gpu=gpu_not_checked",
        f"chutes evidence: instance=instance-2 outcome=admitted reason=measurement {support.REFERENCE['version']} gpu=gpu_arch_mismatch",
    ])
    assert evidence.outcome_counts() == {"admitted": 2, "measurement_not_listed": 1}
    assert evidence.gpu_outcome_counts() == {"gpu_nonce_bound": 1, "gpu_not_checked": 1, "gpu_arch_mismatch": 1}
    text = caplog.text
    assert source.nonces[0] not in text and source.instances[0].e2e_pubkey[:40] not in text and "attested" not in text


def test_the_log_line_and_counters_take_only_known_outcomes_and_plain_text(caplog):
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        evidence.record("instance\nforged outcome=admitted", "made up", "x", gpu="made up")
        evidence.record("i-1", "quote_invalid", "bad\nline \"quoted\" {json}")
    assert evidence.outcome_counts() == {"verifier_error": 1, "quote_invalid": 1}
    assert evidence.gpu_outcome_counts() == {"gpu_malformed": 1, "gpu_not_checked": 1}
    assert [record.getMessage() for record in caplog.records] == [
        "chutes evidence: instance=- outcome=verifier_error reason=unknown outcome gpu=gpu_malformed",
        "chutes evidence: instance=i-1 outcome=quote_invalid reason=bad?line ?quoted? ?json? gpu=gpu_not_checked",
    ]


# --- the evidence request -------------------------------------------------------------------------------------

@pytest.fixture
def network(monkeypatch):
    fake = FakeChutes()
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: fake(request))
    return fake


async def test_the_evidence_request_carries_a_nonce_and_no_key(network):
    body = await evidence.fetch_evidence(CHUTE_ID, NONCE)
    request = network.requests[0]
    assert str(request.url) == f"https://api.chutes.ai/chutes/{CHUTE_ID}/evidence?nonce={NONCE}"
    assert "authorization" not in request.headers and request.headers["accept-encoding"] == "identity"
    rows = json.loads(body)["evidence"]
    assert [row["instance_id"] for row in rows] == ["instance-0", "instance-1", "instance-2"]
    await evidence.aclose()


@pytest.mark.parametrize(("status", "expected"), [(429, "evidence_rate_limited"), (500, "evidence_fetch_failed"),
                                                  (404, "evidence_fetch_failed")])
async def test_an_evidence_request_that_fails_is_an_outcome(network, status, expected):
    network.evidence_status = status
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_evidence(CHUTE_ID, NONCE)
    assert raised.value.outcome == expected


async def test_an_evidence_answer_over_the_size_limit_or_a_bad_request_is_refused(network, monkeypatch):
    monkeypatch.setattr(evidence, "MAX_EVIDENCE_BYTES", 100)
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_evidence(CHUTE_ID, NONCE)
    assert raised.value.outcome == "evidence_fetch_failed"
    for chute_id, nonce in (("not-a-chute", NONCE), (CHUTE_ID, "short"), (CHUTE_ID, NONCE.upper())):
        with pytest.raises(evidence.Rejected) as raised:
            await evidence.fetch_evidence(chute_id, nonce)
        assert raised.value.outcome == "verifier_error"


def test_the_fetch_client_requires_tls_1_3():
    assert evidence.TLS.minimum_version == ssl.TLSVersion.TLSv1_3
    assert evidence.TLS.verify_mode == ssl.CERT_REQUIRED and evidence.TLS.check_hostname
