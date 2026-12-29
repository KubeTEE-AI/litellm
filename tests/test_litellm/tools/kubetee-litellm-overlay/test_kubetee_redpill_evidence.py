# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The evidence check behind RedPill's gateway quote (kubetee_redpill_evidence), with the image's own libraries.

Two sources: the document RedPill served on 2026-12-17 (dstack 0.5.15, which did not yet serve the measurement of
its OS image), and a synthetic gateway in today's format whose keys are made here, so each part can be changed alone.
dstack's own test vectors pin the formulas.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_redpill_evidence as evidence  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_redpill_release as release  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures/redpill_aci"
META = json.loads((FIXTURES / "exchanges.json").read_text())
RECORDED = (FIXTURES / "attestation.json").read_bytes()
APP_ID = "2a" * 20
COMMIT, SOURCE = "c0" * 20, "5e" * 32
CMDLINE = ("console=ttyS0 init=/init panic=1 dstack.rootfs_hash=" + "1" * 64 + " dstack.rootfs_size=4096")
ROOT, APP, KMS, OTHER = (bytes([value]) * 32 for value in (1, 2, 3, 4))
EVENT = evidence.RUNTIME_EVENT_TYPE


# --- a synthetic gateway --------------------------------------------------------------------------------------

def public(secret: bytes) -> bytes:
    _, api, backend, _ = evidence._libraries()
    return api(backend).private_key_to_public_key(api.PrivateKey(secret)).to_compressed_bytes()


def sign(secret: bytes, message: bytes) -> str:
    keccak, api, backend, _ = evidence._libraries()
    digest = keccak.new(digest_bits=256, data=message).digest()
    return api(backend).ecdsa_sign(digest, api.PrivateKey(secret)).to_bytes().hex()


def custody_record(role: str, key: str, purpose: str, algo: str = "ed25519", root: bytes = ROOT,
                   app_id: str = APP_ID) -> dict[str, Any]:
    chain = [sign(APP, f"{purpose}:{public(KMS).hex()}".encode()),
             sign(root, b"dstack-kms-issued:" + bytes.fromhex(app_id) + public(APP))]
    return {"role": role, "public_key": key, "purpose": purpose, "algo": algo, "kms_public_key": public(KMS).hex(),
            "signature_chain": chain}


def cbor(value: Any) -> bytes:
    def head(major: int, size: int) -> bytes:
        return bytes([major << 5 | size]) if size < 24 else bytes([major << 5 | 25]) + size.to_bytes(2, "big")
    if isinstance(value, bool):
        return b"\xf5" if value else b"\xf4"
    if isinstance(value, int):
        return head(0, value)
    if isinstance(value, bytes):
        return head(2, len(value)) + value
    if isinstance(value, str):
        return head(3, len(value.encode())) + value.encode()
    return head(5, len(value)) + b"".join(cbor(key) + cbor(item) for key, item in value.items())


def event(name: str, payload: bytes = b"", canonical: bool = False) -> dict[str, Any]:
    digest = evidence._runtime_digests(name, payload)[canonical]
    return {"imr": 3, "event_type": EVENT, "digest": digest.hex(), "event": name, "event_payload": payload.hex()}


def boot(imr: int, digest: bytes) -> dict[str, Any]:
    return {"imr": imr, "event_type": 6, "digest": digest.hex(), "event": "", "event_payload": ""}


def replay(log: list[dict[str, Any]]) -> dict[str, str]:
    return {f"rtmr{index}": evidence._extend([bytes.fromhex(e["digest"]) for e in log if e["imr"] == index])
            for index in range(4)}


class Gateway:
    """A served attestation and its quote's registers, consistent until a test changes one of them."""

    def __init__(self, canonical: bool = False, config: dict[str, Any] | None = None, two_pass: bool = True) -> None:
        compose = json.dumps({"docker_compose_file": f"- PRIVATE_AI_GATEWAY_REPO_COMMIT={COMMIT}\n"
                                                     f"- PRIVATE_AI_GATEWAY_SOURCE_SHA256={SOURCE}\n"
                                                     "    image: ghcr.io/example/one@sha256:01\n    image: 'two:2'\n"})
        kernel, initrd, mrtd = b"\x22" * 48, b"\x33" * 48, {"single_pass": b"\x44" * 48, "two_pass": b"\x55" * 48}
        measurement = cbor({"version": 4, "image": {"cmdline": CMDLINE, "kernel_authenticode": kernel,
                                                    "kernel_header_normalized": True, "initrd_sha384": initrd},
                            "tdvf": {"ovmf": "pre202505", "mrtd": mrtd, "td_hob": b"\x66"}})
        checksums = (f"{'0' * 64}  ovmf.fd\n{hashlib.sha256(measurement).hexdigest()}  measurement.tdx.cbor\n").encode()
        image, compose_hash = hashlib.sha256(checksums).digest(), hashlib.sha256(compose.encode()).digest()
        provider = {"name": "kms", "id": "30" * 40}
        line = hashlib.sha384((CMDLINE + " initrd=initrd\0").encode("utf-16-le")).digest()
        self.log = [
            boot(0, b"\x0a" * 48), boot(1, kernel), *(boot(1, hashlib.sha384(e).digest()) for e in evidence._BOOT_EVENTS),
            boot(2, line), boot(2, initrd),
            event("system-preparing", canonical=canonical), event("app-id", bytes.fromhex(APP_ID), canonical),
            event("compose-hash", compose_hash, canonical), event("gpu-policy-hash", b"\x07" * 32, canonical),
            event("instance-id", b"\x08" * 20, canonical), event("os-image-hash", image, canonical),
            event("key-provider", json.dumps(provider).encode(), canonical),
            event("app-epoch", (3).to_bytes(4, "big"), canonical), event("system-ready", canonical=canonical),
        ]
        document = {"version": 3, "app_id": APP_ID, "compose_hash": compose_hash.hex(), "key_provider": "kms",
                    "key_provider_id": provider["id"], "instance_id": "08" * 20, **(config or {})}
        text = json.dumps(document, separators=(",", ":"), sort_keys=True).encode()
        self.registers = {"mrtd": mrtd["two_pass" if two_pass else "single_pass"].hex(), **replay(self.log),
                          "mrconfigid": "03" + hashlib.sha256(b"dstack-mr-config-v3:\0" + text).hexdigest() + "00" * 15}
        self.material = {"checksum_file": base64.b64encode(checksums).decode(),
                         "measurement": base64.b64encode(measurement).decode()}
        self.vm_config: dict[str, Any] = {"os_image_hash": image.hex(), "tdx_measurement": self.material}
        self.custody = {"provider": "dstack-kms", "keys": [
            custody_record("receipt", "11" * 32, "aci.receipt.ed25519.v1"),
            custody_record("e2ee-secp256k1", public(KMS).hex(), "aci.e2ee.v1", "secp256k1-aes-256-gcm-hkdf-sha256"),
        ]}
        self.compose = compose
        self.provenance = {"repo_commit": COMMIT, "image_provenance": {"source_sha256": SOURCE}}
        self.receipt_keys = [{"key_id": "receipt", "algo": "ed25519", "public_key": "11" * 32}]

    def attestation(self) -> dict[str, Any]:
        return copy.deepcopy({
            "workload_keyset": {"receipt_signing_keys": self.receipt_keys}, "source_provenance": self.provenance,
            "evidence": {"event_log": json.dumps(self.log), "vm_config": json.dumps(self.vm_config),
                         "app_compose": self.compose, "key_custody": self.custody},
        })

    def check(self) -> evidence.Workload:
        return evidence.check(self.attestation(), self.registers)

    def measured(self, name: str) -> dict[str, Any]:
        return next(e for e in self.log if e["event"] == name)

    def remeasure(self) -> None:
        """The quote of a guest that really logged ``self.log``."""
        self.registers.update(replay(self.log))


def expected_workload(gateway: Gateway) -> evidence.Workload:
    return evidence.Workload(app_id=APP_ID, compose_hash=hashlib.sha256(gateway.compose.encode()).hexdigest(),
                             os_image_hash=gateway.vm_config["os_image_hash"], kms_root=public(ROOT).hex(), commit=COMMIT,
                             kms_ca="30" * 40, images=frozenset({"ghcr.io/example/one@sha256:01", "two:2"}))


@pytest.mark.parametrize("options", [
    {}, {"canonical": True}, {"two_pass": False}, {"config": {"init_script_hashes": []}},
    {"config": {"init_script_hashes": [], "gpu_policy_hash": "07" * 32, "app_epoch": 3}},
], ids=["plain", "canonical-event-digests", "single-pass", "no-init-scripts", "all-optional-members"])
def test_consistent_evidence_names_the_workload(options):
    gateway = Gateway(**options)
    assert gateway.check() == expected_workload(gateway)


# --- contradictions: one part changed, everything else as served --------------------------------------------------

def changed(hexadecimal: str) -> str:
    return ("0" if hexadecimal[0] != "0" else "1") + hexadecimal[1:]


def _event_payload(g: Gateway) -> None:
    g.measured("app-id")["event_payload"] = "2b" * 20


def _event_and_digest(g: Gateway) -> None:
    g.measured("app-id").update(event("app-id", b"\x2b" * 20))


def _event_twice(g: Gateway) -> None:
    g.log.insert(-1, event("compose-hash", b"\x09" * 32))
    g.remeasure()


def _name_with_a_colon(g: Gateway) -> None:
    g.log.insert(-1, event("app:id", b""))
    g.remeasure()


def _boot_digest(g: Gateway) -> None:
    g.log[0]["digest"] = changed(g.log[0]["digest"])


def _compose(g: Gateway) -> None:
    g.compose += " "


def _commit(g: Gateway) -> None:
    g.provenance["repo_commit"] = "c1" * 20


def _source(g: Gateway) -> None:
    g.provenance["image_provenance"] = {"source_sha256": "5f" * 32}


def _image_name(g: Gateway) -> None:
    g.vm_config["os_image_hash"] = "00" * 32


def _checksums(g: Gateway) -> None:
    g.material["checksum_file"] = base64.b64encode(b"other").decode()


def _measurement(g: Gateway) -> None:
    g.material["measurement"] = base64.b64encode(b"\xa0").decode()


def _firmware(g: Gateway) -> None:
    g.registers["mrtd"] = "66" * 48


def _kernel(g: Gateway) -> None:
    g.log[1] = boot(1, b"\x23" * 48)
    g.remeasure()


def _initrd(g: Gateway) -> None:
    index = max(i for i, e in enumerate(g.log) if e["imr"] == 2)
    g.log[index] = boot(2, b"\x34" * 48)
    g.remeasure()


def _config_of_another_compose(g: Gateway) -> None:
    g.registers["mrconfigid"] = "01" + "99" * 32 + "00" * 15


def _receipt_key(g: Gateway) -> None:
    g.receipt_keys[0]["public_key"] = "12" * 32


def _another_root(g: Gateway) -> None:
    g.custody["keys"][0] = custody_record("receipt", "11" * 32, "aci.receipt.ed25519.v1", root=OTHER)


def _keys_of_another_app(g: Gateway) -> None:
    g.custody["keys"][0] = custody_record("receipt", "11" * 32, "aci.receipt.ed25519.v1", app_id="2b" * 20)


def _derived_key(g: Gateway) -> None:
    g.custody["keys"][1]["public_key"] = public(OTHER).hex()


def _no_signature(g: Gateway) -> None:
    g.custody["keys"][0]["signature_chain"][0] = "00" * 65


@pytest.mark.parametrize(("change", "text"), [
    (_event_payload, "an RTMR3 event's digest is not that of its name and payload"),
    (_event_and_digest, "the event log does not replay to RTMR3 of the quote"),
    (_event_twice, "the measured event log states one event twice"),
    (_name_with_a_colon, "an RTMR3 event's digest is not that of its name and payload"),
    (_boot_digest, "the event log does not replay to RTMR0 of the quote"),
    (_compose, "app_compose is not the measured compose file"),
    (_commit, "source_provenance names another commit than the measured compose file"),
    (_source, "source_provenance names another source than the measured compose file"),
    (_image_name, "vm_config names another OS image than the measured one"),
    (_checksums, "the checksum file is not that of the measured OS image"),
    (_measurement, "the TDX measurement is not the one of the OS image"),
    (_firmware, "MRTD is not that of the OS image's firmware"),
    (_kernel, "RTMR1 is not that of the OS image's kernel"),
    (_initrd, "RTMR2 is not that of the OS image's command line and initrd"),
    (_config_of_another_compose, "MRCONFIGID commits to another compose file"),
    (_receipt_key, "a receipt key of the keyset has no custody record"),
    (_another_root, "the custody records lead to different KMS root keys"),
    (_keys_of_another_app, "the custody records lead to different KMS root keys"),
    (_derived_key, "a custody record's key is not the KMS-derived one"),
    (_no_signature, "a custody signature is not a valid one"),
])
def test_a_contradiction_is_named(change, text):
    gateway = Gateway()
    change(gateway)
    with pytest.raises(evidence.Contradiction) as found:
        gateway.check()
    assert str(found.value) == text


# --- incomplete: no statement about the evidence ------------------------------------------------------------------

def _no_ready_event(g: Gateway) -> None:
    g.log.pop()
    g.remeasure()


def _unknown_event_type(g: Gateway) -> None:
    g.measured("app-id")["event_type"] = 5


def _no_app_id(g: Gateway) -> None:
    g.log.remove(g.measured("app-id"))
    g.remeasure()


def _no_image_measurement(g: Gateway) -> None:
    del g.vm_config["tdx_measurement"]


def _unknown_config_member(g: Gateway) -> None:
    g.registers["mrconfigid"] = Gateway(config={"init_script_hashes": ["77" * 32]}).registers["mrconfigid"]


def _unset_config(g: Gateway) -> None:
    g.registers["mrconfigid"] = "00" * 48


def _no_custody(g: Gateway) -> None:
    g.custody.clear()


def _one_record(g: Gateway) -> None:
    """Even a signature of someone else would recover some root key here."""
    g.custody["keys"] = [custody_record("receipt", "11" * 32, "aci.receipt.ed25519.v1", root=OTHER)] * 2


def _too_many_records(g: Gateway) -> None:
    g.custody["keys"] *= evidence.MAX_KEYS


@pytest.mark.parametrize(("change", "text"), [
    (_no_ready_event, "the event log has no system-ready event"),
    (_unknown_event_type, "RTMR3 holds an event of an unknown type"),
    (_no_app_id, "MRCONFIGID is missing or malformed"),
    (_no_image_measurement, "the evidence carries no measurement of its OS image"),
    (_unknown_config_member, "MRCONFIGID commits to a document this gateway cannot rebuild"),
    (_unset_config, "MRCONFIGID has a format this gateway does not check"),
    (_no_custody, "key custody is missing or malformed"),
    (_one_record, "one custody record alone cannot be checked"),
    (_too_many_records, "key custody has no records or too many"),
])
def test_missing_or_unknown_parts_are_no_contradiction(change, text):
    gateway = Gateway()
    change(gateway)
    with pytest.raises(evidence.Incomplete) as found:
        gateway.check()
    assert str(found.value) == text


def test_a_contradiction_wins_over_a_missing_part():
    gateway = Gateway()
    _no_image_measurement(gateway)
    _another_root(gateway)
    with pytest.raises(evidence.Contradiction):
        gateway.check()


@pytest.mark.parametrize("attestation", [{}, {"evidence": None}, {"evidence": []}, {"evidence": {"event_log": "{"}},
                                         {"evidence": {"event_log": [1]}}, {"evidence": {"event_log": [{"imr": 7, "digest": ""}]}}])
def test_any_malformed_document_is_incomplete(attestation):
    with pytest.raises(evidence.Incomplete):
        evidence.check(attestation, Gateway().registers)


def test_a_canonical_event_name_may_hold_a_colon():
    gateway = Gateway(canonical=True)
    gateway.log.insert(-1, event("app:id", b"", canonical=True))
    gateway.remeasure()
    assert gateway.check() == expected_workload(gateway)


def test_events_after_system_ready_cannot_replace_measured_ones():
    """The application can extend RTMR3 itself, but only after system-ready."""
    gateway = Gateway()
    gateway.log.append(event("compose-hash", b"\x09" * 32))
    gateway.remeasure()
    assert gateway.check() == expected_workload(gateway)


def test_a_missing_custody_library_is_incomplete_and_stops_enforce(monkeypatch):
    gateway = Gateway()

    def missing() -> Any:
        raise ImportError("no module", name="eth_keys")
    evidence._recover.cache_clear()
    monkeypatch.setattr(evidence, "_libraries", missing)
    with pytest.raises(evidence.Incomplete, match="the key custody library is not installed"):
        gateway.check()
    with pytest.raises(RuntimeError, match="eth_keys is not installed"):
        evidence.assert_library()


@pytest.mark.parametrize("data", ["", "1f", "42", "4200", "5a", "5affffffff", "a1", "a10102", "a2616101616102", "c0", "fb", "81" * 20 + "00"])
def test_cbor_refuses_what_the_measurement_never_holds(data):
    with pytest.raises((ValueError, LookupError)):
        evidence._cbor(bytes.fromhex(data))


# --- dstack's own vectors (mkosi-os-v0.6.7) -----------------------------------------------------------------------

def test_rtmr2_matches_dstacks_vector():
    """dstack-mr/src/tdx.rs, rtmr2_command_line_event_digest_is_stable and rtmr2_replay_is_stable."""
    line = evidence._sha384((CMDLINE + evidence._INITRD_SUFFIX + "\0").encode("utf-16-le"))
    assert line.hex() == ("bb4154e6e429e184bc63d544ae5720f868e5859b378b13bab69860e1fc65c09f"
                          "1b67277bba010841fbe8bc3619e58d58")
    assert evidence._extend([line, b"\x33" * 48]) == ("2fb6d31492cd2f073fe8fdaa9dbdff4dfdde92bf07f9a16c2b7123ae7be5090007974d33"
                                                      "bfe8807ac56974160f8f2948")


def test_custody_recovery_matches_redpills_vector():
    """private-ai-gateway crates/aci-verify/src/dstack.rs, recovers_legacy_dstack_custody_signature (v = 27)."""
    message = b"dstack-kms-issued:" + b"\x04" * 20 + bytes.fromhex("024d4b6cd1361032ca9bd2aeb9d900aa4d45d9ead80ac9423374c451a7254d0766")
    signature = bytes.fromhex("e5dc84b50389f95eb1f783986bbcaffaa1e8f9b34f7b32c89b41cd3b6818a62b3b"
                              "ab7d52439ad6c1ffdb154687a9bef4998a76df810d7ca4ae035d0363e5db4c1b")
    assert evidence._recover(message, signature).hex() == "031b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f"


# --- RedPill's document of 2026-12-17 -----------------------------------------------------------------------------

def recorded() -> tuple[dict[str, Any], dict[str, str]]:
    attestation = json.loads(RECORDED)["attestation"]
    body = bytes.fromhex(attestation["evidence"]["quote"])[48:]
    return attestation, {"mrtd": body[136:184].hex(), "mrconfigid": body[184:232].hex(),
                         **{f"rtmr{i}": body[328 + 48 * i:376 + 48 * i].hex() for i in range(4)}}


def test_the_recorded_evidence_agrees_except_for_the_image_measurement_it_lacks(monkeypatch):
    attestation, registers = recorded()
    with pytest.raises(evidence.Incomplete, match="carries no measurement of its OS image"):
        evidence.check(attestation, registers)
    monkeypatch.setattr(evidence, "_os_image", lambda _evidence, events, _registers: events["os-image-hash"].hex())
    found = evidence.check(attestation, registers)
    assert found.commit == "be2eb4164b775d6e52e8a9badb02a1a9232442bf"
    assert found.compose_hash == hashlib.sha256(attestation["evidence"]["app_compose"].encode()).hexdigest()
    assert found.os_image_hash == "4597735f1a38ad8ec9f781356b88737fc052062deb7c9aaa4be89bf1b35643ca"


def test_the_recorded_evidence_with_another_quote_is_a_contradiction():
    attestation, registers = recorded()
    registers["rtmr3"] = struct.pack("<48s", b"").hex()
    with pytest.raises(evidence.Contradiction, match="does not replay to RTMR3"):
        evidence.check(attestation, registers)


# --- a document made to be slow -----------------------------------------------------------------------------------

PATTERNS = {f"{module.__name__}.{name}": value for module in (evidence, receipts, release)
            for name, value in {**vars(module), **vars(receipts.EnforcedStream)}.items() if isinstance(value, re.Pattern)}


@pytest.mark.parametrize("name", PATTERNS)
def test_no_pattern_stalls_on_padding(name):
    """``re`` holds the GIL, so a slow match stops the whole gateway worker, also from another thread.

    Under a pattern whose blanks cross lines, these 60,000 characters take seconds; a linear one needs milliseconds.
    """
    pattern = PATTERNS[name]
    size = 60_000
    for unit in ("\n", " ", "\t", "\r", "\r\n", " \n", "image:", "image:\n", "image: ", "data: [DONE]\n", "a", "0"):
        for text in (unit * (size // len(unit)), "image:" + unit * (size // len(unit)),
                     "data: [DONE]" + unit * (size // len(unit)) + "x"):
            subject = text.encode() if isinstance(pattern.pattern, bytes) else text
            started = time.perf_counter()
            pattern.findall(subject)
            pattern.fullmatch(subject)
            assert time.perf_counter() - started < 1, (unit, text[:12])


def padded(size: int) -> Gateway:
    """A gateway that really measured a compose file with ``size`` blank lines in it."""
    gateway = Gateway()
    file = json.loads(gateway.compose)["docker_compose_file"]
    gateway.compose = json.dumps({"docker_compose_file": "\n" * size + file})
    gateway.measured("compose-hash").update(event("compose-hash", hashlib.sha256(gateway.compose.encode()).digest()))
    gateway.remeasure()
    return gateway


def test_a_padded_compose_file_is_read_at_once_or_not_at_all():
    started = time.perf_counter()
    with pytest.raises(evidence.Incomplete, match="MRCONFIGID"):  # read; the padded file is not the committed one
        padded(60_000).check()
    with pytest.raises(evidence.Incomplete, match="app_compose is larger than this gateway reads"):
        padded(evidence.MAX_COMPOSE_CHARS).check()
    assert time.perf_counter() - started < 2


def test_an_image_name_is_read_from_its_own_line_only():
    names = evidence._IMAGE.findall("image: one\n\timage:\t'two'\n  image:\n  three\n# image: four\nimage: \"five\" # x\r\n")
    assert names == ["one", "two", "five"]


# --- in the attestation refresh -----------------------------------------------------------------------------------

async def test_check_evidence_gives_the_three_outcomes(monkeypatch):
    gateway = Gateway()
    found = await receipts.check_evidence(gateway.attestation(), gateway.registers)
    assert found.outcome == receipts.EVIDENCE_CONSISTENT == "evidence_consistent"
    assert f"commit {COMMIT}" in found.reason and found.workload.commit == COMMIT
    _another_root(gateway)
    assert (await receipts.check_evidence(gateway.attestation(), gateway.registers)).outcome == "evidence_contradictory"
    gateway.custody.clear()
    assert (await receipts.check_evidence(gateway.attestation(), gateway.registers)).outcome == "evidence_unchecked"
    assert await receipts.check_evidence(None, None) is receipts.EVIDENCE_NOT_YET_CHECKED

    def broken(*_: Any) -> Any:
        raise RuntimeError("secret text")
    monkeypatch.setattr(evidence, "check", broken)
    found = await receipts.check_evidence(gateway.attestation(), gateway.registers)
    assert (found.outcome, found.reason) == ("evidence_unchecked", "evidence check failed (RuntimeError)")


def test_no_outcome_reads_as_verified_alone():
    assert receipts.PASSED == "receipt_and_quote_verified_workload_matches_signed_release"
    assert set(receipts._REQUEST_OUTCOMES.values()) <= set(receipts.OUTCOMES)
    assert [name for name, outcome in receipts._REQUEST_OUTCOMES.items() if outcome in receipts.PASSES] == list(receipts.RELEASE_PASSES)
    for name in receipts.OUTCOMES:
        assert name != "verified" and not name.endswith("_verified") or name == "upstream_not_verified"
