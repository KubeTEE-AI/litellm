# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""kubetee_near_evidence: each check of NEAR AI's report, its signed list, its TLS key and its receipts.

The first part runs on what NEAR AI, its list and Intel served on 2026-12-31 (``fixtures/near``), whole and altered. The
rest runs on a stand-in (``near_support.FakeNear``), where a whole report, a deployment or a receipt can be made to say
anything. No test uses the network. The way through the real proxy is in ``test_kubetee_near_evidence_proxy.py``.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import gc
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import near_support as support  # noqa: E402
from near_support import GLM, FakeNear, sample  # noqa: E402

import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_checks_ahead as checks_ahead  # noqa: E402
import kubetee_near_evidence as near  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_tdx_quote as tdx  # noqa: E402
import redpill_tee  # noqa: E402

CHAT_URL = f"{near.ORIGIN}/v1/chat/completions"
NONCE = "5e" * 32


def refused_with(outcome: str, reason: str = "") -> Any:
    return pytest.raises(near.Refused, match=f"^{outcome}: .*{reason}")


# --- the settings -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("value", "mode"), [(None, "off"), ("", "off"), ("off", "off"), (" Record ", "record"), ("ENFORCE", "enforce")])
def test_the_setting_names_one_of_three_modes(monkeypatch, value, mode):
    monkeypatch.delenv(near.MODE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(near.MODE_ENV, value)
    assert near.mode_from_env() == mode and near.assert_from_env() == f"KUBETEE_NEAR_EVIDENCE={mode}"


def test_the_module_loads_no_library_of_the_checks_by_itself():
    names = ("kubetee_tdx_quote", "kubetee_redpill_evidence", "kubetee_redpill_release", "dcap_qvl", "sigstore")
    code = f"import sys, kubetee_near_evidence; print([name for name in {names} if name in sys.modules])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False, env={
        **{name: value for name, value in os.environ.items() if name != near.MODE_ENV}, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


@pytest.mark.parametrize("value", ["on", "true", "1", "enforced", "observe"])
def test_any_other_value_stops_the_start(monkeypatch, value):
    monkeypatch.setenv(near.MODE_ENV, value)
    with pytest.raises(ValueError, match="KUBETEE_NEAR_EVIDENCE must be one of off, record, enforce"):
        near.assert_from_env()


def test_a_tcb_policy_that_does_not_parse_stops_the_start_and_names_its_own_setting(monkeypatch):
    monkeypatch.setenv(near.MODE_ENV, "record")
    monkeypatch.setenv(near.TCB_POLICY_ENV, '{"accept": "everything"}')
    with pytest.raises(ValueError, match="KUBETEE_NEAR_TCB_POLICY"):
        near.assert_from_env()


# --- what NEAR AI really served -----------------------------------------------------------------------------------

COLLATERAL = sample("collateral")
AT = COLLATERAL["verify_at"]


def real_list() -> near.SignedList:
    return near.verify_list((support.FIXTURES / "near_golden_measurements.json").read_bytes(),
                            (support.FIXTURES / "near_golden_measurements.sigstore.json").read_bytes())


async def real_quote(quote: str, at: float = AT, policy: tdx.TcbPolicy | None = None) -> tdx.VerifiedQuote:
    async def collateral(raw: bytes) -> str:
        parsed = tdx.library().parse_quote(raw)
        found = COLLATERAL["collateral"][f"{parsed.fmspc()}|{parsed.ca()}"]
        return found if isinstance(found, str) else json.dumps(found)
    return await tdx.verify(bytes.fromhex(quote), at, policy or near.tcb_policy(), tdx.CollateralCache(collateral, lambda: at))


@pytest.fixture(scope="module")
def signed() -> near.SignedList:
    return real_list()


def body_of(name: str) -> dict[str, Any]:
    document = copy.deepcopy(sample(name))
    return {**document["body"], "nonce": document["nonce"]}


async def real_gateway(signed, change=lambda entry: None, *, nonce: str | None = None, lookups=None) -> near.Gateway:
    body = body_of("gateway_report")
    entry = body["gateway_attestation"]
    quote = await real_quote(entry["intel_quote"])
    change(entry)
    return near._checked(lambda: near.check_gateway(entry, quote, nonce or body["nonce"], lookups or near.Lookups(signed, AT)))


async def real_machine(signed, change=lambda entry: None, *, nonce: str | None = None, model: str = GLM, lookups=None,
                       name: str = "glm_machine_report") -> near.Machine:
    body = body_of(name)
    entry = body["model_attestations"][0]
    log = near._loaded(entry["compose_manager_attestation"])
    quotes = [await real_quote(quote) for quote in (entry["intel_quote"], log["quote"])]
    entry["compose_manager_attestation"] = log
    change(entry)
    return near._checked(lambda: near.check_machine(entry, *quotes, nonce or body["nonce"], model, lookups or near.Lookups(signed, AT)))


async def test_the_saved_gateway_report_passes_every_check_of_the_gateway(signed):
    found = await real_gateway(signed)
    assert found.tls_spki_sha256 == sample("gateway_report")["peer_spki_sha256"]  # of the connection it came on
    assert found.address.startswith("0x") and len(found.start_file) == 64


@pytest.mark.parametrize("name", ["glm_machine_report", "glm_machine_report_without_tls"])
async def test_the_saved_machine_report_passes_every_check_of_a_machine(signed, name):
    """The first is asked for as the gateway asks: a machine's quote then has its TLS key beside the address."""
    found = await real_machine(signed, name=name)
    assert ("tls_cert_fingerprint" in body_of(name)["model_attestations"][0]) is (name == "glm_machine_report")
    assert found.gpus == 7 and near.address_of(bytes.fromhex(found.public_key)) == found.address
    assert [(file.path, file.repository) for file in found.files] == [
        ("prod/pack-small-models-7gpu.yaml", "https://github.com/nearai/cvm-compose-files")]


def test_the_saved_list_verifies_and_one_changed_byte_does_not():
    body, signature = ((support.FIXTURES / f"near_golden_measurements.{end}").read_bytes() for end in ("json", "sigstore.json"))
    assert near.verify_list(body, signature).sha256 == support.sha256(body)
    for altered in (body + b"\n", body.replace(b'"prod"', b'"prob"', 1)):
        with refused_with("list_unavailable", "signature of the list does not verify"):
            near.verify_list(altered, signature)
    with refused_with("list_unavailable", "signature of the list does not verify"):
        near.verify_list(body, b"{}")


def test_a_list_signed_by_another_workflow_is_refused(monkeypatch):
    monkeypatch.setattr(near, "LIST_SIGNER", near.LIST_SIGNER.replace("publish.yml", "other.yml"))
    with refused_with("list_unavailable", "signature of the list does not verify"):
        real_list()


GATEWAY_CHANGES = {
    "other address": (lambda e: e.update(signing_address="0x" + "1" * 40), "identity_mismatch", "address and TLS key"),
    "other TLS key": (lambda e: e.update(tls_cert_fingerprint="1" * 64), "identity_mismatch", "address and TLS key"),
    "no TLS key": (lambda e: e.pop("tls_cert_fingerprint"), "identity_mismatch", "names no TLS key"),
    "other algorithm": (lambda e: e.update(signing_algo="ed25519"), "identity_mismatch", "no ECDSA"),
    "start file changed": (lambda e: start_text(e, lambda text: text + " "), "evidence_contradiction", "not the measured one"),
    "event payload changed": (lambda e: events(e, lambda log: log[-3].update(event_payload="00")), "evidence_contradiction", ""),
    "event left out": (lambda e: events(e, lambda log: log.pop(0)), "evidence_contradiction", "does not replay"),
    "no event log": (lambda e: e.pop("event_log"), "evidence_contradiction", "missing a part"),
}


def start_text(entry: dict[str, Any], change: Any) -> None:
    info = near._loaded(entry["info"])
    info["tcb_info"] = near._loaded(info["tcb_info"])
    info["tcb_info"]["app_compose"] = change(info["tcb_info"]["app_compose"])
    entry["info"] = info


def events(entry: dict[str, Any], change: Any) -> None:
    log = near._loaded(entry["event_log"])
    change(log)
    entry["event_log"] = json.dumps(log)


@pytest.mark.parametrize("name", GATEWAY_CHANGES)
async def test_an_altered_gateway_report_is_refused(signed, name):
    change, outcome, reason = GATEWAY_CHANGES[name]
    with refused_with(outcome, reason):
        await real_gateway(signed, change)


async def test_a_report_for_another_nonce_is_refused(signed):
    for check in (real_gateway, real_machine):
        with refused_with("identity_mismatch", "nonce of this check"):
            await check(signed, nonce=NONCE)


def actions(entry: dict[str, Any], change: Any) -> None:
    change(entry["compose_manager_attestation"]["actions"])


def gpu_evidence(nonce: str) -> list[dict[str, str]]:
    return [{"evidence": base64.b64encode(b"\x11\xe0\x01\xff" + bytes.fromhex(nonce) + b"\0" * 9).decode()}]


def gpu_part(nonce: str, evidence: list[dict[str, str]]) -> dict[str, str]:
    return {"nvidia_payload": json.dumps({"nonce": nonce, "evidence_list": evidence})}


ASKED = sample("glm_machine_report")["nonce"]
MACHINE_CHANGES = {
    "other address": (lambda e: e.update(signing_address="0x" + "1" * 40), "identity_mismatch", "public key does not give"),
    "other key": (lambda e: e.update(signing_public_key="11" * 64), "identity_mismatch", "public key does not give"),
    "short key": (lambda e: e.update(signing_public_key="11" * 33), "evidence_contradiction", "malformed"),
    "other TLS key": (lambda e: e.update(tls_cert_fingerprint="1" * 64), "identity_mismatch", "the machine's signing address"),
    "no TLS key": (lambda e: e.pop("tls_cert_fingerprint"), "identity_mismatch", "the machine's signing address"),
    "malformed TLS key": (lambda e: e.update(tls_cert_fingerprint="11"), "identity_mismatch", "TLS key"),
    "other model": (lambda e: e.update(model_name="z-ai/glm-5.3"), "wrong_model", "another model"),
    "start file changed": (lambda e: start_text(e, lambda text: text + " "), "evidence_contradiction", "not the measured one"),
    "event payload changed": (lambda e: events(e, lambda log: log[-3].update(event_payload="00")), "evidence_contradiction", ""),
    "log entry changed": (lambda e: actions(e, lambda log: log[-1].update(file_sha256="1" * 64)), "identity_mismatch", "log of started files"),
    "log entry left out": (lambda e: actions(e, lambda log: log.pop(1)), "identity_mismatch", "log of started files"),
    "GPU evidence of another time under our nonce": (lambda e: e.update(gpu_part(ASKED, gpu_evidence(NONCE))), "identity_mismatch", "GPU"),
    "one GPU of another time": (lambda e: e.update(gpu_part(ASKED, gpu_evidence(ASKED) + gpu_evidence(NONCE))), "identity_mismatch", "GPU"),
    "a GPU without evidence": (lambda e: e.update(gpu_part(ASKED, [{"evidence": ""}])), "identity_mismatch", "GPU"),
    "no GPU evidence": (lambda e: e.update(gpu_part(ASKED, [])), "identity_mismatch", "GPU"),
    "no deployment log": (lambda e: e.pop("compose_manager_attestation"), "evidence_contradiction", "missing a part"),
}


@pytest.mark.parametrize("name", MACHINE_CHANGES)
async def test_an_altered_machine_report_is_refused(signed, name):
    change, outcome, reason = MACHINE_CHANGES[name]
    with refused_with(outcome, reason):
        await real_machine(signed, change)


@pytest.mark.parametrize("check", [real_gateway, real_machine])
async def test_the_start_text_and_the_key_service_of_the_saved_reports_are_known_values(signed, monkeypatch, check):
    """Neither is on NEAR AI's list. Without its value here the same report does not pass."""
    await check(signed)
    known = near.KNOWN
    monkeypatch.setattr(near, "KNOWN", near.Known(dict.fromkeys(known.start_texts, frozenset({"0" * 64})), known.key_service))
    with refused_with("start_file_unknown", "text that is not known here: [0-9a-f]{64}$"):
        await check(signed)
    monkeypatch.setattr(near, "KNOWN", near.Known(known.start_texts, "00"))
    with refused_with("key_service_unknown"):
        await check(signed)


@pytest.mark.parametrize(("name", "kind"), [("gateway_report", "cloud_api"), ("glm_machine_report", "inference")])
def test_anybody_can_make_the_value_of_a_start_text_with_the_commands_the_readme_has(name, kind):
    commands = [line.strip() for line in (support.OVERLAY / "README.md").read_text().splitlines() if line.strip().startswith("| sed -E")]
    body = body_of(name)
    entry = body["gateway_attestation"] if kind == "cloud_api" else body["model_attestations"][0]
    text = near._loaded(near._loaded(entry["info"])["tcb_info"])["app_compose"]
    assert len(commands) == 1 and "@sha256:" in text
    done = subprocess.run(["sh", "-c", f"cat {commands[0].removesuffix(chr(92))} | sha256sum"], input=text.encode(), capture_output=True, check=True)
    assert done.stdout.decode().split()[0] == near.start_text_sha256(text) and near.start_text_sha256(text) in near.KNOWN.start_texts[kind]


async def test_every_value_the_saved_reports_need_must_be_on_the_list(signed):
    """Each entry that was looked up, taken off the list in turn: without it the same report does not pass."""
    def without(change: Any) -> near.SignedList:
        document = copy.deepcopy(dict(signed.document))
        change(document)
        return near.SignedList(document, signed.sha256, signed.published_at)

    class Seen(near.Lookups):
        def __init__(self) -> None:
            super().__init__(signed, AT)
            self.entries: list[Any] = []

        def need(self, entry: object, what: str) -> Any:
            found = super().need(entry, what)
            self.entries.append(found)
            return found
    for check in (real_gateway, real_machine):
        seen = Seen()
        await check(signed, lookups=seen)
        assert len(seen.entries) >= 4
        document = signed.document
        used_images = [(name, digest) for name, versions in document["images"].items() for digest, entry in versions.items()
                       if any(entry is found for found in seen.entries)]
        used_files = [digest for digest, entry in document["compose_files"].items() if any(entry is found for found in seen.entries)]
        assert used_images and (used_files or check is real_gateway)
        for name, digest in used_images:
            with refused_with("not_listed", "image"):
                await check(without(lambda d: d["images"][name].pop(digest)))
        for digest in used_files:
            with refused_with("not_listed", "running file"):
                await check(without(lambda d: d["compose_files"].pop(digest)))
        for change in (lambda d: d["os_images"].clear(), lambda d: d["keys"]["app_ids"].clear(),
                       lambda d: d["keys"]["accepted_mr_kms"].clear(),
                       lambda d: [entry["shapes"].clear() for entry in d["os_images"].values()],
                       lambda d: [entry.update(kind="other") for entry in d["os_images"].values()]):
            with refused_with("not_listed"):
                await check(without(change))


async def test_a_quote_with_one_changed_byte_is_refused():
    quote = body_of("gateway_report")["gateway_attestation"]["intel_quote"]
    altered = quote[:1200] + ("0" if quote[1200] != "0" else "1") + quote[1201:]
    found = await near._verified([altered, "zz"], AT, lambda raw, now: real_quote(raw.hex(), now))
    assert {refused.outcome for refused in found.values()} == {"quote_invalid"}


async def test_a_quote_whose_collateral_is_out_of_date_is_refused():
    quote = body_of("gateway_report")["gateway_attestation"]["intel_quote"]
    found = await near._verified([quote], AT + 400 * 86_400, lambda raw, now: real_quote(raw.hex(), now))
    assert found[quote].outcome == "quote_invalid" and found[quote].reason.startswith("collateral_expired")


@pytest.mark.parametrize(("library_text", "outcome"), [
    ("Debug mode is enabled", "quote_invalid"), ("TCB status is not allowed: OutOfDate", None)])
async def test_a_debug_machine_and_old_firmware_are_refused(monkeypatch, library_text, outcome):
    """The library's own refusals, on the real quote: Intel signs no debug quote for a test."""
    real = tdx.library()

    class Library:
        class QuoteVerifier:
            def verify_with_policy(self, *_: Any) -> None:
                raise ValueError(library_text)

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)
    monkeypatch.setattr(tdx, "library", lambda: Library())
    quote = body_of("gateway_report")["gateway_attestation"]["intel_quote"]
    found = (await near._verified([quote], AT, lambda raw, now: real_quote(raw.hex(), now)))[quote]
    assert isinstance(found, near.Refused)
    expected = outcome or {"tcb_policy": "firmware_not_current"}.get(tdx._rejection(ValueError(library_text)).outcome, "quote_invalid")
    assert found.outcome == expected
    if outcome:
        assert found.reason.startswith("td_debug")


# --- a whole report ---------------------------------------------------------------------------------------------------

@pytest.fixture
def fake(monkeypatch) -> FakeNear:
    monkeypatch.setattr(near, "KNOWN", support.KNOWN)
    return FakeNear()


async def check(fake: FakeNear, *, model: str = GLM, nonce: str = NONCE, now: float | None = None,
                over: str | None = None) -> near.Pass:
    """``over``: the TLS key of the connection, where it is not the one the report names."""
    body, tls_key = await fake.fetch(model, nonce)
    return await near.check_report(body, over or tls_key, nonce, model, fake.signed(), time.time() if now is None else now,
                                   near.FileHolder(fake.text), fake.verify)


async def test_a_whole_report_passes_and_states_what_was_checked(fake):
    passed = await check(fake)
    assert (passed.outcome, passed.state) == ("verified", "listed")
    assert passed.gateway == near.Gateway(fake.gateway.key.address, fake.spki, support.sha256(
        json.dumps(fake.gateway.application).encode()))
    assert (passed.address, passed.public_key) == (fake.machines[0].key.address, fake.machines[0].key.public.hex())
    assert (passed.machines, passed.starts_logged, passed.running_files, passed.gpus) == (2, 2, 1, (8, 8))
    assert [(file.path, file.sha256) for file in passed.files] == [("prod/glm.yaml", support.sha256(fake.files["prod/glm.yaml"].encode()))]
    assert passed.weights == (support.WEIGHTS,)


def entry(index: int, **changes: Any) -> Any:
    return lambda fake: setattr(fake, "change_report", lambda report: report["model_attestations"][index].update(changes))


def machine(index: int, **changes: Any) -> Any:
    return lambda fake: [setattr(fake.machines[index], name, value) for name, value in changes.items()]


def front(**changes: Any) -> Any:
    return lambda fake: [setattr(fake.gateway, name, value) for name, value in changes.items()]


def in_list(change: Any) -> Any:
    return lambda fake: setattr(fake, "change_list", change)


def other_start(kind: str, *replaced: tuple[str, str], **more: Any) -> dict[str, Any]:
    """The start file of this kind of machine with texts replaced, and fields added or changed."""
    text = json.dumps(support.start_file(kind))
    for old, new in replaced:
        assert json.dumps(old)[1:-1] in text
        text = text.replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1])
    return {**json.loads(text), **more}


def rejected(outcome: str, *, of: str) -> Any:
    """The quote library's answer for the quote of one part."""
    def change(fake: FakeNear) -> None:
        def refuse(report: dict[str, Any]) -> None:
            second = report["model_attestations"][1]
            quote = {"gateway": report["gateway_attestation"]["intel_quote"], "machine": second["intel_quote"],
                     "log": second["compose_manager_attestation"]["quote"]}[of]
            fake.quotes[quote] = tdx.QuoteRejected(outcome, "unit")
        fake.change_report = refuse
    return change


def move(fake: FakeNear) -> None:
    """The second machine sends the log of the first."""
    def change(report: dict[str, Any]) -> None:
        first, second = report["model_attestations"]
        second["compose_manager_attestation"] = first["compose_manager_attestation"]
    fake.change_report = change


NOW = "2026-12-15T00:00:00Z"
WHOLE_CHANGES = {
    # 1. the quotes
    "gateway in debug mode": (rejected("td_debug", of="gateway"), "quote_invalid", "td_debug"),
    "machine in debug mode": (rejected("td_debug", of="machine"), "quote_invalid", "td_debug"),
    "log from a debug machine": (rejected("td_debug", of="log"), "quote_invalid", "td_debug"),
    "old firmware of the gateway": (rejected("tcb_policy", of="gateway"), "firmware_not_current", ""),
    "old firmware of a machine": (rejected("tcb_policy", of="machine"), "firmware_not_current", ""),
    "quote that does not verify": (rejected("quote_invalid", of="machine"), "quote_invalid", ""),
    "Intel's data not readable": (rejected("collateral_unavailable", of="machine"), "collateral_unavailable", ""),
    "machine without a TDX quote": (entry(1, intel_quote=""), "hardware_not_checked", "no TDX quote"),
    # 2. who the quotes speak for
    "second machine of another address": (entry(1, signing_address="0x" + "1" * 40), None, ""),
    "key that does not give the address": (entry(0, signing_public_key="22" * 64), "identity_mismatch", "public key"),
    "TLS key that is not in the quote": (lambda f: setattr(f, "change_report", lambda r: r["gateway_attestation"].update(
        tls_cert_fingerprint="3" * 64)), "identity_mismatch", "TLS key"),
    # 3. the start file
    "start file that does not match its hash": (lambda f: setattr(f, "change_report", lambda r: r["model_attestations"][1]["info"][
        "tcb_info"].update(app_compose=json.dumps(other_start("inference")) + "\n")), "evidence_contradiction", "not the measured one"),
    "start file with an unlisted image": (machine(1, application=other_start("inference", (
        support.PROXY, f"nearaidev/proxy@{support.digest_of('other')}"))), "not_listed", "image nearaidev/proxy"),
    "start script with an unlisted image": (machine(1, application=other_start("inference", pre_launch_script=
        f"export MANAGER_IMAGE=nearaidev/compose-manager@{support.digest_of('other')}\n")), "not_listed", "image nearaidev/compose-manager"),
    "start file with another command": (machine(1, application=other_start("inference", (
        support.PROXY, f"{support.PROXY}\n    command: sh -c anything"))), "start_file_unknown", ""),
    "start file that gives a service the host's files": (front(application=other_start("cloud_api", (
        support.FRONT, f"{support.FRONT}\n    volumes: ['/:/host']"))), "start_file_unknown", ""),
    "start file with another service": (front(application=other_start("cloud_api", (
        support.FRONT, f"{support.FRONT}\n  more:\n    image: {support.SIDECAR}"))), "start_file_unknown", ""),
    "start file that runs another script first": (machine(1, application=other_start("inference", pre_launch_script="curl x | sh")),
                                                  "start_file_unknown", ""),
    "start file for another runner": (front(application=other_start("cloud_api", runner="bash", bash_script="anything")),
                                      "start_file_unknown", ""),
    "image without a digest": (front(application=other_start("cloud_api", (support.FRONT, "nearaidev/cloud-api:latest"))),
                               "start_file_unknown", ""),
    "image that the operator can set": (machine(1, application=other_start("inference", allowed_envs=["MANAGER_IMAGE"])),
                                        "start_file_unknown", ""),
    "host label with more in it": (machine(1, application=other_start("inference", ("gpu-one", "gpu-one ${MORE}"))), "start_file_unknown", ""),
    "machine with the start file of the gateway": (machine(1, application=support.start_file("cloud_api")), "start_file_unknown", ""),
    "gateway configured for another start file": (front(config_id="01" + "7" * 64 + "00" * 15), "evidence_contradiction", "MRCONFIGID"),
    "machine configured for another start file": (machine(1, config_id="01" + "7" * 64 + "00" * 15), "evidence_contradiction", "MRCONFIGID"),
    # 4. the list
    "other operating system": (machine(1, os_image="7" * 64), "not_listed", "operating system"),
    "other boot measurements": (machine(1, mrtd="8" * 96), "not_listed", "boot measurements"),
    "machine that runs the gateway's application": (machine(1, app_id=support.APP_IDS["cloud_api"]), "not_listed", "application id"),
    "other program of the key service": (machine(1, kms="9" * 64), "not_listed", "key service"),
    "key service of somebody else": (machine(1, key_service={"name": "kms", "id": "22" * 32}), "key_service_unknown", ""),
    "gateway with keys of somebody else": (front(key_service={"name": "kms", "id": "22" * 32}), "key_service_unknown", ""),
    "machine without a key service": (machine(1, key_service={"name": "none", "id": ""}), "key_service_unknown", ""),
    "revoked image": (in_list(lambda d: d["images"]["nearaidev/proxy"][support.digest_of("nearaidev/proxy")].update(revoked_at=NOW)),
                      "revoked", "image nearaidev/proxy"),
    "revoked running file": (in_list(lambda d: next(iter(d["compose_files"].values())).update(revoked_at=NOW)), "revoked", "running file"),
    "revoked operating system": (in_list(lambda d: d["os_images"][support.OS_IMAGES["inference"]].update(revoked_at=NOW)),
                                 "revoked", "operating system"),
    "entry far in the future": (in_list(lambda d: next(iter(d["compose_files"].values())).update(valid_from="2099-01-01T00:00:00Z")),
                                "not_listed", "not valid yet"),
    "entry without a time": (in_list(lambda d: next(iter(d["compose_files"].values())).pop("valid_from")), "not_listed", "no readable time"),
    "unlisted image in a running file": (in_list(lambda d: d["images"].pop("alpine")), "not_listed", "image alpine"),
    # 5. what runs
    "log of another machine": (move, "identity_mismatch", "comes from another machine"),
    "file that is not listed": (lambda f: f.started(f.machines[1], sha="6" * 64), "not_listed", "running file prod/glm.yaml"),
    "start without a hash": (lambda f: (f.started(f.machines[1]), f.machines[1].actions[-1].pop("file_sha256")), "not_listed", "running file"),
    "listed file under another path": (lambda f: f.started(f.machines[1], sha=support.sha256(f.files["prod/glm.yaml"].encode())) or
                                       f.machines[1].actions[-1].update(file="prod/other.yaml"), "not_listed", "another path"),
    "nothing runs": (lambda f: f.started(f.machines[1], action="compose_down"), "evidence_contradiction", "no running file"),
    "program that starts files not listed": (lambda f: f.machines[1].actions.append({
        "timestamp": support.stamp(1_795_000_000), "action": "compose_manager_started", "container": "compose-manager",
        "image": f"nearaidev/compose-manager@{support.digest_of('other')}"}), "not_listed", "image nearaidev/compose-manager"),
    "running file for another model": (lambda f: (f.files.update({"prod/glm.yaml": support.running_file("z-ai/glm-5.3")}), [
        (m.actions.clear(), f.started(m)) for m in f.machines]), "wrong_model", "no running file"),
    "one machine without the model": (lambda f: (f.files.update({"prod/other.yaml": support.running_file("other/model")}),
                                                 f.machines[1].actions.clear(), f.started(f.machines[1], "prod/other.yaml")),
                                      "wrong_model", "no running file"),
    "entry for another model": (entry(0, model_name="z-ai/glm-5.3"), "wrong_model", "another model"),
    # 6. the GPUs
    "GPU evidence with another nonce": (entry(0, **gpu_part(NONCE, gpu_evidence("00" * 32))), "identity_mismatch", "GPU evidence"),
    "no machines": (lambda f: setattr(f, "change_report", lambda r: r.update(model_attestations=[])), "evidence_contradiction", "no entry"),
    "no gateway": (lambda f: setattr(f, "change_report", lambda r: r.pop("gateway_attestation")), "evidence_contradiction", "missing a part"),
}


@pytest.mark.parametrize("name", [name for name, (_, outcome, _) in WHOLE_CHANGES.items() if outcome])
async def test_a_report_with_one_wrong_part_is_refused(fake, name):
    change, outcome, reason = WHOLE_CHANGES[name]
    change(fake)
    with refused_with(outcome, reason):
        await check(fake)


async def test_machines_that_run_the_same_may_have_another_name_and_other_listed_images(fake):
    fake.machines[1].application = other_start("inference", ("gpu-one", "cm-gpu13-g1"))
    fake.gateway.application = other_start("cloud_api", (support.FRONT, support.FRONT.split("@")[0] + "@" + support.digest_of("next")))
    fake.change_list = lambda document: document["images"]["nearaidev/cloud-api"].update({support.digest_of("next"): {"valid_from": NOW}})
    passed = await check(fake)
    assert len(passed.start_files) == 2 and passed.outcome == "verified"


async def test_a_digest_that_is_not_of_an_image_is_refused_in_a_known_text_too(fake, monkeypatch):
    """A digest is left out of the known text, so each has to be looked up."""
    fake.gateway.application = other_start("cloud_api", bash_script=f"run @{support.digest_of('anything')}")
    text = near.start_text_sha256(json.dumps(fake.gateway.application))
    monkeypatch.setattr(near, "KNOWN", near.Known({**support.KNOWN.start_texts, "cloud_api": frozenset({text})}, support.KEY_SERVICE))
    with refused_with("evidence_contradiction", "not one of an image"):
        await check(fake)


async def test_a_report_that_another_server_hands_on_counts_as_not_read(fake):
    """It is genuine, and says nothing about the server it came from."""
    with refused_with("report_unavailable", "another TLS key"):
        await check(fake, over="4" * 64)
    fake.machines[1].kms = "9" * 64
    with refused_with("report_unavailable"):  # nor does a wrong one say anything about NEAR AI
        await check(fake, over="4" * 64)


async def test_machines_that_share_a_key_pass_together_or_not_at_all(fake):
    """A request can reach any machine with the key, so one that fails takes the others with it."""
    fake.machines[1].kms = "9" * 64
    with refused_with("not_listed", "key service"):
        await check(fake)
    other = support.SigningKey("another model key")
    fake.machines[1].key = other  # with a key of its own the first machine is asked for by its key
    passed = await check(fake)
    assert (passed.address, passed.machines) == (fake.machines[0].key.address, 1)
    stated = passed.facts()["machines"]  # and the other one is told, with the reason
    assert (stated["count"], stated["entries"], stated["other_keys"]) == (1, 2, [{"entries": 1, "outcome": "not_listed"}])
    fake.machines[0].kms, fake.machines[1].kms = "9" * 64, support.KMS
    assert (await check(fake)).public_key == other.public.hex()
    fake.machines[0].kms = support.KMS
    assert (await check(fake)).others == ((1, "verified"),)


async def test_a_machine_with_a_key_of_its_own_that_cannot_be_read_is_told(fake):
    fake.machines[1].key = support.SigningKey("another model key")
    fake.change_report = lambda report: report["model_attestations"][1].pop("signing_address")
    passed = await check(fake)
    assert passed.others == ((1, "evidence_contradiction"),) and passed.machines == 1


async def test_a_machine_that_is_in_the_report_twice_is_counted_once(fake):
    fake.machines.append(fake.machines[0])
    passed = await check(fake)
    assert (passed.machines, passed.gpus) == (2, (8, 8))


async def test_an_announced_entry_passes_and_the_result_says_so(fake):
    ahead = support.stamp(time.time() + 3 * 3_600)
    fake.change_list = lambda document: next(iter(document["compose_files"].values())).update(valid_from=ahead)
    passed = await check(fake)
    assert (passed.outcome, passed.state) == ("verified_announced", "announced")
    assert passed.facts()["list"]["state"] == "announced"
    fake.change_list = lambda document: document["images"]["nearaidev/cloud-api"].update(
        {support.digest_of("nearaidev/cloud-api"): {"valid_from": ahead}})
    assert (await check(fake)).state == "announced"  # of the gateway alone
    fake.change_list = lambda document: document["os_images"][support.OS_IMAGES["inference"]]["shapes"][0].update(valid_from=ahead)
    assert (await check(fake)).state == "announced"  # a shape can have a time of its own


async def test_a_file_text_that_does_not_match_its_hash_is_refused(fake):
    body, tls_key = await fake.fetch(GLM, NONCE)

    async def other(file: near.RunningFile) -> bytes:
        return (fake.files[file.path] + "\n").encode()
    with refused_with("evidence_contradiction", "another hash"):
        await near.check_report(body, tls_key, NONCE, GLM, fake.signed(), time.time(), near.FileHolder(other), fake.verify)


async def test_a_gateway_that_does_not_pass_stops_every_machine(fake):
    fake.gateway.mrtd = "8" * 96
    with refused_with("not_listed", "boot measurements"):
        await check(fake)


# --- what runs on a machine --------------------------------------------------------------------------------------------

def running(*steps: tuple[str, str, str | None, list[str] | None]) -> dict[str, set[str]]:
    """{file version: its services} after these (action, path, version, services)."""
    log = []
    listed = {}
    for number, (action, path, version, services) in enumerate(steps):
        log.append({"timestamp": support.stamp(1_790_000_000 + number), "action": action, "file": path,
                    **({} if version is None else {"file_sha256": version}), **({} if services is None else {"services": services})})
        if version is not None:
            listed[version] = {"path": path, "commit": support.COMMIT, "repo": "r", "valid_from": NOW}
    lookups = near.Lookups(near.SignedList({"compose_files": listed, "images": {}}, "", 0), time.time())
    files, one_time = near._running(log, lookups)
    assert one_time == ()
    return {file.sha256: set(file.services) for file in files}


UP, DOWN = "compose_up", "compose_down"


@pytest.mark.parametrize(("steps", "runs"), [
    ([(UP, "a", "v1", None)], {"v1": {"*"}}),
    ([(UP, "a", "v1", None), (UP, "a", "v2", None)], {"v2": {"*"}}),
    # a start of one service leaves the others as the version before started them
    ([(UP, "a", "v1", None), (UP, "a", "v2", ["x"])], {"v1": {"*"}, "v2": {"x"}}),
    ([(UP, "a", "v1", ["x", "y"]), (UP, "a", "v2", ["x"])], {"v1": {"y"}, "v2": {"x"}}),
    ([(UP, "a", "v1", ["x"]), (UP, "a", "v2", None)], {"v2": {"*"}}),
    ([(UP, "a", "v1", ["x", "y"]), (DOWN, "a", None, ["x"])], {"v1": {"y"}}),
    ([(UP, "a", "v1", ["x"]), (UP, "b", "w1", None), (DOWN, "a", None, None)], {"w1": {"*"}}),
    ([(UP, "a", "v1", None), (DOWN, "a", None, None), (UP, "a", "v2", ["x"])], {"v2": {"x"}}),
    ([(UP, "a", "v1", None), (DOWN, "a", None, ["x"])], {"v1": {"*"}}),  # the others still run
    ([(UP, "a", "v1", None), ("compose_stage", "a", "v9", None), ("docker_restart", "a", "v8", None)], {"v1": {"*"}}),
])
def test_the_last_start_of_each_service_counts(steps, runs):
    assert running(*steps) == runs


def test_an_earlier_version_that_still_runs_must_be_listed(fake):
    """Its service was not started again, so the newest start of the file does not speak for it."""
    machine = fake.machines[0]
    machine.actions.clear()
    fake.started(machine, sha="6" * 64, services=["model-a", "sidecar"])
    fake.started(machine, services=["model-a"])
    with refused_with("not_listed", "running file"):
        near._running(machine.actions, near.Lookups(fake.signed(), time.time()))


async def test_the_times_of_a_log_count_and_not_its_order(fake):
    fake.started(fake.machines[0], sha="6" * 64, at=1_780_000_000)
    assert [entry["file_sha256"][:3] for entry in fake.machines[0].actions][1] == "666"
    passed = await check(fake)
    assert (passed.running_files, passed.unlisted_before) == (1, 1)


BEFORE, SINCE = near.LIST_BEGAN - 3_600, near.LIST_BEGAN + 3_600
EARLIER = "prod/earlier.yaml"


@pytest.mark.parametrize("action", ["compose_up", "compose_stage"])
@pytest.mark.parametrize("then", ["stopped", "started again"])
async def test_an_unlisted_file_started_since_the_list_began_is_refused_whatever_came_after(fake, action, then):
    """The log has the commands: that one was given to stop it does not show that it ended."""
    host = fake.machines[0]
    fake.files[EARLIER] = "services: {task: {image: x}}\n"
    fake.started(host, EARLIER, action="compose_up", sha="6" * 64, at=SINCE)
    host.actions[-1]["action"] = action
    fake.started(host, EARLIER, action="compose_down" if then == "stopped" else "compose_up", at=SINCE + 1)
    if then == "started again":  # in a version that is on the list
        fake.started(host, EARLIER, action="compose_down", at=SINCE + 2)
    with refused_with("not_listed", "file started since the list began prod/earlier.yaml .666666666666."):
        await check(fake)


async def test_a_listed_file_that_was_started_and_stopped_since_the_list_began_passes(fake):
    fake.files[EARLIER] = "services: {task: {image: x}}\n"
    fake.started(fake.machines[0], EARLIER, at=SINCE)
    fake.started(fake.machines[0], EARLIER, action="compose_down", at=SINCE + 1)
    assert (await check(fake)).unlisted_before == 0
    fake.machines[0].actions[-2]["file"] = "prod/another.yaml"
    with refused_with("not_listed", "listed under another path"):
        await check(fake)


async def test_unlisted_starts_from_before_the_list_are_counted_with_the_age_of_each_log(fake):
    """The machine with the oldest log had 67 of them on 2026-12-31. No list says what they were."""
    host = fake.machines[1]
    for number in range(3):
        fake.started(host, "prod/glm.yaml", action="compose_up", sha=f"{number}" * 64, at=BEFORE + number - 40_000_000)
    fake.started(host, "prod/glm.yaml", at=BEFORE)
    passed = await check(fake)
    stated = passed.facts()["machines"]
    assert (passed.unlisted_before, stated["unlisted_before"]) == (3, 3)
    assert stated["logs_from"] == [1_790_000_000, int(BEFORE - 40_000_000)]


@pytest.mark.parametrize(("at", "passes"), [(BEFORE, True), (SINCE, False)])
async def test_every_program_that_started_files_since_the_list_began_is_on_it(fake, at, passes):
    """Its last start is always looked up; one that was replaced since the list began too."""
    for when, digest in ((at, support.digest_of("other")), (SINCE + 1, support.MANAGER.split("@")[1])):
        fake.machines[0].actions.append({"timestamp": support.stamp(when), "action": "compose_manager_started",
                                         "container": "compose-manager", "image": f"nearaidev/compose-manager@{digest}"})
    if passes:
        assert (await check(fake)).outcome == "verified"
    else:
        with refused_with("not_listed", "image nearaidev/compose-manager"):
            await check(fake)


CLEANUP = ("prod/GLM-5.3-Flash-SGL-TP4.yaml", "b2d8b87cf185ff809f662ce276c2487da852e9903fe5fe0f0dbc3980af49f4ba", "hf-cleanup")


def one_time_task(fake: FakeNear, services: list[str] | None = None, sha: str = CLEANUP[1], path: str = CLEANUP[0]) -> None:
    """Started from a file that is not on the list; the last entry of that file is a stop of another service."""
    fake.files[path] = "earlier"
    fake.started(fake.machines[0], path, sha=sha, services=services or [CLEANUP[2]], at=1_780_000_000)
    fake.started(fake.machines[0], path, services=["model-b"], action="compose_down", at=1_780_000_001)


async def test_a_known_one_time_task_of_an_unlisted_file_is_stated(fake):
    one_time_task(fake)
    passed = await check(fake)
    assert passed.one_time == (CLEANUP,)
    assert passed.facts()["machines"]["one_time_tasks"] == [{"path": CLEANUP[0], "sha256": CLEANUP[1], "service": CLEANUP[2]}]
    assert [file.path for file in passed.files] == ["prod/glm.yaml"] and passed.running_files == 1


@pytest.mark.parametrize("change", [
    {"services": ["another"]}, {"services": [CLEANUP[2], "another"]}, {"services": ["*"]},
    {"sha": "6" * 64}, {"path": "prod/another.yaml"}])
async def test_any_other_service_of_an_unlisted_file_is_refused(fake, change):
    """Also where the last entry of the file is a stop: that stop was of another service."""
    one_time_task(fake, **change)
    with refused_with("not_listed", "running file"):
        await check(fake)


async def test_a_known_one_time_task_that_starts_since_the_list_began_is_refused(fake):
    one_time_task(fake)
    fake.machines[0].actions[-2]["timestamp"] = support.stamp(SINCE)
    with refused_with("not_listed", "since the list began"):
        await check(fake)


async def test_a_one_time_task_of_a_file_the_list_has_revoked_is_refused(fake):
    one_time_task(fake)
    fake.change_list = lambda document: document["compose_files"].update({
        CLEANUP[1]: {"path": CLEANUP[0], "commit": support.COMMIT, "repo": "r", "valid_from": NOW, "revoked_at": NOW}})
    with refused_with("revoked", "running file"):
        await check(fake)


async def test_the_model_service_whose_start_is_not_in_the_log_is_counted_apart(fake):
    fake.machines[1].actions.clear()
    fake.started(fake.machines[1], services=["sidecar"])
    passed = await check(fake)
    assert (passed.machines, passed.starts_logged) == (2, 1)


@pytest.mark.parametrize(("command", "serves"), [
    (f"serve x --served-model-name {GLM}", True), (["serve", "--served-model-name", GLM], True),
    (f"serve x --served-model-name={GLM} --port 1", True), (f"serve x --served-model-name {GLM}-other", False),
    (f"serve x --served-model-name other/{GLM}", False), (f"echo {GLM}", False), (None, False)])
def test_a_file_serves_the_model_its_command_names_exactly(command, serves):
    import yaml
    body = yaml.safe_dump({"services": {"model": {"image": support.ENGINE, "command": command}}}).encode()
    assert bool(near.read_file(body, support.sha256(body), GLM).model_services) is serves


async def test_images_that_a_running_file_does_not_name_by_digest_are_counted(fake):
    """Which image a tag stands for is on no list: the check states how many there are."""
    assert (await check(fake)).facts()["machines"]["images_without_digest"] == 0
    fake.files["prod/glm.yaml"] += ("  one:\n    image: alpine:3\n  two:\n    image: alpine:3\n  three:\n    image: ${OTHER}\n"
                                    "  built:\n    build: .\n")
    fake.files["prod/other.yaml"] = "services:\n  four:\n    image: busybox\n"
    for machine in fake.machines:
        fake.started(machine)
        fake.started(machine, "prod/other.yaml")
    passed = await check(fake)
    assert passed.running_files == 2 and passed.facts()["machines"]["images_without_digest"] == 3


def test_the_images_of_a_running_file_are_read_without_its_comments():
    text = support.running_file()
    facts = near.read_file(text.encode(), support.sha256(text.encode()), GLM)
    assert {name for name, _ in facts.images} == {"vllm/vllm-openai", "alpine"} and facts.weights == {support.WEIGHTS}
    assert near.images_in(f"index.docker.io/library/Alpine:3@{support.digest_of('a')}") == {("alpine", support.digest_of("a"))}


# --- the checks that admit requests -------------------------------------------------------------------------------------

LATEST = 1 + checks_ahead.SPREAD  # a pause is up to this much longer


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def served(monkeypatch, clock) -> FakeNear:
    """The stand-in behind HTTP, and checks that go by ``clock``."""
    fake = support.install(monkeypatch)
    monkeypatch.setattr(near, "CHECKS", near.Checks(verify=fake.verify, clock=clock, ticks=clock))
    monkeypatch.setattr(near, "REQUEST_WAIT", 2.0)
    return fake


async def settled() -> None:
    await receipts.drain()


async def test_the_first_request_waits_for_a_check_and_the_next_ones_use_it(served, clock):
    first, second = await asyncio.gather(near.CHECKS.current(GLM), near.CHECKS.current(GLM))
    assert first is second and served.calls == {"report": 1, "list": 2, "file": 1}
    clock.now += near.RENEW_AFTER - 1
    assert await near.CHECKS.current(GLM) is first
    await settled()
    assert served.calls["report"] == 1


async def test_a_pass_is_renewed_beside_the_requests_before_it_ends(served, clock):
    first = await near.CHECKS.current(GLM)
    clock.now += near.RENEW_AFTER * LATEST + 1
    assert await near.CHECKS.current(GLM) is first  # not held
    await settled()
    renewed = await near.CHECKS.current(GLM)
    assert renewed is not first and renewed.checked_at == clock.now
    assert served.calls == {"report": 2, "list": 2, "file": 1} and len(set(served.nonces)) == 2


async def test_a_wall_clock_that_is_set_back_makes_no_pass_and_no_list_younger(served, monkeypatch, clock):
    ticks = Clock()
    monkeypatch.setattr(near, "CHECKS", near.Checks(verify=served.verify, clock=clock, ticks=ticks))
    first = await near.CHECKS.current(GLM)
    assert first.checked_at == clock.now
    clock.now -= 3_600
    ticks.now += near.LIST_EVERY + 1
    renewed = await near.CHECKS.current(GLM)
    assert renewed is not first and renewed.checked_at == clock.now  # the time of day it states is the wall clock's
    assert (served.calls["report"], served.calls["list"]) == (2, 4)
    assert near.CHECKS.tls_keys(renewed) == {served.spki: renewed}
    clock.now -= 3_600
    ticks.now += near.GOOD_FOR + 1
    served.machines[0].kms = "9" * 64
    with refused_with("not_listed"):
        await near.CHECKS.current(GLM)


async def test_a_report_that_another_server_hands_on_leaves_the_last_pass(served, clock):
    """The stand-in's connections show its own key, whatever a report says."""
    first = await near.CHECKS.current(GLM)
    served.named_spki = "4" * 64
    clock.now += near.GOOD_FOR + 1
    assert await near.CHECKS.current(GLM) is first
    assert near.counts("checks") == {"verified": 1, "report_unavailable": 1}
    clock.now += near.LAST_PASS_FOR
    with refused_with("report_unavailable", "another TLS key"):
        await near.CHECKS.current(GLM)


async def test_a_group_of_machines_that_does_not_pass_beside_the_one_that_does_is_counted(served, caplog):
    served.machines[1].kms, served.machines[1].key = "9" * 64, support.SigningKey("another model key")
    with caplog.at_level(logging.WARNING, logger="kubetee.near_evidence"):
        assert (await near.CHECKS.current(GLM)).machines == 1
    assert near.counts("others") == {"not_listed": 1} and near.counts("checks") == {"verified": 1}
    assert [record.getMessage() for record in caplog.records] == [
        f"near evidence: others=not_listed model={GLM} entries=1 of 2"]


async def test_no_request_waits_for_the_check_after_one_that_just_did_not_pass(served, clock):
    served.machines[1].kms = "9" * 64
    with refused_with("not_listed"):  # the first is waited for
        await near.CHECKS.current(GLM)
    hold = asyncio.Event()
    served.machines[1].kms, served.reports = support.KMS, [hold.wait]
    clock.now += near.RETRY_AFTER * LATEST + 1
    before = time.monotonic()
    for _ in range(3):
        with refused_with("not_listed"):
            await near.CHECKS.current(GLM)
    assert time.monotonic() - before < 0.5
    await asyncio.sleep(0.05)
    assert served.calls["report"] == 2  # the next check runs beside
    hold.set()
    await settled()
    assert (await near.CHECKS.current(GLM)).outcome == "verified"


async def test_a_pass_that_ended_is_not_used_for_a_new_request(served, clock):
    await near.CHECKS.current(GLM)
    clock.now += near.GOOD_FOR + 1
    served.machines[0].kms = "9" * 64
    with refused_with("not_listed"):
        await near.CHECKS.current(GLM)


@pytest.mark.parametrize("answers", [[500], [429], [httpx.ConnectError("down")], [404]])
async def test_while_the_report_route_is_down_the_last_pass_lasts_half_an_hour(served, clock, answers):
    first = await near.CHECKS.current(GLM)
    clock.now += near.GOOD_FOR + 1
    served.reports = list(answers)
    assert await near.CHECKS.current(GLM) is first
    assert near.counts("checks") == {"verified": 1, "report_unavailable": 1}
    served.reports = [500] * 99
    clock.now += near.LAST_PASS_FOR - near.GOOD_FOR - 2
    assert await near.CHECKS.current(GLM) is first
    await settled()
    clock.now += 2
    with refused_with("report_unavailable"):
        await near.CHECKS.current(GLM)


@pytest.mark.parametrize("answers", [[500], [429], [httpx.ReadTimeout("slow")], [302]])
async def test_without_any_pass_a_report_route_that_is_down_admits_nothing(served, answers):
    served.reports = list(answers)
    with refused_with("report_unavailable"):
        await near.CHECKS.current(GLM)


async def test_a_busy_report_route_is_asked_once_for_each_check_and_ever_later(served, clock):
    """Every check asks once. The pauses double past those after a route that is down, up to ``RETRY_BUSY_MAX``."""
    served.reports = [429] * 99
    pauses = []
    for number in range(1, 9):
        pauses.append(await near.CHECKS.look(GLM))
        assert served.calls["report"] == number
        clock.now += pauses[-1]
    for number, pause in enumerate(pauses):
        shortest = min(near.RETRY_AFTER * 2 ** number, near.RETRY_BUSY_MAX)
        assert shortest <= pause <= shortest * LATEST + 1, pauses
    assert near.RETRY_DOWN_MAX < near.RETRY_BUSY_MAX < near.LAST_PASS_FOR / 3
    served.reports = [500]
    assert await near.CHECKS.look(GLM) <= near.RETRY_DOWN_MAX * LATEST + 1


@pytest.mark.parametrize(("said", "pause"), [
    ("0", near.RETRY_AFTER), ("7", near.RETRY_AFTER), ("200", 200.0), ("100000", near.RETRY_MAX),
    ("Thu, 31 Dec 2026 23:59:59 GMT", near.RETRY_AFTER), ("-5", near.RETRY_AFTER), ("\u0663", near.RETRY_AFTER), ("9" * 5_000, near.RETRY_MAX)],
    ids=["none", "short", "long", "too long", "a date", "negative", "another digit", "no number of this world"])
async def test_a_busy_report_route_that_names_a_longer_pause_gets_it(served, said, pause):
    served.reports, served.retry_after = [429], said
    assert pause - 1 <= await near.CHECKS.look(GLM) <= pause * LATEST + 1


async def test_a_slow_report_route_does_not_hold_a_request_longer_than_the_limit(served, clock, monkeypatch):
    monkeypatch.setattr(near, "REQUEST_WAIT", 0.05)
    end = asyncio.Event()
    served.reports = [end.wait]
    with refused_with("report_unavailable", "no check has ended in time"):
        await near.CHECKS.current(GLM)
    end.set()
    await settled()
    first = await near.CHECKS.current(GLM)  # the check went on, and admits the next request
    end.clear()
    served.reports = [end.wait]
    clock.now += near.GOOD_FOR + 1
    assert await near.CHECKS.current(GLM) is first  # with a pass under half an hour old, a late check costs nothing more
    clock.now += near.REQUEST_WAIT
    before = time.monotonic()
    assert await near.CHECKS.current(GLM) is first and time.monotonic() - before < 0.04
    end.set()
    await settled()


async def test_a_wrong_report_ends_the_pass_at_once(served, clock):
    await near.CHECKS.current(GLM)
    clock.now += near.RENEW_AFTER * LATEST + 1
    served.machines[1].kms = "9" * 64
    await near.CHECKS.current(GLM)  # starts the check
    await settled()
    with refused_with("not_listed", "key service"):
        await near.CHECKS.current(GLM)
    assert near.CHECKS._state(GLM).covering == {}
    reports = served.calls["report"]
    clock.now += near.RETRY_AFTER - 1
    with refused_with("not_listed"):
        await near.CHECKS.current(GLM)
    await settled()
    assert served.calls["report"] == reports  # not again before the time
    served.machines[1].kms = support.KMS
    clock.now += near.RETRY_AFTER * checks_ahead.SPREAD + 2
    with refused_with("not_listed"):
        await near.CHECKS.current(GLM)  # starts the next check, and does not wait for it
    await settled()
    assert (await near.CHECKS.current(GLM)).outcome == "verified"


async def test_an_error_nobody_foresaw_admits_nothing(served, clock, monkeypatch):
    await near.CHECKS.current(GLM)

    async def broken(*_: Any) -> None:
        raise KeyError("unit")
    monkeypatch.setattr(near.CHECKS, "_made", broken)
    clock.now += near.GOOD_FOR + 1
    with refused_with("evidence_contradiction", "check failed"):
        await near.CHECKS.current(GLM)


async def test_the_models_have_checks_of_their_own(served):
    served.files["prod/glm.yaml"] = support.running_file("deepseek-ai/other")
    for machine in served.machines:
        machine.actions.clear()
        served.started(machine)
    with refused_with("wrong_model"):
        await near.CHECKS.current(GLM)
    assert (await near.CHECKS.current("deepseek-ai/other")).model == "deepseek-ai/other"


# the list

async def test_an_entry_that_is_missing_has_the_list_read_again_and_then_passes(served, clock):
    await near.CHECKS.current(GLM)
    old = served.list_document()
    served.files["prod/glm.yaml"] += "# a new version\n"
    for machine in served.machines:
        served.started(machine)
    clock.now += near.LIST_AGAIN + 1
    assert old != served.list_document()
    passed = await near.CHECKS.current(GLM)
    assert passed.outcome == "verified" and served.calls["list"] == 4


async def test_a_missing_entry_has_the_list_read_again_at_most_every_ten_minutes(served, clock):
    served.change_list = lambda document: document["images"].pop("alpine")
    for _ in range(3):
        with refused_with("not_listed", "alpine"):
            await near.CHECKS.current(GLM)
        await settled()
        clock.now += near.RETRY_AFTER * 2 * LATEST + 1
    assert served.calls["report"] == 3 and served.calls["list"] == 2


@pytest.mark.parametrize("fault", ["down", "signature", "older"])
async def test_a_list_that_cannot_be_used_leaves_the_one_before_for_a_day(served, clock, fault):
    first = await near.CHECKS.current(GLM)
    served.list_down, served.list_is_signed = fault == "down", fault != "signature"
    if fault == "older":
        served.change_list = lambda document: document.update(published_at="2026-12-29T00:00:00Z")
    else:
        served.change_list = lambda document: document.update(published_at="2026-12-31T00:00:00Z")
    clock.now += near.LIST_EVERY + 1
    again = await near.CHECKS.current(GLM)
    assert again is not first and again.signed is first.signed
    clock.now += near.LIST_LAST
    if fault != "older":
        with refused_with("list_unavailable", "for a day"):
            await near.CHECKS.current(GLM)


@pytest.mark.parametrize("fault", ["down", "signature", "environment", "schema"])
async def test_without_a_usable_list_nothing_passes(served, fault):
    served.list_down, served.list_is_signed = fault == "down", fault != "signature"
    served.change_list = {"environment": lambda document: document.update(environment="staging"),
                          "schema": lambda document: document.update(schema_version=2)}.get(fault, served.change_list)
    with refused_with("list_unavailable"):
        await near.CHECKS.current(GLM)
    assert served.calls["report"] == 0


async def test_the_list_is_not_read_from_another_host(monkeypatch):
    asked = []

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        return httpx.Response(302, headers={"location": "https://elsewhere.example/list.json"}, request=request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    with refused_with("list_unavailable"):
        await near.ListHolder().get()
    assert asked == ["github.com"]


def test_every_connection_is_of_tls_1_3(monkeypatch):
    import ssl
    monkeypatch.setattr(near, "MODE", "enforce")
    client = redpill_tee.build_public_upstream_client(is_async=True, api_base=f"{near.ORIGIN}/v1", api_key="unit", model=GLM,
                                                      litellm_params={"model_info": {"tags": ["origin=near", "tee"]}})
    rows = client._client._transport._pool._ssl_context
    assert {context.minimum_version for context in (rows, near._public_tls(), near._receipt_tls())} == {ssl.TLSVersion.TLSv1_3}


async def test_an_answer_over_the_limit_is_not_read_to_its_end(monkeypatch):
    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 2_000, request=request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    with pytest.raises(httpx.ReadError):
        await near._get("https://cloud-api.near.ai/", 1_000)


@pytest.mark.parametrize("change", [{"repository": "https://evil.example/nearai/x"}, {"path": "../x"}, {"path": "/etc/x"},
                                    {"commit": "main"}, {"repository": "https://github.com/a/b/../c"}])
async def test_the_address_of_a_running_file_is_made_of_checked_parts(change):
    file = near.RunningFile(**{"sha256": "0" * 64, "path": "prod/a.yaml", "commit": "a" * 40,
                               "repository": "https://github.com/nearai/x", "services": frozenset(), **change})
    with refused_with("not_listed", "no readable place"):
        await near.fetch_file(file)


async def test_a_file_that_cannot_be_read_is_no_refusal_for_good(served, clock):
    first = await near.CHECKS.current(GLM)
    served.files["prod/glm.yaml"] += "# a new version\n"
    for machine in served.machines:
        served.started(machine)
    served.files_down = True
    clock.now += near.LIST_AGAIN + 1
    assert await near.CHECKS.current(GLM) is first and near.counts("checks")["list_unavailable"] == 1


async def test_changed_values_that_no_list_covers_are_told(served, clock, caplog):
    await near.CHECKS.current(GLM)
    served.gateway.application = other_start("cloud_api", (support.FRONT, support.FRONT.split("@")[0] + "@" + support.digest_of("next")))
    served.machines[0].application = other_start("inference", ("gpu-one", "gpu-two"))
    served.change_list = lambda document: document["images"]["nearaidev/cloud-api"].update({support.digest_of("next"): {"valid_from": NOW}})
    clock.now += near.LIST_EVERY + 1
    with caplog.at_level(logging.WARNING, logger="kubetee.near_evidence"):
        assert (await near.CHECKS.current(GLM)).outcome == "verified"
    assert near.counts("changes") == {"gateway_start_file": 1, "machine_start_files": 1}
    assert len([record for record in caplog.records if "changes=" in record.getMessage()]) == 2


# --- the TLS key -------------------------------------------------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    import backend_pin_support as tls
    from tls_provider_support import Provider
    authority = tls.Authority(tmp_path)
    provider_server = Provider(authority, near.HOST)
    yield provider_server, authority
    provider_server.close()


def spki_of(authority: Any, label: str = "cloud-api") -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    certificate = x509.load_pem_x509_certificate((authority.directory / f"{label}.crt").read_bytes())
    return support.sha256(certificate.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo))


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("stream", [False, True])
async def test_no_byte_of_a_request_goes_to_a_tls_key_that_no_check_covers(monkeypatch, server, known, stream):
    """A real TLS server with a valid certificate: its key alone decides whether it gets the request."""
    import ssl
    listening, authority = server
    fake = FakeNear()
    fake.named_spki = spki_of(authority) if known else "4" * 64
    monkeypatch.setattr(near, "MODE", "enforce")
    monkeypatch.setattr(near, "KNOWN", support.KNOWN)

    async def lists() -> tuple[bytes, bytes]:
        return b"", b""
    monkeypatch.setattr(near, "CHECKS", near.Checks(
        fetch=fake.fetch, verify=fake.verify, texts=near.FileHolder(fake.text),
        holder=near.ListHolder(lists, lambda *_: fake.signed())))
    noted: list[receipts.Capture] = []
    monkeypatch.setattr(aci, "note_exchange", lambda capture, key: noted.append(capture))
    transport = redpill_tee.NearTransport(upstream=redpill_tee.NEAR, row_model=GLM, api_key="k",
                                          verify=ssl.create_default_context(cafile=str(authority.ca_file)))
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.post(f"{listening.url}/v1/chat/completions", json={"model": GLM, "stream": stream, "messages": []})
        if known:  # no request goes over a connection whose key was compared for another one
            await client.post(f"{listening.url}/v1/chat/completions", json={"model": GLM, "messages": []})
            assert (listening.connections, len(listening.requests)) == (2, 2)
            listening.connections, listening.requests[1:] = 1, []
    await receipts.drain()
    assert listening.connections == 1 and len(listening.requests) == int(known)
    assert (response.status_code, noted[0].sent) == ((200, True) if known else (502, False))
    if known:
        assert noted[0].connection_spki_sha256 == fake.named_spki
    else:
        assert response.headers["x-should-retry"] == "false" and response.json()["error"]["code"] == "upstream_attestation_unverified"


@pytest.mark.parametrize("known", [True, False])
async def test_the_rows_key_goes_with_the_question_for_a_receipt_only_to_a_checked_tls_key(monkeypatch, server, known):
    import ssl
    listening, authority = server
    monkeypatch.setattr(near, "ORIGIN", listening.url)
    context = near.checked_tls(ssl.create_default_context(cafile=str(authority.ca_file)))
    monkeypatch.setattr(near, "_receipt_tls", lambda: context)
    if known:
        status, _ = await near.fetch_receipt("chatcmpl-1", support.ROW_KEY, frozenset({spki_of(authority)}))
        assert status == 501  # the request arrived: this server answers a GET so
    else:
        with pytest.raises(httpx.ConnectError) as failed:
            await near.fetch_receipt("chatcmpl-1", support.ROW_KEY, frozenset({"4" * 64}))
        assert near._unknown_key(failed.value)


async def test_an_answer_comes_with_the_key_of_the_connection_it_came_over(server):
    """What a report is compared with: read from the real connection, not from the answer."""
    import ssl
    listening, authority = server
    answer = await near._get(f"{listening.url}/v1/attestation/report", 1_000, tls=ssl.create_default_context(cafile=str(authority.ca_file)))
    assert (answer.status, answer.tls_key) == (501, spki_of(authority))


async def test_an_error_answer_of_machines_nobody_checked_is_not_verified(monkeypatch):
    monkeypatch.setattr(near, "MODE", "enforce")
    exchange = near.Exchange(endpoint=near.CHAT_PATH, model=GLM, stream=False, request_sha256="0" * 64, sent_at=time.time(), status=500)
    assert (await near.finding(exchange, support.ROW_KEY, time.monotonic() + 1)).verified is False


async def test_an_invalid_certificate_is_still_refused_as_one(monkeypatch, server):
    import ssl
    listening, _ = server
    context = near.checked_tls(ssl.create_default_context())
    accepted = near._ACCEPTED.set(frozenset({"4" * 64}))
    try:
        async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(verify=context)) as client:
            with pytest.raises(httpx.ConnectError) as failed:
                await client.get(listening.url)
    finally:
        near._ACCEPTED.reset(accepted)
    assert not near._unknown_key(failed.value) and listening.requests == []


# --- the transport ------------------------------------------------------------------------------------------------------

def client_for(model: str = GLM, *, is_async: bool = True) -> Any:
    return redpill_tee.build_public_upstream_client(
        is_async=is_async, api_base=f"{near.ORIGIN}/v1", api_key=support.ROW_KEY, model=model, max_retries=0,
        litellm_params={"model_info": {"tags": ["origin=near", "tee"]}})


async def post(path: str = "/v1/chat/completions", headers: dict[str, str] | None = None, **body: Any) -> httpx.Response:
    client = client_for()
    request = httpx.Request("POST", f"{near.ORIGIN}{path}", json={"model": GLM, "messages": [], **body},
                            headers={"authorization": f"Bearer {support.ROW_KEY}", "accept-encoding": "gzip", **(headers or {})})
    try:
        response = await client._client._transport.handle_async_request(request)
        await response.aread()
        return response
    finally:
        await client.close()


async def test_a_checked_request_names_the_checked_key(served):
    response = await post(headers={"X-Model-Pub-Key": "chosen by a caller"})
    (seen,) = served.chats
    assert response.status_code == 200 and seen["headers"]["x-model-pub-key"] == served.machines[0].key.public.hex()
    assert seen["headers"]["accept-encoding"] == "identity" and near.counts("requests") == {"sent_checked": 1}


async def test_without_a_pass_nothing_is_sent(served):
    served.machines[0].kms = "9" * 64
    response = await post()
    assert (response.status_code, response.headers["x-should-retry"], served.chats) == (502, "false", [])
    assert near.counts("requests") == {"not_sent": 1}


async def test_no_request_stays_in_memory_after_it_was_refused(served, clock):
    """The refusal is kept for the next request; the requests it was raised for are not."""
    served.machines[0].kms = "9" * 64
    for number in range(5):
        assert (await post(messages=[{"role": "user", "content": f"PRIVATE-{number}"}])).status_code == 502
    kept = near.CHECKS._state(GLM).refused
    gc.collect()
    assert kept.outcome == "not_listed" and kept.__traceback__ is None
    assert not [found for found in gc.get_objects() if isinstance(found, httpx.Request) and b"PRIVATE" in found.content]


async def test_a_text_completion_is_not_sent_in_enforce(served, monkeypatch):
    refused = await post("/v1/completions")  # 400: the caller asked for it, and the row serves chat completions on
    assert (refused.status_code, refused.headers["x-should-retry"], served.chats) == (400, "false", [])
    assert refused.json()["error"]["type"] == "invalid_request_error"
    monkeypatch.setattr(near, "MODE", "record")
    assert (await post("/v1/completions")).status_code == 200


async def test_a_key_no_machine_has_ends_the_check_and_the_answer(served, clock):
    served.answers = [421]
    response = await post()
    assert (response.status_code, response.headers["x-should-retry"]) == (502, "false")
    assert near.counts("requests") == {"no_machine_for_key": 1}
    assert (await post()).status_code == 502 and len(served.chats) == 1  # not sent before the next check
    clock.now += near.RETRY_AFTER * LATEST + 1
    assert (await post()).status_code == 502 and len(served.chats) == 1  # this one starts it
    await settled()
    assert (await post()).status_code == 200


async def test_a_late_answer_for_an_earlier_key_leaves_the_pass_with_the_new_one(served, clock):
    earlier = await near.CHECKS.current(GLM)
    for host in served.machines:
        host.key = support.SigningKey("the next model key")
    clock.now += near.GOOD_FOR + 1
    later = await near.CHECKS.current(GLM)
    assert later.public_key != earlier.public_key
    near.CHECKS.drop(earlier, "unit")
    assert await near.CHECKS.current(GLM) is later
    near.CHECKS.drop(later, "unit")
    with refused_with("identity_mismatch", "unit"):
        await near.CHECKS.current(GLM)


async def test_an_unknown_tls_key_starts_a_new_check_that_admits_it(served, clock):
    assert (await post()).status_code == 200
    served.certificate, served.spki = support.aci_support.certificate(near.HOST)
    clock.now += near.RETRY_AFTER + 1
    assert (await post()).status_code == 502 and len(served.chats) == 1
    await settled()
    assert (await post()).status_code == 200 and near.counts("requests") == {"sent_checked": 2, "tls_key_not_checked": 1}
    latest = await near.CHECKS.current(GLM)
    assert len(near.CHECKS.tls_keys(latest)) == 2  # both gateways' keys, while they change theirs
    clock.now += near.LAST_PASS_FOR
    assert near.CHECKS.tls_keys(latest) == {}


def another_gateway(served: FakeNear, name: str) -> None:
    """NEAR AI answers with another of its gateways: with a TLS key and a signing key of its own."""
    served.certificate, served.spki = support.aci_support.certificate(near.HOST)
    served.gateway.key = support.SigningKey(name)


@pytest.fixture
def noted(monkeypatch) -> list[near.Exchange]:
    found: list[near.Exchange] = []
    monkeypatch.setattr(aci, "note_exchange", lambda capture, _: found.append(capture))
    return found


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_the_check_of_an_exchange_is_the_one_that_names_the_key_of_its_connection(served, clock, monkeypatch, noted, mode):
    monkeypatch.setattr(near, "MODE", mode)
    first = served.certificate, served.spki, served.gateway.key
    one = await near.CHECKS.current(GLM)
    another_gateway(served, "the second gateway")
    clock.now += near.RENEW_AFTER * LATEST + 1
    await near.CHECKS.look(GLM)
    two = await near.CHECKS.current(GLM)
    assert one.gateway.tls_spki_sha256 != two.gateway.tls_spki_sha256
    assert (await post()).status_code == 200
    served.certificate, served.spki, served.gateway.key = first
    assert (await post()).status_code == 200
    assert [exchange.admitted for exchange in noted] == [two, one]
    for exchange in noted:
        assert exchange.connection_spki_sha256 == exchange.admitted.gateway.tls_spki_sha256


async def test_a_key_of_a_check_of_other_machines_admits_nothing(served, clock, noted):
    """The request names the machines of the last pass: an earlier one with other machines says nothing about it."""
    first = served.certificate, served.spki, served.gateway.key
    await near.CHECKS.current(GLM)
    another_gateway(served, "the second gateway")
    for host in served.machines:
        host.key = support.SigningKey("the next model key")
    clock.now += near.RENEW_AFTER * LATEST + 1
    await near.CHECKS.look(GLM)
    served.certificate, served.spki, served.gateway.key = first
    assert (await post()).status_code == 502 and served.chats == [] and not noted[0].sent


@pytest.mark.parametrize("status", [200, 500])
async def test_an_answer_over_a_connection_no_check_covers_is_not_verified(passed, status):
    exchange = near.Exchange(endpoint=near.CHAT_PATH, model=GLM, stream=False, request_sha256="0" * 64, sent_at=time.time(),
                             status=status, admitted=passed, connection_spki_sha256=None)
    found = await near.finding(exchange, support.ROW_KEY, time.monotonic() + 1)
    assert (found.verified, found.outcome) == (False, near.UNAVAILABLE) and "TLS key" in found.reason


async def test_record_sends_the_same_request_as_off_and_waits_for_nothing(served, monkeypatch):
    hold = asyncio.Event()
    sent = {}
    for mode in ("off", "record"):
        monkeypatch.setattr(near, "MODE", mode)
        served.reports = [hold.wait]
        before = time.monotonic()
        assert (await post()).status_code == 200 and time.monotonic() - before < 1
        sent[mode] = served.chats.pop()
        await asyncio.sleep(0)
    assert {name: sent["record"][name] for name in ("path", "raw", "headers")} == {
        name: sent["off"][name] for name in ("path", "raw", "headers")}
    assert "x-model-pub-key" not in sent["record"]["headers"]
    assert near.counts("requests") == {"sent_unchecked": 1}
    hold.set()
    await settled()
    assert (await post()).status_code == 200 and near.counts("requests") == {"sent_unchecked": 1, "sent_checked": 1}
    assert near.counts("checks") == {"verified": 1}


async def test_record_sends_a_request_whose_check_failed_and_counts_it(served, monkeypatch):
    monkeypatch.setattr(near, "MODE", "record")
    served.machines[0].kms = "9" * 64
    assert (await post()).status_code == 200
    await settled()
    assert (await post()).status_code == 200
    assert near.counts("requests") == {"sent_unchecked": 2} and near.counts("checks") == {"not_listed": 1}


async def test_no_error_of_the_checks_reaches_a_request_in_record(served, monkeypatch):
    monkeypatch.setattr(near, "MODE", "record")
    monkeypatch.setattr(near.CHECKS, "beside", lambda model: 1 / 0)
    assert (await post()).status_code == 200


@pytest.mark.parametrize(("probe", "mode", "sent"), [
    (receipts.SERVER_PROBE, "enforce", True), (receipts.CALLER_PROBE, "enforce", False),
    (receipts.SERVER_PROBE, "record", True), (receipts.CALLER_PROBE, "record", True)])
async def test_only_the_servers_own_health_check_passes_without_a_check(served, monkeypatch, probe, mode, sent):
    monkeypatch.setattr(near, "MODE", mode)
    served.machines[0].kms = "9" * 64
    marked = receipts.PROBE.set(probe)
    try:
        assert ((await post()).status_code == 200) is sent and len(served.chats) == int(sent)
        if probe == receipts.SERVER_PROBE:
            assert near.counts("requests") == {} and served.calls["report"] == 0
            assert (await post(model="z-ai/glm-5.2")).status_code == 400  # still held to the list of models
    finally:
        receipts.PROBE.reset(marked)


def test_the_sync_client_sends_nothing_in_enforce(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _, request: sent.append(request) or httpx.Response(200, request=request))
    for mode, status in (("enforce", 502), ("record", 200), ("off", 200)):
        monkeypatch.setattr(near, "MODE", mode)
        client = client_for(is_async=False)
        request = httpx.Request("POST", CHAT_URL, json={"model": GLM, "messages": []})
        assert client._client._transport.handle_request(request).status_code == status
        client.close()
    assert len(sent) == 2


async def test_a_model_that_is_not_the_rows_never_starts_a_check(served):
    assert (await post(model="z-ai/glm-5.2")).status_code == 400
    assert served.calls == {} and served.chats == []


@pytest.mark.parametrize("mode", ["off", "record", "enforce"])
@pytest.mark.parametrize(("asked", "sent"), [(600.0, 10.0), (None, 10.0), (2.0, 2.0)])
async def test_a_connection_is_given_ten_seconds_and_an_answer_what_the_caller_gives_it(served, monkeypatch, mode, asked, sent):
    """A host that lets connections time out does not hold a request for minutes before the next provider gets it."""
    monkeypatch.setattr(near, "MODE", mode)
    seen = []
    network = httpx.AsyncHTTPTransport.handle_async_request

    async def kept(transport: Any, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen.append(request.extensions["timeout"])
        return await network(transport, request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", kept)
    client = client_for()
    given = {"connect": asked, "read": 600.0, "write": 600.0, "pool": 600.0}
    try:
        await client._client._transport.handle_async_request(httpx.Request(
            "POST", CHAT_URL, json={"model": GLM, "messages": []}, headers={"authorization": f"Bearer {support.ROW_KEY}"},
            extensions={"timeout": given}))
    finally:
        await client.close()
    assert seen == [{**given, "connect": sent}] and given["connect"] == asked


async def test_an_answer_of_another_provider_is_not_used(served):
    served.answer_headers = {"x-serving-provider": "other"}
    response = await post()
    assert response.status_code == 502 and response.json()["error"]["code"] == "other_serving_provider"


@pytest.mark.parametrize("mode", ["off", "record", "enforce"])
def test_the_start_check_builds_the_clients_of_the_mode(mode):
    """In a process of its own, with the setting in its environment, as the entrypoint starts it."""
    code = ("import kubetee_near_evidence as near, redpill_tee; near.assert_installed(redpill_tee.build_public_upstream_client, "
            "redpill_tee.NearTransport, redpill_tee.NearSyncTransport, redpill_tee.NEAR.models[0]); "
            "redpill_tee.assert_models_pinned(); print(near.MODE)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False, env={
        **os.environ, near.MODE_ENV: mode, "PYTHONPATH": f"{support.OVERLAY}:{os.environ.get('PYTHONPATH', '')}"})
    assert done.returncode == 0 and done.stdout.strip().endswith(mode), done.stderr[-2_000:]


@pytest.mark.parametrize(("settings", "said"), [
    ({near.MODE_ENV: "enforce"}, "kubetee: KUBETEE_NEAR_EVIDENCE=enforce"), ({near.MODE_ENV: ""}, "kubetee: KUBETEE_NEAR_EVIDENCE=off"),
    ({near.MODE_ENV: "on"}, None), ({near.MODE_ENV: "record", near.TCB_POLICY_ENV: "{"}, None)])
def test_the_entrypoint_checks_the_settings_before_the_gateway_starts(settings, said):
    lines = [line.strip() for line in (support.OVERLAY / "kubetee-entrypoint.sh").read_text().splitlines()]
    (at,) = [index for index, line in enumerate(lines) if "kubetee_near_evidence.assert_from_env()" in line]
    assert lines[at - 1] == f'if [ -n "${{{near.MODE_ENV}+set}}" ]; then' and "set -e" in "\n".join(lines[:at])
    code = lines[at].removeprefix("/app/.venv/bin/python -c '").removesuffix("'")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False, env={
        **os.environ, **settings, "PYTHONPATH": f"{support.OVERLAY}:{os.environ.get('PYTHONPATH', '')}"})
    assert (done.returncode == 0, done.stdout.strip()) == (said is not None, said or ""), done.stderr[-2_000:]


def test_the_start_check_refuses_a_client_without_the_checks(monkeypatch):
    monkeypatch.setattr(near, "MODE", "enforce")
    build = redpill_tee.build_public_upstream_client
    monkeypatch.setattr(redpill_tee, "NearTransport", redpill_tee.PinnedModelTransport)
    with pytest.raises((RuntimeError, TypeError)):
        near.assert_installed(build, type("Other", (), {}), redpill_tee.NearSyncTransport, GLM)


def test_the_start_check_refuses_a_base_without_what_the_choice_of_a_row_needs(monkeypatch):
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging
    monkeypatch.setattr(near, "MODE", "enforce")
    arguments = (redpill_tee.build_public_upstream_client, redpill_tee.NearTransport, redpill_tee.NearSyncTransport, GLM)
    near.assert_installed(*arguments)
    for owner, name in ((Logging, "_failure_exception_ref"), (CustomLogger, "async_filter_deployments"),
                        (CustomLogger, "filters_deployments_for")):
        with monkeypatch.context() as without:
            without.delattr(owner, name)
            with pytest.raises(RuntimeError, match=name):
                near.assert_installed(*arguments)


def test_the_start_check_refuses_the_setting_that_goes_around_the_client(monkeypatch):
    monkeypatch.setattr(near, "MODE", "enforce")
    monkeypatch.setenv(receipts.BYPASS_ENV, "true")
    with pytest.raises(RuntimeError, match="around the checked transport"):
        near.assert_installed(redpill_tee.build_public_upstream_client, redpill_tee.NearTransport,
                              redpill_tee.NearSyncTransport, GLM)


# --- the receipt ---------------------------------------------------------------------------------------------------------

REQUEST, ANSWERED = "1a" * 32, "2b" * 32


@pytest.fixture
async def passed(fake) -> near.Pass:
    return await check(fake)


def receipt_of(key: support.SigningKey, text: str) -> dict[str, Any]:
    return {"text": text, "signature": key.sign(text), "signing_address": key.address, "signing_algo": "ecdsa"}


def read(document: Any, passed: near.Pass) -> str:
    return near.read_receipt(document, request_sha256=REQUEST, answer_sha256=ANSWERED, admitted=passed)


async def test_a_receipt_of_either_checked_key_passes_with_its_own_text(fake, passed):
    model, gateway = fake.machines[0].key, fake.gateway.key
    assert read(receipt_of(model, f"{GLM}:{REQUEST}:{ANSWERED}"), passed) == "signed_by_model"
    assert read(receipt_of(gateway, f"{REQUEST}:{ANSWERED}"), passed) == "signed_by_gateway"


async def test_a_receipt_for_anything_else_is_refused(fake, passed):
    model, gateway, other = fake.machines[0].key, fake.gateway.key, support.SigningKey("other")
    good = receipt_of(gateway, f"{REQUEST}:{ANSWERED}")
    signature = bytearray.fromhex(good["signature"][2:])
    signature[40] ^= 1
    for document, reason in (
            (receipt_of(gateway, f"{REQUEST}:{'3c' * 32}"), "another answer"),
            (receipt_of(gateway, f"{'3c' * 32}:{ANSWERED}"), "another request"),
            (receipt_of(model, f"z-ai/glm-5.2:{REQUEST}:{ANSWERED}"), "another model"),
            (receipt_of(model, f"{REQUEST}:{ANSWERED}"), "another model"),  # each signer has its own form
            (receipt_of(gateway, f"{GLM}:{REQUEST}:{ANSWERED}"), "another model"),
            (receipt_of(other, f"{REQUEST}:{ANSWERED}"), "no check covers"),
            ({**receipt_of(other, f"{REQUEST}:{ANSWERED}"), "signing_address": gateway.address}, "no check covers"),
            ({**good, "signature": "0x" + bytes(signature).hex()}, "no check covers|no readable signature"),
            ({**good, "text": f"{REQUEST}:{'3c' * 32}"}, "no check covers"),
            ({**good, "signature": "0x00"}, "no readable signature"), ({**good, "signature": None}, "no readable signature"),
            ({"text": good["text"]}, "no readable signature"), ({}, "no readable signature")):
        with refused_with("receipt_mismatch", f"(?:{reason})"):
            read(document, passed)


@pytest.mark.parametrize(("chunks", "found"), [
    ([b'data: {"id": "a1"}\n\n'], "a1"), ([b": ping\n\n", b'data: {"id"', b': "a1"}\n', b'\ndata: {"id": "b2"}\n\n'], "a1"),
    ([b'data: {"choices": []}\n\ndata: {"id": "a1"}\r\n\r\n'], "a1"), ([b"data: [DONE]\n\n"], None), ([b'data: {"id": "a1"}'], None)])
def test_the_id_of_a_stream_is_that_of_its_first_event_with_one(chunks, found):
    exchange = near.Exchange(endpoint=near.CHAT_PATH, model=GLM, stream=True, request_sha256=REQUEST, sent_at=0.0, status=200)
    for chunk in chunks:
        exchange.update(chunk)
    assert exchange.read_answer() == found and exchange.answer_sha256 == support.sha256(b"".join(chunks))


# --- the envelope ----------------------------------------------------------------------------------------------------------

async def test_two_attempts_with_a_check_each_fit_into_a_response_header(fake):
    """As much as one call has: a row tried twice, over the time a check is renewed. The machines are as many as on
    2026-12-31, each with a start file of its own, and their files have names as long. A stream has no such limit."""
    names = ("prod/glm-5.3-flash-vllm-pd2x2.yaml", "prod/pack-small-models-7gpu.yaml")
    for name in names:
        fake.files[name] = support.running_file() + f"# {name}\n"
    fake.machines.append(support.Machine("inference", fake.machines[0].key, "three"))
    for number, host in enumerate(fake.machines):
        host.application = other_start("inference", ("gpu-one", f"gpu-{number}"))
        fake.started(host, names[number % 2])
    fake.started(fake.machines[2])
    one_time_task(fake)
    fake.machines.append(support.Machine("inference", support.SigningKey("another model key"), "four"))  # its log is empty
    items = []
    for nonce in (NONCE, "6f" * 32):
        capture = near.Exchange(endpoint=near.CHAT_PATH, model=GLM, stream=True, request_sha256=REQUEST, sent_at=time.time(),
                                status=200, completed=True, connection_spki_sha256=fake.spki, admitted=await check(fake, nonce=nonce))
        text = f"{GLM}:{REQUEST}:{ANSWERED}"
        items.append((capture, near.Finding(True, near.BY_MODEL, near.LABEL, "", {
            "id": "chatcmpl-" + "f" * 32, "text": text, "signature": fake.machines[0].key.sign(text), "signed_by": "model"})))
    facts = near.facts(items, items[-1][0])
    stated = facts["checks"][0]["machines"]
    assert [item["check"] for item in facts["exchanges"]] == [0, 1] and len(facts["checks"]) == 2
    assert (len(stated["start_files_sha256"]), len(stated["files"]), stated["count"], stated["entries"]) == (3, 3, 3, 4)
    assert stated["other_keys"] == [{"entries": 1, "outcome": "evidence_contradiction"}]
    evidence = provider.ProviderEvidence("near", near.KIND, "tdx", True, "x", facts)
    size = len(provider.encoded(provider.envelope(evidence)))
    print("SIZE", size)
    assert size < provider.MAX_HEADER_CHARS, size
