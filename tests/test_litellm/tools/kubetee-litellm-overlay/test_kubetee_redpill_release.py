# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The comparison of RedPill's gateway with the release RedPill signed (kubetee_redpill_release).

Statements here are synthetic, and ``verify`` stands in for the signature check. The library itself, offline, with
the shipped trust root and RedPill's real public statements, runs in CI: .github/scripts/kubetee_sigstore_trust_root.py.
"""
from __future__ import annotations

import base64
import dataclasses
import datetime
import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_redpill_evidence as evidence  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import kubetee_redpill_release as release  # noqa: E402

HOST = receipts.HOST
TAG = "gateway-stable-2030-01-02"
COMPOSE, TLS = "ab" * 32, "cd" * 32
LAUNCHER = "ghcr.io/example/launcher@sha256:" + "ef" * 32
REFERENCE = release.REFERENCE_IDENTITY
REGISTERS = {"mrtd": "a0" * 48, "rtmr0": "b0" * 48, "rtmr1": "b1" * 48, "rtmr2": "b2" * 48, "rtmr3": "b3" * 48}


def running(**changes: Any) -> release.Running:
    return dataclasses.replace(release.Running(
        compose_hash=COMPOSE, app_id=REFERENCE.app_id, commit="c0" * 20, images=frozenset({"other:1", LAUNCHER}),
        kms_root=REFERENCE.kms_root, kms_ca="30" * 40, os_image_hash=REFERENCE.os_image_hash, registers=REGISTERS,
        tls_keys=frozenset({TLS})), **changes)


def statement(live: release.Running | None = None, tag: str = TAG) -> dict[str, Any]:
    live = live or running()
    return {
        "_type": release.STATEMENT_TYPE, "predicateType": release.PREDICATE_TYPE,
        "subject": [{"name": "app_compose.json", "digest": {"sha256": live.compose_hash}},
                    {"uri": "pkg:github/x", "digest": {"sha1": "00"}},
                    {"name": "measurements.json", "digest": {"sha256": "01" * 32}}],
        "predicate": {
            "schema": release.SCHEMA, "release": tag,
            "app": {"compose_hash": live.compose_hash, "app_id": live.app_id, "repo_commit": live.commit,
                    "launcher_image": LAUNCHER},
            "kms": {"k256_public_key": live.kms_root, "ca_public_key": live.kms_ca},
            "os": {"image_hash": live.os_image_hash, "mrtd": "a0" * 48, "rtmr0": "b0" * 48, "rtmr1": "b1" * 48,
                   "rtmr2": "b2" * 48},
            "tls": {HOST: TLS, "other.example": "00" * 32}},
    }


def bundle(document: dict[str, Any] | None = None, signed_as: str = TAG) -> dict[str, Any]:
    payload = base64.b64encode(json.dumps(document or statement()).encode()).decode()
    return {"dsseEnvelope": {"payload": payload}, "signed_as": signed_as}


def answer(*bundles: dict[str, Any]) -> bytes:
    return json.dumps({"attestations": [{"bundle": one} for one in bundles]}).encode()


def signature(one: Any) -> tuple[str, bytes]:
    """Stands in for ``verify_bundle``: the bundle names the tag its certificate would carry, or the failure."""
    failure = {"another signer": release.SignerRefused("signed, but not by the release workflow for a tag"),
               "tampered": release.SignatureInvalid("VerificationError"),
               "new log": release.TrustRootOutdated("transparency log"),
               "no library": ImportError("sigstore")}.get(one["signed_as"])
    if failure is not None:
        raise failure
    return one["signed_as"], base64.b64decode(one["dsseEnvelope"]["payload"])


class GitHub:
    """Serves one answer and counts the lookups."""

    def __init__(self, *bundles: dict[str, Any], status: int = 200) -> None:
        self.status, self.body, self.asked, self.now = status, answer(*bundles), [], 0.0
        self.releases = release.Releases(HOST, fetch=self.fetch, verify=signature, clock=lambda: self.now)

    async def fetch(self, compose_hash: str) -> tuple[int, bytes]:
        self.asked.append(compose_hash)
        if self.status == 0:
            raise httpx.ConnectError("private text")
        return self.status, self.body

    async def check(self, live: release.Running | None = None) -> release.ReleaseCheck:
        return await self.releases.check(live or running())


# --- one release, every value ---------------------------------------------------------------------------------------

async def test_a_signed_release_with_every_value_matches_and_is_looked_up_once():
    github = GitHub(bundle())
    for _ in range(3):
        assert await github.check() == release.ReleaseCheck(release.MATCHES, f"signed release {TAG}")
    assert github.asked == [COMPOSE]


@pytest.mark.parametrize(("change", "named"), [
    ({"app_id": "00" * 20}, "app id"), ({"commit": "00" * 20}, "commit"), ({"images": frozenset({"other:1"})}, "launcher image"),
    ({"kms_root": "02" + "00" * 32}, "KMS root"), ({"kms_ca": "00"}, "KMS CA key"), ({"os_image_hash": "00" * 32}, "OS image"),
    *(({"registers": {**REGISTERS, name: "00" * 48}}, name.upper()) for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2")),
    ({"tls_keys": frozenset({"00" * 32})}, "TLS key"), ({"tls_keys": frozenset({TLS, "00" * 32})}, "TLS key"),
])
async def test_any_other_value_is_named_and_differs(change, named):
    """Someone who runs RedPill's own compose file in a guest of theirs ends here."""
    found = await GitHub(bundle()).check(running(**change))
    assert (found.outcome, found.reason) == (release.DIFFERS, f"not as signed for {TAG}: {named}")


async def test_two_releases_are_never_mixed():
    """Each value is in one of the two releases of this compose file; no release has them all."""
    first = running(app_id="01" * 20)
    second = running(os_image_hash="02" * 32)
    github = GitHub(bundle(statement(first)), bundle(statement(second, "gateway-stable-b"), "gateway-stable-b"))
    assert (await github.check(running(app_id="01" * 20, os_image_hash="02" * 32))).outcome == release.DIFFERS
    assert (await github.check(second)).outcome in release.ACCEPTED


async def test_a_match_outlives_an_outage_and_a_mismatch_does_not_become_unknown():
    github = GitHub(bundle())
    assert (await github.check()).outcome == release.MATCHES
    github.status = 0
    github.now = 1e6
    assert (await github.check()).outcome == release.MATCHES
    assert (await github.check(running(commit="00" * 20))).outcome == release.DIFFERS
    assert len(github.asked) == 2


# --- no verdict, no release ---------------------------------------------------------------------------------------

@pytest.mark.parametrize(("status", "outcome", "reason"), [
    (404, release.UNSIGNED, "GitHub holds no statement for the compose hash"),
    (403, release.NOT_COMPARED, "release lookup at GitHub: status 403"),
    (302, release.NOT_COMPARED, "release lookup at GitHub: status 302"),
    (0, release.NOT_COMPARED, "release lookup at GitHub failed (ConnectError)"),
])
async def test_what_github_answers_without_a_statement(status, outcome, reason):
    assert await GitHub(status=status).check() == release.ReleaseCheck(outcome, reason)


@pytest.mark.parametrize(("signed_as", "outcome", "reason"), [
    ("another signer", release.UNSIGNED, "signed, but not by the release workflow for a tag"),
    ("tampered", release.UNSIGNED, "its signature does not verify"),
    ("no library", release.NOT_COMPARED, "the signature library is not installed"),
    ("gateway-stable-other", release.NOT_COMPARED, "the signed statement does not agree with itself or with the lookup"),
])
async def test_a_statement_that_does_not_count(signed_as, outcome, reason):
    assert await GitHub(bundle(signed_as=signed_as)).check() == release.ReleaseCheck(outcome, reason)


async def test_an_old_trust_root_has_its_own_reason_and_counter(monkeypatch):
    counted: list[Any] = []
    monkeypatch.setattr(release, "_count", lambda counter, **labels: counted.append(counter))
    found = await GitHub(bundle(signed_as="new log")).check()
    assert found == release.ReleaseCheck(
        release.NOT_COMPARED, "this image's Sigstore trust root does not know the transparency log of the signature", True)
    assert counted == [release._prometheus_trust_root]
    await GitHub(status=404).check()
    assert len(counted) == 1  # RedPill signed nothing: not this counter


async def test_a_release_this_gateway_cannot_read_leaves_no_verdict_but_a_match_still_counts():
    newer = {**statement(), "predicateType": release.PREDICATE_FAMILY + "v3"}
    assert (await GitHub(bundle(newer)).check()).outcome == release.NOT_COMPARED
    assert (await GitHub(bundle(newer), bundle()).check()).outcome == release.MATCHES
    assert (await GitHub(bundle(newer), bundle()).check(running(commit="00" * 20))).outcome == release.NOT_COMPARED


async def test_statements_of_another_kind_are_not_verified():
    other = {"predicateType": "https://in-toto.io/attestation/release/v0.2", "subject": []}
    assert await GitHub(bundle(other, "tampered")).check() == release.ReleaseCheck(
        release.UNSIGNED, "GitHub holds no release statement for the compose hash")


@pytest.mark.parametrize("body", [b"", b"[]", b"{}", b'{"attestations": 1}', b'{"attestations": [{"bundle": null}]}',
                                  b'{"attestations": [{}]}', b"[" * 100_000,
                                  b'{"attestations": [{"bundle_url": "https://blob.example/1", "repository_id": 1}]}'])
async def test_an_answer_of_another_form_is_no_verdict(body):
    """The statements must be in the answer: nothing is fetched from a link in it."""
    github = GitHub()
    github.body = body
    assert (await github.check()).outcome == release.NOT_COMPARED


@pytest.mark.parametrize("path", [("predicateType",), ("predicate", "schema"), ("predicate", "release"), ("predicate", "tls"),
                                  ("predicate", "tls", HOST), ("predicate", "app", "compose_hash"), ("predicate", "os", "rtmr0"),
                                  ("predicate", "kms"), ("subject",)])
def test_every_part_of_a_statement_is_needed(path):
    for value in (None, "other", ...):
        document = statement()
        parent: Any = document
        for key in path[:-1]:
            parent = parent[key]
        if value is ...:
            del parent[path[-1]]
        else:
            parent[path[-1]] = value
        if path[-1] in (HOST, "rtmr0") and value == "other":
            continue  # a value of the right type: compared, not refused
        with pytest.raises(release.UnknownForm):
            release.read_statement(json.dumps(document).encode(), TAG, COMPOSE, HOST)


# --- lookups --------------------------------------------------------------------------------------------------------

async def test_a_hash_without_a_match_is_asked_again_ever_more_slowly():
    github = GitHub(status=404)
    for second in range(0, 7_200, 10):
        github.now = float(second)
        await github.check()
    assert len(github.asked) == 8  # at 0, 1, 3, 7, 15, 31, 61 and 91 minutes
    github.status, github.body, github.now = 200, answer(bundle()), 7_300.0
    assert (await github.check()).outcome == release.MATCHES  # RedPill signed it later


async def test_lookups_are_bounded_over_all_hashes():
    github = GitHub(status=404)
    for index in range(100):
        found = await github.check(running(compose_hash=f"{index:064x}"))
    assert len(github.asked) == release.LOOKUPS_PER_HOUR
    assert found == release.ReleaseCheck(release.NOT_COMPARED, "the release was not looked up: too many lookups in an hour")
    assert len(github.releases._workloads) == release.MAX_WORKLOADS
    github.now = 3_601.0
    assert (await github.check(running(compose_hash="ff" * 32))).outcome == release.UNSIGNED


async def test_the_lookup_goes_to_github_only_and_is_bounded(monkeypatch):
    seen: list[httpx.Request] = []

    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, content=b"x" * size)

    monkeypatch.setattr(release.httpx, "AsyncHTTPTransport", lambda verify: Transport())
    size = 10
    assert await release.fetch_statements(COMPOSE) == (200, b"x" * 10)
    await release.fetch_statements(COMPOSE)
    first, second = (request.url for request in seen)
    assert (first.host, first.path) == ("api.github.com", f"/repos/Dstack-TEE/private-ai-gateway/attestations/sha256:{COMPOSE}")
    assert first.params["fresh"] != second.params["fresh"]  # GitHub's cache mixes API versions
    assert "authorization" not in seen[0].headers and seen[0].headers["x-github-api-version"] == "2022-11-28"
    size = release.MAX_LOOKUP_BYTES + 1
    with pytest.raises(httpx.ReadError):
        await release.fetch_statements(COMPOSE)


# --- identity changes -----------------------------------------------------------------------------------------------

async def test_an_identity_change_is_accepted_named_and_reported_once(caplog):
    moved = running(compose_hash="11" * 32, app_id="99" * 20, os_image_hash="88" * 32)
    later = running(compose_hash="22" * 32, app_id="99" * 20, os_image_hash="88" * 32)
    github = GitHub()
    counted: list[dict[str, str]] = []
    with pytest.MonkeyPatch.context() as patch, caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        patch.setattr(release, "_count", lambda counter, **labels: counted.append(labels))
        for live, outcome in ((running(), release.MATCHES), (moved, release.MATCHES_NEW_IDENTITY),
                              (running(), release.MATCHES),  # a replica still on the old release
                              (moved, release.MATCHES_NEW_IDENTITY), (later, release.MATCHES)):
            github.body = answer(bundle(statement(live)))
            assert (await github.check(live)).outcome == outcome
    assert [record.getMessage() for record in caplog.records] == [
        "redpill identity change accepted with a signed release: "
        f"app_id {REFERENCE.app_id} -> {'99' * 20}; os_image_hash {REFERENCE.os_image_hash} -> {'88' * 32}"]
    assert caplog.records[0].levelno == logging.WARNING
    assert counted == [{"value": "app_id"}, {"value": "os_image_hash"}]


async def test_a_second_release_of_the_same_compose_file_can_change_the_identity(caplog):
    """The compose hash says nothing about the OS image, the app id or the KMS: each release is judged on its own."""
    moved = running(os_image_hash="88" * 32, registers={**REGISTERS, "mrtd": "a9" * 48})
    second = statement(moved, "gateway-stable-b")
    second["predicate"]["os"]["mrtd"] = "a9" * 48
    github = GitHub(bundle(), bundle(second, "gateway-stable-b"))
    counted: list[dict[str, str]] = []
    with pytest.MonkeyPatch.context() as patch, caplog.at_level(logging.INFO, logger="kubetee.redpill_receipts"):
        patch.setattr(release, "_count", lambda counter, **labels: counted.append(labels))
        for live, outcome in ((running(), release.MATCHES), (moved, release.MATCHES_NEW_IDENTITY),
                              (running(), release.MATCHES), (moved, release.MATCHES_NEW_IDENTITY)):
            assert (await github.check(live)).outcome == outcome
    assert [record.getMessage() for record in caplog.records] == [
        "redpill identity change accepted with a signed release: "
        f"os_image_hash {REFERENCE.os_image_hash} -> {'88' * 32}"]
    assert counted == [{"value": "os_image_hash"}] and github.releases._last.os_image_hash == "88" * 32
    assert github.asked == [COMPOSE]


async def test_another_firmware_measurement_of_the_same_os_image_is_no_identity_change(caplog):
    """An OS image lists two MRTDs, for a host that adds the firmware in one pass or two; RTMR0 is the machine's shape."""
    other = running(registers={**REGISTERS, "mrtd": "a9" * 48, "rtmr0": "b9" * 48})
    second = statement(other, "gateway-stable-b")
    second["predicate"]["os"].update(mrtd="a9" * 48, rtmr0="b9" * 48)
    github = GitHub(bundle(), bundle(second, "gateway-stable-b"))
    assert (await github.check()).reason == f"signed release {TAG}"
    assert await github.check(other) == release.ReleaseCheck(release.MATCHES, "signed release gateway-stable-b")
    assert not caplog.records


async def test_an_older_signed_release_is_a_match_like_any_other(caplog):
    """The limit the README states: nothing here says which release is the newest."""
    github = GitHub()
    for live, tag in ((running(), "gateway-stable-2030-01-02"), (running(compose_hash="11" * 32), "gateway-stable-2029-01-02")):
        github.body = answer(bundle(statement(live, tag), tag))
        assert await github.check(live) == release.ReleaseCheck(release.MATCHES, f"signed release {tag}")
    assert not caplog.records


async def test_an_unsigned_identity_change_is_not_accepted():
    github = GitHub(bundle())
    assert (await github.check(running(kms_root="02" + "00" * 32))).outcome == release.DIFFERS
    assert github.releases._last == REFERENCE


# --- the signer ----------------------------------------------------------------------------------------------------

KEY = ec.generate_private_key(ec.SECP256R1())
NOW = datetime.datetime(2030, 1, 2, tzinfo=datetime.UTC)
REPOSITORY = "https://github.com/Dstack-TEE/private-ai-gateway"
WORKFLOW = f"{REPOSITORY}/.github/workflows/gateway-release.yml"


def certificate(uri: str = f"{WORKFLOW}@refs/tags/{TAG}", *extra: tuple[str, bytes], **claims: str) -> x509.Certificate:
    """A certificate with the claims Sigstore's CA writes for a GitHub Actions run."""
    ref = uri.partition("@")[2]
    stated = {"8": "https://token.actions.githubusercontent.com", "9": uri, "12": REPOSITORY, "14": ref,
              "15": "1244047930", **{key.lstrip("n"): value for key, value in claims.items()}}
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    builder = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(KEY.public_key())
               .serial_number(1).not_valid_before(NOW).not_valid_after(NOW + datetime.timedelta(minutes=10))
               .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier(uri)]), critical=True))
    raw = [(f"1.3.6.1.4.1.57264.1.{key}", b"\x0c" + (bytes([len(value)]) if len(value) < 128 else b"\x81" + bytes([len(value)]))
            + value.encode()) for key, value in stated.items()]
    for oid, value in (*raw, *extra):
        builder = builder.add_extension(x509.UnrecognizedExtension(x509.ObjectIdentifier(oid), value), critical=False)
    return builder.sign(KEY, hashes.SHA256())


def test_the_release_workflow_at_a_stable_tag_is_the_accepted_signer():
    signer = release._AcceptedSigner()
    signer.verify(certificate())
    assert signer.tag == TAG


@pytest.mark.parametrize("cert", [
    certificate(f"{WORKFLOW}@refs/heads/main"),  # how the 2026-12-07 release was signed
    certificate(f"{WORKFLOW}@refs/heads/gateway-stable-1"),
    certificate(f"{WORKFLOW}@refs/tags/gateway-preview-2030-01-02"),
    certificate(f"{WORKFLOW}@refs/tags/gateway-stable-1/../../x"),
    certificate(f"{REPOSITORY}/.github/workflows/other.yml@refs/tags/{TAG}"),
    certificate(f"{WORKFLOW.replace('Dstack-TEE', 'someone')}@refs/tags/{TAG}"),
    certificate(n8="https://accounts.example"), certificate(n12=REPOSITORY + "2"), certificate(n15="1"),
    certificate(n14="refs/heads/main"), certificate(n9=f"{WORKFLOW}@refs/heads/main"),
])
def test_every_other_signer_is_refused(cert):
    signer = release._AcceptedSigner()
    with pytest.raises(release.SignerRefused):
        signer.verify(cert)
    assert signer.tag == ""


# --- the trust root --------------------------------------------------------------------------------------------------

def test_a_bundle_names_the_sigstore_key_this_image_lacks():
    logs, certificate_logs, authorities = release._known_keys()
    log, certificate_log, authority = sorted(logs)[0], sorted(certificate_logs)[0], sorted(authorities)[0]

    def signed(tlog: str = log, ctlog: bytes = certificate_log, issuer: bytes = authority) -> dict[str, Any]:
        stamp = b"\0" + ctlog + bytes(8) + b"\0\0" + b"\x04\x03" + b"\0\x02ab"
        listed = (len(stamp) + 2).to_bytes(2, "big") + len(stamp).to_bytes(2, "big") + stamp
        cert = certificate(f"{WORKFLOW}@refs/tags/{TAG}",
                           ("1.3.6.1.4.1.11129.2.4.2", b"\x04" + bytes([len(listed)]) + listed),
                           ("2.5.29.35", b"\x30" + bytes([len(issuer) + 2]) + b"\x80" + bytes([len(issuer)]) + issuer))
        raw = base64.b64encode(cert.public_bytes(release_encoding())).decode()
        return {"verificationMaterial": {"certificate": {"rawBytes": raw}, "tlogEntries": [{"logId": {"keyId": tlog}}]}}

    assert release.unknown_key(signed()) is None
    assert release.unknown_key(signed(tlog="AAAA")) == "transparency log"
    assert release.unknown_key(signed(ctlog=bytes(32))) == "certificate log"
    assert release.unknown_key(signed(issuer=bytes(20))) == "certificate authority"


def release_encoding() -> Any:
    from cryptography.hazmat.primitives.serialization import Encoding
    return Encoding.DER


def test_the_library_loads_with_the_shipped_trust_root_and_refuses_what_is_not_a_bundle():
    release.assert_library()
    with pytest.raises(release.SignatureInvalid):
        release.verify_bundle({"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json"})


def test_a_missing_trust_root_stops_enforce_at_start(monkeypatch, tmp_path):
    pytest.importorskip("sigstore")
    release._verifier.cache_clear()
    monkeypatch.setattr(release, "TRUST_ROOT", tmp_path / "absent.json")
    try:
        with pytest.raises(RuntimeError, match="trust root does not load"):
            release.assert_library()
    finally:
        monkeypatch.undo()
        release._verifier.cache_clear()


# --- in the attestation refresh, and before a request is sent ------------------------------------------------------

@pytest.fixture
def workload() -> evidence.Workload:
    live = running()
    return evidence.Workload(app_id=live.app_id, compose_hash=live.compose_hash, os_image_hash=live.os_image_hash,
                             kms_root=live.kms_root, commit=live.commit, kms_ca=live.kms_ca, images=live.images)


async def test_check_release_compares_what_the_evidence_and_the_quote_say(monkeypatch, workload):
    github = GitHub(bundle())
    monkeypatch.setattr(receipts, "_releases", github.releases)
    assert await receipts.check_release(workload, REGISTERS, frozenset({TLS})) == receipts.ReleaseCheck(
        receipts.RELEASE_MATCHES, f"signed release {TAG}")
    assert (await receipts.check_release(workload, {**REGISTERS, "mrtd": "00"}, frozenset({TLS}))).outcome == release.DIFFERS
    assert await receipts.check_release(None, REGISTERS, frozenset({TLS})) is receipts.RELEASE_NOT_YET_CHECKED

    async def broken(_: Any) -> Any:
        raise RuntimeError("secret text")
    monkeypatch.setattr(github.releases, "check", broken)
    assert await receipts.check_release(workload, REGISTERS, frozenset({TLS})) == receipts.ReleaseCheck(
        receipts.RELEASE_NOT_COMPARED, "release check failed (RuntimeError)")


RECORDED = Path(__file__).resolve().parent / "fixtures/redpill_gateway_release"


def signed_tag(one: Any) -> tuple[str, bytes]:
    """The tag the real certificate names. CI verifies the signature itself: kubetee_sigstore_trust_root.py prove."""
    names = release._certificate(one["verificationMaterial"]["certificate"]["rawBytes"]).extensions
    uri, = names.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.UniformResourceIdentifier)
    return uri.rsplit("/", 1)[1], base64.b64decode(one["dsseEnvelope"]["payload"])


async def test_redpills_recorded_gateway_is_the_release_redpill_signed(monkeypatch):
    """Real evidence against the real statement: a value the two write differently fails here, not in production."""
    exchange = json.loads((RECORDED / "exchange.json").read_text())
    gateway = receipts.verify_attestation((RECORDED / "attestation.json").read_bytes(), exchange["nonce"],
                                          exchange["received_at"])
    report = gateway.raw_quote[48:]
    registers = {"mrtd": report[136:184].hex(), "mrconfigid": report[184:232].hex(),
                 **{f"rtmr{i}": report[328 + 48 * i:376 + 48 * i].hex() for i in range(4)}}
    found = await receipts.check_evidence(gateway.document, registers)
    assert found.outcome == receipts.EVIDENCE_CONSISTENT, found.reason
    asked: list[str] = []

    async def recorded(compose_hash: str) -> tuple[int, bytes]:
        asked.append(compose_hash)
        return 200, (RECORDED / "statements.json").read_bytes()
    monkeypatch.setattr(receipts, "_releases", release.Releases(HOST, fetch=recorded, verify=signed_tag))
    assert await receipts.check_release(found.workload, registers, gateway.tls_spki_sha256) == receipts.ReleaseCheck(
        receipts.RELEASE_MATCHES, f"signed release {exchange['release']}")
    assert asked == [exchange["compose_hash"]]


def test_every_release_outcome_has_one_request_outcome_and_only_a_match_passes():
    outcomes = {name: receipts._REQUEST_OUTCOMES[name] for name in (
        release.MATCHES, release.MATCHES_NEW_IDENTITY, release.DIFFERS, release.UNSIGNED, release.NOT_COMPARED)}
    assert {name for name, outcome in outcomes.items() if outcome in receipts.PASSES} == release.ACCEPTED
    assert set(receipts.RELEASE_PASSES) == release.ACCEPTED and set(outcomes.values()) <= set(receipts.OUTCOMES)
    assert outcomes[release.MATCHES_NEW_IDENTITY].endswith("identity_changed")
    assert outcomes[release.NOT_COMPARED].endswith("workload_not_compared")


def attested(check: receipts.ReleaseCheck, at: float) -> receipts.GatewayAttestation:
    return receipts.GatewayAttestation(
        keyset_digest="sha256:00", receipt_keys={}, tls_spki_sha256=frozenset({TLS}), not_after=10**10, attested_at=at,
        valid_until=at + 300, document={}, quote=receipts.NOT_YET_CHECKED, release=check)


@pytest.fixture
def gateway(monkeypatch):
    """An attestation cache whose release check gives ``state["outcome"]``; ``state["fetched"]`` counts attestations."""
    state: dict[str, Any] = {"now": 0.0, "outcome": release.DIFFERS, "fetched": 0, "down": False}

    async def fetch(_: str) -> bytes:
        state["fetched"] += 1
        if state["down"]:
            raise receipts.Rejected("attestation_failed", "attestation fetch failed (ConnectError)")
        return b""

    async def quote(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "text")

    async def consistent(*_: Any) -> receipts.EvidenceCheck:
        return receipts.EvidenceCheck(receipts.EVIDENCE_CONSISTENT, "text")

    async def compared(*_: Any) -> receipts.ReleaseCheck:
        return receipts.ReleaseCheck(state["outcome"], "text")

    monkeypatch.setattr(receipts, "verify_attestation", lambda body, nonce, now: attested(receipts.RELEASE_NOT_YET_CHECKED, now))
    monkeypatch.setattr(receipts, "check_evidence", consistent)
    monkeypatch.setattr(receipts, "check_release", compared)
    cache = receipts.AttestationCache(fetch=fetch, clock=lambda: state["now"], quote_check=quote)
    monkeypatch.setattr(receipts, "ATTESTATIONS", cache)
    return cache, state


async def test_a_known_refusal_lasts_until_a_new_attestation_passes(gateway):
    cache, state = gateway
    assert await cache.known_refusal() is None and state["fetched"] == 0  # nothing known: nothing fetched either
    await cache.get()
    assert await cache.known_refusal() == (receipts.WORKLOAD_DIFFERS, "text")
    state["now"], state["down"] = 61.0, True
    assert (await cache.known_refusal())[0] == "attestation_failed"
    state["now"] = 1_000.0
    assert (await cache.known_refusal())[0] == "attestation_failed"  # still refused after the bad value is gone
    state.update(now=2_000.0, down=False, outcome=release.MATCHES)
    assert await cache.known_refusal() is None
    fetched = state["fetched"]
    assert await cache.known_refusal() is None and state["fetched"] == fetched


@pytest.mark.parametrize("error", [TypeError("private text"), OverflowError("private text"), RecursionError()])
async def test_an_attestation_no_check_foresaw_is_a_failure_like_any_other(gateway, monkeypatch, error):
    cache, state = gateway
    await cache.get()
    failures, state["now"] = receipts.refresh_failure_count(), 1_000.0

    def broken(*_: Any) -> Any:
        raise error
    monkeypatch.setattr(receipts, "verify_attestation", broken)
    for _ in range(3):
        assert await cache.known_refusal() == (
            "attestation_failed", f"attestation check failed ({type(error).__name__})")
    assert state["fetched"] == 2 and receipts.refresh_failure_count() == failures + 1  # then a pause, as after any failure


@pytest.mark.parametrize("enforce", [True, False])
@pytest.mark.parametrize("stream", [True, False])
async def test_enforce_sends_nothing_to_a_gateway_known_not_to_match(gateway, monkeypatch, enforce, stream):
    cache, _ = gateway
    await cache.get()
    sent: list[httpx.Request] = []
    recorded: list[tuple[Any, str, str]] = []

    async def upstream(self: Any, request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(400, content=b"{}", request=request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    monkeypatch.setattr(receipts, "record", lambda *line: recorded.append(line))
    transport = receipts.ReceiptCapturingTransport(api_key="k", enforce=enforce)
    async with httpx.AsyncClient(transport=transport, base_url=receipts.ORIGIN) as http:
        response = await http.post("/v1/chat/completions", json={"model": "z-ai/glm-5.3", "stream": stream})
    if not enforce:
        assert response.status_code == 400 and len(sent) == 1
        return
    assert response.status_code == 502 and sent == [] and response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["code"] == "upstream_attestation_unverified"
    assert recorded == [("z-ai/glm-5.3", receipts.WORKLOAD_DIFFERS, "text; refused before it was sent")]
