# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""``X-KubeTEE-Evidence-Format: compact``: evidence headers a client with small header limits can read.

``X-KubeTEE-Attestation-SNP`` is one value of about 26,000 characters. aiohttp refuses a header value above
8,190 bytes in its default settings and the client loses the whole answer. A client that sends the request header
gets the same evidence in several headers of at most ``PART_CHARS`` characters; every other client gets today's
headers byte for byte.

The requests here go through the real proxy app under uvicorn on loopback, to a real aiohttp client with default
settings. The attestation agent is replaced by one that signs its report with a throwaway key under a throwaway
three-certificate chain of AMD's shape, so the client's checks (chain, report signature, nonce binding, key
possession) run for real. ``read_snp`` and ``read_value`` are what a client has to do; they are written from the
format's description, not with the module's code.
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ["KUBETEE_TEE"] = "snp"
os.environ.pop("KUBETEE_RUNTIME_CLASS", None)

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
FIXTURE = Path(__file__).with_name("fixtures") / "kubetee" / "snp-evidence.json"
sys.path.insert(0, str(OVERLAY))

import kubetee_privacy  # noqa: E402

kubetee_privacy.install_on_import()

import kubetee_attestation as att  # noqa: E402
import kubetee_evidence_format as fmt  # noqa: E402

import aiohttp  # noqa: E402
import uvicorn  # noqa: E402
from multidict import CIMultiDict  # noqa: E402
from cryptography import x509  # noqa: E402
from cryptography.exceptions import InvalidSignature  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.utils import (  # noqa: E402
    decode_dss_signature,
    encode_dss_signature,
)
from cryptography.x509.oid import NameOID  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
SERVED = "unit-served-tee"
NONCE = "ab" * 32
FORMAT = "X-KubeTEE-Evidence-Format"
AIOHTTP_VALUE_LIMIT = 8190
SNP = "X-KubeTEE-Attestation-SNP"
BACKEND = "X-KubeTEE-Backend-Evidence"
PSS = padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=48)

# Every X-KubeTEE-* header a client gets today with a nonce and a proof request, on a row of the gateway's own.
TODAYS_EVIDENCE_HEADERS = {
    "x-kubetee-nonce",
    "x-kubetee-attestation-tee",
    "x-kubetee-runtime-class",
    "x-kubetee-report-data-input",
    "x-kubetee-attestation-report-data",
    "x-kubetee-attestation-snp",
    "x-kubetee-attestation-snp-encoding",
    "x-kubetee-binding-version",
    "x-kubetee-binding-statement",
    "x-kubetee-binding-keyset-digest",
    "x-kubetee-key-possession-input",
    "x-kubetee-key-possession-alg",
    "x-kubetee-key-possession-signature",
}


# --- What a client does ------------------------------------------------------------------------------------------


class Refused(Exception):
    """The client does not accept these headers as evidence."""


def _b64url(value: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value) or len(value) % 4 == 1:
        raise Refused("not base64url")
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def read_snp(headers) -> tuple[bytes, list[tuple[str, bytes]]]:
    """The raw report and the certificates of a compact answer, or Refused."""
    if headers.get(f"{SNP}-Encoding") != "base64url-parts":
        raise Refused("not the compact encoding")
    report = _b64url(headers.get(f"{SNP}-Report") or "")
    if len(report) != 1184:
        raise Refused("report length")
    listed = headers.get(f"{SNP}-Certs") or ""
    labels = [] if listed == "none" else listed.split(",")
    if f"{SNP}-Cert-{len(labels) + 1}" in headers:
        raise Refused("certificate list")
    return report, [
        (label, _b64url(headers.get(f"{SNP}-Cert-{index}") or "")) for index, label in enumerate(labels, start=1)
    ]


def read_value(headers, name: str) -> str:
    """A value that may have been sent in parts: the exact value today's header has, or Refused."""
    announced = headers.get(f"{name}-Parts")
    if announced is None:
        if name not in headers:
            raise Refused("absent")
        return headers[name]
    found = re.fullmatch(r"([2-9]);sha256=([0-9a-f]{64})", announced)
    if found is None or name in headers:
        raise Refused("part list")
    count = int(found[1])
    parts = [headers.get(f"{name}-Part-{index}") for index in range(1, count + 1)]
    if None in parts or f"{name}-Part-{count + 1}" in headers:
        raise Refused("part count")
    value = "".join(parts)
    if hashlib.sha256(value.encode("latin-1")).hexdigest() != found[2]:
        raise Refused("part digest")
    return value


def verify_snp(headers, nonce: str, root_key) -> None:
    """Chain to the pinned root, report signature, nonce binding, key possession. Raises Refused."""
    report, certs = read_snp(headers)
    if [label for label, _ in certs] != ["VCEK", "ASK", "ARK"]:
        raise Refused("chain is not complete")
    try:
        leaf, intermediate, root = (x509.load_der_x509_certificate(der) for _, der in certs)
    except ValueError as error:
        raise Refused("certificate does not parse") from error
    try:
        root_key.verify(root.signature, root.tbs_certificate_bytes, PSS, hashes.SHA384())
        root_key.verify(intermediate.signature, intermediate.tbs_certificate_bytes, PSS, hashes.SHA384())
        intermediate.public_key().verify(leaf.signature, leaf.tbs_certificate_bytes, PSS, hashes.SHA384())
        r, s = (int.from_bytes(report[start : start + 72], "little") for start in (0x2A0, 0x2E8))
        leaf.public_key().verify(encode_dss_signature(r, s), report[:0x2A0], ec.ECDSA(hashes.SHA384()))

        statement = json.loads(headers["X-KubeTEE-Binding-Statement"])
        if statement["nonce"] != nonce:
            raise Refused("another nonce")
        pkix = _b64url(statement["pkix_pubkey_b64url"])
        framed = b"".join(
            len(part).to_bytes(8, "big") + part
            for part in (pkix, bytes.fromhex(nonce), statement["context"].encode())
        )
        expected = hashlib.sha384(b"kubetee.attestation.v2/ReportDataForKeyWithContext" + framed).digest() + bytes(16)
        if report[0x50:0x90] != expected:
            raise Refused("report is not bound to the nonce")
        serialization.load_der_public_key(pkix).verify(
            base64.b64decode(headers["X-KubeTEE-Key-Possession-Signature"]), expected, ec.ECDSA(hashes.SHA256())
        )
    except InvalidSignature as error:
        raise Refused("signature") from error


# --- A throwaway chip and its chain ------------------------------------------------------------------------------


def _certificate(subject: str, key, issuer: str, issuer_key) -> bytes:
    def name(common: str) -> x509.Name:
        return x509.Name(
            [
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "KubeTEE unit test, not AMD"),
                x509.NameAttribute(NameOID.COMMON_NAME, common),
            ]
        )

    return (
        x509.CertificateBuilder()
        .subject_name(name(subject))
        .issuer_name(name(issuer))
        .public_key(key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC))
        .not_valid_after(datetime.datetime(2051, 1, 1, tzinfo=datetime.UTC))
        .sign(issuer_key, hashes.SHA384(), rsa_padding=PSS)
        .public_bytes(serialization.Encoding.DER)
    )


class Chip:
    """An attestation agent whose report is signed under its own chain."""

    def __init__(self) -> None:
        self.root, self.intermediate = (
            rsa.generate_private_key(public_exponent=65537, key_size=4096) for _ in range(2)
        )
        self.leaf = ec.generate_private_key(ec.SECP384R1())
        self.chain = [
            {"cert_type": "VCEK", "data": list(_certificate("VCEK", self.leaf.public_key(), "ASK", self.intermediate))},
            {"cert_type": "ASK", "data": list(_certificate("ASK", self.intermediate.public_key(), "ARK", self.root))},
            {"cert_type": "ARK", "data": list(_certificate("ARK", self.root.public_key(), "ARK", self.root))},
        ]
        self.template = json.loads(FIXTURE.read_text())["attestation_report"]
        self.served: list[dict] = []

    async def evidence(self, runtime_data: str) -> dict:
        report = json.loads(json.dumps(self.template))
        report["report_data"] = list(base64.urlsafe_b64decode(runtime_data + "=" * (-len(runtime_data) % 4)))
        report["signature"] = {"r": [0] * 72, "s": [0] * 72}
        body = att._snp_raw_report(report)[:0x2A0]
        r, s = decode_dss_signature(self.leaf.sign(body, ec.ECDSA(hashes.SHA384())))
        report["signature"] = {"r": list(r.to_bytes(72, "little")), "s": list(s.to_bytes(72, "little"))}
        document = {"attestation_report": report, "cert_chain": self.chain}
        self.served.append(json.loads(json.dumps(document)))
        return document


@pytest.fixture(scope="module")
def chip():
    return Chip()


@pytest.fixture(scope="module")
def server():
    """The real proxy app under uvicorn, on a loopback port, in its own thread."""
    config = uvicorn.Config(proxy_server.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not instance.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert instance.started
    yield f"http://127.0.0.1:{instance.servers[0].sockets[0].getsockname()[1]}"
    instance.should_exit = True
    thread.join(timeout=10)


class Limiter:
    def __init__(self) -> None:
        self.calls = 0

    def check(self, key: str) -> tuple[bool, float]:
        self.calls += 1
        return True, 0.0


@pytest.fixture
def gateway(monkeypatch, tmp_path, chip, server):
    tls_key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "llm.kubetee.ai")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(tls_key.public_key())
        .serial_number(1)
        .not_valid_before(datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC))
        .not_valid_after(datetime.datetime(2051, 1, 1, tzinfo=datetime.UTC))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("llm.kubetee.ai")]), critical=False)
        .sign(tls_key, hashes.SHA256())
    )
    (tmp_path / "tls.crt").write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    monkeypatch.setattr(att, "_TLS_CERT_PATH", str(tmp_path / "tls.crt"))
    monkeypatch.setattr(att, "_aa_get_evidence", chip.evidence)
    limiter = Limiter()
    monkeypatch.setattr(att, "_fresh_mint_limiter", limiter)
    backend: dict[str, str] = {}

    async def backend_headers(data, litellm_call_info, **_):
        return dict(backend)

    monkeypatch.setattr(att, "_backend_identity_headers", backend_headers)
    router = Router(
        model_list=[
            {
                "model_name": SERVED,
                "litellm_params": {"model": "openai/unit-model", "api_key": "sk-unit-test-backend",
                                   "num_retries": 0, "mock_response": "hi"},
                "model_info": {"id": "served-row", "tags": ["tee"]},
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [att.kubetee_attestation_logger])
    chip.served.clear()
    return {"url": server, "backend": backend, "limiter": limiter, "chip": chip}


async def _call(gateway, headers: dict[str, str], *, stream: bool = False, **session):
    """One chat call with an aiohttp client; ``session`` stays empty for a client with default settings."""
    body = {"model": SERVED, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": stream}
    async with aiohttp.ClientSession(**session) as client:
        async with client.post(
            f"{gateway['url']}/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}", **headers}
        ) as response:
            return response.status, response.headers, await response.text()


# --- Clients of today --------------------------------------------------------------------------------------------


async def test_todays_format_does_not_pass_a_default_aiohttp_client(gateway):
    """The problem itself. If this stops failing, aiohttp's limit has changed and the format can be reviewed."""
    with pytest.raises(aiohttp.ClientError, match=str(AIOHTTP_VALUE_LIMIT)):
        await _call(gateway, {"X-KubeTEE-Nonce": NONCE})


@pytest.mark.parametrize("asked", [{}, {FORMAT: ""}, {FORMAT: "  "}], ids=["absent", "empty", "whitespace only"])
async def test_a_client_that_asks_for_nothing_new_gets_todays_headers_byte_for_byte(gateway, asked):
    gateway["backend"][BACKEND] = "e" * 15810

    status, headers, text = await _call(gateway, {"X-KubeTEE-Nonce": NONCE, **asked}, max_field_size=65536)

    assert status == 200, text
    names = {name.lower() for name in headers if name.lower().startswith("x-kubetee-")}
    assert names - {"x-kubetee-provider", BACKEND.lower()} == TODAYS_EVIDENCE_HEADERS
    (served,) = gateway["chip"].served
    raw = att._snp_raw_report(served["attestation_report"])
    document = {
        "attestation_report": served["attestation_report"],
        "cert_chain": served["cert_chain"],
        "raw_report": base64.b64encode(raw).decode(),
        "raw_report_len": 1184,
        "raw_report_sha256": hashlib.sha256(raw).hexdigest(),
        "schema": "kubetee.snp-evidence/1",
    }
    text_form = json.dumps(document, separators=(",", ":"), sort_keys=True).encode()
    assert headers[SNP] == base64.urlsafe_b64encode(text_form).decode().rstrip("=")
    assert headers[f"{SNP}-Encoding"] == "base64url-json"
    assert headers[BACKEND] == "e" * 15810


async def test_the_new_header_alone_asks_for_no_evidence(gateway):
    status, headers, _ = await _call(gateway, {FORMAT: "compact"})

    assert status == 200
    assert {n.lower() for n in headers if n.lower().startswith("x-kubetee-")} <= {"x-kubetee-provider"}
    assert gateway["chip"].served == []


# --- The compact form --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("asked", ["compact", " Compact "])
async def test_a_default_aiohttp_client_reads_the_answer_and_verifies_the_evidence(gateway, stream, asked):
    status, headers, text = await _call(gateway, {"X-KubeTEE-Nonce": NONCE, FORMAT: asked}, stream=stream)

    assert status == 200, text
    assert "hi" in text
    verify_snp(headers, NONCE, gateway["chip"].root.public_key())
    report, certs = read_snp(headers)
    (served,) = gateway["chip"].served
    assert report == att._snp_raw_report(served["attestation_report"])
    assert certs == [(c["cert_type"], bytes(c["data"])) for c in served["cert_chain"]]
    names = {name.lower() for name in headers if name.lower().startswith("x-kubetee-")}
    assert TODAYS_EVIDENCE_HEADERS - names == {SNP.lower()}
    assert max(len(value) for value in headers.values()) <= fmt.PART_CHARS


async def test_backend_evidence_arrives_in_parts_that_join_to_todays_value(gateway):
    value = base64.urlsafe_b64encode(hashlib.shake_256(b"backend").digest(11857)).decode().rstrip("=")
    assert len(value) == 15810  # the size of a TDX backend's evidence
    gateway["backend"].update({BACKEND: value, f"{BACKEND}-Tee": "tdx"})

    status, headers, text = await _call(gateway, {"X-KubeTEE-Proof": "1", FORMAT: "compact"})

    assert status == 200, text
    assert headers[f"{BACKEND}-Parts"].startswith("3;")
    assert read_value(headers, BACKEND) == value
    assert headers[f"{BACKEND}-Tee"] == "tdx"
    assert gateway["chip"].served == []


async def test_a_chain_amd_could_not_complete_is_announced_as_empty(gateway, monkeypatch):
    monkeypatch.setattr(gateway["chip"], "chain", [])
    monkeypatch.setattr(att, "_snp_cert_chain_augment", lambda report, chain: chain)

    status, headers, _ = await _call(gateway, {"X-KubeTEE-Nonce": NONCE, FORMAT: "compact"})

    assert status == 200
    assert headers[f"{SNP}-Certs"] == "none"
    assert read_snp(headers)[1] == []
    with pytest.raises(Refused, match="chain is not complete"):
        verify_snp(headers, NONCE, gateway["chip"].root.public_key())


@pytest.mark.parametrize("value", ["json", "compact2", "compact, compact", "none"])
@pytest.mark.parametrize("evidence", [{"X-KubeTEE-Nonce": NONCE}, {"X-KubeTEE-Proof": "1"}, {}],
                         ids=["nonce", "proof", "no evidence asked"])
async def test_an_unknown_format_is_refused_before_the_model_runs(gateway, value, evidence):
    status, headers, text = await _call(gateway, {**evidence, FORMAT: value})

    assert status == 400, text
    error = json.loads(text)["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == FORMAT
    assert "compact" in error["message"]
    assert gateway["limiter"].calls == 0
    assert gateway["chip"].served == []
    assert SNP not in headers


async def test_evidence_that_does_not_fit_the_format_is_withheld_not_cut(gateway, monkeypatch):
    chain = [*gateway["chip"].chain, {"cert_type": "a b", "data": [1, 2, 3]}]
    monkeypatch.setattr(gateway["chip"], "chain", chain)

    status, headers, text = await _call(gateway, {"X-KubeTEE-Nonce": NONCE, FORMAT: "compact"})

    assert status == 200, text
    names = {n.lower() for n in headers if n.lower().startswith("x-kubetee-")}
    assert names - {"x-kubetee-provider"} == {"x-kubetee-attestation-error"}
    assert "/v1/attestation" in headers["X-KubeTEE-Attestation-Error"]


# --- A client refuses what is not the evidence of its request ----------------------------------------------------


def _flip(value: str) -> str:
    middle = len(value) // 2
    return value[:middle] + ("A" if value[middle] != "A" else "B") + value[middle + 1 :]


CHANGES = {
    "report changed": lambda h, other: h.update({f"{SNP}-Report": _flip(h[f"{SNP}-Report"])}),
    "report cut": lambda h, other: h.update({f"{SNP}-Report": h[f"{SNP}-Report"][:-4]}),
    "report missing": lambda h, other: h.pop(f"{SNP}-Report"),
    "report of another answer": lambda h, other: h.update({f"{SNP}-Report": other[f"{SNP}-Report"]}),
    "certificate changed": lambda h, other: h.update({f"{SNP}-Cert-1": _flip(h[f"{SNP}-Cert-1"])}),
    "certificate cut": lambda h, other: h.update({f"{SNP}-Cert-2": h[f"{SNP}-Cert-2"][:-4]}),
    "certificate missing": lambda h, other: h.pop(f"{SNP}-Cert-3"),
    "certificate not listed": lambda h, other: h.update({f"{SNP}-Cert-4": h[f"{SNP}-Cert-3"]}),
    "certificates swapped": lambda h, other: h.update(
        {f"{SNP}-Cert-1": h[f"{SNP}-Cert-2"], f"{SNP}-Cert-2": h[f"{SNP}-Cert-1"]}
    ),
    "list shortened": lambda h, other: h.update({f"{SNP}-Certs": "VCEK,ASK"}),
    "list emptied": lambda h, other: h.update({f"{SNP}-Certs": "none"}),
    "statement of another answer": lambda h, other: h.update(
        {"X-KubeTEE-Binding-Statement": other["X-KubeTEE-Binding-Statement"]}
    ),
}


async def test_changed_cut_or_mixed_parts_are_refused(gateway):
    root = gateway["chip"].root.public_key()
    _, headers, _ = await _call(gateway, {"X-KubeTEE-Nonce": NONCE, FORMAT: "compact"})
    _, other, _ = await _call(gateway, {"X-KubeTEE-Nonce": "cd" * 32, FORMAT: "compact"})
    verify_snp(headers, NONCE, root)
    verify_snp(other, "cd" * 32, root)

    for label, change in CHANGES.items():
        changed = CIMultiDict(headers)
        verify_snp(changed, NONCE, root)
        change(changed, other)
        with pytest.raises(Refused):
            verify_snp(changed, NONCE, root)
            pytest.fail(f"accepted: {label}")
    with pytest.raises(Refused):
        verify_snp(headers, "cd" * 32, root)


# --- The format itself, without a request ------------------------------------------------------------------------


def _shorten(headers: dict[str, str]) -> dict[str, str]:
    return fmt.shorten(headers, {FORMAT: "compact"})


def _snp_header(report: bytes, chain: list[tuple[str, bytes]]) -> dict[str, str]:
    document = {
        "schema": "kubetee.snp-evidence/1",
        "raw_report": base64.b64encode(report).decode(),
        "cert_chain": [{"cert_type": label, "data": list(der)} for label, der in chain],
    }
    value = base64.urlsafe_b64encode(json.dumps(document).encode()).decode().rstrip("=")
    return {SNP: value, f"{SNP}-Encoding": "base64url-json"}


async def test_the_real_certificate_sizes_leave_room():
    """Genoa's certificates are 1,366, 1,677 and 1,639 bytes; a report is 1,184."""
    out = _shorten(_snp_header(bytes(1184), [("VCEK", bytes(1366)), ("ASK", bytes(1677)), ("ARK", bytes(1639))]))

    assert {name: len(value) for name, value in out.items()} == {
        f"{SNP}-Encoding": 15,
        f"{SNP}-Report": 1579,
        f"{SNP}-Certs": 12,
        f"{SNP}-Cert-1": 1822,
        f"{SNP}-Cert-2": 2236,
        f"{SNP}-Cert-3": 2186,
    }


@pytest.mark.parametrize("length, parts", [
    (fmt.PART_CHARS, None),
    (fmt.PART_CHARS + 1, 2),
    (AIOHTTP_VALUE_LIMIT, 2),
    (AIOHTTP_VALUE_LIMIT + 1, 2),
    (2 * fmt.PART_CHARS, 2),
    (2 * fmt.PART_CHARS + 1, 3),
    (24000, 4),
])
async def test_a_long_value_is_split_at_the_part_size(length, parts):
    value = (hashlib.sha256(b"x").hexdigest() * (length // 64 + 1))[:length]

    out = _shorten({BACKEND: value, "X-KubeTEE-Provider": "kubetee"})

    assert out["X-KubeTEE-Provider"] == "kubetee"
    assert max(map(len, out.values())) <= fmt.PART_CHARS
    assert read_value(out, BACKEND) == value
    if parts is None:
        assert out == {BACKEND: value, "X-KubeTEE-Provider": "kubetee"}
    else:
        assert out[f"{BACKEND}-Parts"].startswith(f"{parts};")


async def test_a_part_never_starts_or_ends_with_a_space():
    """HTTP drops spaces around a header value, so a part that had one would not join to the same value."""
    value = "a" * (fmt.PART_CHARS - 2) + "    " + "b" * 50

    out = _shorten({"X-KubeTEE-Attestation-Event-Log": value})

    parts = [v for name, v in out.items() if "-Part-" in name]
    assert parts == [part.strip() for part in parts]
    assert read_value(out, "X-KubeTEE-Attestation-Event-Log") == value


@pytest.mark.parametrize("change", ["cut", "changed", "missing", "swapped", "one more", "whole value too"])
async def test_backend_parts_that_are_not_the_value_are_refused(change):
    out = _shorten({BACKEND: hashlib.shake_256(b"b").hexdigest(7905)})
    assert read_value(out, BACKEND)
    one, two = f"{BACKEND}-Part-1", f"{BACKEND}-Part-2"
    if change == "cut":
        out[two] = out[two][:-1]
    elif change == "changed":
        out[one] = _flip(out[one])
    elif change == "missing":
        del out[two]
    elif change == "swapped":
        out[one], out[two] = out[two], out[one]
    elif change == "one more":
        out[f"{BACKEND}-Part-4"] = "a"
    else:
        out[BACKEND] = "a"

    with pytest.raises(Refused):
        read_value(out, BACKEND)


REAL_CHAIN = [("VCEK", bytes(1366)), ("ASK", bytes(1677)), ("ARK", bytes(1639))]
MALFORMED = {
    "not base64": {SNP: "%%%", f"{SNP}-Encoding": "base64url-json"},
    "not JSON": {SNP: "AAAA", f"{SNP}-Encoding": "base64url-json"},
    "another encoding": {**_snp_header(bytes(1184), REAL_CHAIN), f"{SNP}-Encoding": "other"},
    "no encoding": {SNP: _snp_header(bytes(1184), REAL_CHAIN)[SNP]},
    "short report": _snp_header(bytes(1183), REAL_CHAIN),
    "label with a comma": _snp_header(bytes(1184), [("VCEK,ASK", b"a")]),
    "label none": _snp_header(bytes(1184), [("none", b"a")]),
    "empty certificate": _snp_header(bytes(1184), [("VCEK", b"")]),
    "certificate over the part size": _snp_header(bytes(1184), [("VCEK", bytes(4501))]),
    "nine certificates": _snp_header(bytes(1184), [(f"C{i}", b"a") for i in range(9)]),
    "value over nine parts": {BACKEND: "a" * (9 * fmt.PART_CHARS + 1)},
}


@pytest.mark.parametrize("headers", list(MALFORMED.values()), ids=list(MALFORMED))
async def test_what_the_format_cannot_carry_raises(headers):
    with pytest.raises(ValueError, match="compact evidence"):
        _shorten(headers)


async def test_an_unknown_format_is_never_answered_with_the_default_one():
    with pytest.raises(ValueError, match="compact evidence"):
        fmt.shorten({"X-KubeTEE-Provider": "kubetee"}, {FORMAT: "json"})


async def test_the_headers_of_other_clients_are_the_same_object():
    headers = {BACKEND: "a" * 20000}

    for request_headers in ({}, None, {FORMAT: ""}, {"x-kubetee-nonce": NONCE}):
        assert fmt.shorten(headers, request_headers) is headers


# --- The limit this is about -------------------------------------------------------------------------------------


@pytest.mark.parametrize("length, accepted", [(AIOHTTP_VALUE_LIMIT, True), (AIOHTTP_VALUE_LIMIT + 1, False)])
async def test_aiohttp_accepts_a_value_at_its_limit_and_refuses_one_byte_more(length, accepted):
    async def answer(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\nX-Long: " + b"a" * length + b"\r\n\r\nok")
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(answer, "127.0.0.1", 0) as listener:
        url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}/"
        async with aiohttp.ClientSession() as client:
            if accepted:
                async with client.get(url) as response:
                    assert len(response.headers["X-Long"]) == length
            else:
                with pytest.raises(aiohttp.ClientError, match=str(AIOHTTP_VALUE_LIMIT)):
                    await client.get(url)
