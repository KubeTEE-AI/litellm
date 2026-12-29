# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""In-guest ACME issuance for the gateway's serving key (kubetee_acme).

The CA is a fake injected as the transport: it verifies every request's JWS
under the account key, enforces the dns-persist-01 flow, and signs the CSR's
own public key with a test CA, so these tests exercise the real protocol code
and the real certificate checks without a network.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import importlib.util
import json
import os
import ssl
import stat
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.x509.oid import NameOID

_OVERLAY: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


acme: Final = _load("kubetee_acme")
binding: Final = _load("kubetee_binding")
ephemeral: Final = _load("kubetee_ephemeral")

DOMAIN: Final = "staging-llm.kubetee.ai"
DIRECTORY: Final = "https://ca.test/directory"
ACCOUNT: Final = "https://ca.test/account/42"
NOW: Final = datetime.datetime.now(datetime.UTC)


def _b64u_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _ca() -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "kubetee test CA")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(NOW - datetime.timedelta(days=1))
        .not_valid_after(NOW + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return key, cert


@dataclass
class FakeCA:
    """Just enough of RFC 8555 + dns-persist-01 to drive the client."""

    account_key: ec.EllipticCurvePrivateKey
    offer: tuple[str, ...] = ("dns-persist-01",)
    authz_outcome: str = "valid"
    issued_key: ec.EllipticCurvePrivateKey | None = None
    issued_domain: str | None = None
    validity: datetime.timedelta = datetime.timedelta(days=90)
    bad_nonce_once: bool = False
    polls_before_valid: int = 0
    requests: list[tuple[str, str]] = field(default_factory=list)
    challenge_payloads: list[object] = field(default_factory=list)
    csr_domains: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ca_key, self.ca_cert = _ca()
        self.nonces = iter(f"nonce-{n}" for n in range(10_000))
        self.authz_status = "pending"
        self.order_status = "pending"
        self.authz_polls = 0
        self.cert_pem = b""

    def _response(self, status: int, body: object = b"", headers: Mapping[str, str] | None = None):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        return acme.Response(status, {"replay-nonce": next(self.nonces), **(headers or {})}, raw)

    def _verify(self, url: str, jws: bytes) -> object:
        message = json.loads(jws)
        protected = json.loads(_b64u_decode(message["protected"]))
        assert protected["alg"] == "ES256" and protected["kid"] == ACCOUNT and protected["url"] == url
        assert protected["nonce"].startswith("nonce-")
        raw = _b64u_decode(message["signature"])
        signature = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
        signed = f"{message['protected']}.{message['payload']}".encode()
        self.account_key.public_key().verify(signature, signed, ec.ECDSA(hashes.SHA256()))
        return None if message["payload"] == "" else json.loads(_b64u_decode(message["payload"]))

    def __call__(self, method: str, url: str, body: bytes | None, headers: Mapping[str, str]):
        self.requests.append((method, url))
        if url == DIRECTORY:
            return self._response(200, {"newNonce": "https://ca.test/nonce", "newOrder": "https://ca.test/order"})
        if url == "https://ca.test/nonce":
            return self._response(200)
        assert method == "POST" and headers.get("Content-Type") == "application/jose+json" and body is not None
        payload = self._verify(url, body)
        if self.bad_nonce_once:
            self.bad_nonce_once = False
            return self._response(400, {"type": "urn:ietf:params:acme:error:badNonce", "detail": "stale"})
        if url == "https://ca.test/order":
            assert payload == {"identifiers": [{"type": "dns", "value": DOMAIN}]}
            return self._response(201, self._order(), {"location": "https://ca.test/order/1"})
        if url == "https://ca.test/authz/1":
            if self.authz_status == "processing":
                self.authz_polls += 1
                if self.authz_polls > self.polls_before_valid:
                    self.authz_status = self.authz_outcome
                    self.order_status = "ready" if self.authz_outcome == "valid" else "invalid"
            return self._response(200, self._authz())
        if url == "https://ca.test/chall/1":
            self.challenge_payloads.append(payload)
            self.authz_status = "processing"
            return self._response(200, {"type": "dns-persist-01", "status": "processing", "url": url})
        if url == "https://ca.test/order/1":
            return self._response(200, self._order())
        if url == "https://ca.test/finalize/1":
            self._issue(payload)
            return self._response(200, self._order())
        if url == "https://ca.test/cert/1":
            assert headers.get("Accept") == "application/pem-certificate-chain"
            return self._response(200, self.cert_pem)
        raise AssertionError(f"unexpected request {method} {url}")

    def _order(self) -> dict[str, object]:
        order: dict[str, object] = {
            "status": self.order_status,
            "authorizations": ["https://ca.test/authz/1"],
            "finalize": "https://ca.test/finalize/1",
        }
        if self.order_status == "valid":
            order["certificate"] = "https://ca.test/cert/1"
        return order

    def _authz(self) -> dict[str, object]:
        challenges = [
            {"type": kind, "status": "pending", "url": "https://ca.test/chall/1", "issuer-domain-names": ["ca.test"]}
            for kind in self.offer
        ]
        authz: dict[str, object] = {"status": self.authz_status, "identifier": {"type": "dns", "value": DOMAIN}}
        authz["challenges"] = challenges
        if self.authz_status == "invalid":
            authz["challenges"] = [
                {
                    **challenges[0],
                    "status": "invalid",
                    "error": {"detail": "No valid TXT record found for DNS-PERSIST-01 challenge"},
                }
            ]
        return authz

    def _issue(self, payload: object) -> None:
        assert isinstance(payload, dict) and self.order_status == "ready"
        csr = x509.load_der_x509_csr(_b64u_decode(payload["csr"]))
        assert csr.is_signature_valid
        names = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        self.csr_domains.extend(names.get_values_for_type(x509.DNSName))
        public_key = (self.issued_key or csr).public_key()
        now = datetime.datetime.now(datetime.UTC)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([]))
            .issuer_name(self.ca_cert.subject)
            .public_key(public_key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + self.validity)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(self.issued_domain or DOMAIN)]), critical=True)
            .sign(self.ca_key, hashes.SHA256())
        )
        self.cert_pem = cert.public_bytes(serialization.Encoding.PEM) + self.ca_cert.public_bytes(
            serialization.Encoding.PEM
        )
        self.order_status = "valid"


@dataclass(frozen=True)
class Account:
    key: ec.EllipticCurvePrivateKey
    path: Path

    def write(self) -> None:
        self.path.write_bytes(
            self.key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )


@pytest.fixture
def account(tmp_path: Path) -> Account:
    return Account(ec.generate_private_key(ec.SECP256R1()), tmp_path / "account.key")


def _environ(tmp_path: Path, account_path: Path) -> dict[str, str]:
    return {
        "KUBETEE_ACME_DIRECTORY": DIRECTORY,
        "KUBETEE_ACME_ACCOUNT_URI": ACCOUNT,
        "KUBETEE_ACME_ACCOUNT_KEY": str(account_path),
        "KUBETEE_TLS_DOMAIN": DOMAIN,
        "KUBETEE_TLS_DIR": str(tmp_path / "tls"),
    }


def _run(tmp_path: Path, account: Account, ca: FakeCA) -> int:
    (tmp_path / "tls").mkdir(exist_ok=True)
    account.write()
    return acme.main(_environ(tmp_path, account.path), transport=ca, sleep=lambda _s: None)


def _served(tmp_path: Path) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    key = serialization.load_pem_private_key((tmp_path / "tls" / "tls.key").read_bytes(), password=None)
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    leaf = x509.load_pem_x509_certificates((tmp_path / "tls" / "tls.crt").read_bytes())[0]
    return key, leaf


def _spki(public_key: object) -> bytes:
    return public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def test_a_fresh_guest_key_gets_its_certificate_through_dns_persist(tmp_path: Path, account: Account) -> None:
    ca = FakeCA(account.key)

    assert _run(tmp_path, account, ca) == 0

    served_key, leaf = _served(tmp_path)
    assert _spki(leaf.public_key()) == _spki(served_key.public_key())
    assert leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(
        x509.DNSName
    ) == [DOMAIN]
    assert ca.challenge_payloads == [{}]
    assert ca.csr_domains == [DOMAIN]
    assert stat.S_IMODE(os.stat(tmp_path / "tls" / "tls.key").st_mode) == 0o400
    assert stat.S_IMODE(os.stat(tmp_path / "tls" / "tls.crt").st_mode) == 0o444
    assert sorted(p.name for p in (tmp_path / "tls").iterdir()) == ["tls.crt", "tls.key"]


def _pem_key(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def _self_signed(key: ec.EllipticCurvePrivateKey, domain: str) -> bytes:
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, domain)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=90))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(domain)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


def test_every_start_certifies_a_new_key_and_never_reuses_a_pair_already_there(
    tmp_path: Path, account: Account
) -> None:
    # A valid pair already in the directory (for example one a KBS release
    # put there) is replaced: it is never served or attested.
    planted = ec.generate_private_key(ec.SECP256R1())
    tls = tmp_path / "tls"
    tls.mkdir()
    (tls / "tls.key").write_bytes(_pem_key(planted))
    (tls / "tls.crt").write_bytes(_self_signed(planted, DOMAIN))
    first = FakeCA(account.key)
    assert _run(tmp_path, account, first) == 0
    before, _ = _served(tmp_path)

    again = FakeCA(account.key)
    assert _run(tmp_path, account, again) == 0

    after, leaf = _served(tmp_path)
    assert first.requests and again.requests
    assert len({_spki(planted.public_key()), _spki(before.public_key()), _spki(after.public_key())}) == 3
    assert _spki(leaf.public_key()) == _spki(after.public_key())


def test_the_account_key_file_is_deleted_once_used(tmp_path: Path, account: Account) -> None:
    assert _run(tmp_path, account, FakeCA(account.key)) == 0
    assert not account.path.exists()

    assert _run(tmp_path, account, FakeCA(account.key, authz_outcome="invalid")) == 1
    assert not account.path.exists()


@pytest.mark.parametrize(
    "ca_changes, message",
    [
        ({"offer": ("dns-01", "http-01")}, "no dns-persist-01 challenge"),
        ({"authz_outcome": "invalid"}, "No valid TXT record found for DNS-PERSIST-01 challenge"),
        ({"issued_domain": "llm.kubetee.ai"}, "does not name"),
        ({"validity": datetime.timedelta(minutes=-1)}, "not valid now"),
        ({"issued_key": ec.generate_private_key(ec.SECP256R1())}, "does not carry the guest key"),
    ],
)
def test_a_refusal_or_a_wrong_certificate_stops_the_start_and_writes_nothing(
    tmp_path: Path,
    account: Account,
    capsys: pytest.CaptureFixture[str],
    ca_changes: dict[str, object],
    message: str,
) -> None:
    ca = FakeCA(account.key, **ca_changes)  # pyright: ignore[reportArgumentType]

    assert _run(tmp_path, account, ca) == 1

    assert message in capsys.readouterr().err
    assert list((tmp_path / "tls").iterdir()) == []


def test_a_stale_nonce_is_retried_once_with_a_fresh_one(tmp_path: Path, account: Account) -> None:
    ca = FakeCA(account.key, bad_nonce_once=True)

    assert _run(tmp_path, account, ca) == 0

    assert ca.requests.count(("POST", "https://ca.test/order")) == 2


def test_the_authorization_is_polled_until_the_ca_decides(tmp_path: Path, account: Account) -> None:
    ca = FakeCA(account.key, polls_before_valid=3)

    assert _run(tmp_path, account, ca) == 0

    assert ca.requests.count(("POST", "https://ca.test/authz/1")) == 5


def test_a_ca_that_never_decides_times_out(
    tmp_path: Path, account: Account, capsys: pytest.CaptureFixture[str]
) -> None:
    ca = FakeCA(account.key, polls_before_valid=10**6)
    ticks = iter(range(0, 10**6, 10))
    (tmp_path / "tls").mkdir()
    account.write()

    code = acme.main(
        _environ(tmp_path, account.path), transport=ca, sleep=lambda _s: None, clock=lambda: float(next(ticks))
    )

    assert code == 1
    assert "did not finish" in capsys.readouterr().err
    assert list((tmp_path / "tls").iterdir()) == []


def test_an_account_key_that_is_not_p256_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path / "account.key"
    path.write_bytes(
        rsa_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    ca = FakeCA(ec.generate_private_key(ec.SECP256R1()))
    (tmp_path / "tls").mkdir()

    assert acme.main(_environ(tmp_path, path), transport=ca, sleep=lambda _s: None) == 1

    assert "P-256" in capsys.readouterr().err
    assert ca.requests == []
    assert not path.exists()


@pytest.mark.parametrize("missing", ["KUBETEE_ACME_ACCOUNT_URI", "KUBETEE_ACME_ACCOUNT_KEY"])
def test_an_incomplete_configuration_is_refused(
    tmp_path: Path, account: Account, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    account.write()
    environ = {k: v for k, v in _environ(tmp_path, account.path).items() if k != missing}

    assert acme.main(environ, transport=FakeCA(account.key), sleep=lambda _s: None) == 1

    assert missing in capsys.readouterr().err


def test_the_ca_connection_refuses_anything_below_tls_1_3() -> None:
    context = acme.tls_context(None)

    assert context.minimum_version == ssl.TLSVersion.TLSv1_3
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED


def test_the_https_transport_refuses_a_plain_http_url() -> None:
    send = acme.https_transport(None)

    with pytest.raises(acme.AcmeError, match="https"):
        send("GET", "http://ca.test/directory", None, {})


# --- kubetee_ephemeral in ACME mode: the TLS key is the quote-bound key ------


@pytest.fixture
def acme_mode(tmp_path: Path, account: Account, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    for name, value in _environ(tmp_path, account.path).items():
        monkeypatch.setenv(name, value)
    for name in ("KUBETEE_TLS_KEY", "KUBETEE_TLS_CERT"):
        monkeypatch.delenv(name, raising=False)
    ephemeral.reset_for_tests()
    yield tmp_path / "tls"
    ephemeral.reset_for_tests()


def test_in_acme_mode_the_boot_key_is_the_certified_serving_key(
    tmp_path: Path, account: Account, acme_mode: Path
) -> None:
    assert _run(tmp_path, account, FakeCA(account.key)) == 0
    served_key, leaf = _served(tmp_path)
    leaf_spki = _spki(leaf.public_key())

    eph = ephemeral.boot_key(DOMAIN)

    assert ephemeral.boot_key(DOMAIN) is eph
    assert eph.pkix_pubkey == leaf_spki == _spki(served_key.public_key())
    assert eph.cert_pem == (acme_mode / "tls.crt").read_bytes()
    nonce = "ab" * 32
    keyset = binding.keyset_with_pkix(binding.keyset_from_cert_pem(eph.cert_pem, DOMAIN), DOMAIN, eph.pkix_pubkey)
    bound = binding.build_binding_v2(eph.pkix_pubkey, keyset, nonce, "kubetee-test-context")
    # The verifier's two checks on the connection leaf: the SPKI pin
    # (keyset) and tls-key-custody (the statement's quote-bound key).
    assert keyset["tls_public_keys"][0]["spki_sha256"] == hashlib.sha256(leaf_spki).hexdigest()
    assert _b64u_decode(json.loads(bound.statement)["pkix_pubkey_b64url"]) == leaf_spki
    signature, alg = eph.possession_signature(bound.report_data)
    assert alg == "ecdsa-secp256r1-sha256"
    leaf_key = leaf.public_key()
    assert isinstance(leaf_key, ec.EllipticCurvePublicKey)
    leaf_key.verify(signature, bound.report_data, ec.ECDSA(hashes.SHA256()))


@pytest.mark.parametrize("damage", ["missing", "other key", "expired"])
def test_in_acme_mode_a_missing_or_wrong_pair_refuses_instead_of_generating(
    tmp_path: Path, account: Account, acme_mode: Path, damage: str
) -> None:
    if damage == "expired":
        assert _run(tmp_path, account, FakeCA(account.key, validity=datetime.timedelta(seconds=2))) == 0
        time.sleep(2.1)
    elif damage == "other key":
        assert _run(tmp_path, account, FakeCA(account.key)) == 0
        stray = ec.generate_private_key(ec.SECP256R1())
        key_path = acme_mode / "tls.key"
        key_path.chmod(0o600)
        key_path.write_bytes(_pem_key(stray))

    with pytest.raises(RuntimeError, match="serving key"):
        ephemeral.boot_key(DOMAIN)
    with pytest.raises(RuntimeError, match="serving key"):
        ephemeral.boot_key(DOMAIN)  # not cached: no fallback key was kept


def test_without_acme_mode_a_kbs_released_serving_key_is_never_the_boot_key(
    tmp_path: Path, account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(tmp_path, account, FakeCA(account.key)) == 0
    _, leaf = _served(tmp_path)
    monkeypatch.delenv(acme.DIRECTORY_ENV, raising=False)
    monkeypatch.setenv("KUBETEE_TLS_DIR", str(tmp_path / "tls"))
    ephemeral.reset_for_tests()
    try:
        eph = ephemeral.boot_key(DOMAIN)
    finally:
        ephemeral.reset_for_tests()

    assert eph.pkix_pubkey != _spki(leaf.public_key())
