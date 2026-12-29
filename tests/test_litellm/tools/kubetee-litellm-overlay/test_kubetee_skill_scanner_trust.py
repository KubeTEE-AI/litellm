# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The Skills Hub scan client reaches a KubeTEE scanner over east-west mutual TLS 1.3 only."""

from __future__ import annotations

import asyncio
import datetime
import http.server
import ipaddress
import ssl
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_skill_scanner_trust as trust  # noqa: E402


def _name(common_name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])


def _issue(subject: str, issuer: tuple[x509.Certificate, Any] | None, *, ca: bool = False) -> tuple[bytes, bytes, Any]:
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(issuer[0].subject if issuer else _name(subject))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
    )
    cert = builder.sign(issuer[1] if issuer else key, hashes.SHA256())
    pem_key = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return cert.public_bytes(serialization.Encoding.PEM), pem_key, (cert, key)


def _material(directory: Path, ca: tuple[x509.Certificate, Any], ca_pem: bytes, subject: str) -> Path:
    directory.mkdir()
    crt, key, _ = _issue(subject, ca)
    (directory / "ca.pem").write_bytes(ca_pem)
    (directory / "tls.crt").write_bytes(crt)
    (directory / "tls.key").write_bytes(key)
    return directory


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        peer = self.connection.getpeercert() or {}
        subject = dict(pair[0] for pair in peer.get("subject", ()))
        body = f"{self.connection.version()}|{subject.get('commonName', '')}".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        return


@pytest.fixture
def lanes(tmp_path: Path) -> Iterator[SimpleNamespace]:
    """An mTLS scanner under one CA, plus client material under that CA and under a stranger CA."""
    ca_pem, _, ca = _issue("east-west test CA", None, ca=True)
    other_pem, _, other = _issue("stranger CA", None, ca=True)
    server_dir = _material(tmp_path / "server", ca, ca_pem, "scanner")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(server_dir / "tls.crt", server_dir / "tls.key")
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cafile=server_dir / "ca.pem")
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            port=httpd.server_address[1],
            gateway=_material(tmp_path / "gateway", ca, ca_pem, "gateway"),
            stranger=_material(tmp_path / "stranger", other, other_pem, "stranger"),
        )
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


async def _original(client: httpx.AsyncClient, config: Any, api_key: str, target: Any) -> str:
    try:
        response = await client.post(config.endpoint, timeout=5)
    except httpx.HTTPError:
        return "unreachable"
    return response.text


def _scan(endpoint: str, client: Any = None) -> Any:
    wrapped = trust._wrap(_original)
    return asyncio.run(wrapped(client, SimpleNamespace(endpoint=endpoint), "key", None))


def test_a_named_host_gets_tls13_and_the_east_west_client_identity(lanes, monkeypatch):
    monkeypatch.setenv(trust.HOSTS_ENV, "other.example, LOCALHOST")
    monkeypatch.setattr(trust, "_EASTWEST_DIR", str(lanes.gateway))
    assert _scan(f"https://localhost:{lanes.port}/scan") == "TLSv1.3|gateway"


def test_a_named_host_is_never_reached_with_public_trust_or_another_identity(lanes, monkeypatch):
    monkeypatch.setenv(trust.HOSTS_ENV, "localhost")
    # Material from another CA: the scanner's certificate is not trusted, and ours is not accepted.
    monkeypatch.setattr(trust, "_EASTWEST_DIR", str(lanes.stranger))
    assert _scan(f"https://localhost:{lanes.port}/scan") == "unreachable"


def test_missing_east_west_material_fails_the_scan_without_calling_out(lanes, monkeypatch, tmp_path):
    monkeypatch.setenv(trust.HOSTS_ENV, "localhost")
    monkeypatch.setattr(trust, "_EASTWEST_DIR", str(tmp_path / "absent"))
    calls: list[object] = []

    async def original(*args: object) -> str:
        calls.append(args)
        return "called"

    wrapped = trust._wrap(original)
    result = asyncio.run(wrapped(None, SimpleNamespace(endpoint=f"https://localhost:{lanes.port}/scan"), "k", None))
    assert result == trust.UNAVAILABLE
    assert calls == []


def test_a_named_host_over_plain_http_is_refused(monkeypatch):
    monkeypatch.setenv(trust.HOSTS_ENV, "localhost")
    assert _scan("http://localhost:8099/scan") == trust.NOT_HTTPS


@pytest.mark.parametrize("hosts", (None, "", "scanner.internal"))
def test_other_endpoints_keep_the_upstream_client(monkeypatch, hosts):
    if hosts is None:
        monkeypatch.delenv(trust.HOSTS_ENV, raising=False)
    else:
        monkeypatch.setenv(trust.HOSTS_ENV, hosts)
    seen: list[object] = []
    sentinel = object()

    async def original(client: object, *args: object) -> str:
        seen.append(client)
        return "upstream"

    wrapped = trust._wrap(original)
    assert asyncio.run(wrapped(sentinel, SimpleNamespace(endpoint="https://localhost:1/scan"), "k", None)) == "upstream"
    assert seen == [sentinel]


def test_install_replaces_the_real_scan_client_once():
    scanning = pytest.importorskip("litellm.proxy.discovery_endpoints.skill_scanning")
    before = scanning.scan_report
    try:
        trust.install(scanning)
        installed = scanning.scan_report
        assert installed is not before
        trust.install(scanning)
        assert scanning.scan_report is installed
        trust.assert_installed()
    finally:
        scanning.scan_report = before
