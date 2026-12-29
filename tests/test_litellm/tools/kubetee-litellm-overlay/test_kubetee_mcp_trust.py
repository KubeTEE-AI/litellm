# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Trust-scope tests for kubetee_mcp_trust (the MCP-client trust fix).

The property under test: the MCP lane's trust context is *built by measured
code* and is scoped — it must never silently widen to the platform trust store
and must never depend on unmeasured OS state. These assertions are on the
resolved source paths (TRUST_CONTEXT_DESCR) plus the resulting SSLContext's
verification posture.

Loaded from the overlay path like the binding tests: no package install, the
file is the artifact (it ships COPY'd into site-packages).
"""

from __future__ import annotations

import datetime
import importlib.util
import socket
import ssl
import sys
import threading
import types
from pathlib import Path
from typing import Final

import certifi
import pytest

_MODULE_PATH: Final = (
    Path(__file__).resolve().parents[4]
    / "tools"
    / "kubetee-litellm-overlay"
    / "kubetee_mcp_trust.py"
)
_SPEC: Final = importlib.util.spec_from_file_location("kubetee_mcp_trust", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None, f"cannot load {_MODULE_PATH}"
mt: Final = importlib.util.module_from_spec(_SPEC)
sys.modules["kubetee_mcp_trust"] = mt
_SPEC.loader.exec_module(mt)


def test_certifi_mode_uses_the_measured_web_pki_bundle() -> None:
    ctx: Final = mt.build_mcp_trust_context(source="certifi")
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname
    assert mt.TRUST_CONTEXT_DESCR == {
        "mode": "certifi",
        "cafile": certifi.where(),
    }


def test_system_mode_is_explicit_and_still_verifies() -> None:
    ctx: Final = mt.build_mcp_trust_context(source="system")
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert mt.TRUST_CONTEXT_DESCR == {"mode": "system"}


def test_default_mode_is_certifi_only_no_eastwest_anchor() -> None:
    # Operator directive (2026-10-28): the lanes stay DISJOINT — the MCP lane
    # must not widen the measured-only east-west trust. Default = web PKI.
    ctx: Final = mt.build_mcp_trust_context()
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert mt.TRUST_CONTEXT_DESCR == {"mode": "certifi", "cafile": certifi.where()}
    assert mt.TRUST_CONTEXT_DESCR["cafile"] != mt._EASTWEST_CA


def test_eastwest_composite_is_opt_in_only() -> None:
    ctx: Final = mt.build_mcp_trust_context(source="eastwest")
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert mt.TRUST_CONTEXT_DESCR.get("certifi") == certifi.where()


def test_explicit_ca_bundle_path_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mt, "_EASTWEST_CA", "/nonexistent/kubetee-eastwest/ca.pem")
    ctx: Final = mt.build_mcp_trust_context(source=certifi.where())
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert mt.TRUST_CONTEXT_DESCR == {"mode": "file", "cafile": certifi.where()}


def test_unreadable_anchor_fails_closed() -> None:
    with pytest.raises(FileNotFoundError):
        mt.build_mcp_trust_context(source="/nonexistent/kubetee-ca.pem")


def test_eastwest_anchor_loads_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stand-in anchor: any parseable PEM bundle. Presence (not identity) is
    # what this asserts — the real anchor is fetched in-guest by
    # kubetee_eastwest before LiteLLM starts.
    monkeypatch.setattr(mt, "_EASTWEST_CA", certifi.where())
    mt.build_mcp_trust_context(source="eastwest")
    assert mt.TRUST_CONTEXT_DESCR == {
        "mode": "eastwest",
        "cafile": certifi.where(),
        "certifi": certifi.where(),
    }


def test_eastwest_mode_degrades_only_the_private_half(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No anchor in the image -> public trust still works, nothing platform-wide
    # is pulled in, and no exception escapes to the request path.
    monkeypatch.setattr(mt, "_EASTWEST_CA", "/nonexistent/kubetee-eastwest/ca.pem")
    ctx: Final = mt.build_mcp_trust_context(source="eastwest")
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert mt.TRUST_CONTEXT_DESCR == {
        "mode": "eastwest",
        "certifi": certifi.where(),
    }


def test_contexts_are_fresh_per_call() -> None:
    # The east-west client-cert attach (sitecustomize) keys on a shared
    # context identity; the MCP lane must not hand out a context that carries
    # (or later receives) the east-west client identity.
    first: Final = mt.build_mcp_trust_context(source="certifi")
    second: Final = mt.build_mcp_trust_context(source="certifi")
    assert first is not second


# --- Private MCP upstreams on the east-west lane ---------------------------
# An MCP server named in KUBETEE_MCP_EASTWEST_HOSTS is a KubeTEE backend: the
# gateway reaches it with mutual TLS 1.3, trusting the east-west CA alone and
# presenting the east-west client identity. Every other MCP server keeps the
# public lane with no client identity.

PRIVATE_HOST: Final = "staging-firecrawl-mcp.staging-firecrawl.svc.cluster.local"
PRIVATE_URL: Final = f"https://{PRIVATE_HOST}:3000/v2/mcp"


def _key():
    from cryptography.hazmat.primitives.asymmetric import ec

    return ec.generate_private_key(ec.SECP256R1())


def _cert(subject_cn, key, issuer_cn, issuer_key, *, ca=False, san=None, eku=None):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject_cn)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer_cn)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    if ca:
        builder = builder.add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True
        ).add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
    else:
        builder = builder.add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), critical=False
        )
    if san:
        builder = builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(san)]), critical=False)
    if eku:
        builder = builder.add_extension(x509.ExtendedKeyUsage([eku]), critical=False)
    return builder.sign(issuer_key, hashes.SHA256())


def _pem(cert) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return cert.public_bytes(serialization.Encoding.PEM)


def _key_pem(key) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


@pytest.fixture
def pki(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from cryptography.x509.oid import ExtendedKeyUsageOID

    ca_key = _key()
    ca = _cert("kubetee-eastwest-ca", ca_key, "kubetee-eastwest-ca", ca_key, ca=True)
    other_key = _key()
    client_key = _key()
    client = _cert("eastwest-litellm", client_key, "kubetee-eastwest-ca", ca_key, eku=ExtendedKeyUsageOID.CLIENT_AUTH)
    server_key = _key()
    server = _cert(
        "mcp", server_key, "kubetee-eastwest-ca", ca_key, san=PRIVATE_HOST, eku=ExtendedKeyUsageOID.SERVER_AUTH
    )
    rogue_key = _key()
    rogue = _cert("mcp", rogue_key, "other-ca", other_key, san=PRIVATE_HOST, eku=ExtendedKeyUsageOID.SERVER_AUTH)

    eastwest = tmp_path / "eastwest"
    eastwest.mkdir()
    (eastwest / "ca.pem").write_bytes(_pem(ca))
    (eastwest / "tls.crt").write_bytes(_pem(client))
    (eastwest / "tls.key").write_bytes(_key_pem(client_key))
    files = {
        "ca": eastwest / "ca.pem",
        "server": tmp_path / "server.pem",
        "rogue": tmp_path / "rogue.pem",
    }
    files["server"].write_bytes(_pem(server) + _key_pem(server_key))
    files["rogue"].write_bytes(_pem(rogue) + _key_pem(rogue_key))
    monkeypatch.setattr(mt, "_EASTWEST_DIR", str(eastwest), raising=False)
    monkeypatch.setattr(mt, "_EASTWEST_CA", str(eastwest / "ca.pem"))
    monkeypatch.setenv("KUBETEE_MCP_EASTWEST_HOSTS", f"deepwiki.example, {PRIVATE_HOST}")
    return files


def _serve_once(cert_file: Path, client_ca: Path, *, max_version=None) -> tuple[int, dict]:
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_file)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(cafile=client_ca)
    if max_version is not None:
        server_ctx.maximum_version = max_version
    listener = socket.create_server(("127.0.0.1", 0))
    seen: dict = {}

    def accept() -> None:
        conn, _ = listener.accept()
        try:
            with server_ctx.wrap_socket(conn, server_side=True) as tls:
                seen["peer"] = tls.getpeercert()
                seen["version"] = tls.version()
        except (ssl.SSLError, OSError) as error:
            seen["error"] = error
        finally:
            listener.close()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    seen["done"] = thread
    return listener.getsockname()[1], seen


def _client_cn(seen: dict) -> str:
    seen["done"].join(timeout=5)
    return dict(item[0] for item in seen["peer"]["subject"])["commonName"]


def _connect(ctx: ssl.SSLContext, port: int) -> str:
    with (
        socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
        ctx.wrap_socket(raw, server_hostname=PRIVATE_HOST) as tls,
    ):
        return str(tls.version())


def test_a_private_mcp_upstream_gets_mutual_tls_13_with_the_eastwest_identity(pki) -> None:
    ctx = mt.mcp_ssl_verify_for(PRIVATE_URL)
    port, seen = _serve_once(pki["server"], pki["ca"])
    assert _connect(ctx, port) == "TLSv1.3"
    assert _client_cn(seen) == "eastwest-litellm"


def test_the_private_lane_trusts_the_eastwest_ca_alone(pki) -> None:
    ctx = mt.mcp_ssl_verify_for(PRIVATE_URL)
    assert [dict(item[0] for item in ca["subject"]) for ca in ctx.get_ca_certs()] == [
        {"commonName": "kubetee-eastwest-ca"}
    ]
    port, _ = _serve_once(pki["rogue"], pki["ca"])
    with pytest.raises(ssl.SSLCertVerificationError):
        _connect(ctx, port)


def test_the_private_lane_refuses_tls_12(pki) -> None:
    ctx = mt.mcp_ssl_verify_for(PRIVATE_URL)
    port, _ = _serve_once(pki["server"], pki["ca"], max_version=ssl.TLSVersion.TLSv1_2)
    with pytest.raises(ssl.SSLError):
        _connect(ctx, port)


def test_a_private_host_over_plain_http_is_refused(pki) -> None:
    with pytest.raises(ValueError):
        mt.mcp_ssl_verify_for(f"http://{PRIVATE_HOST}:3000/v2/mcp")


def test_a_private_host_without_eastwest_material_fails_closed(pki) -> None:
    pki["ca"].with_name("tls.key").unlink()
    with pytest.raises(FileNotFoundError):
        mt.mcp_ssl_verify_for(PRIVATE_URL)


def test_other_mcp_upstreams_keep_the_public_lane_without_a_client_identity(pki) -> None:
    for url in (
        "https://mcp.deepwiki.com/mcp",
        f"https://{PRIVATE_HOST}.evil.example/mcp",
        f"https://evil.{PRIVATE_HOST}/mcp",
    ):
        ctx = mt.mcp_ssl_verify_for(url)
        assert mt.TRUST_CONTEXT_DESCR == {"mode": "certifi", "cafile": certifi.where()}
        port, seen = _serve_once(pki["server"], pki["ca"])
        with pytest.raises(ssl.SSLError):
            _connect(ctx, port)
        seen["done"].join(timeout=5)
        assert "peer" not in seen


def test_the_mcp_client_receives_the_lane_for_its_server(pki, monkeypatch: pytest.MonkeyPatch) -> None:
    received: list = []

    class FakeMCPClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            received.append(kwargs.get("ssl_verify"))

    package = types.ModuleType("litellm.experimental_mcp_client")
    module = types.ModuleType("litellm.experimental_mcp_client.client")
    module.MCPClient = FakeMCPClient  # type: ignore[attr-defined]
    package.client = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm.experimental_mcp_client", package)
    monkeypatch.setitem(sys.modules, "litellm.experimental_mcp_client.client", module)
    assert mt.apply_mcp_trust()
    explicit = ssl.create_default_context()

    FakeMCPClient(server_url=PRIVATE_URL)
    FakeMCPClient(server_url="https://mcp.deepwiki.com/mcp")
    FakeMCPClient(server_url=PRIVATE_URL, ssl_verify=explicit)

    private, public, kept = received
    port, seen = _serve_once(pki["server"], pki["ca"])
    assert _connect(private, port) == "TLSv1.3"
    assert _client_cn(seen) == "eastwest-litellm"
    assert len(public.get_ca_certs()) > 1
    assert kept is explicit
