# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Shared pieces of the backend pin tests: committed evidence, a test CA, and local TLS backends.

Not a test file. The evidence fixtures are what a client of the staging gateway received on 2026-12-17; the
keys and certificates of the local backends are generated per test run and never written to the repository.
"""

from __future__ import annotations

import base64
import datetime
import ipaddress
import json
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "backend_pin"
DOMAIN = ".inference.kubetee.ai"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def quote_bytes(name: str) -> bytes:
    return base64.b64decode(fixture(name)["evidence"]["quote"])


def evidence(name: str) -> dict:
    """The fixture as the gateway's normalized evidence document."""
    doc = fixture(name)
    return {**json.loads(json.dumps(doc["evidence"])), "api_base": doc["api_base"]}


def backend_document(name: str) -> dict:
    """The fixture in the shape a backend's evidence route serves it."""
    served = fixture(name)["evidence"]
    return {
        "tee": "tdx",
        "role": served["role"],
        "quote": served["quote"],
        "report_data": served["report_data"],
        "report_data_statement": served["report_data_statement"],
        "keyset": served["keyset"],
        "bindings": {"keyset_digest": served["keyset_digest"]},
        "epoch_id": served["epoch"]["id"],
        "issued_at": served["epoch"]["issued_at"],
        "valid_until": served["epoch"]["valid_until"],
    }


def registers(name: str) -> dict[str, str]:
    """MRTD, RTMR0-3 and MRCONFIGID of the fixture's quote (the TD report starts at byte 48)."""
    body = quote_bytes(name)[48:]
    return {
        "mrtd": body[136:184].hex(),
        "mrconfigid": body[184:232].hex(),
        "rtmr0": body[328:376].hex(),
        "rtmr1": body[376:424].hex(),
        "rtmr2": body[424:472].hex(),
        "rtmr3": body[472:520].hex(),
    }


def host_of(name: str) -> str:
    from urllib.parse import urlsplit

    return urlsplit(fixture(name)["api_base"]).hostname or ""


def registry(*names: str) -> dict:
    """A reference registry whose active records are the fixtures' launch measurements."""
    records = []
    for name in names:
        measured = registers(name)
        records.append({"id": name, "status": "active", "measurements": {k: measured[k] for k in ("mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3")}})
    return {"records": records}


COLLATERAL = json.dumps(fixture("collateral")["collateral"])


class CollateralSource:
    """Serves the committed Intel collateral, or fails while ``down``."""

    def __init__(self) -> None:
        self.down = False
        self.calls = 0

    async def __call__(self, raw_quote: bytes) -> str:
        self.calls += 1
        if self.down:
            raise ConnectionError("collateral source unreachable")
        return COLLATERAL


class Clock:
    def __init__(self, now: float) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now


# ------------------------------------------------------------------------------------------------ certificates


class Authority:
    """A throwaway CA that issues server and client certificates for the local backends."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._key = ec.generate_private_key(ec.SECP384R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "backend pin test CA")])
        now = datetime.datetime.now(datetime.timezone.utc)
        self._certificate = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(self._key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(self._key.public_key()), critical=False)
            .sign(self._key, hashes.SHA384())
        )
        self.ca_file = directory / "ca.pem"
        self.ca_file.write_bytes(self._certificate.public_bytes(serialization.Encoding.PEM))

    def issue(self, label: str, hosts: tuple[str, ...] = (), client: bool = False) -> tuple[Path, Path, str]:
        """(certificate file, key file, SHA-256 of the DER SubjectPublicKeyInfo) for a new key."""
        key = ec.generate_private_key(ec.SECP384R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        builder = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, label)]))
            .issuer_name(self._certificate.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key()), critical=False)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(
                x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH if client else ExtendedKeyUsageOID.SERVER_AUTH]),
                critical=False,
            )
        )
        if hosts:
            names: list[x509.GeneralName] = [x509.DNSName(host) for host in hosts]
            names.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
            builder = builder.add_extension(x509.SubjectAlternativeName(names), critical=False)
        certificate = builder.sign(self._key, hashes.SHA384())
        cert_file = self.directory / f"{label}.crt"
        key_file = self.directory / f"{label}.key"
        cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        key_file.write_bytes(
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        )
        spki = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        import hashlib

        return cert_file, key_file, hashlib.sha256(spki).hexdigest()


def server_context(authority: Authority, cert_file: Path, key_file: Path, require_client: bool = False) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(str(cert_file), str(key_file))
    if require_client:
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(str(authority.ca_file))
    return context


# ---------------------------------------------------------------------------------------- a raw TLS echo server


class EchoServer:
    """Accepts TLS connections and records every application-data chunk it reads, per connection."""

    def __init__(self, context: ssl.SSLContext) -> None:
        self._context = context
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.port = self._socket.getsockname()[1]
        self.handshakes = 0
        self.received: list[bytes] = []
        self._open = True
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while self._open:
            try:
                raw, _ = self._socket.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(raw,), daemon=True).start()

    def _serve(self, raw: socket.socket) -> None:
        try:
            connection = self._context.wrap_socket(raw, server_side=True)
        except (OSError, ssl.SSLError):
            raw.close()
            return
        self.handshakes += 1
        try:
            while True:
                data = connection.recv(65536)
                if not data:
                    return
                self.received.append(data)
                connection.sendall(b"ok:" + data)
        except (OSError, ssl.SSLError):
            return
        finally:
            try:
                connection.close()
            except OSError:
                pass

    def close(self) -> None:
        self._open = False
        self._socket.close()


# ------------------------------------------------------------------------------- an OpenAI-compatible backend

REPLY = "served-by-"


class Backend:
    """A local HTTPS backend that answers chat, streaming chat, images and decisions calls.

    ``events`` is a shared list the backend appends ``("request", label, path)`` to when a request has been
    read, so a test can order it against the connection check. ``hold`` makes a streaming answer stop after
    its first content chunk until ``release`` is set.
    """

    def __init__(self, label: str, host: str, authority: Authority, events: list, hold: bool = False) -> None:
        self.label = label
        self.host = host
        self.posts = 0
        self.paths: list[str] = []
        self.client_certificates = 0
        self.hold = hold
        self.release = threading.Event()
        self.first_chunk_sent = threading.Event()
        cert_file, key_file, self.key_hash = authority.issue(label, hosts=(host,))
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 -- http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                backend.posts += 1
                backend.paths.append(self.path)
                if self.connection.getpeercert():
                    backend.client_certificates += 1
                events.append(("request", backend.label, self.path))
                if self.path.endswith("/chat/completions") and body.get("stream"):
                    self._stream()
                elif self.path.endswith("/chat/completions"):
                    self._json(
                        {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": REPLY + backend.label}}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                    )
                elif self.path.endswith("/images/generations"):
                    self._json({"created": 0, "data": [{"b64_json": base64.b64encode(backend.label.encode()).decode()}]})
                else:
                    self._json({"id": "d", "object": "decision", "model": "m", "answers": {}})

            def _json(self, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()

            def _chunk(self, content: str, finish: str | None = None) -> None:
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self._chunk(REPLY)
                backend.first_chunk_sent.set()
                if backend.hold:
                    backend.release.wait(20)
                self._chunk(backend.label, "stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.socket = server_context(authority, cert_file, key_file, require_client=True).wrap_socket(
            self.server.socket, server_side=True
        )
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"https://{self.host}:{self.port}/v1"

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def resolve_locally(monkeypatch: Any) -> None:
    """Replace name resolution: every host under the inference domain is this machine."""
    real = socket.getaddrinfo

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(host, (str, bytes)):
            text = host.decode() if isinstance(host, bytes) else host
            if text.lower().endswith(DOMAIN):
                return real("127.0.0.1", *args, **kwargs)
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    try:
        import aiohttp.connector
        import aiohttp.resolver

        monkeypatch.setattr(aiohttp.connector, "DefaultResolver", aiohttp.resolver.ThreadedResolver)
    except ImportError:
        pass


async def until(condition: Any, seconds: float = 5.0) -> None:
    import asyncio

    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.01)
