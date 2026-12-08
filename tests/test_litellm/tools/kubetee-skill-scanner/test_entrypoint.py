from __future__ import annotations

import http.client
import io
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[4]
ADAPTER: Final = ROOT / "litellm" / "proxy" / "discovery_endpoints" / "skill_scanner_adapter"
TOOLS: Final = ROOT / "tools" / "kubetee-skill-scanner"
START: Final = "import entrypoint; entrypoint.main(check_interval=0.05)"
INVALID_CONFIGURATION: Final = "Skill scanner configuration is invalid\n"
BODY_CAP: Final = 65 * 1024 * 1024
REJECTED_SCAN: Final = {"detail": "ZIP upload with use_llm=false is required"}
IDENTITY_REFUSED: Final = "Client certificate identity is not allowed; connection closed"
GATEWAY_IDENTITY: Final = "eastwest-litellm"
CLIENT_IDENTITY_FAILURES: Final = {
    "empty-client-identities": "",
    "blank-client-identities": "  ",
    "empty-client-identity-entry": "eastwest-litellm,,127.0.0.1",
    "wildcard-client-identity": "eastwest-*",
}
TRUE_VALUES: Final = ("1", "t", "T", "true", "TRUE", "y", "Y", "yes", "YES", "on", "ON")
FALSE_VALUES: Final = ("0", "f", "F", "false", "FALSE", "n", "N", "no", "NO", "off", "OFF")


@dataclass(frozen=True)
class Scanner:
    process: subprocess.Popen[str]
    port: int
    api_key: str
    cert: Path
    child_report: Path


def _tls_material(directory: Path) -> tuple[Path, Path]:
    directory.mkdir()
    cert: Final = directory / "tls.crt"
    key: Final = directory / "tls.key"
    subprocess.run(
        (
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (directory / "ca.pem").write_bytes(cert.read_bytes())
    return cert, key


def _fake_skillspector(root: Path) -> Path:
    package: Final = root / "skillspector"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "mcp_server.py").write_text(
        "import json\n"
        "import os\n"
        "from pathlib import Path\n\n"
        "async def run_scan(target, use_llm, allow_local_targets):\n"
        "    Path(os.environ['SCANNER_TEST_CHILD_REPORT']).write_text(json.dumps({\n"
        "        'key_environment_present': 'SKILL_SCANNER_API_KEY' in os.environ,\n"
        "    }))\n"
        "    return {\n"
        "        'version': 'test-scanner',\n"
        "        'execution_successful': True,\n"
        "        'analysis_completeness': {'is_complete': True, 'limitations': []},\n"
        "        'scan_mode': 'static-only',\n"
        "        'risk_score': 0,\n"
        "        'findings': [],\n"
        "    }\n"
    )
    return root


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _environment(root: Path, key_file: Path, cert: Path, tls_key: Path, port: int) -> dict[str, str]:
    clean: Final = {
        name: value
        for name, value in os.environ.items()
        if name not in {"PYTHONHOME", "VIRTUAL_ENV", "PYTHONPATH", "SKILL_SCANNER_API_KEY"}
    }
    return {
        **clean,
        "PYTHONPATH": os.pathsep.join((str(_fake_skillspector(root / "stub")), str(TOOLS))),
        "SKILL_SCANNER_API_KEY_FILE": str(key_file),
        "SKILL_SCANNER_TLS_CERT": str(cert),
        "SKILL_SCANNER_TLS_KEY": str(tls_key),
        # The self-signed test certificate doubles as the client CA and the client certificate.
        "SKILL_SCANNER_TLS_CLIENT_CA": str(cert.with_name("ca.pem")),
        "SKILL_SCANNER_CLIENT_IDENTITIES": "127.0.0.1",
        "SCANNER_TEST_CHILD_REPORT": str(root / "child.json"),
        "PORT": str(port),
    }


def _launch(environment: dict[str, str], start: str = START) -> subprocess.Popen[str]:
    return subprocess.Popen(
        (sys.executable, "-c", start),
        cwd=ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _archive() -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("SKILL.md", "# Test skill\n")
    return buffer.getvalue()


def _post(
    port: int,
    cert: Path,
    token: str | None,
    *,
    use_llm: bool | str = False,
    attach_file: bool = True,
) -> tuple[int, dict[str, object]]:
    boundary: Final = "scanner-test-boundary"
    archive: Final = _archive()
    body: Final = b"".join(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="source"\r\n\r\n'.encode(),
            b'{"source":"upload"}',
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="use_llm"\r\n\r\n{str(use_llm).lower()}\r\n'.encode(),
            *(
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="skill.zip"\r\n'.encode(),
                    b"Content-Type: application/zip\r\n\r\n",
                    archive,
                )
                if attach_file
                else ()
            ),
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )
    context: Final = ssl.create_default_context(cafile=str(cert))
    context.load_cert_chain(cert, cert.with_name("tls.key"))
    connection: Final = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=10)
    try:
        connection.request(
            "POST",
            "/scan",
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
                "Accept-Encoding": "identity",
                **({"Authorization": f"Bearer {token}"} if token is not None else {}),
            },
        )
        response: Final = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def _wait_until_ready(process: subprocess.Popen[str], port: int, cert: Path) -> None:
    for _ in range(100):
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(f"Scanner exited before serving: {stdout}{stderr}")
        try:
            status, _ = _post(port, cert, None)
        except OSError:
            time.sleep(0.05)
        else:
            assert status == 401
            return
    pytest.fail("Scanner did not start within five seconds")


@contextmanager
def _running_scanner(root: Path, start: str = START) -> Iterator[Scanner]:
    key_file: Final = root / "api-key"
    api_key: Final = secrets.token_urlsafe(24)
    key_file.write_text(api_key + "\n")
    cert, tls_key = _tls_material(root / "tls")
    port: Final = _free_port()
    process: Final = _launch(_environment(root, key_file, cert, tls_key, port), start)
    scanner: Final = Scanner(process, port, api_key, cert, root / "child.json")
    try:
        _wait_until_ready(process, port, cert)
        yield scanner
    finally:
        if process.poll() is None:
            process.terminate()
        stdout, stderr = process.communicate(timeout=10)
        assert api_key not in stdout + stderr


def _tls_12_handshake(port: int, cert: Path) -> None:
    context: Final = ssl.create_default_context(cafile=str(cert))
    context.load_cert_chain(cert, cert.with_name("tls.key"))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    with (
        socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
        context.wrap_socket(raw, server_hostname="127.0.0.1"),
    ):
        pass


def test_tls_13_scan_requires_the_file_key_and_children_do_not_inherit_it(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        with pytest.raises(OSError):
            _tls_12_handshake(scanner.port, scanner.cert)

        assert _post(scanner.port, scanner.cert, None)[0] == 401
        assert _post(scanner.port, scanner.cert, "wrong-token")[0] == 401
        status, report = _post(scanner.port, scanner.cert, scanner.api_key)
        assert (status, report) == (
            200,
            {
                "scanner_version": "test-scanner",
                "complete": True,
                "scan_mode": "static-only",
                "risk_score": 0,
                "findings": [],
                "limitations": [],
            },
        )
        assert json.loads(scanner.child_report.read_text()) == {"key_environment_present": False}


def _tls_connection(port: int, cert: Path) -> ssl.SSLSocket:
    context: Final = ssl.create_default_context(cafile=str(cert))
    context.load_cert_chain(cert, cert.with_name("tls.key"))
    raw: Final = socket.create_connection(("127.0.0.1", port), timeout=10)
    return context.wrap_socket(raw, server_hostname="127.0.0.1")


def _declared_large_body_status(scanner: Scanner, token: str | None) -> int:
    with _tls_connection(scanner.port, scanner.cert) as connection:
        authorization: Final = f"Authorization: Bearer {token}\r\n" if token is not None else ""
        connection.sendall(
            (
                "POST /scan HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"{authorization}"
                "Content-Type: multipart/form-data; boundary=scanner-test-boundary\r\n"
                f"Content-Length: {BODY_CAP + 1}\r\n\r\n"
            ).encode()
        )
        connection.sendall(b"x" * 4096)
        connection.settimeout(2)
        response: Final = http.client.HTTPResponse(connection)
        response.begin()
        response.read()
        return response.status


def _chunked_large_body_status(scanner: Scanner) -> int:
    with _tls_connection(scanner.port, scanner.cert) as connection:
        connection.sendall(
            (
                "POST /scan HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Authorization: Bearer {scanner.api_key}\r\n"
                "Content-Type: multipart/form-data; boundary=scanner-test-boundary\r\n"
                "Transfer-Encoding: chunked\r\n\r\n"
            ).encode()
        )
        chunk: Final = b"x" * (1024 * 1024)
        try:
            for _ in range(BODY_CAP // len(chunk) + 1):
                connection.sendall(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            connection.sendall(b"0\r\n\r\n")
        except OSError:
            pass
        response: Final = http.client.HTTPResponse(connection)
        response.begin()
        response.read()
        return response.status


def test_unauthenticated_large_declared_body_is_refused_without_reading_it(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        assert _declared_large_body_status(scanner, None) == 401
        assert not scanner.child_report.exists()


def test_authenticated_large_declared_body_is_refused_without_reading_it(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        assert _declared_large_body_status(scanner, scanner.api_key) == 413
        assert not scanner.child_report.exists()


def test_authenticated_chunked_body_is_stopped_at_the_cap(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        assert _chunked_large_body_status(scanner) == 413
        assert not scanner.child_report.exists()


@pytest.mark.parametrize(("use_llm", "attach_file"), ((True, True), (False, False)))
def test_only_static_zip_uploads_are_accepted(
    tmp_path: Path,
    use_llm: bool,
    attach_file: bool,
) -> None:
    with _running_scanner(tmp_path) as scanner:
        status, body = _post(
            scanner.port,
            scanner.cert,
            scanner.api_key,
            use_llm=use_llm,
            attach_file=attach_file,
        )
        assert (status, body) == (400, REJECTED_SCAN)
        assert not scanner.child_report.exists()


def test_every_pydantic_true_value_is_rejected_even_in_other_cases(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        for value in TRUE_VALUES:
            status, body = _post(scanner.port, scanner.cert, scanner.api_key, use_llm=value)
            assert (value, status, body) == (value, 400, REJECTED_SCAN)
        assert not scanner.child_report.exists()


def test_every_pydantic_false_value_keeps_static_uploads_working(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        for value in FALSE_VALUES:
            status, report = _post(scanner.port, scanner.cert, scanner.api_key, use_llm=value)
            assert (value, status, report["complete"]) == (value, 200, True)
        assert json.loads(scanner.child_report.read_text()) == {"key_environment_present": False}


@pytest.mark.parametrize("value", ("maybe", "2", ""))
def test_unparseable_use_llm_values_are_rejected(tmp_path: Path, value: str) -> None:
    with _running_scanner(tmp_path) as scanner:
        status, body = _post(scanner.port, scanner.cert, scanner.api_key, use_llm=value)
        assert (status, body) == (400, REJECTED_SCAN)
        assert not scanner.child_report.exists()


def test_replay_falls_back_to_receive_after_the_buffered_body(tmp_path: Path) -> None:
    (tmp_path / "stub").mkdir()
    (tmp_path / "stub" / "server.py").write_text(
        "import asyncio\n"
        "from fastapi import FastAPI, Request\n\n"
        "app = FastAPI()\n\n"
        "def authenticate():\n"
        "    pass\n\n"
        "@app.post('/scan')\n"
        "async def scan(request: Request):\n"
        "    await request.body()\n"
        "    try:\n"
        "        message = await asyncio.wait_for(request.receive(), timeout=0.05)\n"
        "    except TimeoutError:\n"
        "        return {'second_receive': 'delegated'}\n"
        "    return {'second_receive': message['type']}\n"
    )
    with _running_scanner(tmp_path) as scanner:
        body: Final = b"short body"
        with _tls_connection(scanner.port, scanner.cert) as connection:
            connection.sendall(
                (
                    "POST /scan HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    f"Authorization: Bearer {scanner.api_key}\r\n"
                    "Content-Type: application/octet-stream\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            response: Final = http.client.HTTPResponse(connection)
            response.begin()
            result: Final = (response.status, json.loads(response.read()))
        assert result == (200, {"second_receive": "delegated"})


def test_a_second_connection_is_served_while_another_connection_is_open(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        with _tls_connection(scanner.port, scanner.cert):
            status, report = _post(scanner.port, scanner.cert, scanner.api_key)
        assert (status, report["complete"]) == (200, True)


@pytest.mark.parametrize(
    "failure",
    (
        "missing-key",
        "unreadable-key",
        "empty-key",
        "short-key",
        "environment-key",
        "missing-cert",
        "invalid-cert",
        "missing-tls-key",
        "mismatched-tls-key",
        "missing-client-ca",
        "invalid-client-ca",
        "unset-client-identities",
        "empty-client-identities",
        "blank-client-identities",
        "empty-client-identity-entry",
        "wildcard-client-identity",
    ),
)
def test_invalid_key_or_tls_configuration_refuses_to_start(tmp_path: Path, failure: str) -> None:
    key_file: Final = tmp_path / "api-key"
    api_key: Final = secrets.token_urlsafe(48)
    key_file.write_text(api_key)
    cert, tls_key = _tls_material(tmp_path / "tls")
    port: Final = _free_port()
    if failure == "missing-key":
        key_file.unlink()
    if failure == "unreadable-key":
        key_file.unlink()
        key_file.mkdir()
    if failure == "empty-key":
        key_file.write_bytes(b"")
    if failure == "short-key":
        key_file.write_bytes(b"x" * 31)
    if failure == "missing-cert":
        cert.unlink()
    if failure == "invalid-cert":
        cert.write_bytes(b"not a certificate")
    if failure == "missing-tls-key":
        tls_key.unlink()
    if failure == "missing-client-ca":
        cert.with_name("ca.pem").unlink()
    if failure == "invalid-client-ca":
        cert.with_name("ca.pem").write_bytes(b"not a certificate")
    if failure == "mismatched-tls-key":
        _, other_key = _tls_material(tmp_path / "other")
        tls_key.write_bytes(other_key.read_bytes())
    environment: Final = {
        **_environment(tmp_path, key_file, cert, tls_key, port),
        **({"SKILL_SCANNER_API_KEY": api_key} if failure == "environment-key" else {}),
        **(
            {"SKILL_SCANNER_CLIENT_IDENTITIES": CLIENT_IDENTITY_FAILURES[failure]}
            if failure in CLIENT_IDENTITY_FAILURES
            else {}
        ),
    }
    if failure == "unset-client-identities":
        del environment["SKILL_SCANNER_CLIENT_IDENTITIES"]

    result: Final = subprocess.run(
        (sys.executable, "-c", START),
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode != 0
    assert result.stderr == INVALID_CONFIGURATION
    assert api_key not in result.stdout + result.stderr


def test_certificate_content_change_exits_nonzero_for_kubelet_restart(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        renewed, _ = _tls_material(tmp_path / "renewed")
        scanner.cert.write_bytes(renewed.read_bytes())

        stdout, stderr = scanner.process.communicate(timeout=10)

        assert scanner.process.returncode != 0
        assert "TLS certificate or key changed" in stderr
        assert scanner.api_key not in stdout + stderr


def _handshake_and_request(port: int, context: ssl.SSLContext) -> int:
    connection: Final = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=10)
    try:
        connection.request("POST", "/scan", body=b"")
        return connection.getresponse().status
    finally:
        connection.close()


def test_a_client_without_a_certificate_from_the_client_ca_is_refused(tmp_path: Path) -> None:
    with _running_scanner(tmp_path) as scanner:
        trusted: Final = ssl.create_default_context(cafile=str(scanner.cert))
        trusted.load_cert_chain(scanner.cert, scanner.cert.with_name("tls.key"))
        # With the right client certificate the handshake completes and the bearer check answers.
        assert _handshake_and_request(scanner.port, trusted) == 401

        anonymous: Final = ssl.create_default_context(cafile=str(scanner.cert))
        with pytest.raises((ssl.SSLError, ConnectionError, http.client.HTTPException)):
            _handshake_and_request(scanner.port, anonymous)

        other_cert, other_key = _tls_material(tmp_path / "other-ca")
        stranger: Final = ssl.create_default_context(cafile=str(scanner.cert))
        stranger.load_cert_chain(other_cert, other_key)
        with pytest.raises((ssl.SSLError, ConnectionError, http.client.HTTPException)):
            _handshake_and_request(scanner.port, stranger)

        # The scanner survives refused handshakes.
        assert _handshake_and_request(scanner.port, trusted) == 401


def _openssl(*arguments: str) -> None:
    subprocess.run(("openssl", *arguments), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@dataclass(frozen=True)
class EastWestCa:
    """A private CA like the east-west one: it signs the scanner's server leaf and every client leaf."""

    directory: Path

    @property
    def cert(self) -> Path:
        return self.directory / "ca.pem"

    def leaf(self, name: str, subject: str, *, usage: str = "clientAuth", alt_names: str = "") -> tuple[Path, Path]:
        key: Final = self.directory / f"{name}.key"
        request: Final = self.directory / f"{name}.csr"
        extensions: Final = self.directory / f"{name}.ext"
        cert: Final = self.directory / f"{name}.crt"
        _openssl("req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", subject, "-keyout", str(key), "-out", str(request))
        extensions.write_text(
            f"extendedKeyUsage={usage}\n" + (f"subjectAltName={alt_names}\n" if alt_names else ""),
        )
        _openssl(
            "x509", "-req", "-in", str(request), "-CA", str(self.cert), "-CAkey", str(self.directory / "ca.key"),
            "-CAcreateserial", "-days", "1", "-extfile", str(extensions), "-out", str(cert),
        )  # fmt: skip
        return cert, key


def _east_west_ca(directory: Path) -> EastWestCa:
    directory.mkdir()
    _openssl(
        "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=test-eastwest-ca",
        "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign",
        "-keyout", str(directory / "ca.key"), "-out", str(directory / "ca.pem"),
    )  # fmt: skip
    return EastWestCa(directory)


@contextmanager
def _pinned_scanner(root: Path, identities: str = GATEWAY_IDENTITY) -> Iterator[tuple[Scanner, EastWestCa]]:
    """A scanner whose server leaf and client CA come from one private CA, pinned to `identities`."""
    key_file: Final = root / "api-key"
    api_key: Final = secrets.token_urlsafe(24)
    key_file.write_text(api_key + "\n")
    authority: Final = _east_west_ca(root / "tls")
    cert, tls_key = authority.leaf("tls", "/CN=skill-scanner", usage="serverAuth", alt_names="IP:127.0.0.1")
    gateway: Final = authority.leaf("gateway", f"/CN={GATEWAY_IDENTITY}")
    port: Final = _free_port()
    process: Final = _launch(
        {
            **_environment(root, key_file, cert, tls_key, port),
            "SKILL_SCANNER_CLIENT_IDENTITIES": identities,
        }
    )
    scanner: Final = Scanner(process, port, api_key, authority.cert, root / "child.json")
    try:
        for _ in range(100):
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(f"Scanner exited before serving: {stdout}{stderr}")
            try:
                # Ready once the gateway's certificate gets an HTTP answer.
                _client_status(scanner, authority, gateway, token=None)
            except OSError:
                time.sleep(0.05)
            else:
                break
        else:
            pytest.fail("Scanner did not start within five seconds")
        yield scanner, authority
    finally:
        if process.poll() is None:
            process.terminate()
        stdout, stderr = process.communicate(timeout=10)
        assert api_key not in stdout + stderr
        (root / "stderr.txt").write_text(stderr)


def _client_status(
    scanner: Scanner,
    authority: EastWestCa,
    pair: tuple[Path, Path] | None,
    *,
    token: str | None,
) -> int:
    """POST /scan with this client certificate (or none) and return the HTTP status."""
    context: Final = ssl.create_default_context(cafile=str(authority.cert))
    if pair is not None:
        context.load_cert_chain(*pair)
    connection: Final = http.client.HTTPSConnection("127.0.0.1", scanner.port, context=context, timeout=10)
    try:
        connection.request(
            "POST",
            "/scan",
            body=b"",
            headers={"Authorization": f"Bearer {token}"} if token is not None else {},
        )
        response: Final = connection.getresponse()
        response.read()
        return response.status
    finally:
        connection.close()


REFUSED: Final = (ssl.SSLError, ConnectionError, http.client.HTTPException)


def test_only_the_pinned_gateway_certificate_reaches_the_bearer_check(tmp_path: Path) -> None:
    with _pinned_scanner(tmp_path) as (scanner, authority):
        gateway: Final = (authority.directory / "gateway.crt", authority.directory / "gateway.key")
        # The gateway's certificate is served: without the key it gets the bearer
        # check's 401, with the key the request passes it (400: the body is no upload).
        assert _client_status(scanner, authority, gateway, token=None) == 401
        assert _client_status(scanner, authority, gateway, token=scanner.api_key) == 400

        # Another leaf from the same CA is closed before any HTTP answer, even
        # with the right bearer key: it never reaches the bearer check.
        model: Final = authority.leaf("model", "/CN=eastwest-nim-lu133-kimi-k3-1-pro")
        with pytest.raises(REFUSED):
            _client_status(scanner, authority, model, token=scanner.api_key)
        with pytest.raises(REFUSED):
            _client_status(scanner, authority, model, token=None)

        # No client certificate at all fails the handshake.
        with pytest.raises(REFUSED):
            _client_status(scanner, authority, None, token=scanner.api_key)

        # The scanner survives refusals and still serves the gateway.
        assert _client_status(scanner, authority, gateway, token=scanner.api_key) == 400
        assert not scanner.child_report.exists()
    assert (tmp_path / "stderr.txt").read_text().count(IDENTITY_REFUSED) == 2


@pytest.mark.parametrize(
    ("subject", "alt_names"),
    (
        ("/CN=eastwest-litellm-staging", ""),
        ("/CN=eastwest", ""),
        ("/CN=xeastwest-litellm", ""),
        ("/CN=EASTWEST-LITELLM", ""),
        ("/CN=eastwest-litellm.attacker.example", ""),
        ("/CN=*", ""),
        ("/CN=other", "DNS:*.eastwest-litellm"),
        ("/CN=other", "DNS:eastwest-litellm.svc"),
        # The name appears, but not as a common name or a DNS alternative name.
        ("/O=eastwest-litellm/CN=other", ""),
        ("/CN=other", "email:eastwest-litellm"),
        ("/CN=other", "URI:eastwest-litellm"),
        # No common name and no alternative name at all: nothing to match, so nothing is served.
        ("/O=nameless", ""),
        ("/O=nameless", "IP:127.0.0.1"),
    ),
)
def test_a_near_miss_identity_from_the_same_ca_is_refused(tmp_path: Path, subject: str, alt_names: str) -> None:
    with _pinned_scanner(tmp_path) as (scanner, authority):
        near_miss: Final = authority.leaf("near-miss", subject, alt_names=alt_names)
        with pytest.raises(REFUSED):
            _client_status(scanner, authority, near_miss, token=scanner.api_key)
    assert IDENTITY_REFUSED in (tmp_path / "stderr.txt").read_text()


def test_an_exact_dns_alternative_name_or_a_second_listed_identity_is_served(tmp_path: Path) -> None:
    with _pinned_scanner(tmp_path, identities=f" {GATEWAY_IDENTITY} , staging-gateway.internal ") as (scanner, authority):
        by_dns_name: Final = authority.leaf("dns", "/CN=other", alt_names="DNS:eastwest-litellm")
        second: Final = authority.leaf("second", "/CN=staging-gateway.internal")
        unlisted: Final = authority.leaf("unlisted", "/CN=other", alt_names="DNS:other.internal")
        assert _client_status(scanner, authority, by_dns_name, token=None) == 401
        assert _client_status(scanner, authority, second, token=None) == 401
        with pytest.raises(REFUSED):
            _client_status(scanner, authority, unlisted, token=None)


def _without_script_header(path: Path) -> str:
    """The adapter source without its PEP 723 `# /// script` dependency block."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    start = lines.index("# /// script\n")
    end = lines.index("# ///\n", start + 1)
    return "".join(lines[:start] + lines[end + 1 :])


def test_scanner_copy_differs_from_upstream_adapter_only_in_its_dependency_header() -> None:
    # The upstream package stays verbatim (the overlay build checks it), so the
    # pinned adapter lives in tools/. Any other upstream change must be ported here.
    assert _without_script_header(TOOLS / "server.py") == _without_script_header(ADAPTER / "server.py")
    assert (TOOLS / "server.py").read_bytes() != (ADAPTER / "server.py").read_bytes()
