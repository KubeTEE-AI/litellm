from __future__ import annotations

import http.client
import importlib.util
import json
import os
import ssl
import sys
import tempfile
import time
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

API_KEY: Final = Path("/run/secrets/skill-scanner/api-key").read_bytes().removesuffix(b"\n").decode()
SPEC: Final = importlib.util.spec_from_file_location("skill_scanning", "/contract/skill_scanning.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Cannot load SkillScanReport")
CONTRACT: Final = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CONTRACT
SPEC.loader.exec_module(CONTRACT)
BODY_LIMIT: Final = 65 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ScanSummary:
    fixture: str
    http: int
    complete: bool
    risk_score: int
    scanner_version: str
    finding_ids: tuple[str, ...]
    limitations: tuple[str, ...]


def _write_archive(root: Path, name: str, files: Mapping[str, str]) -> Path:
    destination: Final = root / f"{name}.zip"
    with zipfile.ZipFile(destination, "w") as archive:
        for relative_path, content in files.items():
            archive.writestr(relative_path, content)
    return destination


def _post(archive: Path, token: str | None) -> tuple[int, bytes]:
    content: Final = archive.read_bytes()
    boundary: Final = "kubetee-smoke-boundary"
    body: Final = b"".join(
        (
            b'--kubetee-smoke-boundary\r\nContent-Disposition: form-data; name="source"\r\n\r\n',
            b'{"source":"upload"}',
            b'\r\n--kubetee-smoke-boundary\r\nContent-Disposition: form-data; name="use_llm"\r\n\r\nfalse\r\n',
            b'--kubetee-smoke-boundary\r\nContent-Disposition: form-data; name="file"; filename="skill.zip"\r\n',
            b"Content-Type: application/zip\r\n\r\n",
            content,
            b"\r\n--kubetee-smoke-boundary--\r\n",
        )
    )
    context: Final = ssl.create_default_context(cafile="/run/tls/tls.crt")
    context.load_cert_chain("/run/tls/tls.crt", "/run/tls/tls.key")
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    connection: Final = http.client.HTTPSConnection("127.0.0.1", 8443, context=context, timeout=600)
    try:
        connection.request(
            "POST",
            "/scan",
            body=body,
            headers={
                "Accept-Encoding": "identity",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
                **({"Authorization": f"Bearer {token}"} if token is not None else {}),
            },
        )
        response: Final = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _unauthenticated_large_body_status() -> int:
    context: Final = ssl.create_default_context(cafile="/run/tls/tls.crt")
    context.load_cert_chain("/run/tls/tls.crt", "/run/tls/tls.key")
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    connection: Final = http.client.HTTPSConnection("127.0.0.1", 8443, context=context, timeout=5)
    try:
        connection.putrequest("POST", "/scan")
        connection.putheader("Content-Type", "multipart/form-data; boundary=kubetee-smoke-boundary")
        connection.putheader("Content-Length", str(BODY_LIMIT + 1))
        connection.endheaders()
        connection.send(b"x" * 4096)
        response: Final = connection.getresponse()
        response.read()
        return response.status
    finally:
        connection.close()


def _unauthenticated_response_when_ready(archive: Path) -> tuple[int, bytes]:
    for _ in range(600):
        try:
            return _post(archive, None)
        except (OSError, http.client.HTTPException):
            time.sleep(0.1)
    raise RuntimeError("Scanner did not become ready")


def _scan(archive: Path) -> ScanSummary:
    status, raw = _post(archive, API_KEY)
    if status != 200:
        raise RuntimeError(f"Scan of {archive.name} returned HTTP {status}")
    report: Final = CONTRACT.SkillScanReport.model_validate_json(raw)
    return ScanSummary(
        fixture=archive.name,
        http=status,
        complete=report.complete,
        risk_score=report.risk_score,
        scanner_version=report.scanner_version,
        finding_ids=tuple(finding.rule_id for finding in report.findings),
        limitations=tuple(report.limitations),
    )


def _emit(value: str) -> None:
    sys.stdout.write(value + "\n")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="skill-scanner-smoke-") as directory:
        root: Final = Path(directory)
        benign: Final = _write_archive(
            root,
            "benign",
            {"SKILL.md": "# Benign smoke skill\n\nRead the provided files and summarize them.\n"},
        )
        dependencies: Final = _write_archive(
            root,
            "deps",
            {
                "requirements.txt": "requests==2.19.1\nPyYAML==5.3\n",
                "package.json": (
                    '{\n  "name": "deps-probe",\n  "version": "1.0.0",\n  "private": true,\n'
                    '  "dependencies": {\n    "lodash": "4.17.15"\n  }\n}\n'
                ),
                "SKILL.md": "# Dependency smoke skill\n",
            },
        )
        no_token_status, _ = _unauthenticated_response_when_ready(benign)
        wrong_token_status, _ = _post(benign, "wrong-token")
        assert (no_token_status, wrong_token_status) == (401, 401)
        _emit(json.dumps({"no_token": no_token_status, "wrong_token": wrong_token_status}, sort_keys=True))
        large_body_status: Final = _unauthenticated_large_body_status()
        assert large_body_status == 401
        _emit(
            json.dumps(
                {"unauthenticated_declared_body_bytes": BODY_LIMIT + 1, "http": large_body_status},
                sort_keys=True,
            )
        )
        benign_summary: Final = _scan(benign)
        assert benign_summary.complete and not benign_summary.finding_ids
        _emit(json.dumps(asdict(benign_summary), sort_keys=True))
        dependency_started: Final = time.monotonic()
        dependency_summary: Final = _scan(dependencies)
        dependency_seconds: Final = time.monotonic() - dependency_started
        assert dependency_summary.complete and "SC4" in dependency_summary.finding_ids
        _emit(json.dumps(asdict(dependency_summary), sort_keys=True))
        _emit(json.dumps({"dependency_scan_seconds": round(dependency_seconds, 3)}, sort_keys=True))
    pid_1_environment: Final = Path("/proc/1/environ").read_bytes().split(b"\0")
    assert not any(entry.startswith(b"SKILL_SCANNER_API_KEY=") for entry in pid_1_environment)
    assert "SKILL_SCANNER_API_KEY" not in os.environ
    _emit(
        json.dumps(
            {
                "scanner_pid_1_api_key_environment_present": False,
                "smoke_process_api_key_environment_present": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
