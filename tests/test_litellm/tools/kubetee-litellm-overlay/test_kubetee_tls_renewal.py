# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Expiry guard for the guest's ACME certificate (Phase 6 tls_possession).

A certificate issued at container start is renewed by restarting the
container: GET /kubetee/tls-renewal answers 503 once the serving certificate
is due, and the liveness probe pointed at it makes kubelet restart the
container, which generates a new key and orders a new certificate. Each pod
falls due at its own time, between two thirds and seven ninths of the
certificate lifetime.
"""

from __future__ import annotations

import datetime
import importlib.util
import sys
import types
from pathlib import Path
from typing import Final

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

_OVERLAY: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


acme: Final = _load("kubetee_acme")

DOMAIN: Final = "staging-llm.kubetee.ai"
NOT_BEFORE: Final = datetime.datetime(2026, 12, 7, 1, 6, 28, tzinfo=datetime.UTC)


def _leaf(
    days: float, key: ec.EllipticCurvePrivateKey | None = None, not_before: datetime.datetime = NOT_BEFORE
) -> x509.Certificate:
    signer: Final = key or ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, DOMAIN)])
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(signer.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_before + datetime.timedelta(days=days))
        .sign(signer, hashes.SHA256())
    )


@pytest.mark.parametrize("days", [90, 47])
def test_renewal_falls_due_between_two_thirds_and_seven_ninths_of_the_lifetime(days: int) -> None:
    lifetime: Final = datetime.timedelta(days=days)
    for _ in range(32):
        due = acme.renewal_due_at(_leaf(days))
        assert NOT_BEFORE + lifetime * 2 / 3 <= due < NOT_BEFORE + lifetime * 7 / 9


def test_refuses_a_certificate_without_a_validity_period() -> None:
    with pytest.raises(ValueError, match="validity"):
        acme.renewal_due_at(_leaf(0))


def test_each_key_falls_due_at_its_own_fixed_time() -> None:
    key: Final = ec.generate_private_key(ec.SECP256R1())
    assert acme.renewal_due_at(_leaf(90, key)) == acme.renewal_due_at(_leaf(90, key))
    times: Final = {acme.renewal_due_at(_leaf(90)) for _ in range(32)}
    assert len(times) == 32
    midpoint: Final = NOT_BEFORE + datetime.timedelta(days=65)
    assert any(t < midpoint for t in times)
    assert any(t >= midpoint for t in times)


def _pem(*certificates: x509.Certificate) -> bytes:
    return b"".join(c.public_bytes(serialization.Encoding.PEM) for c in certificates)


def _acme_environ(cert_path: Path) -> dict[str, str]:
    return {"KUBETEE_ACME_DIRECTORY": "https://ca.test/directory", "KUBETEE_TLS_CERT": str(cert_path)}


def test_static_mode_never_asks_for_a_restart(tmp_path: Path) -> None:
    """A restart cannot renew a pair the KBS delivers, so only ACME mode renews."""
    expired: Final = NOT_BEFORE + datetime.timedelta(days=400)
    environ: Final = {"KUBETEE_TLS_CERT": str(tmp_path / "absent.crt")}
    assert acme.renewal_status(environ, expired) == (200, {"status": "ok", "mode": "static"})


def test_acme_mode_answers_ok_until_the_leaf_falls_due_then_asks_for_a_restart(tmp_path: Path) -> None:
    leaf: Final = _leaf(90)
    issuer: Final = _leaf(365)
    cert_path: Final = tmp_path / "tls.crt"
    cert_path.write_bytes(_pem(leaf, issuer))
    due: Final = acme.renewal_due_at(leaf)
    times: Final = {"not_after": leaf.not_valid_after_utc.isoformat(), "renew_at": due.isoformat()}
    environ: Final = _acme_environ(cert_path)
    assert acme.renewal_status(environ, NOT_BEFORE) == (200, {"status": "ok", "mode": "acme", **times})
    before: Final = due - datetime.timedelta(microseconds=1)
    assert acme.renewal_status(environ, before) == (200, {"status": "ok", "mode": "acme", **times})
    assert acme.renewal_status(environ, due) == (503, {"status": "renew", "mode": "acme", **times})
    expired: Final = leaf.not_valid_after_utc + datetime.timedelta(days=1)
    assert acme.renewal_status(environ, expired) == (503, {"status": "renew", "mode": "acme", **times})


@pytest.mark.parametrize("content", [None, b"", b"not a certificate"])
def test_acme_mode_asks_for_a_restart_when_the_certificate_cannot_be_read(
    tmp_path: Path, content: bytes | None
) -> None:
    cert_path: Final = tmp_path / "tls.crt"
    if content is not None:
        cert_path.write_bytes(content)
    status, body = acme.renewal_status(_acme_environ(cert_path), NOT_BEFORE)
    assert status == 503
    assert set(body) == {"status", "mode", "detail"}
    assert (body["status"], body["mode"]) == ("error", "acme")
    assert body["detail"].startswith("the serving certificate cannot be read: ")


def _paths(app: FastAPI) -> list[str]:
    return [route.path for route in app.routes if isinstance(route, APIRoute)]


def test_the_route_answers_what_kubelet_acts_on(tmp_path: Path) -> None:
    cert_path: Final = tmp_path / "tls.crt"
    app: Final = FastAPI()
    acme.mount_renewal_route(app, _acme_environ(cert_path))
    client: Final = TestClient(app)
    now: Final = datetime.datetime.now(datetime.UTC)
    fresh: Final = _leaf(90, not_before=now - datetime.timedelta(hours=1))
    due: Final = _leaf(90, not_before=now - datetime.timedelta(days=80))
    for leaf, code, status in ((fresh, 200, "ok"), (due, 503, "renew")):
        cert_path.write_bytes(_pem(leaf))
        response = client.get(acme.RENEWAL_PATH)
        assert response.status_code == code
        assert response.json() == {
            "status": status,
            "mode": "acme",
            "not_after": leaf.not_valid_after_utc.isoformat(),
            "renew_at": acme.renewal_due_at(leaf).isoformat(),
        }


def test_the_route_answers_ok_in_static_mode_and_mounts_once(tmp_path: Path) -> None:
    app: Final = FastAPI()
    environ: Final = {"KUBETEE_TLS_CERT": str(tmp_path / "absent.crt")}
    acme.mount_renewal_route(app, environ)
    acme.mount_renewal_route(app, environ)
    assert _paths(app).count(acme.RENEWAL_PATH) == 1
    response: Final = TestClient(app).get(acme.RENEWAL_PATH)
    assert (response.status_code, response.json()) == (200, {"status": "ok", "mode": "static"})


def test_the_route_stays_out_of_the_openapi_spec(tmp_path: Path) -> None:
    """LiteLLM's /openapi.json and the Gamma customer spec are both built from app.openapi()."""
    app: Final = FastAPI()
    acme.mount_renewal_route(app, {"KUBETEE_TLS_CERT": str(tmp_path / "absent.crt")})
    spec: Final = app.openapi()
    assert acme.RENEWAL_PATH not in spec.get("paths", {})
    route: Final = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == acme.RENEWAL_PATH)
    assert (route.include_in_schema, route.response_model) == (False, None)
    assert TestClient(app).get(acme.RENEWAL_PATH).status_code == 200


@pytest.fixture
def proxy_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """The app the attestation callback mounts its routes on."""
    app: Final = FastAPI()
    proxy_server: Final = types.ModuleType("litellm.proxy.proxy_server")
    setattr(proxy_server, "app", app)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy_server)
    monkeypatch.syspath_prepend(str(_OVERLAY))
    return app


def test_the_attestation_callback_mounts_the_renewal_route(proxy_app: FastAPI) -> None:
    _load("kubetee_attestation")
    paths: Final = _paths(proxy_app)
    assert "/v1/attestation" in paths
    assert acme.RENEWAL_PATH in paths


def test_a_failed_attestation_mount_does_not_hide_the_renewal_route(
    proxy_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    attestation: Final = _load("kubetee_attestation")
    later: Final = FastAPI()
    monkeypatch.setattr(sys.modules["litellm.proxy.proxy_server"], "app", later)

    def refuse() -> None:
        raise RuntimeError("attestation route refused")

    monkeypatch.setattr(attestation, "_mount_attestation_route", refuse)
    attestation._mount_once()
    assert _paths(later) == [acme.RENEWAL_PATH]
