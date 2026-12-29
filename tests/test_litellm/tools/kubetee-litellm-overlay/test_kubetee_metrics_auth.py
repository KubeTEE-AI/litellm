# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The gateway's /metrics opens only for its guest-minted Kubernetes metrics identity."""

from __future__ import annotations

import asyncio
import base64
import datetime
import io
import json
import os
import ssl
import subprocess
import sys
import textwrap
import time
import urllib.error
from pathlib import Path

import jwt
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_metrics_auth as metrics_auth  # noqa: E402

SUBJECT = "system:serviceaccount:staging-litellm:litellm-metrics"
AUDIENCE = "kubetee-litellm-metrics"
ISSUER = "https://kubernetes.default.svc.cluster.local"
KID = "signing-key-1"
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _jwks(*pairs):
    keys = []
    for kid, private in pairs:
        entry = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key()))
        entry.update({"kid": kid, "use": "sig", "alg": "RS256"})
        keys.append(entry)
    return {"keys": keys}


def _token(*, key=SIGNING_KEY, kid=KID, **overrides):
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": [AUDIENCE], "sub": SUBJECT, "iat": now, "nbf": now, "exp": now + 21600}
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm="RS256", headers={"kid": kid})


def _b64(value) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()


class Fetch:
    def __init__(self, document):
        self.document = document
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if isinstance(self.document, Exception):
            raise self.document
        return self.document


def _verifier(clock=time.time):
    fetch = Fetch(_jwks((KID, SIGNING_KEY)))
    verifier = metrics_auth.MetricsTokenVerifier(
        subject=SUBJECT, audience=AUDIENCE, issuer=ISSUER, fetch_jwks=fetch, clock=clock
    )
    return verifier, fetch


def _verify(verifier, token) -> bool:
    return asyncio.run(verifier.verify(token))


def test_the_metrics_identity_verifies():
    verifier, fetch = _verifier()
    assert _verify(verifier, _token()) is True
    assert _verify(verifier, _token()) is True
    assert fetch.calls == 1


NOW = int(time.time())


@pytest.mark.parametrize(
    "overrides",
    [
        {"sub": "system:serviceaccount:staging-litellm:default"},
        {"sub": "system:serviceaccount:litellm:litellm-metrics"},
        {"aud": ["https://kubernetes.default.svc.cluster.local"]},
        {"iss": "https://attacker.example"},
        {"iat": NOW - 30000, "nbf": NOW - 30000, "exp": NOW - 3600},
        {"nbf": NOW + 3600},
        {"exp": None},
        {"sub": None},
        {"aud": None},
        {"iss": None},
    ],
)
def test_any_other_claim_is_refused(overrides):
    verifier, _ = _verifier()
    assert _verify(verifier, _token(**overrides)) is False


def test_a_token_signed_by_another_key_is_refused():
    verifier, _ = _verifier()
    assert _verify(verifier, _token(key=OTHER_KEY)) is False


def test_tokens_that_are_not_rs256_are_refused():
    verifier, fetch = _verifier()
    claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": SUBJECT, "iat": NOW, "exp": NOW + 600}
    hmac = jwt.encode(claims, "an-hmac-secret-of-at-least-32-bytes!!", algorithm="HS256", headers={"kid": KID})
    unsigned = _b64({"alg": "none", "kid": KID}) + "." + _b64(claims) + "."
    ec_signed = jwt.encode(claims, ec.generate_private_key(ec.SECP256R1()), algorithm="ES256", headers={"kid": KID})
    for token in (hmac, unsigned, ec_signed):
        assert _verify(verifier, token) is False
    assert fetch.calls == 0


def test_virtual_keys_and_garbage_are_refused_without_a_key_fetch():
    verifier, fetch = _verifier()
    for token in ("sk-1234", "", "a.b.c", "x" * 10000, _token() + "x" * 9000):
        assert _verify(verifier, token) is False
    assert fetch.calls == 0


def test_unknown_key_ids_refetch_at_most_once_a_minute():
    now = [1000.0]
    verifier, fetch = _verifier(clock=lambda: now[0])
    assert _verify(verifier, _token()) is True
    for _ in range(5):
        assert _verify(verifier, _token(kid="unknown")) is False
    assert fetch.calls == 1
    now[0] += 61
    assert _verify(verifier, _token(kid="unknown")) is False
    assert fetch.calls == 2


def test_a_rotated_signing_key_is_picked_up():
    now = [1000.0]
    verifier, fetch = _verifier(clock=lambda: now[0])
    assert _verify(verifier, _token()) is True
    fetch.document = _jwks((KID, SIGNING_KEY), ("rotated", OTHER_KEY))
    now[0] += 61
    assert _verify(verifier, _token(key=OTHER_KEY, kid="rotated")) is True


def test_signing_keys_that_cannot_be_reread_are_not_used():
    now = [1000.0]
    verifier, fetch = _verifier(clock=lambda: now[0])
    assert _verify(verifier, _token()) is True
    fetch.document = OSError("API server unreachable")
    now[0] += 3601
    assert _verify(verifier, _token()) is False
    fetch.document = _jwks((KID, SIGNING_KEY))
    now[0] += 61
    assert _verify(verifier, _token()) is True


def test_a_key_set_without_an_rs256_signing_key_verifies_nothing():
    verifier, fetch = _verifier()
    fetch.document = {"keys": [{"kty": "EC", "kid": KID, "crv": "P-256", "x": "AA", "y": "AA"}]}
    assert _verify(verifier, _token()) is False


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv(metrics_auth.SUBJECT_ENV, SUBJECT)
    monkeypatch.setenv(metrics_auth.AUDIENCE_ENV, AUDIENCE)
    monkeypatch.setenv(metrics_auth.ISSUER_ENV, ISSUER)


@pytest.fixture
def middleware(configured, monkeypatch):
    from litellm.proxy.middleware import prometheus_auth_middleware as module

    original = module.PrometheusAuthMiddleware.__call__

    async def native_auth(**_):
        raise AssertionError("LiteLLM key authentication must not decide /metrics")

    monkeypatch.setattr(module, "user_api_key_auth", native_auth)
    verifier, _ = _verifier()
    assert metrics_auth.install(module, verifier=verifier) is True
    try:
        yield module
    finally:
        module.PrometheusAuthMiddleware.__call__ = original


def _call(module, path, authorization=None):
    reached = []

    async def app(scope, receive, send):
        reached.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"metrics"})

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    headers = [] if authorization is None else [(b"authorization", authorization.encode())]
    scope = {"type": "http", "method": "GET", "path": path, "root_path": "", "headers": headers, "query_string": b""}
    asyncio.run(module.PrometheusAuthMiddleware(app)(scope, receive, send))
    return sent[0]["status"], reached, b"".join(m.get("body", b"") for m in sent[1:])


def test_metrics_open_for_the_metrics_identity(middleware):
    assert _call(middleware, "/metrics", "Bearer " + _token())[:2] == (200, ["/metrics"])
    assert _call(middleware, "/metrics/", "bearer " + _token())[:2] == (200, ["/metrics/"])


@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer sk-1234", "Basic dXNlcjpwYXNz", "Bearer", "Bearer " + _token(sub="system:serviceaccount:x:y")],
)
def test_metrics_refuse_everything_else(middleware, authorization):
    status, reached, body = _call(middleware, "/metrics", authorization)
    assert (status, reached) == (401, [])
    assert b"sk-1234" not in body and b"eyJ" not in body


def test_other_routes_are_untouched(middleware):
    assert _call(middleware, "/health/liveliness")[:2] == (200, ["/health/liveliness"])


def test_an_unconfigured_gateway_keeps_native_metrics_auth(monkeypatch):
    for name in (metrics_auth.SUBJECT_ENV, metrics_auth.AUDIENCE_ENV, metrics_auth.ISSUER_ENV):
        monkeypatch.delenv(name, raising=False)
    from litellm.proxy.middleware import prometheus_auth_middleware as module

    original = module.PrometheusAuthMiddleware.__call__
    assert metrics_auth.install(module) is False
    assert module.PrometheusAuthMiddleware.__call__ is original
    metrics_auth.assert_installed()


@pytest.mark.parametrize(
    "environment",
    [
        {metrics_auth.SUBJECT_ENV: SUBJECT, metrics_auth.ISSUER_ENV: ISSUER},
        {metrics_auth.SUBJECT_ENV: SUBJECT, metrics_auth.AUDIENCE_ENV: AUDIENCE},
        {metrics_auth.SUBJECT_ENV: SUBJECT, metrics_auth.AUDIENCE_ENV: " ", metrics_auth.ISSUER_ENV: ISSUER},
        {metrics_auth.SUBJECT_ENV: "litellm-metrics", metrics_auth.AUDIENCE_ENV: AUDIENCE, metrics_auth.ISSUER_ENV: ISSUER},
        {metrics_auth.SUBJECT_ENV: SUBJECT + " ", metrics_auth.AUDIENCE_ENV: AUDIENCE, metrics_auth.ISSUER_ENV: ISSUER},
    ],
)
def test_partial_or_malformed_configuration_fails(environment):
    with pytest.raises(metrics_auth.MetricsAuthConfigError):
        metrics_auth.configuration(environment)


def test_a_configured_but_missing_install_is_detected(configured):
    from litellm.proxy.middleware import prometheus_auth_middleware as module

    assert not getattr(module.PrometheusAuthMiddleware.__call__, "_kubetee_metrics_auth", False)
    with pytest.raises(RuntimeError):
        metrics_auth.assert_installed()


def _self_signed_ca() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-cluster-ca")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


def test_signing_keys_come_from_the_api_server_over_pinned_tls13(tmp_path, monkeypatch):
    (tmp_path / "token").write_text("gateway-identity\n")
    (tmp_path / "ca.crt").write_bytes(_self_signed_ca())
    seen = {}

    class Opener:
        def open(self, request, timeout):
            seen.update(url=request.full_url, auth=request.get_header("Authorization"), timeout=timeout)
            return io.BytesIO(json.dumps(_jwks((KID, SIGNING_KEY))).encode())

    def opener(context):
        seen["context"] = context
        return Opener()

    monkeypatch.setattr(metrics_auth, "_opener", opener)
    document = metrics_auth.kubernetes_jwks(
        str(tmp_path), {"KUBERNETES_SERVICE_HOST": "10.43.0.1", "KUBERNETES_SERVICE_PORT": "443"}
    )
    assert document["keys"][0]["kid"] == KID
    assert seen["url"] == "https://10.43.0.1:443/openid/v1/jwks"
    assert seen["auth"] == "Bearer gateway-identity"
    assert seen["context"].minimum_version == ssl.TLSVersion.TLSv1_3
    assert seen["context"].verify_mode == ssl.CERT_REQUIRED
    assert seen["context"].check_hostname is True


def _api_server_serves(accept):
    """kube-apiserver's /openid/v1/jwks produces only application/jwk-set+json.
    Measured on the kubetee cluster (2026-12-06): Accept application/json gets
    406 Not Acceptable; application/jwk-set+json, */* or no Accept gets 200."""
    if accept is None:
        return True
    kinds = {part.split(";", 1)[0].strip() for part in accept.split(",")}
    return bool(kinds & {"application/jwk-set+json", "application/*", "*/*"})


def test_the_key_request_accepts_what_the_api_server_serves(tmp_path, monkeypatch):
    (tmp_path / "token").write_text("gateway-identity\n")
    (tmp_path / "ca.crt").write_bytes(_self_signed_ca())

    class ApiServer:
        def open(self, request, timeout):
            if not _api_server_serves(request.get_header("Accept")):
                raise urllib.error.HTTPError(request.full_url, 406, "Not Acceptable", {}, io.BytesIO(b""))
            return io.BytesIO(json.dumps(_jwks((KID, SIGNING_KEY))).encode())

    monkeypatch.setattr(metrics_auth, "_opener", lambda context: ApiServer())
    document = metrics_auth.kubernetes_jwks(
        str(tmp_path), {"KUBERNETES_SERVICE_HOST": "10.43.0.1", "KUBERNETES_SERVICE_PORT": "443"}
    )
    assert document["keys"][0]["kid"] == KID


def test_the_guard_attaches_when_the_middleware_module_is_imported_later():
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(OVERLAY)!r})
        import kubetee_metrics_auth
        kubetee_metrics_auth.install_on_import()
        assert "{metrics_auth.MIDDLEWARE_MODULE}" not in sys.modules
        kubetee_metrics_auth.assert_installed()
        print("attached")
        """
    )
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
        **{
            metrics_auth.SUBJECT_ENV: SUBJECT,
            metrics_auth.AUDIENCE_ENV: AUDIENCE,
            metrics_auth.ISSUER_ENV: ISSUER,
        },
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", script], env=environment, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("attached")
