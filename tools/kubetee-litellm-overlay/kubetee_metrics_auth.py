# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Kubernetes service-account authentication for the gateway's /metrics.

LiteLLM's PrometheusAuthMiddleware accepts only LiteLLM virtual keys
(``sk-``). KubeTEE keeps every LiteLLM key out of Kubernetes Secrets, so the
guest mints a six-hour token for the ``litellm-metrics`` service account,
with its own audience, and patches it into the scrape Secret. This module
replaces the middleware's decision on /metrics with verification of that
token: an RS256 signature by one of the cluster's service-account signing
keys (``/openid/v1/jwks`` on the in-cluster API server, TLS 1.3 pinned to the
service-account CA), the exact issuer, the metrics audience, the exact
subject, and the validity window. Nothing else opens /metrics: virtual keys,
the master key and anonymous requests get 401, so no customer key can read
gateway-wide usage.

Opt-in: a gateway with KUBETEE_METRICS_SUBJECT set installs it, and then
KUBETEE_METRICS_AUDIENCE and KUBETEE_METRICS_ISSUER are required too.
Signing keys are re-read at most once a minute for an unknown key id and at
least hourly; keys that cannot be re-read are dropped, never reused. No token
is ever logged.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import ssl
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Final

SUBJECT_ENV: Final = "KUBETEE_METRICS_SUBJECT"
AUDIENCE_ENV: Final = "KUBETEE_METRICS_AUDIENCE"
ISSUER_ENV: Final = "KUBETEE_METRICS_ISSUER"
MIDDLEWARE_MODULE: Final = "litellm.proxy.middleware.prometheus_auth_middleware"
ACCOUNT_DIR: Final = "/var/run/secrets/kubernetes.io/serviceaccount"
_MARKER: Final = "_kubetee_metrics_auth"
_LEEWAY_S: Final = 30
_MIN_REFRESH_S: Final = 60.0
_MAX_KEY_AGE_S: Final = 3600.0
_MAX_TOKEN_CHARS: Final = 8192
_REFUSAL: Final = json.dumps({"error": "metrics require the gateway's Kubernetes metrics identity"}).encode()


class MetricsAuthConfigError(RuntimeError):
    """Raised when the metrics identity is only partly configured."""


def configuration(environ: Mapping[str, str] = os.environ) -> tuple[str, str, str] | None:
    """Return (subject, audience, issuer), or None when the gateway did not opt in."""
    subject = environ.get(SUBJECT_ENV)
    if subject is None:
        return None
    audience = environ.get(AUDIENCE_ENV) or ""
    issuer = environ.get(ISSUER_ENV) or ""
    values = {SUBJECT_ENV: subject, AUDIENCE_ENV: audience, ISSUER_ENV: issuer}
    bad = sorted(name for name, value in values.items() if not value or value != value.strip() or " " in value)
    if bad:
        raise MetricsAuthConfigError("metrics authentication needs a non-empty " + ", ".join(bad))
    parts = subject.split(":")
    if len(parts) != 4 or parts[:2] != ["system", "serviceaccount"] or not all(parts[2:]):
        raise MetricsAuthConfigError(f"{SUBJECT_ENV} must name one service account")
    return subject, audience, issuer


def _opener(context: ssl.SSLContext) -> urllib.request.OpenerDirector:
    # No proxy: the API server is reached only on its in-cluster address.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context))


def kubernetes_jwks(account_dir: str = ACCOUNT_DIR, environ: Mapping[str, str] = os.environ) -> Mapping[str, Any]:
    """Read the cluster's service-account signing keys from the in-cluster API server."""
    host = environ["KUBERNETES_SERVICE_HOST"]
    port = environ["KUBERNETES_SERVICE_PORT"]
    if ":" in host:
        host = f"[{host}]"
    context = ssl.create_default_context(cafile=os.path.join(account_dir, "ca.crt"))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    with open(os.path.join(account_dir, "token")) as handle:
        identity = handle.read().strip()
    # The API server serves this route only as application/jwk-set+json and
    # answers 406 Not Acceptable to Accept: application/json alone.
    request = urllib.request.Request(
        f"https://{host}:{port}/openid/v1/jwks",
        headers={"Authorization": "Bearer " + identity, "Accept": "application/jwk-set+json, application/json"},
    )
    with _opener(context).open(request, timeout=10) as response:
        return json.load(response)


def _rs256_keys(document: Mapping[str, Any]) -> dict[str, Any]:
    import jwt

    keys: dict[str, Any] = {}
    for entry in document.get("keys") or ():
        if not isinstance(entry, Mapping) or entry.get("kty") != "RSA":
            continue
        kid = entry.get("kid")
        if not isinstance(kid, str) or not kid or entry.get("use", "sig") != "sig":
            continue
        if entry.get("alg", "RS256") != "RS256":
            continue
        keys[kid] = jwt.PyJWK(dict(entry), algorithm="RS256").key
    if not keys:
        raise ValueError("the key set holds no RS256 signing key")
    return keys


_last_log: dict[str, float] = {}


def _log(message: str) -> None:
    now = time.monotonic()
    if now - _last_log.get(message, -_MIN_REFRESH_S) >= _MIN_REFRESH_S:
        _last_log[message] = now
        print("kubetee metrics auth: " + message, file=sys.stderr, flush=True)


class MetricsTokenVerifier:
    """Verifies the metrics identity against the cluster's signing keys."""

    def __init__(
        self,
        *,
        subject: str,
        audience: str,
        issuer: str,
        fetch_jwks: Callable[[], Mapping[str, Any]] = kubernetes_jwks,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.subject = subject
        self.audience = audience
        self.issuer = issuer
        self._fetch_jwks = fetch_jwks
        self._clock = clock
        self._keys: dict[str, Any] = {}
        self._read_at: float | None = None

    async def verify(self, token: str) -> bool:
        try:
            return await self._verify(token)
        except Exception as error:  # noqa: BLE001 - any doubt refuses
            _log("refused a metrics token: " + type(error).__name__)
            return False

    async def _verify(self, token: str) -> bool:
        import jwt

        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_CHARS:
            return False
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
            return False
        key = await self._key(kid)
        if key is None:
            return False
        claims = jwt.decode(
            token,
            key=key,
            algorithms=["RS256"],
            audience=self.audience,
            issuer=self.issuer,
            leeway=_LEEWAY_S,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        return claims.get("sub") == self.subject

    async def _key(self, kid: str) -> Any | None:
        now = self._clock()
        age = None if self._read_at is None else now - self._read_at
        if age is None or age >= _MAX_KEY_AGE_S or (kid not in self._keys and age >= _MIN_REFRESH_S):
            self._read_at = now
            try:
                self._keys = _rs256_keys(await asyncio.to_thread(self._fetch_jwks))
            except Exception as error:  # noqa: BLE001 - keys we cannot re-read are not used
                self._keys = {}
                _log("could not read the service-account signing keys: " + type(error).__name__)
        return self._keys.get(kid)


def _bearer(scope: Mapping[str, Any]) -> str | None:
    for name, value in scope.get("headers") or ():
        if name.lower() == b"authorization":
            scheme, _, credentials = value.decode("latin-1").partition(" ")
            credentials = credentials.strip()
            return credentials if scheme.lower() == "bearer" and credentials else None
    return None


async def _refuse(send: Callable[[dict[str, Any]], Any]) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                [b"content-type", b"application/json"],
                [b"content-length", str(len(_REFUSAL)).encode("ascii")],
                [b"www-authenticate", b"Bearer"],
            ],
        }
    )
    await send({"type": "http.response.body", "body": _REFUSAL})


def _guarded_call(verifier: MetricsTokenVerifier, is_metrics_route: Callable[[Any], bool]) -> Callable[..., Any]:
    async def __call__(self: Any, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not is_metrics_route(scope):
            await self.app(scope, receive, send)
            return
        token = _bearer(scope)
        if token is not None and await verifier.verify(token):
            await self.app(scope, receive, send)
            return
        await _refuse(send)

    setattr(__call__, _MARKER, True)
    return __call__


def install(module: Any, verifier: MetricsTokenVerifier | None = None) -> bool:
    """Make ``module.PrometheusAuthMiddleware`` decide /metrics with the metrics identity."""
    config = configuration()
    if config is None:
        return False
    middleware = module.PrometheusAuthMiddleware
    if getattr(middleware.__call__, _MARKER, False):
        return True
    if verifier is None:
        subject, audience, issuer = config
        verifier = MetricsTokenVerifier(subject=subject, audience=audience, issuer=issuer)
    middleware.__call__ = _guarded_call(verifier, module._is_metrics_route)
    return True


def install_on_import() -> None:
    if configuration() is None:
        return
    from kubetee_import_hooks import after_import

    after_import(MIDDLEWARE_MODULE, install)


def assert_installed() -> None:
    """Fail if the metrics identity is configured but /metrics does not check it."""
    if configuration() is None:
        return
    module = importlib.import_module(MIDDLEWARE_MODULE)
    if not getattr(module.PrometheusAuthMiddleware.__call__, _MARKER, False):
        raise RuntimeError("the metrics identity is configured but /metrics does not verify it")
