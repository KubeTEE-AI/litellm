# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Reach the Skills Hub scanner over east-west mutual TLS 1.3.

Upstream's scan client (``litellm.proxy.discovery_endpoints.skill_scanning``)
builds its HTTP client with ``ssl_verify=True``. An explicit ``True`` resolves
to public web PKI (``SSL_CERT_FILE``, else certifi), never to the gateway's
east-west CA, and the ``skill_scanner`` setting has no field for a CA. A
scanner that is a KubeTEE confidential guest serves an east-west certificate
and requires the gateway's east-west client certificate, so the stock client
cannot reach it, and a scanner the stock client can reach would need a
host-managed public certificate.

``KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS`` (comma-separated exact hostnames)
names scanner endpoints that are KubeTEE backends. For those, and only those,
the scan is sent with its own context: TLS 1.3, trust in the east-west CA
alone, and the east-west client identity. Missing east-west material, or a
non-HTTPS endpoint for such a host, fails the scan instead of falling back to
public trust. Every other endpoint keeps upstream's client. Unset: this
module changes nothing.

The context is built here, not through ``ssl.create_default_context``, so it
does not depend on the serving lane's hook in ``sitecustomize.py`` and the
east-west identity is offered to the named hosts only.

sitecustomize installs it when the variable is set, and
kubetee-entrypoint.sh asserts it before LiteLLM starts.
"""

from __future__ import annotations

import importlib
import os
import ssl
from collections.abc import Awaitable, Callable
from typing import Any, Final
from urllib.parse import urlsplit

import httpx

SCANNING_MODULE: Final = "litellm.proxy.discovery_endpoints.skill_scanning"
HOSTS_ENV: Final = "KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS"
UNAVAILABLE: Final = "The scanner's east-west identity is not available on this gateway."
NOT_HTTPS: Final = "An east-west scanner endpoint must use HTTPS."
_MARKER: Final = "_kubetee_skill_scanner_trust"
_EASTWEST_DIR: Final = os.environ.get("KUBETEE_EASTWEST_DIR", "/run/kubetee-eastwest")


def eastwest_hosts() -> frozenset[str]:
    """Exact, lower-cased hostnames from ``KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS``."""
    return frozenset(host.strip().lower() for host in os.environ.get(HOSTS_ENV, "").split(",") if host.strip())


def build_context() -> ssl.SSLContext:
    """TLS 1.3 client context: east-west CA only, east-west client identity."""
    ca: Final = os.path.join(_EASTWEST_DIR, "ca.pem")
    crt: Final = os.path.join(_EASTWEST_DIR, "tls.crt")
    key: Final = os.path.join(_EASTWEST_DIR, "tls.key")
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_verify_locations(cafile=ca)
    context.load_cert_chain(crt, key)
    return context


def _wrap(original: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    async def scan_report(client: Any, config: Any, api_key: str, target: Any) -> Any:
        endpoint: Final = urlsplit(config.endpoint)
        if (endpoint.hostname or "").lower() not in eastwest_hosts():
            return await original(client, config, api_key, target)
        if endpoint.scheme != "https":
            return NOT_HTTPS
        try:
            context: Final = build_context()
        except (OSError, ssl.SSLError):
            return UNAVAILABLE
        async with httpx.AsyncClient(verify=context, follow_redirects=False, trust_env=False) as eastwest:
            return await original(eastwest, config, api_key, target)

    setattr(scan_report, _MARKER, True)
    return scan_report


def install(scanning: Any) -> None:
    """Replace ``skill_scanning.scan_report``; ``complete_scan`` looks it up at call time."""
    current = scanning.scan_report
    if getattr(current, _MARKER, False):
        return
    scanning.scan_report = _wrap(current)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(SCANNING_MODULE, install)


def assert_installed() -> None:
    """Fail unless the scan client in this process is the east-west aware one."""
    module = importlib.import_module(SCANNING_MODULE)
    if not getattr(getattr(module, "scan_report", None), _MARKER, False):
        raise RuntimeError("the skill scanner client is not east-west aware")
