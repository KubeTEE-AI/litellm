# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""RFC 9261 exported-authenticator response contract for the KubeTEE gateway.

The TLS exporter and authenticator are minted by the in-guest TLS stack. This
module only validates the minted values and expresses them as response headers.
When exporter access is absent, it emits no headers and never synthesizes a
connection-binding claim.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping
from typing import Final, cast

AUTHENTICATOR_HEADER: Final = "X-KubeTEE-Exported-Authenticator"
CONTEXT_HEADER: Final = "X-KubeTEE-EA-Context"
_MAX_AUTHENTICATOR_BYTES: Final = 1 << 20
_MAX_CONTEXT_BYTES: Final = 255


class ExportedAuthenticatorError(ValueError):
    """Raised when an exported authenticator cannot be served fail-closed."""


def derive_context(report_data_statement: object) -> bytes:
    if not isinstance(report_data_statement, str) or not report_data_statement:
        raise ExportedAuthenticatorError("report_data_statement must be non-empty")
    return hashlib.sha256(report_data_statement.encode("utf-8")).digest()


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def connection_binding_headers(binding: object) -> dict[str, str]:
    if binding is None:
        return {}
    if not isinstance(binding, Mapping):
        raise ExportedAuthenticatorError("connection binding must be a mapping")
    typed_binding = cast(Mapping[str, object], binding)
    if tuple(sorted(typed_binding)) != (
        "authenticator",
        "certificate_request_context",
        "report_data_statement",
    ):
        raise ExportedAuthenticatorError("connection binding has an invalid shape")
    authenticator = typed_binding["authenticator"]
    context = typed_binding["certificate_request_context"]
    statement = typed_binding["report_data_statement"]
    if (
        not isinstance(authenticator, bytes)
        or not 0 < len(authenticator) < _MAX_AUTHENTICATOR_BYTES
    ):
        raise ExportedAuthenticatorError(
            "authenticator must be non-empty bounded bytes"
        )
    if not isinstance(context, bytes) or not 0 < len(context) <= _MAX_CONTEXT_BYTES:
        raise ExportedAuthenticatorError(
            "certificate_request_context must be non-empty bounded bytes"
        )
    if context != derive_context(statement):
        raise ExportedAuthenticatorError(
            "certificate_request_context does not match the report-data statement"
        )
    return {
        AUTHENTICATOR_HEADER: _b64url(authenticator),
        CONTEXT_HEADER: _b64url(context),
    }
