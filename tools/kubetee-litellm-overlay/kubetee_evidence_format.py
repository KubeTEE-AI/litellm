# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""``X-KubeTEE-Evidence-Format: compact``: the evidence headers in values every HTTP client accepts.

``X-KubeTEE-Attestation-SNP`` is base64url of JSON that writes bytes as lists of numbers: about 26,000 characters
in one value. aiohttp refuses a header value above 8,190 bytes in its default settings, and the client loses the
whole answer. A client that sends the request header above gets the same evidence in values of at most
``PART_CHARS`` characters. A client that does not send it gets the same headers as before: ``shorten`` returns the
dict it was given.

Compact form, for a client that asks for it together with ``X-KubeTEE-Nonce`` or ``X-KubeTEE-Proof``:

  * ``X-KubeTEE-Attestation-SNP`` is replaced by

      X-KubeTEE-Attestation-SNP-Encoding: base64url-parts
      X-KubeTEE-Attestation-SNP-Report:   base64url of the 1,184 bytes AMD signed (today's ``raw_report``)
      X-KubeTEE-Attestation-SNP-Certs:    the certificate types in order, "VCEK,ASK,ARK", or "none"
      X-KubeTEE-Attestation-SNP-Cert-1:   base64url of the DER of the first certificate in that list, and so on

    What is left out (the report's fields as JSON, its length and its SHA-256) is read or computed from the report.
  * Any other value above ``PART_CHARS`` (a backend's ``X-KubeTEE-Backend-Evidence``) is replaced by
    ``<name>-Part-1`` to ``<name>-Part-N`` and ``<name>-Parts: N;sha256=<hex>``. The parts joined in order are
    today's value, and the digest is over that value.

The binding statement, the report data and the possession signature are the same headers in both forms, and the
client makes the same checks on them. The digest of a split value only tells a client that parts are missing or
mixed; what is trusted is still the signature inside the evidence. Evidence that this form cannot carry raises, and
the caller sends no evidence instead of a part of it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any, Final

REQUEST_HEADER: Final = "X-KubeTEE-Evidence-Format"
COMPACT: Final = "compact"
# Below aiohttp's 8,190 with room for a header name and for proxies that count the whole line against 8 KiB.
PART_CHARS: Final = 6000
# Bounds on the number of headers: some clients accept 100 in one answer.
_MAX_PARTS: Final = 9
_MAX_CERTS: Final = 8
_SNP: Final = "X-KubeTEE-Attestation-SNP"
_SNP_REPORT_LEN: Final = 1184
_NO_CERTS: Final = "none"
_CERT_TYPE: Final = re.compile(r"[A-Za-z0-9_.-]{1,32}")


def requested(request_headers: Any) -> str | None:
    """The format a request asks for, in lower case; None when the header is absent, empty or whitespace only."""
    for name, value in (request_headers or {}).items():
        if str(name).lower() == REQUEST_HEADER.lower():
            return str(value).strip().lower() or None
    return None


def is_unknown(request_headers: Any) -> bool:
    """True when the request asks for a format this gateway does not have."""
    return requested(request_headers) not in (None, COMPACT)


def unknown_format_error() -> dict[str, Any]:
    """The OpenAI-style 400 body for a format this gateway does not have."""
    return {
        "error": {
            "message": f'{REQUEST_HEADER} must be "{COMPACT}". Leave the header out to get the evidence headers in '
            "their default format.",
            "type": "invalid_request_error",
            "param": REQUEST_HEADER,
            "code": "kubetee_unknown_evidence_format",
        }
    }


def shorten(headers: dict[str, str], request_headers: Any) -> dict[str, str]:
    """``headers`` in the form the request asks for: the same object when it asks for none. Raises ValueError."""
    if requested(request_headers) is None:
        return headers
    if is_unknown(request_headers):
        raise _refuse(f"{REQUEST_HEADER} is not {COMPACT!r}")
    out: dict[str, str] = {}
    for name, value in headers.items():
        if name == _SNP:
            out.update(_snp_headers(value, headers.get(f"{_SNP}-Encoding")))
        elif name == f"{_SNP}-Encoding":
            continue
        elif len(value) > PART_CHARS:
            out.update(_split(name, value))
        else:
            out[name] = value
    return out


def _refuse(reason: str) -> ValueError:
    return ValueError(f"compact evidence: {reason}")


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _snp_headers(value: str, encoding: str | None) -> dict[str, str]:
    if encoding != "base64url-json":
        raise _refuse("the SNP evidence has another encoding")
    try:
        evidence = json.loads(base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)))
        report = base64.b64decode(evidence["raw_report"], validate=True)
        chain = [(entry["cert_type"], _der(entry["data"])) for entry in evidence["cert_chain"]]
    except (ValueError, KeyError, TypeError) as error:
        raise _refuse(f"the SNP evidence is not readable ({type(error).__name__})") from error
    if len(report) != _SNP_REPORT_LEN:
        raise _refuse(f"the SNP report has {len(report)} bytes")
    if len(chain) > _MAX_CERTS:
        raise _refuse(f"{len(chain)} certificates")
    for label, _ in chain:
        if not isinstance(label, str) or not _CERT_TYPE.fullmatch(label) or label == _NO_CERTS:
            raise _refuse("a certificate type cannot be listed in a header")
    out: Final = {
        f"{_SNP}-Encoding": "base64url-parts",
        f"{_SNP}-Report": _b64url(report),
        f"{_SNP}-Certs": ",".join(label for label, _ in chain) or _NO_CERTS,
    }
    for index, (label, der) in enumerate(chain, start=1):
        encoded = _b64url(der)
        if not 0 < len(encoded) <= PART_CHARS:
            raise _refuse(f"the {label} certificate has {len(der)} bytes")
        out[f"{_SNP}-Cert-{index}"] = encoded
    return out


def _der(data: Any) -> bytes:
    if not isinstance(data, list):
        raise TypeError("certificate bytes are not a list")
    return bytes(data)


def _split(name: str, value: str) -> dict[str, str]:
    parts: list[str] = []
    rest = value
    while rest:
        cut = PART_CHARS
        # HTTP drops spaces around a value: a part that starts or ends with one would not join to the same value.
        while 0 < cut < len(rest) and (rest[cut - 1] in " \t" or rest[cut] in " \t"):
            cut -= 1
        if cut == 0:
            raise _refuse(f"{name} cannot be split")
        parts.append(rest[:cut])
        rest = rest[cut:]
    if len(parts) > _MAX_PARTS:
        raise _refuse(f"{name} has {len(value)} characters")
    digest: Final = hashlib.sha256(value.encode("latin-1")).hexdigest()
    return {
        f"{name}-Parts": f"{len(parts)};sha256={digest}",
        **{f"{name}-Part-{index}": part for index, part in enumerate(parts, start=1)},
    }
