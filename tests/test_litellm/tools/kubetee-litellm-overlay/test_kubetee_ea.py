# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Fail-closed RFC 9261 response headers for the KubeTEE gateway overlay."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Final

import pytest

_MODULE_PATH: Final = (
    Path(__file__).resolve().parents[4]
    / "tools"
    / "kubetee-litellm-overlay"
    / "kubetee_ea.py"
)
_SPEC: Final = importlib.util.spec_from_file_location("kubetee_ea", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None, f"cannot load {_MODULE_PATH}"
kea: Final = importlib.util.module_from_spec(_SPEC)
sys.modules["kubetee_ea"] = kea
_SPEC.loader.exec_module(kea)


def _load_gateway():
    for name in (
        "kubetee_evidence_format",
        "kubetee_backend_mrconfigid",
        "kubetee_binding",
        "kubetee_ear",
        "kubetee_proof",
        "kubetee_ephemeral",
        "kubetee_provider_evidence",
        "kubetee_stream_evidence",
        "kubetee_redpill_receipts",
        "kubetee_redpill_evidence",
        "kubetee_model_files",
        "kubetee_checks_ahead",
        "kubetee_near_evidence",
        "kubetee_aci_evidence",
        "kubetee_served",
    ):
        spec = importlib.util.spec_from_file_location(
            name, _MODULE_PATH.parent / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    for name, module in {
        "litellm": types.ModuleType("litellm"),
        "litellm.integrations": types.ModuleType("litellm.integrations"),
        "litellm.integrations.custom_logger": types.ModuleType(
            "litellm.integrations.custom_logger"
        ),
        "litellm.router_rust": types.ModuleType("litellm.router_rust"),
        "litellm.router_rust.invoke": types.ModuleType("litellm.router_rust.invoke"),
        "litellm.router_rust.invoke.streaming": types.ModuleType("litellm.router_rust.invoke.streaming"),
        "fastapi": types.ModuleType("fastapi"),
    }.items():
        sys.modules[name] = module
    # The module refuses to load without the stream recovery class it guards.
    streaming = sys.modules["litellm.router_rust.invoke.streaming"]
    setattr(sys.modules["litellm.router_rust.invoke"], "streaming", streaming)
    setattr(
        streaming,
        "StreamAttempt",
        type("StreamAttempt", (), {name: lambda self, *args: None for name in ("fallback", "fallback_sync", "retry")}),
    )
    setattr(
        sys.modules["litellm.integrations.custom_logger"],
        "CustomLogger",
        type("CustomLogger", (), {}),
    )
    setattr(
        sys.modules["fastapi"], "HTTPException", type("HTTPException", (Exception,), {})
    )
    spec = importlib.util.spec_from_file_location(
        "kubetee_attestation_ea_test", _MODULE_PATH.parent / "kubetee_attestation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PKIX: Final = bytes.fromhex(
    "302a300506032b6570032100"
    + "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
)
STATEMENT: Final = (
    '{"context":"llm.kubetee.ai/tls-possession","keyset_digest":"sha256:'
    + "ab" * 32
    + '","nonce":"'
    + "cd" * 32
    + '","pkix_pubkey_b64url":"'
    + base64.urlsafe_b64encode(PKIX).decode("ascii").rstrip("=")
    + '","purpose":"kubetee.attestation.v2"}'
)
CONTEXT: Final = hashlib.sha256(STATEMENT.encode("utf-8")).digest()
AUTHENTICATOR: Final = (
    bytes.fromhex("0b00000400000000") + b"certificate" + b"signature" + b"finished"
)


def test_absent_connection_binding_emits_no_headers() -> None:
    assert kea.connection_binding_headers(None) == {}


def test_complete_binding_emits_exact_headers() -> None:
    headers = kea.connection_binding_headers(
        {
            "authenticator": AUTHENTICATOR,
            "certificate_request_context": CONTEXT,
            "report_data_statement": STATEMENT,
        }
    )
    assert headers == {
        "X-KubeTEE-Exported-Authenticator": base64.urlsafe_b64encode(AUTHENTICATOR)
        .decode("ascii")
        .rstrip("="),
        "X-KubeTEE-EA-Context": base64.urlsafe_b64encode(CONTEXT)
        .decode("ascii")
        .rstrip("="),
    }


def test_partial_or_malformed_binding_fails_closed() -> None:
    good = {
        "authenticator": AUTHENTICATOR,
        "certificate_request_context": CONTEXT,
        "report_data_statement": STATEMENT,
    }
    for bad in (
        {},
        {"authenticator": AUTHENTICATOR},
        {"certificate_request_context": CONTEXT, "report_data_statement": STATEMENT},
        {**good, "authenticator": b""},
        {**good, "certificate_request_context": b""},
        {**good, "certificate_request_context": b"x" * 256},
        {**good, "authenticator": b"x" * (1 << 20)},
        {**good, "report_data_statement": STATEMENT[:-1]},
        {**good, "unexpected": 1},
    ):
        with pytest.raises(kea.ExportedAuthenticatorError):
            kea.connection_binding_headers(bad)


def test_context_must_match_statement_digest() -> None:
    with pytest.raises(kea.ExportedAuthenticatorError):
        kea.connection_binding_headers(
            {
                "authenticator": AUTHENTICATOR,
                "certificate_request_context": hashlib.sha256(b"other").digest(),
                "report_data_statement": STATEMENT,
            }
        )


def test_derive_context_matches_pinned_construction() -> None:
    assert (
        kea.derive_context(STATEMENT)
        == hashlib.sha256(STATEMENT.encode("utf-8")).digest()
    )


def test_attestation_headers_are_unchanged_without_connection_binding() -> None:
    payload = {
        "tee": "snp",
        "runtime_class": "kata-qemu-snp-runtime-rs",
        "report_data_input": "kubetee.attestation.v2",
        "bindings": {
            "version": "kubetee.attestation.v2",
            "report_data_statement": STATEMENT,
            "keyset_digest": "sha256:" + "ab" * 32,
        },
        "evidence": {"snp": {"schema": "kubetee.snp-evidence/1"}},
        "key_possession": {
            "input": "quote_report_data",
            "alg": "ecdsa-secp256r1-sha256",
            "signature_b64": "sig",
        },
    }
    module = _load_gateway()
    headers = module._attestation_headers(payload, "11" * 32)
    assert kea.AUTHENTICATOR_HEADER not in headers
    assert kea.CONTEXT_HEADER not in headers


def test_attestation_headers_add_verified_connection_binding() -> None:
    payload = {
        "tee": "snp",
        "runtime_class": "kata-qemu-snp-runtime-rs",
        "report_data_input": "kubetee.attestation.v2",
        "bindings": {
            "version": "kubetee.attestation.v2",
            "report_data_statement": STATEMENT,
            "keyset_digest": "sha256:" + "ab" * 32,
        },
        "evidence": {"snp": {"schema": "kubetee.snp-evidence/1"}},
        "key_possession": {
            "input": "quote_report_data",
            "alg": "ecdsa-secp256r1-sha256",
            "signature_b64": "sig",
        },
    }
    module = _load_gateway()
    headers = module._attestation_headers(
        payload,
        "11" * 32,
        {
            "authenticator": AUTHENTICATOR,
            "certificate_request_context": CONTEXT,
            "report_data_statement": STATEMENT,
        },
    )
    assert headers[kea.AUTHENTICATOR_HEADER] == base64.urlsafe_b64encode(
        AUTHENTICATOR
    ).decode("ascii").rstrip("=")
    assert headers[kea.CONTEXT_HEADER] == base64.urlsafe_b64encode(CONTEXT).decode(
        "ascii"
    ).rstrip("=")
