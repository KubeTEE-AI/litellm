# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Trustee EAR / AR4SI appraisal for the KubeTEE attestation bundle.

Standards core (plan ``ear-in-report``): the bundle's ``appraisal`` block
carries Trustee's **EAR** (EAT + AR4SI trustworthiness vector) alongside the
raw evidence — the *results* leg of the RATS map (evidence = TDX quote,
reference values = CoRIM, results = EAR/AR4SI).

Why the appraisal is minted per boot (and what it does and does not bind)
------------------------------------------------------------------------
The CoCo AS checks runtime data against the quote's REPORTDATA with
``RuntimeData::Raw`` compared 1:1 (``regularize_data`` only pads), but the
KBS RCAR client (``/kbs/v0/auth`` + ``/kbs/v0/attest``) force-hashes
``{"additional-evidence", "nonce", "tee-pubkey"}`` — a construction that
collides with the v1 statement binding carried by the per-request quote.
So ``appraisal.ear_token`` is minted **once per boot** over that RCAR
binding and serves purely as the platform appraisal:

- it appraises this guest's launch measurement and initdata
  (``role`` + ``agent_policy_claims``) — fixed for the boot's lifetime;
  Trustee continues supporting TDX for external guests independently;
- it does **not** bind the per-request nonce. That is the v1 statement's
  job (``bindings.report_data_statement`` in REPORTDATA, spec §5 item 2).
  The two mechanisms are complementary: spec §5 item 4 ("Appraisal")
  versus item 2 ("Binding").

The EAR is signed by Trustee's token key; verifiers check it against the
KBS JWKS (``/kbs/v0/attestation/keys``), never against anything the guest
says. The RCAR mint also binds a **per-boot key** (its ``TeePubKey::EC`` JWK
is the hashed ``tee-pubkey``) — under the attestation-gated signer design
that is the east-west identity key whose signed certificate gates backend
access, so the appraisal is linked to the key that carries authorization.

Wire facts (pinned against unmodified CoCo Trustee v0.23.0, retrieved at
commit 564a3ba51eaedd4734e88e1883a905dd780ee45b):

- ``Attestation`` is kebab-case at the top level (``runtime-data``,
  ``tee-evidence``, ``init-data``) while ``CompositeEvidence`` is
  snake_case (``primary_evidence``, ``additional_evidence``) and
  ``RuntimeData`` is ``{"nonce", "tee-pubkey"}``.
- The primary runtime-data map hashed into REPORTDATA is
  ``{"additional-evidence": "", "nonce": …, "tee-pubkey": {…}}`` (backend.rs),
  canonicalized RFC 8785 JCS and SHA-384'd (48 bytes) then zero-padded to
  64 by the verifier. ``kubetee_binding.jcs`` is RFC 8785 for the strings /
  objects / arrays attestation input class and is pinned over the RCAR map by
  ``tests/test_litellm/tools/kubetee-litellm-overlay/test_kubetee_ear.py``
  (SHA-384 ``cf82398c…2376d`` + 16 zero bytes). The AS's own canonicalization
  vector (``{"a":"test","b":1,"c":{"d":"e"}}`` → ``e71ce8e7…870c3``,
  attestation-service/src/lib.rs) carries a **number** and so is outside this
  input class — it is the RFC 8785 equivalence reference for the AS, not a
  runnable vector here (``jcs`` rejects numbers on purpose).
- KBS protocol version is exact-match ``0.4.0`` (KBS_MINOR_VERSION in
  backend.rs; live-probed against https://kbs.kubetee.ai 2026-10-24).

AR4SI group → partner claim mapping (spec §1) is exposed by ``ar4si()`` so
adapters never parse the JWT by hand:

    executables   -> serving_software_known_good
    configuration -> tcb_up_to_date
    environment   -> os_known_good
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import os
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

import tomllib
from kubetee_binding import jcs
from pydantic import TypeAdapter
from typing_extensions import TypeAliasType

KBS_BASE: Final = os.environ.get("KUBETEE_KBS_BASE", "https://kbs.kubetee.ai")
KBS_PROTOCOL_VERSION: Final = os.environ.get("KUBETEE_KBS_PROTOCOL_VERSION", "0.4.0")
CDH_BASE: Final = os.environ.get("KUBETEE_CDH_BASE", "http://127.0.0.1:8006")
# The measured initdata reaches the container as the cc_init_data annotation
# (downward API: KUBETEE_INITDATA_B64). A file path override exists for
# setups that mount the guest's /run/confidential-containers instead.
INITDATA_B64_ENV: Final = "KUBETEE_INITDATA_B64"
INITDATA_TOML_PATH: Final = os.environ.get(
    "KUBETEE_INITDATA_PATH", "/run/confidential-containers/initdata/initdata.toml"
)
EAR_CACHE_PATH: Final = os.environ.get("KUBETEE_EAR_CACHE", "/run/kubetee-eastwest/boot-ear.jwt")

# AR4SI group -> KubeTEE claim name (the partner adapter contract, spec §1).
AR4SI_CLAIM_MAP: Final[dict[str, str]] = {
    "executables": "serving_software_known_good",
    "configuration": "tcb_up_to_date",
    "environment": "os_known_good",
}

INITDATA_FILE_KEYS: Final[tuple[str, ...]] = ("aa.toml", "cdh.toml", "policy.rego")


class EarError(RuntimeError):
    """Raised when a Trustee EAR cannot be minted or parsed."""


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64u_decode(value: str) -> bytes:
    pad = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + pad)


# --- the RCAR runtime-data construction (byte-exact) ------------------------


def rcar_runtime_data_json(nonce: str, tee_pubkey: dict[str, str]) -> dict[str, Any]:
    """The exact JSON the KBS hashes for the primary TDX evidence.

    Mirrors ``kbs/src/attestation/backend.rs``::

        primary_runtime_data = {"tee-pubkey": …, "nonce": …,
                                "additional-evidence": …}

    with ``additional-evidence` an empty string for a CPU-only TDX guest.
    """
    return {
        "additional-evidence": "",
        "nonce": nonce,
        "tee-pubkey": tee_pubkey,
    }


def rcar_report_data(runtime_data_json: dict[str, Any]) -> bytes:
    """REPORTDATA for the RCAR mint: SHA-384 over the JCS, zero-padded to 64.

    The CoCo AS computes ``HashAlgorithm::Sha384.digest(serialize_canon_json(...))``
    (48 bytes) and compares it to the quote's 64-byte REPORTDATA after
    ``regularize_data(..., 64)`` — 48 bytes of digest + 16 zero bytes.
    """
    digest = hashlib.sha384(jcs(runtime_data_json).encode("utf-8")).digest()
    return digest + b"\x00" * 16


# --- initdata (evidence.vm_config source) -----------------------------------


def load_initdata_text() -> str | None:
    """The measured initdata TOML as exact text, from the annotation or file."""
    encoded = os.environ.get(INITDATA_B64_ENV)
    if encoded:
        try:
            return gzip.decompress(_b64u_decode(encoded.strip())).decode("utf-8")
        except Exception:
            return None
    try:
        with open(INITDATA_TOML_PATH, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def load_initdata() -> dict[str, Any] | None:
    """The initdata TOML parsed (``tomllib``), or None when unavailable."""
    text = load_initdata_text()
    if text is None:
        return None
    try:
        return tomllib.loads(text)
    except Exception:
        return None


def initdata_sha384() -> str | None:
    """SHA-384 of the exact InitData TOML (TDX MRCONFIGID source)."""
    text = load_initdata_text()
    if text is None:
        return None
    return hashlib.sha384(text.encode("utf-8")).hexdigest()


def tee_pubkey_of(key: Any) -> dict[str, str]:
    """The ``TeePubKey`` JWK (kbs-types) of the RCAR ``tee-pubkey`` input.

    Both kbs-types variants are produced (``TeePubKey`` is ``#[serde(tag =
    "kty")]``): an EC P-256 key → ``TeePubKey::EC``, an RSA key →
    ``TeePubKey::RSA`` (wire names ``n``/``e`` per the serde renames in
    kbs-types/src/lib.rs). The KBS runtime-data map accepts either.

    The bound key is the EAST-WEST identity key whose cert carries
    authorization (see ``bootstrap_ear_from_key_pem``): that key is fetched
    from KBS as **RSA** (gen-certs.sh: ``openssl genrsa``) while an in-guest
    per-boot key is P-256 — so both arms are live paths, not defensive ones.
    The RSA arm is why ``appraisal`` was permanently absent before
    2026-10-27: this helper was EC-only and raised
    ``AttributeError: … 'RSAPublicNumbers' object has no attribute 'x'`` on
    the real east-west key.

    Lives here (not in the retired ``kubetee_serving_cert``) because the RCAR
    runtime-data construction above consumes it.
    """
    numbers = key.public_key().public_numbers()
    if hasattr(numbers, "x") and hasattr(numbers, "y"):
        # Only P-256 (RFC 7518 ES256) is a supported EC arm — a wider curve
        # would serialize to the wrong coordinate width and silently produce
        # a non-verifiable JWK. Reject it explicitly instead.
        if numbers.x.bit_length() > 256 or numbers.y.bit_length() > 256:
            raise EarError("tee-pubkey EC key must be P-256 (ES256)")
        size = 32  # P-256 coordinate octet strings are fixed 32 bytes (RFC 7518)
        return {
            "kty": "EC",
            "crv": "P-256",
            "alg": "ES256",
            "x": _b64u(numbers.x.to_bytes(size, "big")),
            "y": _b64u(numbers.y.to_bytes(size, "big")),
        }
    if hasattr(numbers, "n") and hasattr(numbers, "e"):
        return {
            "kty": "RSA",
            "alg": "RS256",
            "n": _b64u(numbers.n.to_bytes((numbers.n.bit_length() + 7) // 8, "big")),
            "e": _b64u(numbers.e.to_bytes((numbers.e.bit_length() + 7) // 8, "big")),
        }
    raise EarError(f"unsupported tee-pubkey key type: {type(key.public_key()).__name__}")


def agent_policy_claims(rego_text: str) -> Any | None:
    """Mirror of the AS's ``extract_policy_data`` (attestation-service/src/lib.rs).

    The ``policy_data`` block must be the last thing in the rego file and
    pure JSON after the brace — the same constraint the AS imposes (its
    ``find()`` matches the declaration literal, so it may not appear in a
    comment above the block).
    """
    marker = "policy_data := {"
    idx = rego_text.find(marker)
    if idx < 0:
        return None
    json_start = idx + len(marker) - 1
    try:
        return json.loads(rego_text[json_start:])
    except Exception:
        return None


def vm_config() -> dict[str, Any] | None:
    """``evidence.vm_config`` — the composition anchor a verifier diffs.

    Carries ``initdata_toml``: the deployment configuration document exactly as
    measured into the quote (``host_data``/``MRCONFIGID`` = SHA-384 of its
    bytes). A verifier recomputes the hash from the served document and checks
    it against the hardware quote — the deployment configuration (InitData) is
    sent with the evidence.

    This is self-reported composition, not an appraisal. On TDX the verifier
    compares SHA-384(initdata) with MRCONFIGID (spec §5 item 3); on SNP it
    must use the actual runtime's HOST_DATA digest semantics and independently
    derived values. Neither path accepts serving text alone as measurement proof.
    ``initdata_toml`` (the exact document) makes that check executable on the
    client: hash the served bytes, compare to the quote field.
    """
    initdata = load_initdata()
    if initdata is None:
        return None
    data = initdata.get("data")
    out: dict[str, Any] = {
        "algorithm": initdata.get("algorithm", "sha384"),
        "version": initdata.get("version", "0.1.0"),
    }
    # The deployment configuration document itself, VERBATIM — the exact bytes
    # the firmware hashed at launch. A verifier recomputes SHA-384 of
    # initdata_toml and checks it against the quote's host_data (SNP, first 32
    # bytes) / MRCONFIGID (TDX). It is the normative binding input; the parsed
    # `files` below are a readability aid only. Never re-serialized from the
    # parsed form.
    text = load_initdata_text()
    if text is not None:
        out["initdata_toml"] = text
    if isinstance(data, dict):
        out["role"] = data.get("role")
        out["files"] = {k: data[k] for k in INITDATA_FILE_KEYS if k in data}
        claims = agent_policy_claims(data.get("policy.rego", ""))
        if claims is not None:
            out["agent_policy_claims"] = claims
    sha = initdata_sha384()
    if sha is not None:
        out["initdata_sha384"] = sha
        # Kata 4.4 runtime-rs supplies SHA-384 truncated to 32 bytes as
        # sev-snp-guest host-data. Do not confuse it with SNP's SHA-256
        # CCAAcertificateDigest policy claim or report_data binding.
        from kubetee_attestation import TEE_TYPE

        # The name the evidence reports (kubetee_attestation.RUNTIME_CLASS), whichever class name is set.
        out["runtime_class"] = {"tdx": "kata-qemu-tdx-runtime-rs", "snp": "kata-qemu-snp-runtime-rs"}[TEE_TYPE]
        if TEE_TYPE == "snp":
            text = load_initdata_text()
            if text is None:
                return out
            out["host_data"] = hashlib.sha384(text.encode("utf-8")).digest()[:32].hex()
            out["host_data_semantics"] = "kata4initdataSha384Truncated32"
        else:
            # TDX: the quote's MRCONFIGID IS SHA-384 of the initdata document
            # (Kata 4.4) — the same recomputation check, the full 48 bytes.
            sha = initdata_sha384()
            if sha is not None:
                out["mrconfigid"] = sha
    return out


# --- EAR parsing (the EAR is a JWS; signature checks belong to the verifier) -

_EarJson = TypeAliasType(  # rebind-ok: TypeAliasType requires an unannotated assignment
    "_EarJson", str | int | float | bool | None | list["_EarJson"] | Mapping[str, "_EarJson"]
)


_EAR_JSON_ADAPTER: Final[TypeAdapter[_EarJson]] = TypeAdapter(  # pyright: ignore[reportUnknownVariableType]  # Pydantic stub
    _EarJson  # pyright: ignore[reportArgumentType]  # Pydantic accepts named recursive aliases
)
_EAR_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, _EarJson])


def decode_ear_claims(ear_token: str) -> dict[str, _EarJson]:
    """Decode the EAR JWT payload claims."""
    try:
        _header, payload, _sig = ear_token.split(".")
    except ValueError as error:
        raise EarError("EAR token is not a JWS compact serialization") from error
    try:
        claims: Final = _EAR_JSON_ADAPTER.validate_python(json.loads(_b64u_decode(payload)))
    except Exception as error:
        raise EarError("EAR payload is not JSON") from error
    if not isinstance(claims, dict):
        raise EarError("EAR payload is not a JSON object")
    return claims


_EAR_STATUS_KEYS: Final = ("ear_status", "ear.status")
_EAR_VECTOR_KEYS: Final = ("ear_trustworthiness_vector", "ear.trustworthiness-vector")
_EAR_KNOWN_STATUSES: Final = frozenset({"affirming", "warning", "contraindicated", "none", "conflicting"})
_AR4SI_VECTOR_MEMBERS: Final = frozenset(
    {
        "instance-identity",
        "configuration",
        "executables",
        "file-system",
        "hardware",
        "runtime-opaque",
        "storage-opaque",
        "sourced-data",
    }
)


def _json_strings(values: Iterable[_EarJson]) -> Iterator[str]:
    for value in values:
        if isinstance(value, str):
            yield value


def _json_objects(values: Iterable[_EarJson]) -> Iterator[Mapping[str, _EarJson]]:
    for value in values:
        if isinstance(value, dict):
            yield _EAR_OBJECT_ADAPTER.validate_python(value)


def _ar4si_parent_status(node: Mapping[str, _EarJson]) -> Mapping[str, _EarJson]:
    """The top-level EAR verdict: derived label + non-lossy raw alias verdicts.

    Labels follow the aggregate level's ``distinct_known`` semantics: only
    two distinct known verdicts are ``"conflicting"``; a disagreement that
    involves an unknown-enum verdict is ``"unknown"``. Whenever the derived
    label does not capture the raw verdicts outright, they are kept under
    ``statuses`` so ``ar4si()`` publishes them verbatim instead of leaving
    them only inside the error text.
    """
    statuses: Final = tuple(_json_strings(node.get(key) for key in _EAR_STATUS_KEYS))
    if not any(key in node for key in _EAR_STATUS_KEYS):
        return {"status": "unknown", "error": "missing direct top-level EAR status"}
    if any(key in node and not isinstance(node[key], str) for key in _EAR_STATUS_KEYS):
        return {
            "status": "unknown",
            **({"statuses": list(statuses)} if statuses else {}),
            "error": "malformed direct top-level EAR status",
        }

    unique_statuses: Final = tuple(dict.fromkeys(statuses))
    if len(unique_statuses) > 1:
        distinct_known: Final = tuple(s for s in unique_statuses if s in _EAR_KNOWN_STATUSES and s != "conflicting")
        genuine: Final = "conflicting" in unique_statuses or len(distinct_known) > 1
        return {
            "status": "conflicting" if genuine else "unknown",
            "statuses": list(statuses),
            "error": (
                "conflicting direct top-level EAR statuses"
                if genuine
                else "disagreeing direct top-level EAR statuses"
            ),
        }
    status: Final = statuses[0]
    if status != "affirming":
        label: Final = status if status in _EAR_KNOWN_STATUSES else "unknown"
        return {
            "status": label,
            **({"statuses": list(statuses)} if label != status else {}),
            "error": f"top-level EAR status is not affirming: {status}",
        }
    return {"status": status}


def _merge_agreeing(sources: Iterable[Mapping[str, _EarJson]]) -> tuple[dict[str, _EarJson], frozenset[str]]:
    """Merge JSON objects key-by-key — the union of asserted keys, minus conflicts.

    Every key asserted by any source survives with its agreeing value: a
    source that omits a key never vetoes it (this is union, not
    intersection), and equal re-assertions are fine (first discovered value
    wins). A key asserted with differing values is excluded from the merge
    and reported in the conflict set so the caller surfaces the disagreement
    instead of silently keeping one value — never ``dict.update``-style
    last-wins.
    """
    first_seen: dict[str, _EarJson] = {}
    conflicts: set[str] = set()
    for source in sources:
        for key, value in source.items():
            if key in first_seen and first_seen[key] != value:
                conflicts.add(key)
            else:
                first_seen.setdefault(key, value)
    return ({key: value for key, value in first_seen.items() if key not in conflicts}, frozenset(conflicts))


def _valid_ar4si_vector(vector: _EarJson) -> bool:
    if not isinstance(vector, dict) or not vector:
        return False
    return all(
        key in _AR4SI_VECTOR_MEMBERS and isinstance(value, int) and not isinstance(value, bool) and -128 <= value <= 127
        for key, value in vector.items()
    )


def _ar4si_result(node: _EarJson) -> Mapping[str, _EarJson]:
    if not isinstance(node, dict):
        return {"status": "unknown", "error": "submodule must be a JSON object"}
    statuses: Final = tuple(_json_strings(node.get(key) for key in _EAR_STATUS_KEYS))
    alias_vectors: Final = {key: node[key] for key in _EAR_VECTOR_KEYS if key in node}
    # Only VALID AR4SI vectors take part in agreement checks: a malformed or
    # empty alias is unassessed evidence, never a dissenting value, so a
    # valid+malformed or malformed+malformed pair reads unknown/malformed —
    # never "conflicting". Genuine vector disagreement needs two valid
    # vectors with differing values.
    vectors: Final = tuple(v for v in _json_objects(alias_vectors.values()) if _valid_ar4si_vector(v))
    vector, vector_conflicts = _merge_agreeing(vectors)
    malformed_status: Final = any(key in node and not isinstance(node[key], str) for key in _EAR_STATUS_KEYS)
    missing_status: Final = not any(key in node for key in _EAR_STATUS_KEYS)
    missing_vector: Final = not alias_vectors
    empty_vector: Final = any(isinstance(value, dict) and not value for value in alias_vectors.values())
    malformed_vector: Final = any(
        not isinstance(value, dict) or (bool(value) and not _valid_ar4si_vector(value)) for value in alias_vectors.values()
    )
    invalid_vector: Final = missing_vector or empty_vector or malformed_vector or bool(vector_conflicts)
    partner_claims: Final = (
        {}
        if invalid_vector
        else {AR4SI_CLAIM_MAP[group]: vector[group] for group in AR4SI_CLAIM_MAP if group in vector}
    )
    unique_statuses: Final = tuple(dict.fromkeys(statuses))
    # Verdict labels mirror the aggregate level's distinct_known semantics:
    # "conflicting" names a genuine disagreement (disputed values, a
    # reported conflict, or two distinct known verdicts); malformed/missing
    # evidence and any verdict disagreement involving an unknown-enum
    # verdict are "unknown" — unassessed, never conflated with contested.
    # A lone unknown-enum verdict stays verbatim (contract).
    distinct_known: Final = tuple(s for s in unique_statuses if s in _EAR_KNOWN_STATUSES and s != "conflicting")
    status: str
    if vector_conflicts or "conflicting" in unique_statuses or len(distinct_known) > 1:
        status = "conflicting"
    elif (
        len(unique_statuses) > 1
        or malformed_status
        or missing_status
        or missing_vector
        or empty_vector
        or malformed_vector
    ):
        status = "unknown"
    else:
        status = statuses[0]
    error: str | None
    if missing_status:
        error = "missing EAR status"
    elif malformed_status:
        error = "malformed EAR status"
    elif missing_vector:
        error = "missing EAR trustworthiness vector"
    elif malformed_vector:
        error = "malformed EAR trustworthiness vector"
    elif empty_vector:
        error = "empty EAR trustworthiness vector"
    elif vector_conflicts:
        error = "conflicting EAR trustworthiness vectors"
    else:
        error = None
    # Normalization never forges or overwrites a value: the singular
    # trustworthiness_vector is published only when every discovered alias is
    # a valid vector and they agree; otherwise each discovered vector is
    # preserved verbatim, keyed by its original claim spelling. Every
    # discovered verdict likewise survives verbatim: whenever the derived
    # status does not capture the verdicts outright (a masked verdict, or
    # several disagreeing ones), the raw statuses list is kept — a missing,
    # empty or malformed trustworthiness vector must never make it disappear.
    normalized_vector: Final = bool(vector) and not invalid_vector
    return {
        "status": status,
        **(
            {"statuses": list(statuses)}
            if statuses and (len(unique_statuses) > 1 or status != statuses[0])
            else {}
        ),
        **({"error": error} if error else {}),
        **({"trustworthiness_vector": dict(vector)} if normalized_vector else {}),
        **({"trustworthiness_vectors": dict(alias_vectors)} if alias_vectors and not normalized_vector else {}),
        **({"claims": partner_claims} if partner_claims else {}),
    }


def ar4si(claims: dict[str, Any]) -> dict[str, Any]:
    """The direct AR4SI trust vector plus the partner claim mapping.

    Approval uses only a direct, affirming top-level EAR status and a present,
    nonempty ``submods`` object whose every direct submodule has a direct
    affirming status and a direct, nonempty valid AR4SI vector. Trustee's
    draft-04 underscored claim names and the legacy dotted spellings are
    accepted only at those two levels. Compatible duplicate aliases must
    agree — but only valid AR4SI vectors take part in agreement checks: a
    malformed or empty alias is unassessed evidence (``"unknown"`` with a
    malformed/empty error), never a dissenting value, so a valid+malformed
    or malformed+malformed pairing is never ``"conflicting"``. Arbitrary
    metadata and extensions are never searched for approval.

    Normalization is non-lossy: per-submodule records under ``submodules``
    keep each verdict, vector and claim mapping verbatim (the raw
    ``statuses`` list survives whenever the derived status does not capture
    the verdicts outright — a missing, empty or malformed trustworthiness
    vector never erases it), the parent's raw verdict aliases survive the
    same way under the top-level ``statuses`` list, and merges never use
    ``dict.update`` last-wins. A key asserted with differing values — across
    alias spellings or across submodules — forces ``status: "conflicting"``,
    non-approval, and an error naming the disputed keys; disputed keys stay
    out of the normalized top-level aggregates while every discovered value
    survives (the ``trustworthiness_vectors`` per-alias map and the
    ``submodules`` records). Per-submodule errors are also surfaced at top
    level, prefixed with the submodule name.

    Verdict labels stay truthful at every level (parent, submodule,
    aggregate): ``"conflicting"`` names a genuine disagreement (disputed
    values, a submodule-reported conflict, or two distinct known verdicts)
    while malformed or missing evidence and any verdict disagreement that
    involves an unknown-enum verdict label as ``"unknown"`` — unassessed,
    never conflated with contested (a lone unknown-enum submodule verdict
    stays verbatim).

    This appraisal remains additive and never gates authorization. Individual
    records and their errors remain under ``submodules`` for inspection, and
    every invalid parent or submodule forces both non-approval and a
    non-affirming aggregate result.
    """
    decoded: Final = _EAR_JSON_ADAPTER.validate_python(claims)
    if not isinstance(decoded, dict):
        return {
            "status": "unknown",
            "approved": False,
            "error": "EAR claims must be a JSON object",
        }

    parent: Final = _ar4si_parent_status(decoded)
    submods: Final = decoded.get("submods")
    results: tuple[tuple[str, Mapping[str, _EarJson]], ...]
    valid_submods: bool
    if isinstance(submods, dict) and submods:
        valid_submods = True
        results = tuple((name, _ar4si_result(node)) for name, node in submods.items())
    else:
        valid_submods = False
        results = ()
    statuses: Final = tuple(_json_strings(result.get("status") for _name, result in results))
    vectors: Final = tuple(_json_objects(result.get("trustworthiness_vector") for _name, result in results))
    vector, vector_conflicts = _merge_agreeing(vectors)
    claim_sets: Final = tuple(_json_objects(result.get("claims") for _name, result in results))
    mapped, claim_conflicts = _merge_agreeing(claim_sets)
    submodules: Final = {name: result for name, result in results}
    unique_statuses: Final = tuple(dict.fromkeys(statuses))
    parent_status: Final = str(parent["status"])
    cross_conflict: Final = bool(vector_conflicts or claim_conflicts)
    # Aggregate labels stay truthful: "conflicting" names a genuine
    # disagreement (disputed values across submodules, a submodule-reported
    # conflict, or two distinct known verdicts), while malformed or missing
    # evidence aggregates to "unknown" — unassessed, never conflated with
    # contested.
    distinct_known: Final = tuple(s for s in unique_statuses if s in _EAR_KNOWN_STATUSES and s != "conflicting")
    status: str
    if cross_conflict or "conflicting" in unique_statuses or len(distinct_known) > 1:
        status = "conflicting"
    elif not statuses:
        status = parent_status if parent_status != "affirming" else "unknown"
    elif any(s not in _EAR_KNOWN_STATUSES for s in unique_statuses):
        status = "unknown"
    else:
        # reaching here: one single known verdict across all submodules
        status = statuses[0]
    valid_parent: Final = parent_status == "affirming" and "error" not in parent
    approved: Final = (
        valid_parent
        and valid_submods
        and bool(results)
        and not cross_conflict
        and all(result.get("status") == "affirming" for _name, result in results)
    )
    aggregate_status: str
    if status == "affirming" and not approved:
        aggregate_status = parent_status if parent_status != "affirming" else "unknown"
    else:
        aggregate_status = status
    errors: list[str] = []
    if "error" in parent:
        errors.append(str(parent["error"]))
    if not valid_submods:
        errors.append("EAR submods must be a nonempty JSON object")
    if vector_conflicts:
        errors.append("conflicting trustworthiness vector values across submodules: " + ", ".join(sorted(vector_conflicts)))
    if claim_conflicts:
        errors.append("conflicting claim values across submodules: " + ", ".join(sorted(claim_conflicts)))
    for name, result in results:
        if "error" in result:
            errors.append(f"{name}: {result['error']}")
    return {
        "status": aggregate_status,
        "approved": approved,
        **({"error": "; ".join(errors)} if errors else {}),
        # Non-lossy: the parent's raw verdict aliases survive verbatim
        # whenever the derived label does not capture them outright (a
        # conflict, an unknown-enum disagreement, or a masked verdict) — not
        # only inside the error text.
        **({"statuses": parent["statuses"]} if "statuses" in parent else {}),
        **({"trustworthiness_vector": vector} if vector else {}),
        **({"claims": mapped} if mapped else {}),
        **({"submodules": submodules} if submodules else {}),
    }


def _numeric_date(claims: Mapping[str, _EarJson], key: str) -> int | float | None:
    """A JSON NumericDate (RFC 7519): nonnegative, finite, never a boolean.

    None when the claim is absent or malformed — the display-side twin of
    ``numeric_date`` in kubetee-attestation-verifier ear.rs.
    """
    value = claims.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value < 0:
        return None
    return value


def _unambiguously_current(claims: Mapping[str, _EarJson]) -> bool:
    """The EAR's validity window is well formed and open right now.

    Mirrors ``verify_times`` in kubetee-attestation-verifier ear.rs: ``iat``
    and ``exp`` must both be present NumericDates with ``iat <= now < exp``,
    and an optional ``nbf`` must not be in the future. Anything else cannot
    be presented as a current appraisal — in particular an expired historical
    boot EAR, or one whose window is missing or malformed.
    """
    iat = _numeric_date(claims, "iat")
    exp = _numeric_date(claims, "exp")
    if iat is None or exp is None:
        return False
    now = time.time()  # one read: nbf and the window judged at the same instant
    if "nbf" in claims:
        nbf = _numeric_date(claims, "nbf")
        if nbf is None or nbf > now:
            return False
    return iat <= now < exp


def appraisal(ear_token: str | None) -> dict[str, Any] | None:
    """The bundle's ``appraisal`` block — served only for a current EAR.

    The block is emitted only when the EAR is **unambiguously current**
    (``_unambiguously_current``: an open ``iat``/``exp`` window, mirroring the
    verifier's ``verify_times``). A cached historical boot EAR — expired, or
    missing/malformed ``iat``/``exp`` — is never presented as a current
    affirmative appraisal: it is omitted entirely. An undecodable token
    passes through as bare ``ear_token`` material with no appraisal content.

    The appraisal stays additive: it never gates authorization, never clears
    the evidence breaker, never mints or re-mints, and never replaces the v2
    possession proof (``kubetee_attestation.get_attestation_payload``).
    """
    if not ear_token:
        return None
    block: dict[str, Any] = {"ear_token": ear_token}
    try:
        claims = decode_ear_claims(ear_token)
    except EarError:
        return block
    if not _unambiguously_current(claims):
        return None
    block["ar4si"] = ar4si(claims)
    return block


def load_cached_ear() -> str | None:
    """The boot-time EAR captured during startup, if the cache file exists."""
    try:
        with open(EAR_CACHE_PATH, encoding="utf-8") as f:
            value = f.read().strip()
    except OSError:
        return None
    return value or None


# --- minting the boot-time EAR (RCAR against KBS) ---------------------------


@dataclass(frozen=True, slots=True)
class BootEar:
    token: str
    report_data: bytes


async def mint_boot_ear(tee_pubkey: dict[str, str]) -> BootEar:
    """Run one RCAR exchange to obtain a Trustee EAR for this boot.

    ``tee_pubkey`` is the kbs-types ``TeePubKey::EC`` JWK of the **per-boot
    identity key** (the east-west key under the attestation-gated signer
    design), so the appraisal is linked to the key that carries
    authorization. [``tee_pubkey_of``](#tee_pubkey_of) formats it from the
    key object.
    """
    import httpx
    from kubetee_attestation import TEE_TYPE, _hardware_evidence

    async with httpx.AsyncClient(timeout=30.0) as http:
        auth = await http.post(
            f"{KBS_BASE}/kbs/v0/auth",
            json={"version": KBS_PROTOCOL_VERSION, "tee": TEE_TYPE, "extra-params": ""},
        )
        auth.raise_for_status()
        challenge = auth.json()
        nonce = challenge["nonce"]
        cookies = dict(auth.cookies)

        runtime_data = rcar_runtime_data_json(nonce, tee_pubkey)
        report_data = rcar_report_data(runtime_data)
        raw_evidence = await _aa_evidence(report_data)
        evidence = _hardware_evidence(raw_evidence, report_data)

        # kbs-types wire: Attestation is kebab-case at the top level,
        # CompositeEvidence snake_case inside (pinned above).
        attestation: dict[str, Any] = {
            "runtime-data": {"nonce": nonce, "tee-pubkey": tee_pubkey},
            "tee-evidence": {
                "primary_evidence": evidence,
                "additional_evidence": "",
            },
        }
        initdata_text = load_initdata_text()
        if initdata_text is not None:
            attestation["init-data"] = {"format": "toml", "body": initdata_text}

        resp = await http.post(f"{KBS_BASE}/kbs/v0/attest", json=attestation, cookies=cookies)
        resp.raise_for_status()
        token = resp.json().get("token")
        if not token:
            raise EarError("KBS /kbs/v0/attest returned no attestation token")
        return BootEar(token=token, report_data=report_data)


async def _aa_evidence(report_data: bytes) -> dict[str, Any]:
    """Mint native AMD SEV-SNP report_data evidence for this gateway."""
    from urllib.parse import urlencode

    import httpx

    url = f"{CDH_BASE}/aa/evidence?{urlencode({'runtime_data': _b64u(report_data), 'encoding': 'base64'})}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return json.loads(resp.content)


async def bootstrap_ear(tee_pubkey: dict[str, str]) -> str | None:
    """Mint and cache the boot-time EAR. Best-effort: None on any failure.

    The appraisal is additive — the quote and its v1 binding stand without
    it — so a Trustee outage degrades ``appraisal`` to absent rather than
    taking the gateway down. East-west identity provisioning, by contrast,
    is fail-closed (``kubetee_eastwest``; the attestation-gated signer
    follow-up makes it per-boot).
    """
    try:
        boot = await mint_boot_ear(tee_pubkey)
    except Exception:
        return None
    try:
        os.makedirs(os.path.dirname(EAR_CACHE_PATH), mode=0o700, exist_ok=True)
        fd = os.open(EAR_CACHE_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            # Owner-only BEFORE any token bytes land: a pre-existing loose
            # file must never hold the token while readable beyond the owner.
            os.fchmod(fd, 0o600)
            os.write(fd, boot.token.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        pass
    return boot.token


def tee_pubkey_from_key_pem(tls_key_pem: bytes) -> dict[str, str] | None:
    """``tee_pubkey_of`` over an east-west PEM private key (best-effort, None).

    The east-west identity key arrives as TLS PEM (``tls.key`` from
    ``kubetee_eastwest``); the RCAR mint wants the kbs-types ``TeePubKey``
    JWK. Never raises — the appraisal is additive.
    """
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    try:
        return tee_pubkey_of(load_pem_private_key(tls_key_pem, password=None))
    except Exception:
        return None
