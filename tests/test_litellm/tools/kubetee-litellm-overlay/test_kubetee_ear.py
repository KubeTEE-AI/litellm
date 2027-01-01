# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Pinned tests for the boot-time EAR mint (kubetee_ear) — 2026-10-27 fix.

Two root causes are pinned here so they cannot silently regress:

1. ``tee_pubkey_of`` was EC-only and raised ``AttributeError`` on the real
   (RSA) east-west identity key, so the RCAR mint could never bind the
   authorization key.
2. ``bootstrap_ear()`` had no caller at all, so ``/run/kubetee-eastwest/
   boot-ear.jwt`` was never written and the v1 bundle's ``appraisal`` block
   was permanently absent. The wiring lives in ``kubetee_eastwest.
   fetch_eastwest()`` (additive, best-effort).

Vectors are byte-for-byte on purpose: the RCAR runtime-data map is the
KBS/AS binding input (trustee backend.rs), so a mismatch here means the mint
would quote the wrong bytes.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import json
import os
import stat
import sys
import time
import types
from pathlib import Path
from typing import Final

import pytest

_OVERLAY_DIR: Final = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _OVERLAY_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None, f"cannot load {name}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


kb: Final = _load("kubetee_binding")  # kubetee_ear imports `from kubetee_binding import jcs`
ke: Final = _load("kubetee_ear")


def _unsigned_ear_token(claims: object) -> str:
    payload: Final = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{payload}.unsigned"


# --- fixed keys (deterministic JWK vectors) -------------------------------

P256_PEM: Final = b"""-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgGEuMvLr692JPquVD
hJos+zsLjlvEkk5bYPsXyD/p5IShRANCAATLGzr5JfYep08CB+2PuQdveiztXvWk
V2QjathhYFIYrAumGAlIWs6F2y/TfFmDNBdrRJloZ/NfKd7NzNZZgaZ7
-----END PRIVATE KEY-----"""

RSA_PEM: Final = b"""-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQDLo/augTWKOKP9
7uKwh8cxyz7uIdxOAHKUU8S0CNYxzo8xlwVb6k1r//MoUNgPhWdG25SRq78UXd4G
lde5TqOI9cnhGmECnQXnk7bDzxtv9vIzWZDguZbiuHcq4TL9Xh3BhtjPzWWYH+u9
oKOOk9JcEbv38hpQizdYlPRHxIP6sY8qIX+C0jHJq8Cyq+RoE45pgqt4kw5Hei++
6/TI6pRNxKaGjZONb+kDYRVEkjKAfy2W/bA26Zx4XgZFz7FDjeq9bbx2qvhoO/RH
2YU0N0h4bf++F5tXEz/fYuWBzeX4V/o4we5hOxDYMC9Puw20ZLOomV/OWvL0m8QC
45K/A/SDAgMBAAECggEAY2qx1LHZ7JgIX8FPRHWVJtcd6u32+tG3Hnji8C3cPEam
m8Qp5py1nYNAN694O+OZ7vrmRlO9nnjRGw/uWFZu+j9chpv1PmxgZJU1xdSHhZre
1XjlhQC2DAuYigOVfCKFjmSB1rlk3ua+lT4me0Xpje9OgBbfB/FfXMyjkaH7+Nf1
M4Jdw4hYI100w9Crzh3JuSB/dkXvccUAvitzpvSK/b1yIa78BrLDGj5YRUeAUkaM
7zLtHYda3nu64ZgcAAUBfeGps9Nvdfqt+QNEClJ3soX0CIAhKryaXMAxSgfJmZI4
xpz+RIcj9QD3E+x4t3Ze36gGTKN6s5/2HEpkiCwmYQKBgQDzXTcv3Ua5mFdRvEyk
GT1bplcmBH6u4dJVr9hL5AiylzMdzZ+53Q6xBzivf8XtXd0vPfgTyh/uu49LnEUN
Vr+0Txbm6ZJU9ha757g/vdrkWETzDMJmffHHnTn/wwmSbR9Ps79bAYKfP2daPXh1
XXpiRMgOyHp2KGN22VaESW54EQKBgQDWNr5HLqEdkqd+TwGlyh1/q8vs96o69jXv
E6jy0HpEFAkdIOeIHFu7PtYuOiFNc0tezgiHawQJXoAAfp1sKcyLVUtGlLZbV+JY
nXEPM3+WpUWeGpJtOd4hZN9r8LvtkKXK2I+bTpYnjVXYfyszydAD36NHFIFFF5o2
/zA4KlGXUwKBgQCnfQ/uMSvrr5zo898LUROZb/GqiI1nbqODtXH3SQlzX/weFtZG
5Iyn6YBpyFY/9smzKcMCW6l+dDc6omIjvABT59qrMTU0o+khiWiU9eUgIl/RpoZk
Y2lzKBIyo9iCnfdesyaPS4rKbqiCwquUmrEP0KafBfrCNym9MfcJNECDAQKBgDl/
ci17F6XvcmPV4xRUHvzg6RjPFXNEGQ/2D/g0+0yAsD2QUnVXX0vwPt8jnULDuqxU
0zc+A1RceDEpyyl4Qr33hAAK9LOp8Ehm4iz5XrrZ28jnSvxkdvoxsEKx2E+Y7td2
r305Z9Zv+mXlJHx/JAWWJqZym4wnHK68an345fOfAoGBAN3igJrjKURex+drVipR
WMAr9HflxwP1Tnmp+K0n5BGaVFMo+Zcm2oZ5QY4AkYfqa9NqnpvaJc1YlqqV9ZG1
YRr/Shskj0ujBLk9lyo7N6GwqNHM3gZzl7lfCVzmxdha6XKAZpgpvc0OmI/oIlqx
zwisK9fsFxX0sSAc5lYmrxAv
-----END PRIVATE KEY-----"""

EC_JWK: Final[dict[str, str]] = {
    "kty": "EC",
    "crv": "P-256",
    "alg": "ES256",
    "x": "yxs6-SX2HqdPAgftj7kHb3os7V71pFdkI2rYYWBSGKw",
    "y": "C6YYCUhazoXbL9N8WYM0F2tEmWhn818p3s3M1lmBpns",
}
RSA_JWK: Final[dict[str, str]] = {
    "kty": "RSA",
    "alg": "RS256",
    "n": (
        "y6P2roE1ijij_e7isIfHMcs-7iHcTgBylFPEtAjWMc6PMZcFW-pNa__zKFDYD4VnRtuU"
        "kau_FF3eBpXXuU6jiPXJ4RphAp0F55O2w88bb_byM1mQ4LmW4rh3KuEy_V4dwYbYz81l"
        "mB_rvaCjjpPSXBG79_IaUIs3WJT0R8SD-rGPKiF_gtIxyavAsqvkaBOOaYKreJMOR3ov"
        "vuv0yOqUTcSmho2TjW_pA2EVRJIygH8tlv2wNumceF4GRc-xQ43qvW28dqr4aDv0R9mF"
        "NDdIeG3_vhebVxM_32Llgc3l-Ff6OMHuYTsQ2DAvT7sNtGSzqJlfzlry9JvEAuOSvwP0gw"
    ),
    "e": "AQAB",
}

VECTOR_NONCE: Final = "0123456789abcdef" * 4
VECTOR_RC_JCS: Final = (
    '{"additional-evidence":"","nonce":"0123456789abcdef0123456789abcdef'
    '0123456789abcdef0123456789abcdef",'
    '"tee-pubkey":{"alg":"ES256","crv":"P-256","kty":"EC",'
    '"x":"yxs6-SX2HqdPAgftj7kHb3os7V71pFdkI2rYYWBSGKw",'
    '"y":"C6YYCUhazoXbL9N8WYM0F2tEmWhn818p3s3M1lmBpns"}}'
)
VECTOR_RC_REPORT_DATA_HEX: Final = (
    "cf82398c59a016e3077a9e60d7257022b42b6b5918af46413ad7e8df92d2376db585ff5220d1f16089522fed38e71d3e" + "00" * 16
)


def _load_key(pem: bytes):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    return load_pem_private_key(pem, password=None)


def test_snp_vm_config_hashes_the_measured_initdata(tmp_path, monkeypatch):
    text = 'algorithm = "sha384"\nversion = "0.1.0"\n\n[data]\nrole = "litellm"\n'
    path = tmp_path / "initdata.toml"
    path.write_text(text)
    monkeypatch.setattr(ke, "INITDATA_TOML_PATH", str(path))
    monkeypatch.delenv(ke.INITDATA_B64_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "kubetee_attestation", types.SimpleNamespace(TEE_TYPE="snp"))
    # The evidence keeps one name for both runtime classes.
    monkeypatch.setenv("KUBETEE_RUNTIME_CLASS", "kata-qemu-snp-runtime-rs-guest-pull")

    config = ke.vm_config()
    assert config is not None
    assert config["host_data"] == hashlib.sha384(text.encode()).digest()[:32].hex()
    assert config["host_data_semantics"] == "kata4initdataSha384Truncated32"
    assert config["initdata_sha384"] == hashlib.sha384(text.encode()).hexdigest()
    assert config["runtime_class"] == "kata-qemu-snp-runtime-rs"


# --- tee_pubkey_of: both kbs-types arms ------------------------------------


def test_tee_pubkey_of_ec_p256():
    assert ke.tee_pubkey_of(_load_key(P256_PEM)) == EC_JWK


def test_tee_pubkey_of_rsa():
    # THE regression: the live east-west key is RSA (gen-certs.sh: genrsa).
    # Before the fix this raised AttributeError on RSAPublicNumbers.x.
    assert ke.tee_pubkey_of(_load_key(RSA_PEM)) == RSA_JWK


def test_tee_pubkey_of_rejects_non_p256_ec():
    from cryptography.hazmat.primitives.asymmetric import ec

    with pytest.raises(ke.EarError):
        ke.tee_pubkey_of(ec.generate_private_key(ec.SECP384R1()))


def test_tee_pubkey_from_key_pem_parses_and_never_raises():
    assert ke.tee_pubkey_from_key_pem(RSA_PEM) == RSA_JWK
    assert ke.tee_pubkey_from_key_pem(P256_PEM) == EC_JWK
    assert ke.tee_pubkey_from_key_pem(b"not a key") is None


# --- RCAR runtime-data binding (the bytes KBS hashes) ----------------------


def test_rcar_runtime_data_json_shape():
    data = ke.rcar_runtime_data_json(VECTOR_NONCE, EC_JWK)
    assert data == {
        "additional-evidence": "",
        "nonce": VECTOR_NONCE,
        "tee-pubkey": EC_JWK,
    }
    assert kb.jcs(data) == VECTOR_RC_JCS


def test_rcar_report_data_is_sha384_zero_padded():
    data = ke.rcar_runtime_data_json(VECTOR_NONCE, EC_JWK)
    rd = ke.rcar_report_data(data)
    assert len(rd) == 64
    assert rd == bytes.fromhex(VECTOR_RC_REPORT_DATA_HEX)
    # construction: SHA-384 (48 bytes) || 16 zero bytes (AS regularize_data)
    assert rd[48:] == b"\x00" * 16
    assert rd[:48] == hashlib.sha384(VECTOR_RC_JCS.encode()).digest()


def test_ar4si_preserves_submodule_results_and_derives_approval():
    tdx_vector: Final = {"configuration": 96, "storage-opaque": 96}
    gpu_vector: Final = {"executables": 96, "hardware": 96}

    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {"ear_status": "affirming", "ear_trustworthiness_vector": tdx_vector},
                "gpu": {"ear_status": "affirming", "ear_trustworthiness_vector": gpu_vector},
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": {**tdx_vector, **gpu_vector},
        "claims": {"tcb_up_to_date": 96, "serving_software_known_good": 96},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": tdx_vector,
                "claims": {"tcb_up_to_date": 96},
            },
            "gpu": {
                "status": "affirming",
                "trustworthiness_vector": gpu_vector,
                "claims": {"serving_software_known_good": 96},
            },
        },
    }


def test_ar4si_accepts_actual_vector_members_with_valid_integer_values():
    vector: Final = {
        "instance-identity": 2,
        "configuration": 3,
        "executables": 2,
        "file-system": 2,
        "hardware": 2,
        "runtime-opaque": 0,
        "storage-opaque": 0,
        "sourced-data": 0,
    }
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": vector,
                }
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": vector,
        "claims": {"tcb_up_to_date": 3, "serving_software_known_good": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": vector,
                "claims": {"tcb_up_to_date": 3, "serving_software_known_good": 2},
            }
        },
    }


def test_ar4si_normalizes_dotted_and_underscored_fields_without_hiding_conflict():
    legacy_vector: Final = {"configuration": 32}
    draft_vector: Final = {"executables": 96}

    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "legacy": {"ear.status": "warning", "ear.trustworthiness-vector": legacy_vector},
                "draft": {"ear_status": "affirming", "ear_trustworthiness_vector": draft_vector},
            },
        }
    )

    assert result == {
        "status": "conflicting",
        "approved": False,
        "trustworthiness_vector": {**legacy_vector, **draft_vector},
        "claims": {"tcb_up_to_date": 32, "serving_software_known_good": 96},
        "submodules": {
            "legacy": {
                "status": "warning",
                "trustworthiness_vector": legacy_vector,
                "claims": {"tcb_up_to_date": 32},
            },
            "draft": {
                "status": "affirming",
                "trustworthiness_vector": draft_vector,
                "claims": {"serving_software_known_good": 96},
            },
        },
    }


def test_ar4si_accepts_legacy_dotted_spellings_at_both_direct_levels():
    vector: Final = {"configuration": 2}
    result: Final = ke.ar4si(
        {
            "ear.status": "affirming",
            "submods": {
                "tdx": {
                    "ear.status": "affirming",
                    "ear.trustworthiness-vector": vector,
                }
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": vector,
        "claims": {"tcb_up_to_date": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": vector,
                "claims": {"tcb_up_to_date": 2},
            }
        },
    }


def test_ar4si_preserves_conflicting_verdict_aliases_within_a_submodule():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear.status": "warning",
                    "ear_trustworthiness_vector": {"configuration": 32},
                }
            },
        }
    )

    assert result == {
        "status": "conflicting",
        "approved": False,
        "trustworthiness_vector": {"configuration": 32},
        "claims": {"tcb_up_to_date": 32},
        "submodules": {
            "tdx": {
                "status": "conflicting",
                "statuses": ["affirming", "warning"],
                "trustworthiness_vector": {"configuration": 32},
                "claims": {"tcb_up_to_date": 32},
            }
        },
    }


def test_ar4si_conflicting_vector_aliases_fail_closed_with_an_error_record():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear.status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {"configuration": 3},
                }
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] == "conflicting"
    assert "claims" not in result
    assert result["submodules"]["tdx"]["status"] == "conflicting"
    assert "claims" not in result["submodules"]["tdx"]
    assert "conflicting" in result["submodules"]["tdx"]["error"]


def test_ar4si_equal_vector_aliases_remain_valid():
    vector: Final = {"configuration": 3, "hardware": 2}
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "ear.status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear.status": "affirming",
                    "ear_trustworthiness_vector": vector,
                    "ear.trustworthiness-vector": vector,
                }
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": vector,
        "claims": {"tcb_up_to_date": 3},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": vector,
                "claims": {"tcb_up_to_date": 3},
            }
        },
    }


def test_ar4si_malformed_status_payload_fails_closed():
    # A malformed direct status gets an explicit error entry (it used to be
    # the one hole in the error ladder: malformed silently produced no
    # error), surfaced at top level alongside the per-submodule record.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "gpu": {
                    "ear_status": ["affirming"],
                    "ear_trustworthiness_vector": {"executables": 96},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "gpu: malformed EAR status",
        "trustworthiness_vector": {"executables": 96},
        "claims": {"serving_software_known_good": 96},
        "submodules": {
            "gpu": {
                "status": "unknown",
                "error": "malformed EAR status",
                "trustworthiness_vector": {"executables": 96},
                "claims": {"serving_software_known_good": 96},
            }
        },
    }


def test_ar4si_malformed_verdict_alias_cancels_an_affirming_alias():
    # The malformed alias cancels the affirming one (fail-closed to
    # "unknown") but the surviving verdict is preserved verbatim under
    # statuses, the malformed status produces an explicit error entry, and
    # that error is surfaced at top level.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear.status": {"unexpected": True},
                    "ear_trustworthiness_vector": {"configuration": 96},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "tdx: malformed EAR status",
        "trustworthiness_vector": {"configuration": 96},
        "claims": {"tcb_up_to_date": 96},
        "submodules": {
            "tdx": {
                "status": "unknown",
                "statuses": ["affirming"],
                "error": "malformed EAR status",
                "trustworthiness_vector": {"configuration": 96},
                "claims": {"tcb_up_to_date": 96},
            }
        },
    }


def test_ar4si_unknown_status_is_preserved_per_submodule_but_not_approved():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "gpu": {
                    "ear_status": "needs-review",
                    "ear_trustworthiness_vector": {"executables": 96},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "trustworthiness_vector": {"executables": 96},
        "claims": {"serving_software_known_good": 96},
        "submodules": {
            "gpu": {
                "status": "needs-review",
                "trustworthiness_vector": {"executables": 96},
                "claims": {"serving_software_known_good": 96},
            }
        },
    }


def test_ar4si_affirming_submodule_does_not_approve_a_missing_status_peer():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                },
                "gpu": {"ear_trustworthiness_vector": {"executables": 96}},
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] != "affirming"
    assert set(result["submodules"]) == {"tdx", "gpu"}
    assert result["submodules"]["gpu"]["status"] == "unknown"
    assert result["submodules"]["gpu"]["error"]


def test_ar4si_submodule_does_not_inherit_a_nested_metadata_status():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                },
                "gpu": {
                    "metadata": {
                        "ear_status": "affirming",
                        "ear_trustworthiness_vector": {"executables": 2},
                    }
                },
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] != "affirming"
    assert set(result["submodules"]) == {"tdx", "gpu"}
    assert result["submodules"]["tdx"]["status"] == "affirming"
    assert result["submodules"]["gpu"]["status"] == "unknown"
    assert result["submodules"]["gpu"]["error"]


def test_ar4si_affirming_submodule_does_not_approve_a_scalar_peer():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                },
                "gpu": "malformed",
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] != "affirming"
    assert set(result["submodules"]) == {"tdx", "gpu"}
    assert result["submodules"]["gpu"]["status"] == "unknown"
    assert result["submodules"]["gpu"]["error"]


def test_ar4si_malformed_trustworthiness_vector_invalidates_affirming_status():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": "malformed",
                }
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] != "affirming"
    assert result["submodules"]["tdx"]["status"] == "unknown"
    assert result["submodules"]["tdx"]["error"]


@pytest.mark.parametrize(
    "vector",
    [
        {"configuration": "malformed"},
        {"configuration": True},
        {"configuration": 1.5},
        {"configuration": 128},
        {"configuration": -129},
        {"not-an-ar4si-claim": 2},
    ],
)
def test_ar4si_rejects_malformed_or_unsupported_trustworthiness_vector_members(
    vector: dict[str, object],
):
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": vector,
                }
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result["status"] != "affirming"
    assert "claims" not in result
    assert result["submodules"]["tdx"]["status"] == "unknown"
    assert "claims" not in result["submodules"]["tdx"]
    assert result["submodules"]["tdx"]["error"]


@pytest.mark.parametrize(
    "status_fields",
    [
        {},
        {"ear_status": None},
        {"ear_status": ["affirming"]},
        {"ear_status": "needs-review"},
        {"ear_status": "affirming", "ear.status": "warning"},
    ],
    ids=["missing", "null", "malformed", "unknown", "conflicting"],
)
def test_ar4si_strict_direct_top_level_status_is_required(status_fields: dict[str, object]):
    result: Final = ke.ar4si(
        {
            **status_fields,
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result.get("status") != "affirming"
    assert result["error"]
    assert result["submodules"]["tdx"]["status"] == "affirming"


@pytest.mark.parametrize(
    ("include_submods", "submods"),
    [
        (False, None),
        (True, None),
        (True, []),
        (True, "malformed"),
        (True, 0),
        (True, {}),
    ],
    ids=["missing", "null", "list", "scalar", "number", "empty"],
)
def test_ar4si_strict_direct_parser_requires_nonempty_submods_object(include_submods: bool, submods: object):
    claims: dict[str, object] = {"ear_status": "affirming"}
    if include_submods:
        claims["submods"] = submods

    result: Final = ke.ar4si(claims)

    assert result is not None
    assert result["approved"] is False
    assert result.get("status") != "affirming"
    assert result["error"]


@pytest.mark.parametrize(
    ("vector", "expected_error"),
    [
        (None, "missing EAR trustworthiness vector"),
        ({}, "empty EAR trustworthiness vector"),
    ],
    ids=["missing", "empty"],
)
def test_ar4si_strict_direct_parser_requires_a_nonempty_submodule_vector(vector: object, expected_error: str):
    # Missing and empty vectors are distinct defects with distinct errors.
    submodule: dict[str, object] = {"ear_status": "affirming"}
    if vector is not None:
        submodule["ear_trustworthiness_vector"] = vector

    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": submodule,
                "gpu": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"executables": 2},
                },
            },
        }
    )

    assert result is not None
    assert result["approved"] is False
    assert result.get("status") != "affirming"
    assert set(result["submodules"]) == {"tdx", "gpu"}
    assert result["submodules"]["tdx"]["status"] == "unknown"
    assert result["submodules"]["tdx"]["error"] == expected_error
    assert result["submodules"]["gpu"]["status"] == "affirming"


@pytest.mark.parametrize(
    "claims",
    [
        {
            "metadata": {
                "ear_status": "affirming",
                "ear_trustworthiness_vector": {"configuration": 2},
            }
        },
        {
            "extension": {
                "metadata": {
                    "ear.status": "affirming",
                    "ear.trustworthiness-vector": {"configuration": 2},
                }
            }
        },
    ],
    ids=["metadata-only", "nested-inheritance"],
)
def test_ar4si_strict_direct_parser_rejects_status_and_vector_outside_the_contract(
    claims: dict[str, object],
):
    result: Final = ke.ar4si(claims)

    assert result is not None
    assert result["approved"] is False
    assert result.get("status") != "affirming"
    assert result["error"]


def test_ar4si_strict_direct_parser_ignores_arbitrary_metadata_members():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
            "metadata": {
                "ear_status": "affirming",
                "ear_trustworthiness_vector": {"not-an-ar4si-claim": 2},
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": {"configuration": 2},
        "claims": {"tcb_up_to_date": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 2},
                "claims": {"tcb_up_to_date": 2},
            }
        },
    }


def test_appraisal_strict_direct_absence_remains_optional():
    assert ke.appraisal(None) is None
    assert ke.appraisal("") is None


def test_appraisal_does_not_derive_approval_from_a_non_object_json_payload():
    token: Final = _unsigned_ear_token(
        [{"ear_status": "affirming", "ear_trustworthiness_vector": {"configuration": 96}}]
    )

    assert ke.appraisal(token) == {"ear_token": token}


@pytest.mark.parametrize(
    ("time_claims", "is_current"),
    [
        ({"iat": 1_699_999_990, "exp": 1_699_999_999}, False),
        ({"iat": 1_699_999_990, "exp": 1_700_000_000}, False),
        ({"iat": 1_699_999_990, "exp": 1_700_000_001}, True),
        ({"iat": 1_700_000_000, "exp": 1_700_000_001}, True),
        ({"iat": 1_700_000_001, "exp": 1_700_000_002}, False),
        ({"exp": 1_700_000_001}, False),
        ({"iat": 1_699_999_990}, False),
        ({}, False),
        ({"iat": 1_700_000_005, "exp": 1_700_000_001}, False),
        ({"iat": "1699999990", "exp": 1_700_000_001}, False),
        ({"iat": 1_699_999_990, "exp": "1700000001"}, False),
        ({"iat": 1_699_999_990, "exp": float("nan")}, False),
        ({"iat": 1_699_999_990, "exp": float("inf")}, False),
        ({"iat": True, "exp": 1_700_000_001}, False),
        ({"iat": 1_699_999_990, "exp": True}, False),
        ({"iat": -1, "exp": 1_700_000_001}, False),
        ({"iat": 1_699_999_990, "exp": -1}, False),
        ({"iat": 1_699_999_989.5, "exp": 1_700_000_001.5}, True),
        ({"iat": 1_699_999_990, "exp": 1_700_000_001, "nbf": 1_700_000_050}, False),
        ({"iat": 1_699_999_990, "exp": 1_700_000_001, "nbf": 1_700_000_000}, True),
        ({"iat": 1_699_999_990, "exp": 1_700_000_001, "nbf": "soon"}, False),
    ],
    ids=[
        "expired",
        "exp-at-now",
        "current",
        "iat-at-now",
        "iat-in-future",
        "missing-iat",
        "missing-exp",
        "missing-both",
        "exp-before-iat",
        "iat-malformed-string",
        "exp-malformed-string",
        "exp-nan",
        "exp-inf",
        "iat-bool",
        "exp-bool",
        "iat-negative",
        "exp-negative",
        "numericdate-float-window",
        "nbf-in-future",
        "nbf-at-now",
        "nbf-malformed",
    ],
)
def test_appraisal_presents_only_an_unambiguously_current_iat_exp_window(
    monkeypatch: pytest.MonkeyPatch, time_claims: dict[str, object], is_current: bool
):
    # Expiry is unambiguous: the appraisal block is served ONLY for an EAR
    # whose NumericDate window is well formed and open now (mirroring
    # kubetee-attestation-verifier ear.rs::verify_times). A cached historical
    # boot EAR — expired, or missing/malformed iat/exp — is never presented
    # as a current affirmative appraisal.
    token: Final = _unsigned_ear_token(
        {
            **time_claims,
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                }
            },
        }
    )
    monkeypatch.setattr("time.time", lambda: 1_700_000_000)
    current: Final = {
        "ear_token": token,
        "ar4si": {
            "status": "affirming",
            "approved": True,
            "trustworthiness_vector": {"configuration": 96},
            "claims": {"tcb_up_to_date": 96},
            "submodules": {
                "tdx": {
                    "status": "affirming",
                    "trustworthiness_vector": {"configuration": 96},
                    "claims": {"tcb_up_to_date": 96},
                }
            },
        },
    }

    assert ke.appraisal(token) == (current if is_current else None)


def test_unambiguously_current_reads_the_clock_once(monkeypatch: pytest.MonkeyPatch):
    # One clock read per check: nbf and the iat/exp window must be judged
    # against the same instant (a second read could straddle a boundary).
    reads: list[float] = []

    def now() -> float:
        reads.append(1.0)
        return 1_700_000_000.0

    monkeypatch.setattr(time, "time", now)
    assert ke._unambiguously_current({"iat": 1_699_999_990, "exp": 1_700_000_001, "nbf": 1_700_000_000}) is True
    assert len(reads) == 1


# --- bootstrap_ear: cache write / best-effort semantics ---------------------


def test_bootstrap_ear_caches_token(tmp_path, monkeypatch):
    cache = tmp_path / "run" / "kubetee-eastwest" / "boot-ear.jwt"
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(cache))

    async def fake_mint(tee_pubkey):
        assert tee_pubkey == RSA_JWK
        return ke.BootEar(token="ear.token.value", report_data=b"\x01" * 64)

    monkeypatch.setattr(ke, "mint_boot_ear", fake_mint)
    token = asyncio.run(ke.bootstrap_ear(RSA_JWK))
    assert token == "ear.token.value"
    assert cache.read_text() == "ear.token.value"
    assert ke.load_cached_ear() == "ear.token.value"


def test_bootstrap_ear_is_best_effort(tmp_path, monkeypatch):
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(tmp_path / "boot-ear.jwt"))

    async def boom(tee_pubkey):
        raise RuntimeError("Trustee down")

    monkeypatch.setattr(ke, "mint_boot_ear", boom)
    assert asyncio.run(ke.bootstrap_ear(EC_JWK)) is None
    assert ke.load_cached_ear() is None


def test_load_cached_ear_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(tmp_path / "missing.jwt"))
    assert ke.load_cached_ear() is None


def test_bootstrap_ear_tightens_the_cache_mode_before_the_token_lands(tmp_path, monkeypatch):
    # No window where the token is on disk with loose permissions: the mode
    # is owner-only BEFORE any token bytes are written — even when a
    # pre-existing cache file was world-readable.
    cache = tmp_path / "run" / "kubetee-eastwest" / "boot-ear.jwt"
    cache.parent.mkdir(parents=True)
    cache.write_text("stale")
    cache.chmod(0o644)
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(cache))

    async def fake_mint(tee_pubkey):
        return ke.BootEar(token="ear.token.value", report_data=b"\x01" * 64)

    monkeypatch.setattr(ke, "mint_boot_ear", fake_mint)

    contents_when_tightened: list[str] = []
    real_fchmod = os.fchmod
    real_chmod = os.chmod

    def record_fchmod(fd: int, mode: int) -> None:
        contents_when_tightened.append(cache.read_text())
        real_fchmod(fd, mode)

    def record_chmod(path: int | str | bytes, mode: int) -> None:
        contents_when_tightened.append(cache.read_text())
        real_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", record_chmod)
    monkeypatch.setattr(os, "fchmod", record_fchmod)

    assert asyncio.run(ke.bootstrap_ear(RSA_JWK)) == "ear.token.value"
    # tightened at least once, and the token was never visible at the moment
    # permissions were tightened (it lands only after the mode is owner-only)
    assert contents_when_tightened
    assert "ear.token.value" not in contents_when_tightened
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    assert cache.read_text() == "ear.token.value"

# --- output normalization: draft-04 vs legacy, per-claim preservation --------


def test_ar4si_normalizes_draft04_and_legacy_layouts_identically():
    # Trustee draft-04 (underscored) and the legacy dotted spellings are two
    # layouts for the SAME data: both must normalize to the identical output.
    vector: Final = {"configuration": 96, "executables": 64}
    claims_out: Final = {"tcb_up_to_date": 96, "serving_software_known_good": 64}
    expected: Final = {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": vector,
        "claims": claims_out,
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": vector,
                "claims": claims_out,
            }
        },
    }

    draft04: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": vector,
                }
            },
        }
    )
    legacy: Final = ke.ar4si(
        {
            "ear.status": "affirming",
            "submods": {
                "tdx": {
                    "ear.status": "affirming",
                    "ear.trustworthiness-vector": vector,
                }
            },
        }
    )

    assert draft04 == legacy
    assert draft04 == expected


def test_ar4si_never_overwrites_conflicting_claim_values_across_submodules():
    # The audit regression: merging trust vectors with dict.update kept only
    # the LAST discovered value. Disagreement across submodules must surface
    # as a conflict — per-submodule results preserved, disputed keys kept out
    # of the normalized aggregate, never approval.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96, "storage-opaque": 96},
                },
                "gpu": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 32, "executables": 96},
                },
            },
        }
    )

    assert result == {
        "status": "conflicting",
        "approved": False,
        "error": (
            "conflicting trustworthiness vector values across submodules: configuration; "
            "conflicting claim values across submodules: tcb_up_to_date"
        ),
        "trustworthiness_vector": {"storage-opaque": 96, "executables": 96},
        "claims": {"serving_software_known_good": 96},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 96, "storage-opaque": 96},
                "claims": {"tcb_up_to_date": 96},
            },
            "gpu": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 32, "executables": 96},
                "claims": {"tcb_up_to_date": 32, "serving_software_known_good": 96},
            },
        },
    }


def test_ar4si_merges_equal_claim_values_across_submodules():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                },
                "gpu": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96, "executables": 64},
                },
            },
        }
    )

    assert result == {
        "status": "affirming",
        "approved": True,
        "trustworthiness_vector": {"configuration": 96, "executables": 64},
        "claims": {"tcb_up_to_date": 96, "serving_software_known_good": 64},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 96},
                "claims": {"tcb_up_to_date": 96},
            },
            "gpu": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 96, "executables": 64},
                "claims": {"tcb_up_to_date": 96, "serving_software_known_good": 64},
            },
        },
    }


def test_ar4si_preserves_each_alias_vector_when_aliases_conflict():
    # Conflicting draft-04/legacy aliases must never collapse to one value:
    # the normalized vector is withheld and every discovered vector survives
    # verbatim under trustworthiness_vectors.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {"configuration": 3},
                }
            },
        }
    )

    assert result == {
        "status": "conflicting",
        "approved": False,
        "error": "tdx: conflicting EAR trustworthiness vectors",
        "submodules": {
            "tdx": {
                "status": "conflicting",
                "statuses": ["affirming"],
                "error": "conflicting EAR trustworthiness vectors",
                "trustworthiness_vectors": {
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {"configuration": 3},
                },
            }
        },
    }


def test_ar4si_withholds_the_normalized_vector_for_malformed_vectors():
    # A malformed vector is never published as the normalized
    # trustworthiness_vector; the discovered value is preserved verbatim —
    # and the verdict survives verbatim under statuses even though the
    # vector is malformed (non-lossy), with the error surfaced at top level.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": "malformed"},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "tdx: malformed EAR trustworthiness vector",
        "submodules": {
            "tdx": {
                "status": "unknown",
                "statuses": ["affirming"],
                "error": "malformed EAR trustworthiness vector",
                "trustworthiness_vectors": {"ear_trustworthiness_vector": {"configuration": "malformed"}},
            }
        },
    }


def test_ar4si_malformed_peer_aggregates_unknown_not_conflicting():
    # A malformed/missing peer is UNASSESSED, not contested: mixing it with
    # an affirming submodule must aggregate to "unknown", never
    # "conflicting" (which claims a genuine disagreement), and the peer's
    # error is surfaced at top level.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                },
                "gpu": {"ear_trustworthiness_vector": {"executables": 96}},
            },
        }
    )

    assert result["status"] == "unknown"
    assert result["approved"] is False
    assert result["error"] == "gpu: missing EAR status"
    assert result["submodules"]["tdx"]["status"] == "affirming"
    assert result["submodules"]["gpu"]["status"] == "unknown"


def test_ar4si_genuine_verdict_disagreement_still_aggregates_conflicting():
    # Two distinct known verdicts are a genuine conflict, not an unknown.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "warning",
                    "ear_trustworthiness_vector": {"configuration": 96},
                },
                "gpu": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"executables": 96},
                },
            },
        }
    )

    assert result["status"] == "conflicting"
    assert result["approved"] is False


def test_ar4si_verdict_conflict_is_not_masked_by_a_malformed_vector():
    # "conflicting" and "unknown" stay distinct at every level: a genuine
    # verdict disagreement remains "conflicting" even when the vector is
    # malformed, every verdict survives verbatim under statuses, and the
    # vector error rides along (surfaced at top level).
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear.status": "warning",
                    "ear_trustworthiness_vector": {"configuration": "malformed"},
                }
            },
        }
    )

    tdx: Final = result["submodules"]["tdx"]
    assert tdx["status"] == "conflicting"
    assert tdx["statuses"] == ["affirming", "warning"]
    assert tdx["error"] == "malformed EAR trustworthiness vector"
    assert result["status"] == "conflicting"
    assert result["approved"] is False
    assert result["error"] == "tdx: malformed EAR trustworthiness vector"


def test_ar4si_valid_plus_malformed_vector_aliases_are_malformed_never_conflicting():
    # Only VALID AR4SI vectors take part in agreement checks: a malformed
    # alias is unassessed evidence, not a dissenting value. A valid+malformed
    # pairing must read unknown/malformed — never "conflicting".
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {"configuration": "malformed"},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "tdx: malformed EAR trustworthiness vector",
        "submodules": {
            "tdx": {
                "status": "unknown",
                "statuses": ["affirming"],
                "error": "malformed EAR trustworthiness vector",
                "trustworthiness_vectors": {
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {"configuration": "malformed"},
                },
            }
        },
    }

def test_ar4si_malformed_plus_malformed_vector_aliases_are_malformed_never_conflicting():
    # Two malformed aliases that happen to differ are still unassessed
    # evidence: unknown/malformed, never "conflicting" (which would claim a
    # genuine disagreement between two valid vectors).
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": "x"},
                    "ear.trustworthiness-vector": {"configuration": "y"},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "tdx: malformed EAR trustworthiness vector",
        "submodules": {
            "tdx": {
                "status": "unknown",
                "statuses": ["affirming"],
                "error": "malformed EAR trustworthiness vector",
                "trustworthiness_vectors": {
                    "ear_trustworthiness_vector": {"configuration": "x"},
                    "ear.trustworthiness-vector": {"configuration": "y"},
                },
            }
        },
    }

def test_ar4si_valid_plus_empty_vector_aliases_are_empty_never_conflicting():
    # An empty alias asserts zero members — unassessed, never a dissenting
    # value: valid+empty reads unknown/empty.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "tdx: empty EAR trustworthiness vector",
        "submodules": {
            "tdx": {
                "status": "unknown",
                "statuses": ["affirming"],
                "error": "empty EAR trustworthiness vector",
                "trustworthiness_vectors": {
                    "ear_trustworthiness_vector": {"configuration": 2},
                    "ear.trustworthiness-vector": {},
                },
            }
        },
    }

@pytest.mark.parametrize(
    ("vector_aliases", "expected_error"),
    [
        ({}, "missing EAR trustworthiness vector"),
        ({"ear_trustworthiness_vector": {}}, "empty EAR trustworthiness vector"),
        ({"ear_trustworthiness_vector": {"configuration": "malformed"}}, "malformed EAR trustworthiness vector"),
        (
            {"ear_trustworthiness_vector": {}, "ear.trustworthiness-vector": {"configuration": "malformed"}},
            "malformed EAR trustworthiness vector",
        ),
    ],
    ids=["missing", "empty", "malformed", "empty-and-malformed"],
)
def test_ar4si_distinguishes_empty_and_malformed_vector_errors(vector_aliases: dict[str, object], expected_error: str):
    # Missing, empty and malformed vectors are three distinct defects: an
    # empty vector (present, zero members) is never reported as malformed,
    # and each is unknown — never "conflicting".
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {"tdx": {"ear_status": "affirming", **vector_aliases}},
        }
    )
    tdx: Final = result["submodules"]["tdx"]
    assert tdx["status"] == "unknown"
    assert tdx["error"] == expected_error
    assert result["status"] == "unknown"
    assert result["approved"] is False
    assert result["error"] == f"tdx: {expected_error}"
    assert "claims" not in tdx
    assert "trustworthiness_vector" not in tdx

@pytest.mark.parametrize(
    ("alias_a", "alias_b", "expected"),
    [
        ("affirming", "warning", "conflicting"),
        ("contraindicated", "none", "conflicting"),
        ("conflicting", "affirming", "conflicting"),
        ("affirming", "needs-review", "unknown"),
        ("warning", "needs-review", "unknown"),
        ("needs-review", "defer", "unknown"),
    ],
    ids=["two-known", "known-pair", "reported-conflict", "known-vs-unknown-enum", "warning-vs-unknown-enum", "two-unknown-enums"],
)
def test_ar4si_submodule_verdict_labels_follow_distinct_known_semantics(alias_a: str, alias_b: str, expected: str):
    # Submodule verdict labels use the aggregate level's distinct_known
    # semantics: only two distinct known verdicts are "conflicting", while a
    # disagreement involving an unknown-enum verdict is "unknown" —
    # unassessed, never conflated with contested. The raw verdicts survive
    # verbatim under statuses either way.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": alias_a,
                    "ear.status": alias_b,
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )
    tdx: Final = result["submodules"]["tdx"]
    assert tdx["status"] == expected
    assert tdx["statuses"] == [alias_a, alias_b]
    assert result["status"] == expected
    assert result["approved"] is False

def test_merge_agreeing_is_union_minus_conflicts():
    # The merge keeps the UNION of asserted keys minus the disputed ones: a
    # source omitting a key never vetoes it, and disputed keys are excluded
    # and reported (never dict.update last-wins).
    merged, conflicts = ke._merge_agreeing([{"a": 1, "b": 2}, {"b": 2, "c": 3}, {"c": 4}])
    assert merged == {"a": 1, "b": 2}
    assert conflicts == frozenset({"c"})


def test_ar4si_non_affirming_parent_never_approves_affirming_submodules():
    result: Final = ke.ar4si(
        {
            "ear_status": "warning",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )

    assert result == {
        "status": "warning",
        "approved": False,
        "error": "top-level EAR status is not affirming: warning",
        "trustworthiness_vector": {"configuration": 2},
        "claims": {"tcb_up_to_date": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 2},
                "claims": {"tcb_up_to_date": 2},
            }
        },
    }


def test_ar4si_conflicting_parent_verdict_aliases_never_approve():
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "ear.status": "contraindicated",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )

    assert result["status"] == "conflicting"
    assert result["approved"] is False
    assert "conflicting direct top-level EAR statuses" in result["error"]
    # Non-lossy: the parent's conflicting alias verdicts survive verbatim
    # under the top-level statuses list — not only inside the error text.
    assert result["statuses"] == ["affirming", "contraindicated"]
    assert result["submodules"]["tdx"]["status"] == "affirming"

def test_ar4si_parent_verdict_labels_follow_distinct_known_semantics():
    # The parent's verdict aliases carry the same labels as submodules and
    # the aggregate: only two distinct known verdicts are "conflicting"; an
    # unknown-enum disagreement is "unknown" — with the raw verdicts
    # preserved verbatim under the top-level statuses list.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "ear.status": "needs-review",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "disagreeing direct top-level EAR statuses",
        "statuses": ["affirming", "needs-review"],
        "trustworthiness_vector": {"configuration": 2},
        "claims": {"tcb_up_to_date": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 2},
                "claims": {"tcb_up_to_date": 2},
            }
        },
    }

def test_ar4si_parent_malformed_verdict_alias_preserves_the_surviving_verdict():
    # A malformed parent verdict alias cancels the affirming one (fail-closed
    # to "unknown") but the surviving verdict is preserved verbatim under the
    # top-level statuses list, mirroring the submodule records.
    result: Final = ke.ar4si(
        {
            "ear_status": "affirming",
            "ear.status": {"unexpected": True},
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 2},
                }
            },
        }
    )

    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "malformed direct top-level EAR status",
        "statuses": ["affirming"],
        "trustworthiness_vector": {"configuration": 2},
        "claims": {"tcb_up_to_date": 2},
        "submodules": {
            "tdx": {
                "status": "affirming",
                "trustworthiness_vector": {"configuration": 2},
                "claims": {"tcb_up_to_date": 2},
            }
        },
    }

# --- malformed claims -------------------------------------------------------


def _b64u_json(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")


@pytest.mark.parametrize(
    "token",
    [
        "not-a-jws",
        "a.b",
        "a.b.c.d",
        "e30.###.sig",
        "e30." + base64.urlsafe_b64encode(b"not json").decode().rstrip("=") + ".sig",
        "e30." + _b64u_json([1, 2]) + ".sig",
    ],
    ids=["no-dots", "two-parts", "four-parts", "bad-base64", "payload-not-json", "payload-not-object"],
)
def test_decode_ear_claims_rejects_malformed_tokens(token: str):
    with pytest.raises(ke.EarError):
        ke.decode_ear_claims(token)


def test_decode_ear_claims_round_trips_an_object_payload():
    claims: Final = {"ear_status": "affirming", "exp": 1_700_000_001}
    assert ke.decode_ear_claims(_unsigned_ear_token(claims)) == claims


def test_appraisal_passes_through_an_undecodable_token_without_any_appraisal():
    token: Final = "not-a-jws"
    assert ke.appraisal(token) == {"ear_token": token}


def test_ar4si_rejects_non_object_claims():
    result: Final = ke.ar4si([{"ear_status": "affirming"}])
    assert result == {
        "status": "unknown",
        "approved": False,
        "error": "EAR claims must be a JSON object",
    }

# --- RCAR binding (the bytes the boot EAR is minted over) --------------------


class _Resp:
    def __init__(self, payload: object, cookies: dict[str, str] | None = None, status_error: Exception | None = None):
        self._payload = payload
        self.cookies: dict[str, str] = cookies or {}
        self._status_error = status_error

    def raise_for_status(self) -> None:
        if self._status_error is not None:
            raise self._status_error

    def json(self) -> object:
        return self._payload


def _fake_httpx(responses: dict[str, _Resp], calls: list) -> types.ModuleType:
    mod: Final = types.ModuleType("httpx")

    class AsyncClient:
        def __init__(self, timeout: float | None = None) -> None:
            pass

        async def __aenter__(self) -> AsyncClient:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def post(self, url: str, json: object = None, cookies: object = None) -> _Resp:
            calls.append((url, json, cookies))
            return responses[url]

    mod.AsyncClient = AsyncClient
    return mod


_AUTH_URL: Final = f"{ke.KBS_BASE}/kbs/v0/auth"
_ATTEST_URL: Final = f"{ke.KBS_BASE}/kbs/v0/attest"


def test_mint_boot_ear_binds_the_rcar_report_data_and_session(monkeypatch: pytest.MonkeyPatch):
    calls: list = []
    responses: Final = {
        _AUTH_URL: _Resp({"nonce": VECTOR_NONCE}, cookies={"kbs-session": "s1"}),
        _ATTEST_URL: _Resp({"token": "ear.token.value"}),
    }
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx(responses, calls))
    bound: dict[str, object] = {}

    def fake_hardware_evidence(raw: object, report_data: object) -> dict[str, str]:
        bound["raw"] = raw
        bound["hardware_report_data"] = report_data
        return {"quote": "QUOTEB64"}

    monkeypatch.setitem(
        sys.modules,
        "kubetee_attestation",
        types.SimpleNamespace(TEE_TYPE="snp", _hardware_evidence=fake_hardware_evidence),
    )

    async def fake_aa_evidence(report_data: bytes) -> dict[str, str]:
        bound["aa_report_data"] = report_data
        return {"fake": "raw"}

    monkeypatch.setattr(ke, "_aa_evidence", fake_aa_evidence)
    monkeypatch.setattr(ke, "load_initdata_text", lambda: 'algorithm = "sha384"\n')

    boot = asyncio.run(ke.mint_boot_ear(EC_JWK))

    # The quote must bind the exact RCAR construction
    # {"additional-evidence", "nonce", "tee-pubkey"} — SHA-384 over the JCS,
    # zero-padded to 64 — at every leg of the mint.
    expected_rd: Final = ke.rcar_report_data(ke.rcar_runtime_data_json(VECTOR_NONCE, EC_JWK))
    assert boot.report_data == expected_rd
    assert len(boot.report_data) == 64
    assert bound["aa_report_data"] == expected_rd
    assert bound["hardware_report_data"] == expected_rd
    assert bound["raw"] == {"fake": "raw"}
    assert boot.token == "ear.token.value"

    assert len(calls) == 2
    (auth_url, auth_body, _auth_cookies), (attest_url, attest_body, attest_cookies) = calls
    assert auth_url == _AUTH_URL
    assert auth_body == {"version": ke.KBS_PROTOCOL_VERSION, "tee": "snp", "extra-params": ""}
    assert attest_url == _ATTEST_URL
    # one RCAR session: the auth cookies carry over to the attest leg
    assert attest_cookies == {"kbs-session": "s1"}
    assert isinstance(attest_body, dict)
    assert attest_body["runtime-data"] == {"nonce": VECTOR_NONCE, "tee-pubkey": EC_JWK}
    assert attest_body["tee-evidence"] == {"primary_evidence": {"quote": "QUOTEB64"}, "additional_evidence": ""}
    assert attest_body["init-data"] == {"format": "toml", "body": 'algorithm = "sha384"\n'}


def test_mint_boot_ear_rejects_an_attest_response_without_a_token(monkeypatch: pytest.MonkeyPatch):
    responses: Final = {
        _AUTH_URL: _Resp({"nonce": VECTOR_NONCE}),
        _ATTEST_URL: _Resp({}),
    }
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx(responses, []))
    monkeypatch.setitem(
        sys.modules,
        "kubetee_attestation",
        types.SimpleNamespace(TEE_TYPE="snp", _hardware_evidence=lambda raw, rd: {"quote": "Q"}),
    )

    async def fake_aa_evidence(report_data: bytes) -> dict[str, str]:
        return {"fake": "raw"}

    monkeypatch.setattr(ke, "_aa_evidence", fake_aa_evidence)
    monkeypatch.setattr(ke, "load_initdata_text", lambda: None)

    with pytest.raises(ke.EarError, match="no attestation token"):
        asyncio.run(ke.mint_boot_ear(EC_JWK))


def test_mint_boot_ear_propagates_a_hardware_evidence_binding_failure(monkeypatch: pytest.MonkeyPatch):
    # The hardware evidence must bind the RCAR report_data; a rejection at
    # that seam fails the mint outright — never a half-bound appraisal.
    responses: Final = {
        _AUTH_URL: _Resp({"nonce": VECTOR_NONCE}),
        _ATTEST_URL: _Resp({"token": "ear.token.value"}),
    }
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx(responses, []))
    monkeypatch.setitem(
        sys.modules,
        "kubetee_attestation",
        types.SimpleNamespace(
            TEE_TYPE="snp",
            _hardware_evidence=lambda raw, rd: (_ for _ in ()).throw(RuntimeError("REPORTDATA mismatch")),
        ),
    )

    async def fake_aa_evidence(report_data: bytes) -> dict[str, str]:
        return {"fake": "raw"}

    monkeypatch.setattr(ke, "_aa_evidence", fake_aa_evidence)
    monkeypatch.setattr(ke, "load_initdata_text", lambda: None)

    with pytest.raises(RuntimeError, match="REPORTDATA mismatch"):
        asyncio.run(ke.mint_boot_ear(EC_JWK))


def test_bootstrap_ear_stays_additive_when_the_rcar_exchange_fails(tmp_path, monkeypatch: pytest.MonkeyPatch):
    cache: Final = tmp_path / "boot-ear.jwt"
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(cache))
    responses: Final = {_AUTH_URL: _Resp({}, status_error=RuntimeError("KBS 502"))}
    monkeypatch.setitem(sys.modules, "httpx", _fake_httpx(responses, []))
    monkeypatch.setitem(
        sys.modules,
        "kubetee_attestation",
        types.SimpleNamespace(TEE_TYPE="snp", _hardware_evidence=lambda raw, rd: {}),
    )
    monkeypatch.setattr(ke, "load_initdata_text", lambda: None)

    # The appraisal is additive: an RCAR failure degrades it to absent and
    # never takes the gateway down or leaves a partial cache behind.
    assert asyncio.run(ke.bootstrap_ear(EC_JWK)) is None
    assert not cache.exists()
    assert ke.load_cached_ear() is None

# --- additive invariants: never mints, never replaces v2 possession ---------


def test_the_cached_ear_path_never_mints(tmp_path, monkeypatch: pytest.MonkeyPatch):
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the appraisal path must never mint or bootstrap")

    monkeypatch.setattr(ke, "mint_boot_ear", boom)
    monkeypatch.setattr(ke, "bootstrap_ear", boom)
    cache: Final = tmp_path / "boot-ear.jwt"
    monkeypatch.setattr(ke, "EAR_CACHE_PATH", str(cache))

    assert ke.load_cached_ear() is None

    expired: Final = _unsigned_ear_token(
        {
            "iat": 1_000_000_000,
            "exp": 1_000_000_100,
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                }
            },
        }
    )
    cache.write_text(expired)
    assert ke.load_cached_ear() == expired
    assert ke.appraisal(expired) is None


def _ensure_packages() -> None:
    """Register minimal ``litellm`` + ``fastapi`` stubs only when absent.

    Mirrors ``test_kubetee_proof`` so ``kubetee_attestation`` loads under the
    standalone runner as well as under CI.
    """
    try:  # pragma: no cover - trivial import probe
        import litellm.integrations.custom_logger  # noqa: F401
    except Exception:
        litellm_mod = types.ModuleType("litellm")
        integrations = types.ModuleType("litellm.integrations")
        custom_logger = types.ModuleType("litellm.integrations.custom_logger")

        class CustomLogger:  # noqa: D401 - stub base class
            pass

        custom_logger.CustomLogger = CustomLogger
        logging_mod = types.ModuleType("litellm._logging")

        class _L:
            def error(self, *a: object, **k: object) -> None:
                pass

            def info(self, *a: object, **k: object) -> None:
                pass

        logging_mod.verbose_proxy_logger = _L()
        sys.modules["litellm"] = litellm_mod
        sys.modules["litellm.integrations"] = integrations
        sys.modules["litellm.integrations.custom_logger"] = custom_logger
        sys.modules["litellm._logging"] = logging_mod

    try:  # pragma: no cover - trivial import probe
        import fastapi  # noqa: F401
    except Exception:
        fastapi_mod = types.ModuleType("fastapi")

        class HTTPException(Exception):
            def __init__(self, status_code: int, detail=None, headers=None):
                super().__init__(status_code, detail)
                self.status_code = status_code
                self.detail = detail
                self.headers = headers or {}

        fastapi_mod.HTTPException = HTTPException
        sys.modules["fastapi"] = fastapi_mod


def test_appraisal_is_additive_and_never_replaces_v2_possession_or_clears_the_breaker(
    monkeypatch: pytest.MonkeyPatch,
):
    _ensure_packages()
    sys.path.insert(0, str(_OVERLAY_DIR))
    ka: Final = _load("kubetee_attestation")

    monkeypatch.setattr(ka, "TEE_TYPE", "tdx")
    monkeypatch.setattr(ka, "_pod_name", lambda: None)

    async def fake_aa_get_evidence(runtime_data: str) -> dict[str, str]:
        return {"fake": "raw"}

    monkeypatch.setattr(ka, "_aa_get_evidence", fake_aa_get_evidence)
    monkeypatch.setattr(ka, "_hardware_evidence", lambda raw, rd: {"quote": "QUOTEB64"})
    monkeypatch.setattr(
        ka,
        "_read_tls_cert_pem",
        lambda: ka.kubetee_ephemeral.boot_key(ka._TLS_DOMAIN).cert_pem,
    )
    monkeypatch.setattr(ke, "load_initdata_text", lambda: None)

    # a tripped backend breaker the appraisal must never clear
    breaker: Final = ka._breaker_for("https://backend.test")
    breaker.state = ka.BREAKER_OPEN
    breaker.trips = 1
    breaker.last_reason = "measurement drift"

    current: Final = _unsigned_ear_token(
        {
            "iat": 1_699_999_990,
            "exp": 9_999_999_999,
            "ear_status": "affirming",
            "submods": {
                "tdx": {
                    "ear_status": "affirming",
                    "ear_trustworthiness_vector": {"configuration": 96},
                }
            },
        }
    )
    monkeypatch.setattr(ke, "load_cached_ear", lambda: current)

    payload: Final = asyncio.run(ka.get_attestation_payload("ab" * 32))

    assert payload["appraisal"]["ear_token"] == current
    assert payload["appraisal"]["ar4si"]["approved"] is True
    # the appraisal rides ALONGSIDE the v2 possession proof, never replaces it
    assert payload["key_possession"]["input"] == "quote_report_data"
    assert payload["key_possession"]["alg"] == "ecdsa-secp256r1-sha256"
    assert payload["key_possession"]["signature_b64"]
    assert payload["spec_version"] == "kubetee.attestation.v2"
    # an affirming appraisal never clears a tripped breaker
    assert breaker.state == ka.BREAKER_OPEN
    assert breaker.trips == 1
    assert breaker.last_reason == "measurement drift"

    # an expired historical boot EAR: appraisal absent, possession intact
    monkeypatch.setattr(
        ke,
        "load_cached_ear",
        lambda: _unsigned_ear_token(
            {
                "iat": 1_000_000_000,
                "exp": 1_000_000_100,
                "ear_status": "affirming",
                "submods": {
                    "tdx": {
                        "ear_status": "affirming",
                        "ear_trustworthiness_vector": {"configuration": 96},
                    }
                },
            }
        ),
    )
    payload = asyncio.run(ka.get_attestation_payload("ab" * 32))

    assert "appraisal" not in payload
    assert payload["key_possession"]["input"] == "quote_report_data"
    assert breaker.state == ka.BREAKER_OPEN
