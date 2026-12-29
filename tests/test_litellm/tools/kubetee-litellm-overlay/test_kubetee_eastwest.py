# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""East-west material: placed by the measured startup, or fetched through the CDH."""

from __future__ import annotations

import asyncio
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "kubetee-litellm-overlay"))

import kubetee_eastwest as eastwest  # noqa: E402

CA = b"-----BEGIN CERTIFICATE-----\nca\n-----END CERTIFICATE-----\n"
CRT = b"-----BEGIN CERTIFICATE-----\nleaf\n-----END CERTIFICATE-----\n"
KEY = b"-----BEGIN PRIVATE KEY-----\nkey\n-----END PRIVATE KEY-----\n"


@pytest.fixture
def placed(tmp_path, monkeypatch):
    directory = tmp_path / "kubetee-eastwest"
    directory.mkdir(mode=0o700)
    for name, data, mode in (("ca.pem", CA, 0o444), ("tls.crt", CRT, 0o444), ("tls.key", KEY, 0o400)):
        (directory / name).write_bytes(data)
        (directory / name).chmod(mode)
    monkeypatch.setattr(eastwest, "EASTWEST_DIR", str(directory))
    monkeypatch.setenv("KUBETEE_EASTWEST_SOURCE", "files")
    booted = []

    async def bootstrap_ear(tee_pubkey):
        booted.append(tee_pubkey)

    import kubetee_ear

    monkeypatch.setattr(kubetee_ear, "tee_pubkey_from_key_pem", lambda pem: {"kty": "test", "pem": pem})
    monkeypatch.setattr(kubetee_ear, "bootstrap_ear", bootstrap_ear)

    async def no_fetch(*_):
        raise AssertionError("files mode must not call the CDH")

    monkeypatch.setattr(eastwest, "_fetch", no_fetch)
    return directory, booted


def test_files_mode_uses_the_placed_material_without_the_cdh(placed):
    directory, booted = placed
    paths = asyncio.run(eastwest.fetch_eastwest())
    assert paths == {
        "ca.pem": str(directory / "ca.pem"),
        "tls.crt": str(directory / "tls.crt"),
        "tls.key": str(directory / "tls.key"),
        "client.pem": str(directory / "client.pem"),
    }
    assert (directory / "client.pem").read_bytes() == CRT + KEY
    assert stat.S_IMODE((directory / "client.pem").stat().st_mode) == 0o600
    assert stat.S_IMODE((directory / "tls.key").stat().st_mode) == 0o400
    assert booted == [{"kty": "test", "pem": KEY}]


@pytest.mark.parametrize("name", ["ca.pem", "tls.crt", "tls.key"])
def test_files_mode_fails_closed_on_missing_material(placed, name):
    directory, booted = placed
    (directory / name).unlink()
    with pytest.raises(eastwest.EastWestError, match=name):
        asyncio.run(eastwest.fetch_eastwest())
    assert booted == [] and not (directory / "client.pem").exists()


@pytest.mark.parametrize("name", ["ca.pem", "tls.crt", "tls.key"])
def test_files_mode_fails_closed_on_empty_material(placed, name):
    directory, _ = placed
    (directory / name).chmod(0o600)
    (directory / name).write_bytes(b"")
    with pytest.raises(eastwest.EastWestError, match=name):
        asyncio.run(eastwest.fetch_eastwest())


def test_files_mode_refuses_a_symlink(placed, tmp_path):
    directory, _ = placed
    elsewhere = tmp_path / "elsewhere.key"
    elsewhere.write_bytes(KEY)
    (directory / "tls.key").unlink()
    (directory / "tls.key").symlink_to(elsewhere)
    with pytest.raises(eastwest.EastWestError, match="tls.key"):
        asyncio.run(eastwest.fetch_eastwest())


def test_an_unknown_source_fails_closed(placed, monkeypatch):
    monkeypatch.setenv("KUBETEE_EASTWEST_SOURCE", "kbs")
    with pytest.raises(eastwest.EastWestError, match="KUBETEE_EASTWEST_SOURCE"):
        asyncio.run(eastwest.fetch_eastwest())
