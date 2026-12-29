# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
import asyncio
import builtins
import datetime
import io
import os
import socket
import socketserver
import ssl
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import bittensor as bt
import httpx
import pytest
from bittensor.sp_core import CRYPTO_SR25519, Keypair
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fakeredis import FakeServer, TcpFakeServer
from fastapi import FastAPI, Request
from starlette.datastructures import Headers

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "kubetee-litellm-overlay"))

import kubetee_gamma_gateway as gateway
import kubetee_gamma_hotkey_bindings as hotkey_bindings
from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

ALICE = Keypair.create_from_uri("//Alice", CRYPTO_SR25519)
BOB = Keypair.create_from_uri("//Bob", CRYPTO_SR25519)
RECEIVER = gateway.DEFAULT_RECEIVER_HOTKEY
BRIDGE_SECRET = b"b" * 40
NAMESPACE = "kubetee-gamma-test"

# Shared with the private reconciler's copy of the derivation: both must produce this exact key.
VECTOR_SECRET = b"kubetee-gamma-bridge-test-vector-0000000000000000"
VECTOR_NAMESPACE = "kubetee-gamma-vector"
VECTOR_HOTKEY = "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE"
VECTOR_KEY = "sk-kubetee-gamma-v1-fc99ead6d6eb930d9713b6479646ccb46d53dfdb716d337af8fd023e4a001e48"


def _certificate(subject: str, key, issuer: str, issuer_key, *, ca: bool) -> x509.Certificate:
    now = datetime.datetime.now(datetime.timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)]))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .sign(issuer_key, hashes.SHA256())
    )


def _pem_key(key) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


@pytest.fixture(scope="module")
def tls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directory = tmp_path_factory.mktemp("tls")
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = _certificate("east-west-ca", ca_key, "east-west-ca", ca_key, ca=True)
    client_key = ec.generate_private_key(ec.SECP256R1())
    client = _certificate("gateway", client_key, "east-west-ca", ca_key, ca=False)
    other_key = ec.generate_private_key(ec.SECP256R1())
    files = {
        "ca": (directory / "ca.pem", ca.public_bytes(serialization.Encoding.PEM)),
        "cert": (directory / "gateway.pem", client.public_bytes(serialization.Encoding.PEM)),
        "key": (directory / "gateway-key.pem", _pem_key(client_key)),
        "other_key": (directory / "other-key.pem", _pem_key(other_key)),
    }
    for path, data in files.values():
        path.write_bytes(data)
    return {name: path for name, (path, _data) in files.items()}


@pytest.fixture
def env(tmp_path: Path, tls: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    secret = tmp_path / "bridge"
    secret.write_bytes(BRIDGE_SECRET + b"\n")
    values = {
        "KUBETEE_GAMMA_SERVICE_NAMESPACE": NAMESPACE,
        "KUBETEE_GAMMA_BRIDGE_SECRET_FILE": str(secret),
        "KUBETEE_GAMMA_REDIS_URL": "redis://127.0.0.1:1/0",
        "KUBETEE_GAMMA_RECONCILER_URL": "https://127.0.0.1:1",
        "KUBETEE_GAMMA_PUBLIC_BASE_URL": "https://staging-llm.kubetee.ai",
        "KUBETEE_GAMMA_MTLS_CERT_FILE": str(tls["cert"]),
        "KUBETEE_GAMMA_MTLS_KEY_FILE": str(tls["key"]),
        "KUBETEE_GAMMA_MTLS_CA_FILE": str(tls["ca"]),
    }
    for name in tuple(os.environ):
        if name.startswith("KUBETEE_GAMMA_"):
            monkeypatch.delenv(name)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


_STORE = object()


class FakeRedis:
    """The one call RedisNonceStore makes: SET key 1 NX PX."""

    def __init__(self, reply=_STORE, fail: bool = False) -> None:
        self.keys: dict[str, int] = {}
        self.reply = reply
        self.fail = fail

    def set(self, name, value, *, nx, px):
        assert value == "1" and nx is True
        if self.fail:
            raise ConnectionError("redis is down")
        if self.reply is not _STORE:
            return self.reply
        if name in self.keys:
            return None
        self.keys[name] = px
        return True


def bindings_with(redis: FakeRedis):
    return gateway.bindings(gateway.GatewaySettings.from_env(), redis_factory=lambda target: redis)


def signed(
    keypair=ALICE,
    *,
    method="POST",
    target="/v1/chat/completions?stream=false",
    body=b'{"model":"glm-5"}',
    receiver=RECEIVER,
    nonce=None,
):
    headers = bt.http_auth.sign(
        keypair, method=method, path=target, body=body, receiver_ss58=receiver, nonce_ns=nonce or time.time_ns()
    )
    raw = [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers.items()]
    return method, target, Headers(raw=raw), body


def is_auth_error(error: BaseException) -> bool:
    return any(cls.__name__.endswith("AuthError") for cls in type(error).__mro__)


# build() and the overlay contract ------------------------------------------------------------------


def test_build_returns_bindings_the_overlay_accepts(env) -> None:
    validated = hotkey_bindings._validated_bindings(gateway.build())
    assert set(validated) == hotkey_bindings.BINDINGS
    assert validated["receiver_hotkey"] == RECEIVER
    assert validated["netuid"] == 90
    assert validated["reconciler_url"] == "https://127.0.0.1:1"
    assert validated["public_base_url"] == "https://staging-llm.kubetee.ai"
    assert asyncio.iscoroutinefunction(validated["verify_identity"])


def test_the_factory_variable_installs_the_middleware(env, monkeypatch) -> None:
    monkeypatch.setenv(hotkey_bindings.FACTORY_ENV, "kubetee_gamma_gateway:build")
    app = FastAPI()
    assert hotkey_bindings.install(app) is True
    hotkey_bindings.assert_installed(app)


def test_build_fails_fast_on_bad_settings(env, monkeypatch) -> None:
    monkeypatch.delenv("KUBETEE_GAMMA_RECONCILER_URL")
    with pytest.raises(gateway.ConfigError, match="^KUBETEE_GAMMA_RECONCILER_URL is required$"):
        gateway.build()


class Trapped(AssertionError):
    pass


def _trap(*_args, **_kwargs):
    raise Trapped("build() must not touch files or the network")


@pytest.mark.parametrize("sentinels", [False, True])
def test_build_and_redis_client_read_no_file_and_open_no_connection(env, monkeypatch, sentinels) -> None:
    if sentinels:
        monkeypatch.delenv("KUBETEE_GAMMA_REDIS_URL")
        monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINELS", "127.0.0.1:1,127.0.0.1:2")
        monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINEL_MASTER", "mymaster")
    settings = gateway.GatewaySettings.from_env()
    with monkeypatch.context() as patch:
        for target, name in (
            (builtins, "open"),
            (io, "open"),
            (os, "open"),
            (Path, "read_bytes"),
            (Path, "read_text"),
            (socket.socket, "connect"),
            (socket, "create_connection"),
            (socket, "getaddrinfo"),
            (ssl.SSLContext, "load_cert_chain"),
            (ssl.SSLContext, "load_verify_locations"),
        ):
            patch.setattr(target, name, _trap)
        built = gateway.build()
        gateway.build()
        gateway.redis_client(settings.redis)
    assert set(built) == hotkey_bindings.BINDINGS


# key_for_hotkey ------------------------------------------------------------------------------------


def test_the_shared_bridge_vector_is_derived_through_the_factory(env, tmp_path, monkeypatch) -> None:
    secret = tmp_path / "vector"
    secret.write_bytes(VECTOR_SECRET)
    monkeypatch.setenv("KUBETEE_GAMMA_BRIDGE_SECRET_FILE", str(secret))
    monkeypatch.setenv("KUBETEE_GAMMA_SERVICE_NAMESPACE", VECTOR_NAMESPACE)
    assert gateway.build()["key_for_hotkey"](VECTOR_HOTKEY) == VECTOR_KEY


def test_key_for_hotkey_reads_the_secret_once_on_first_use(env, monkeypatch) -> None:
    reads = []
    original = Path.read_bytes

    def counting(self):
        reads.append(self)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    key_for_hotkey = gateway.build()["key_for_hotkey"]
    assert reads == []
    expected = gateway.BtauthKeyDeriver(bridge_secret=BRIDGE_SECRET, service_namespace=NAMESPACE).key_for(
        ALICE.ss58_address
    )
    assert key_for_hotkey(ALICE.ss58_address) == expected
    assert key_for_hotkey(ALICE.ss58_address) == expected
    assert key_for_hotkey(BOB.ss58_address) != expected
    assert len(reads) == 1


def test_hotkey_secret_and_namespace_each_change_the_key() -> None:
    def key(secret=BRIDGE_SECRET, namespace=NAMESPACE, hotkey=ALICE.ss58_address):
        return gateway.BtauthKeyDeriver(bridge_secret=secret, service_namespace=namespace).key_for(hotkey)

    assert len({key(), key(secret=b"c" * 40), key(namespace="other"), key(hotkey=BOB.ss58_address)}) == 4


@pytest.mark.parametrize("secret", [b"x" * 31, "x" * 40, bytearray(b"x" * 40)])
def test_short_or_non_bytes_secret_is_refused(secret) -> None:
    with pytest.raises(ValueError, match="at least 32 bytes"):
        gateway.BtauthKeyDeriver(bridge_secret=secret, service_namespace=NAMESPACE)


@pytest.mark.parametrize("namespace", ["", " ns", "ns\x00", "a b", "n" * 129])
def test_bad_namespace_is_refused(namespace) -> None:
    with pytest.raises(ValueError, match="service namespace"):
        gateway.BtauthKeyDeriver(bridge_secret=BRIDGE_SECRET, service_namespace=namespace)


@pytest.mark.parametrize("hotkey", ["", "not-a-hotkey", ALICE.ss58_address + "x"])
def test_invalid_hotkey_is_refused(hotkey) -> None:
    deriver = gateway.BtauthKeyDeriver(bridge_secret=BRIDGE_SECRET, service_namespace=NAMESPACE)
    with pytest.raises(ValueError, match="SS58"):
        deriver.key_for(hotkey)


def test_repr_shows_no_secret() -> None:
    deriver = gateway.BtauthKeyDeriver(bridge_secret=BRIDGE_SECRET, service_namespace=NAMESPACE)
    assert "bbbb" not in repr(deriver)
    assert NAMESPACE in repr(deriver)


def test_a_missing_bridge_secret_fails_on_use_not_at_build(env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("KUBETEE_GAMMA_BRIDGE_SECRET_FILE", str(tmp_path / "absent"))
    key_for_hotkey = gateway.build()["key_for_hotkey"]
    with pytest.raises(gateway.ConfigError, match="BRIDGE_SECRET_FILE"):
        key_for_hotkey(ALICE.ss58_address)


def test_a_short_bridge_secret_file_is_refused_on_use(env, tmp_path, monkeypatch) -> None:
    short = tmp_path / "short"
    short.write_bytes(b"x" * 8)
    monkeypatch.setenv("KUBETEE_GAMMA_BRIDGE_SECRET_FILE", str(short))
    with pytest.raises(ValueError, match="at least 32 bytes"):
        gateway.build()["key_for_hotkey"](ALICE.ss58_address)


# verify_identity -----------------------------------------------------------------------------------


async def test_verify_identity_returns_the_sender_and_consumes_the_nonce(env) -> None:
    redis = FakeRedis()
    verify = bindings_with(redis)["verify_identity"]
    request = signed()
    assert await verify(*request) == ALICE.ss58_address
    ((key, expiry),) = redis.keys.items()
    assert key.startswith(f"kubetee-gamma:nonce:{ALICE.ss58_address}:")
    assert expiry == 60_000
    with pytest.raises(Exception) as replay:
        await verify(*request)
    assert is_auth_error(replay.value)


async def test_verify_identity_accepts_a_plain_header_mapping(env) -> None:
    verify = bindings_with(FakeRedis())["verify_identity"]
    method, target, headers, body = signed(method="GET", body=b"")
    assert await verify(method, target, dict(headers.items()), body) == ALICE.ss58_address


async def test_a_percent_encoded_target_is_verified_exactly(env) -> None:
    verify = bindings_with(FakeRedis())["verify_identity"]
    target = "/v1/models/a%2Fb?x=%20y&x=2"
    method, _target, headers, body = signed(method="GET", target=target, body=b"")
    with pytest.raises(Exception) as caught:
        await verify(method, "/v1/models/a/b?x=%20y&x=2", headers, body)
    assert is_auth_error(caught.value)
    assert await verify(method, target, headers, body) == ALICE.ss58_address


@pytest.mark.parametrize(
    "tamper",
    [
        lambda m, t, h, b: (m, t, h, b + b" "),
        lambda m, t, h, b: (m, t + "&x=1", h, b),
        lambda m, t, h, b: ("PUT", t, h, b),
        lambda m, t, h, b: (m, "/v1/é", h, b),
    ],
)
async def test_tampered_requests_are_auth_errors(env, tamper) -> None:
    redis = FakeRedis()
    verify = bindings_with(redis)["verify_identity"]
    with pytest.raises(Exception) as caught:
        await verify(*tamper(*signed()))
    assert is_auth_error(caught.value)
    assert redis.keys == {}


@pytest.mark.parametrize(
    "case",
    ["other_receiver", "stale", "future", "repeated_hotkey", "bad_sender", "declared_ed25519"],
)
async def test_untrusted_requests_are_auth_errors(env, case) -> None:
    redis = FakeRedis()
    verify = bindings_with(redis)["verify_identity"]
    nonce = {"stale": time.time_ns() - 60 * 10**9, "future": time.time_ns() + 60 * 10**9}.get(case)
    method, target, headers, body = signed(
        receiver=BOB.ss58_address if case == "other_receiver" else RECEIVER, nonce=nonce
    )
    extra = {
        "repeated_hotkey": [(b"x-bittensor-hotkey", BOB.ss58_address.encode())],
        "declared_ed25519": [(b"x-bittensor-crypto", b"ed25519")],
    }.get(case, [])
    raw = [
        (n, ALICE.ss58_address.encode() + b"x") if case == "bad_sender" and n == b"x-bittensor-hotkey" else (n, v)
        for n, v in headers.raw
    ]
    with pytest.raises(Exception) as caught:
        await verify(method, target, Headers(raw=raw + extra), body)
    assert is_auth_error(caught.value)
    assert redis.keys == {}


async def test_an_unavailable_nonce_store_is_not_an_auth_error(env) -> None:
    verify = bindings_with(FakeRedis(fail=True))["verify_identity"]
    with pytest.raises(gateway.NonceStoreUnavailable) as caught:
        await verify(*signed())
    assert not is_auth_error(caught.value)


async def test_the_nonce_store_is_shared_between_builds(env) -> None:
    redis = FakeRedis()
    request = signed()
    await bindings_with(redis)["verify_identity"](*request)
    with pytest.raises(Exception) as caught:
        await bindings_with(redis)["verify_identity"](*request)
    assert is_auth_error(caught.value)


# RedisNonceStore -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("retention", "expiry"), [(12, 12_000), (12.0001, 12_001), (60.5, 60_500)])
def test_the_expiry_is_rounded_up_and_never_below_the_retention(retention, expiry) -> None:
    redis = FakeRedis()
    assert gateway.RedisNonceStore(redis, "ns", retention).check_and_store(ALICE.ss58_address, 7) is True
    assert redis.keys == {f"ns:nonce:{ALICE.ss58_address}:7": expiry}


def test_namespaces_and_hotkeys_do_not_share_replay_state() -> None:
    redis = FakeRedis()
    first = gateway.RedisNonceStore(redis, "one", 60)
    assert first.check_and_store(ALICE.ss58_address, 1) is True
    assert first.check_and_store(BOB.ss58_address, 1) is True
    assert gateway.RedisNonceStore(redis, "two", 60).check_and_store(ALICE.ss58_address, 1) is True
    assert first.check_and_store(ALICE.ss58_address, 1) is False


@pytest.mark.parametrize(("reply", "seen"), [(None, True), (False, True), (0, None), ("OK", None), (1, None)])
def test_redis_replies_map_to_replay_or_unavailable(reply, seen) -> None:
    store = gateway.RedisNonceStore(FakeRedis(reply=reply), "ns", 60)
    if seen is None:
        with pytest.raises(gateway.NonceStoreUnavailable):
            store.check_and_store(ALICE.ss58_address, 1)
    else:
        assert store.check_and_store(ALICE.ss58_address, 1) is False


@pytest.mark.parametrize(("hotkey", "nonce"), [("a:b", 1), ("", 1), ("é", 1), ("a", -1), ("a", True), ("a", "1")])
def test_a_malformed_pair_never_reaches_redis(hotkey, nonce) -> None:
    redis = FakeRedis()
    with pytest.raises(ValueError):
        gateway.RedisNonceStore(redis, "ns", 60).check_and_store(hotkey, nonce)
    assert redis.keys == {}


@pytest.mark.parametrize(
    ("client", "namespace", "retention"),
    [
        (object(), "ns", 60),
        (FakeRedis(), "", 60),
        (FakeRedis(), "a:b", 60),
        (FakeRedis(), "a b", 60),
        (FakeRedis(), "ns", 0),
        (FakeRedis(), "ns", float("inf")),
        (FakeRedis(), "ns", True),
    ],
)
def test_redis_store_refuses_invalid_construction(client, namespace, retention) -> None:
    with pytest.raises(ValueError):
        gateway.RedisNonceStore(client, namespace, retention)


# settings ------------------------------------------------------------------------------------------


def test_gateway_settings_defaults(env) -> None:
    settings = gateway.GatewaySettings.from_env()
    assert settings.receiver_hotkey == RECEIVER
    assert settings.netuid == 90
    assert settings.nonce_namespace == "kubetee-gamma"
    assert settings.nonce_retention_seconds == 60.0
    assert settings.reconciler_timeout_seconds == 10.0
    assert settings.redis == gateway.RedisDirect(url="redis://127.0.0.1:1/0", password=None)
    assert settings.bridge_secret.path == Path(env["KUBETEE_GAMMA_BRIDGE_SECRET_FILE"])


def test_gateway_overrides_are_parsed(env, monkeypatch) -> None:
    monkeypatch.setenv("KUBETEE_GAMMA_RECEIVER_HOTKEY", BOB.ss58_address)
    monkeypatch.setenv("KUBETEE_GAMMA_NETUID", "7")
    monkeypatch.setenv("KUBETEE_GAMMA_NONCE_NAMESPACE", "staging-gamma")
    monkeypatch.setenv("KUBETEE_GAMMA_NONCE_RETENTION_SECONDS", "12")
    monkeypatch.setenv("KUBETEE_GAMMA_RECONCILER_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", "/run/redis/password")
    settings = gateway.GatewaySettings.from_env()
    assert (settings.receiver_hotkey, settings.netuid, settings.nonce_namespace) == (
        BOB.ss58_address,
        7,
        "staging-gamma",
    )
    assert (settings.nonce_retention_seconds, settings.reconciler_timeout_seconds) == (12.0, 2.5)
    assert settings.redis.password == gateway.SecretFile(
        "KUBETEE_GAMMA_REDIS_PASSWORD_FILE", Path("/run/redis/password")
    )


def test_sentinel_settings_are_parsed(env, monkeypatch) -> None:
    monkeypatch.delenv("KUBETEE_GAMMA_REDIS_URL")
    monkeypatch.setenv(
        "KUBETEE_GAMMA_REDIS_SENTINELS",
        " redis-litellm-sentinel.staging-litellm.svc.cluster.local:26379 , 10.0.0.2:26380",
    )
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINEL_MASTER", "mymaster")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", "/run/redis/password")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINEL_PASSWORD_FILE", "/run/redis/sentinel-password")
    assert gateway.GatewaySettings.from_env().redis == gateway.RedisSentinels(
        nodes=(("redis-litellm-sentinel.staging-litellm.svc.cluster.local", 26379), ("10.0.0.2", 26380)),
        master="mymaster",
        password=gateway.SecretFile("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", Path("/run/redis/password")),
        sentinel_password=gateway.SecretFile(
            "KUBETEE_GAMMA_REDIS_SENTINEL_PASSWORD_FILE", Path("/run/redis/sentinel-password")
        ),
    )


@pytest.mark.parametrize(
    "name",
    [
        "SERVICE_NAMESPACE",
        "BRIDGE_SECRET_FILE",
        "REDIS_URL",
        "RECONCILER_URL",
        "PUBLIC_BASE_URL",
        "MTLS_CERT_FILE",
        "MTLS_KEY_FILE",
        "MTLS_CA_FILE",
    ],
)
def test_gateway_required_variables_are_named(env, monkeypatch, name) -> None:
    monkeypatch.delenv(f"KUBETEE_GAMMA_{name}")
    with pytest.raises(gateway.ConfigError, match=f"^KUBETEE_GAMMA_{name} is required$"):
        gateway.GatewaySettings.from_env()


@pytest.mark.parametrize(
    ("updates", "variable"),
    [
        ({"REDIS_SENTINELS": "127.0.0.1:26379"}, "REDIS_URL"),
        ({"REDIS_URL": None, "REDIS_SENTINELS": "127.0.0.1:26379"}, "REDIS_SENTINEL_MASTER"),
        ({"REDIS_SENTINEL_MASTER": "mymaster"}, "REDIS_SENTINEL_MASTER"),
        ({"REDIS_SENTINEL_PASSWORD_FILE": "/run/p"}, "REDIS_SENTINEL_PASSWORD_FILE"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "m", "REDIS_SENTINELS": "host"}, "REDIS_SENTINELS"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "m", "REDIS_SENTINELS": "h:1,h:1"}, "REDIS_SENTINELS"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "m", "REDIS_SENTINELS": "h:1,"}, "REDIS_SENTINELS"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "m", "REDIS_SENTINELS": "u:pw@h:1"}, "REDIS_SENTINELS"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "m", "REDIS_SENTINELS": "h:99999"}, "REDIS_SENTINELS"),
        ({"REDIS_URL": None, "REDIS_SENTINEL_MASTER": "a b", "REDIS_SENTINELS": "h:1"}, "REDIS_SENTINEL_MASTER"),
        ({"REDIS_URL": "redis://:hunter2@redis:6379"}, "REDIS_URL"),
        ({"REDIS_URL": "http://redis:6379"}, "REDIS_URL"),
        ({"RECONCILER_URL": "http://reconciler.gamma.svc:8443"}, "RECONCILER_URL"),
        ({"PUBLIC_BASE_URL": "https://llm.kubetee.ai/v1"}, "PUBLIC_BASE_URL"),
        ({"RECEIVER_HOTKEY": "hunter2"}, "RECEIVER_HOTKEY"),
        ({"NETUID": "0"}, "NETUID"),
        ({"NONCE_RETENTION_SECONDS": "11.9"}, "NONCE_RETENTION_SECONDS"),
        ({"NONCE_RETENTION_SECONDS": "nan"}, "NONCE_RETENTION_SECONDS"),
        ({"NONCE_NAMESPACE": "a:b"}, "NONCE_NAMESPACE"),
        ({"SERVICE_NAMESPACE": "a b"}, "SERVICE_NAMESPACE"),
        ({"BRIDGE_SECRET_FILE": "relative/path"}, "BRIDGE_SECRET_FILE"),
    ],
)
def test_invalid_values_name_the_variable_only(env, monkeypatch, updates, variable) -> None:
    for suffix, value in updates.items():
        if value is None:
            monkeypatch.delenv(f"KUBETEE_GAMMA_{suffix}")
        else:
            monkeypatch.setenv(f"KUBETEE_GAMMA_{suffix}", value)
    with pytest.raises(gateway.ConfigError) as caught:
        gateway.GatewaySettings.from_env()
    assert f"KUBETEE_GAMMA_{variable}" in str(caught.value)
    assert "hunter2" not in str(caught.value)


def test_a_blank_required_variable_is_missing(env, monkeypatch) -> None:
    monkeypatch.setenv("KUBETEE_GAMMA_RECONCILER_URL", "  ")
    with pytest.raises(gateway.ConfigError, match="^KUBETEE_GAMMA_RECONCILER_URL is required$"):
        gateway.GatewaySettings.from_env()


def test_plain_http_is_allowed_only_to_loopback(env, monkeypatch) -> None:
    monkeypatch.setenv("KUBETEE_GAMMA_RECONCILER_URL", "http://127.0.0.1:8443/")
    assert gateway.GatewaySettings.from_env().reconciler_url == "http://127.0.0.1:8443"


@pytest.mark.parametrize(("data", "expected"), [(b"token\n", "token"), (b"token\r\n", "token"), (b"token", "token")])
def test_secret_file_strips_one_trailing_line_break(tmp_path, data, expected) -> None:
    path = tmp_path / "secret"
    path.write_bytes(data)
    assert gateway.SecretFile("KUBETEE_GAMMA_X_FILE", path).read_text() == expected


@pytest.mark.parametrize("data", [b"", b"\n", b"two words", b"caf\xc3\xa9"])
def test_bad_secret_text_is_refused_without_echo(tmp_path, data) -> None:
    path = tmp_path / "secret"
    path.write_bytes(data)
    with pytest.raises(gateway.ConfigError, match="KUBETEE_GAMMA_X_FILE") as caught:
        gateway.SecretFile("KUBETEE_GAMMA_X_FILE", path).read_text()
    assert "words" not in str(caught.value)


# Redis clients -------------------------------------------------------------------------------------


def test_the_direct_redis_client_is_lazy_and_carries_the_password(tmp_path) -> None:
    password = tmp_path / "redis-password"
    password.write_text("redis-pass-123\n")
    client = gateway.redis_client(
        gateway.RedisDirect(url="redis://10.0.0.9:6380/2", password=gateway.SecretFile("V", password))
    )
    kwargs = client.connection_pool.connection_kwargs
    assert (kwargs["host"], kwargs["port"], kwargs["db"], kwargs["password"]) == ("10.0.0.9", 6380, 2, "redis-pass-123")
    assert kwargs["socket_timeout"] > 0 and kwargs["socket_connect_timeout"] > 0


class FakeSentinel(socketserver.BaseRequestHandler):
    """A Sentinel that requires its own password and names one master."""

    def handle(self) -> None:
        reader = self.request.makefile("rb")
        authenticated = False
        while command := self._command(reader):
            name = command[0].upper()
            if name == b"AUTH":
                authenticated = command[-1] == self.server.password
                self.server.auth_attempts.append(command[-1])
                self.request.sendall(b"+OK\r\n" if authenticated else b"-WRONGPASS invalid password\r\n")
            elif name in (b"CLIENT", b"PING"):
                self.request.sendall(b"+OK\r\n")
            elif not authenticated:
                self.request.sendall(b"-NOAUTH Authentication required.\r\n")
            elif command[:2] == [b"SENTINEL", b"MASTERS"]:
                fields = [
                    b"name",
                    self.server.master_name,
                    b"ip",
                    b"127.0.0.1",
                    b"port",
                    str(self.server.master_port).encode(),
                    b"flags",
                    b"master",
                    b"num-other-sentinels",
                    b"0",
                ]
                self.request.sendall(
                    b"*1\r\n*%d\r\n" % len(fields) + b"".join(b"$%d\r\n%s\r\n" % (len(f), f) for f in fields)
                )
            else:
                self.request.sendall(b"-ERR unknown command\r\n")

    @staticmethod
    def _command(reader) -> list[bytes]:
        header = reader.readline()
        if not header.startswith(b"*"):
            return []
        parts = []
        for _ in range(int(header[1:])):
            length = int(reader.readline()[1:])
            parts.append(reader.read(length + 2)[:-2])
        return parts


def _serve(server: socketserver.BaseServer) -> Iterator[socketserver.BaseServer]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def redis_master() -> Iterator[TcpFakeServer]:
    server = TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    server.fake_server = FakeServer(config={b"requirepass": b"master-pass"})
    yield from _serve(server)


@pytest.fixture
def sentinel(redis_master) -> Iterator[socketserver.ThreadingTCPServer]:
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeSentinel)
    server.daemon_threads = True
    server.password = b"sentinel-pass"
    server.master_name = b"mymaster"
    server.master_port = redis_master.server_address[1]
    server.auth_attempts = []
    yield from _serve(server)


def _sentinel_env(env, monkeypatch, tmp_path, sentinel, *, master="mymaster", sentinel_password="sentinel-pass"):
    for name, value in (("password", "master-pass"), ("sentinel-password", sentinel_password)):
        (tmp_path / name).write_text(value + "\n")
    monkeypatch.delenv("KUBETEE_GAMMA_REDIS_URL")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINELS", f"127.0.0.1:1,127.0.0.1:{sentinel.server_address[1]}")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINEL_MASTER", master)
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", str(tmp_path / "password"))
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_SENTINEL_PASSWORD_FILE", str(tmp_path / "sentinel-password"))


async def test_sentinel_mode_finds_the_master_and_shares_replay_state(env, monkeypatch, tmp_path, sentinel) -> None:
    _sentinel_env(env, monkeypatch, tmp_path, sentinel)
    request = signed()
    assert await gateway.build()["verify_identity"](*request) == ALICE.ss58_address
    with pytest.raises(Exception) as caught:
        await gateway.build()["verify_identity"](*request)
    assert is_auth_error(caught.value)
    assert set(sentinel.auth_attempts) == {b"sentinel-pass"}


@pytest.mark.parametrize("change", [{"master": "othermaster"}, {"sentinel_password": "wrong"}])
async def test_sentinel_misconfiguration_is_unavailable_not_unauthenticated(
    env, monkeypatch, tmp_path, sentinel, change
) -> None:
    _sentinel_env(env, monkeypatch, tmp_path, sentinel, **change)
    with pytest.raises(gateway.NonceStoreUnavailable) as caught:
        await gateway.build()["verify_identity"](*signed())
    assert not is_auth_error(caught.value)


async def test_a_wrong_master_password_is_unavailable(env, monkeypatch, tmp_path, redis_master) -> None:
    (tmp_path / "password").write_text("wrong\n")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_URL", f"redis://127.0.0.1:{redis_master.server_address[1]}/0")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", str(tmp_path / "password"))
    with pytest.raises(gateway.NonceStoreUnavailable):
        await gateway.build()["verify_identity"](*signed())


# through the overlay middleware --------------------------------------------------------------------


async def test_a_signed_request_reaches_litellm_with_the_derived_key(env, monkeypatch, tmp_path, redis_master) -> None:
    (tmp_path / "password").write_text("master-pass\n")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_URL", f"redis://127.0.0.1:{redis_master.server_address[1]}/0")
    monkeypatch.setenv("KUBETEE_GAMMA_REDIS_PASSWORD_FILE", str(tmp_path / "password"))
    native = FastAPI()

    @native.post("/v1/chat/completions")
    async def completions(request: Request) -> dict[str, str]:
        return {"authorization": request.headers["authorization"], "body": (await request.body()).decode()}

    built = gateway.build()
    app = GammaHotkeyMiddleware(
        native,
        **hotkey_bindings._validated_bindings(built),
        native_credential_headers=lambda: frozenset({"x-litellm-api-key"}),
        openapi_source=lambda: {},
    )
    method, target, headers, body = signed()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://gateway.test") as client:
        first = await client.request(method, target, headers=dict(headers.items()), content=body)
        replay = await client.request(method, target, headers=dict(headers.items()), content=body)
    assert first.status_code == 200, first.text
    assert first.json() == {
        "authorization": f"Bearer {built['key_for_hotkey'](ALICE.ss58_address)}",
        "body": body.decode(),
    }
    assert replay.status_code == 401


# reconciler_client ---------------------------------------------------------------------------------


async def test_reconciler_client_is_one_shared_mtls_client(env) -> None:
    reconciler_client = gateway.build()["reconciler_client"]
    client = reconciler_client()
    try:
        assert reconciler_client() is client
        assert client.follow_redirects is False
        assert client.trust_env is False
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("variable", "replacement", "message"),
    [
        ("MTLS_KEY_FILE", "absent", "KUBETEE_GAMMA_MTLS_KEY_FILE names a file"),
        ("MTLS_KEY_FILE", "other_key", "do not hold a matching certificate and key"),
        ("MTLS_CA_FILE", "key", "KUBETEE_GAMMA_MTLS_CA_FILE does not hold a CA certificate"),
    ],
)
def test_reconciler_client_needs_valid_files_only_on_first_use(
    env, tls, monkeypatch, tmp_path, variable, replacement, message
) -> None:
    monkeypatch.setenv(f"KUBETEE_GAMMA_{variable}", str(tls.get(replacement, tmp_path / replacement)))
    reconciler_client = gateway.build()["reconciler_client"]
    with pytest.raises(gateway.ConfigError, match=message):
        reconciler_client()
