# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Gamma V1.3 gateway bindings for btauth/1: the ``KUBETEE_GAMMA_AUTH_FACTORY`` target.

Deploy with ``KUBETEE_GAMMA_AUTH_FACTORY=kubetee_gamma_gateway:build``. ``build()`` returns exactly the bindings
``kubetee_gamma_hotkey_bindings`` validates. It reads environment variables only: the bridge secret, the Redis
client and the reconciler mTLS client are made on first use and then shared by the worker. The gateway holds the
bridge secret, never the LiteLLM management key.

Variables, each prefixed ``KUBETEE_GAMMA_`` (* = required): SERVICE_NAMESPACE*, BRIDGE_SECRET_FILE*,
MTLS_CERT_FILE*, MTLS_KEY_FILE*, MTLS_CA_FILE*, RECEIVER_HOTKEY (our SN90 hotkey), NETUID (90), REDIS_URL
(* unless REDIS_SENTINELS), REDIS_SENTINELS (``host:port`` comma list), REDIS_SENTINEL_MASTER (* with
REDIS_SENTINELS), REDIS_SENTINEL_PASSWORD_FILE, REDIS_PASSWORD_FILE, NONCE_NAMESPACE (kubetee-gamma),
NONCE_RETENTION_SECONDS (60), RECONCILER_URL*, PUBLIC_BASE_URL*, RECONCILER_TIMEOUT_SECONDS (10). ``*_FILE``
variables name mounted files. A validation error names the variable and never echoes its value.
"""

import asyncio
import hashlib
import hmac
import ipaddress
import math
import os
import ssl
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Generic, Protocol, TypeVar, assert_never
from urllib.parse import SplitResult, urlsplit

import bittensor as bt
import httpx
import redis
from bittensor.sp_core import CRYPTO_SR25519
from bittensor.wallets import is_bittensor_address
from redis.sentinel import Sentinel
from starlette.datastructures import Headers

PREFIX: Final = "KUBETEE_GAMMA_"
DEFAULT_RECEIVER_HOTKEY: Final = "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE"
DEFAULT_NETUID: Final = 90
BTAUTH_KEY_PREFIX: Final = "sk-kubetee-gamma-v1-"
_REDIS_TIMEOUT_SECONDS: Final = 2.0
_AUTH_HEADERS: Final = (
    bt.http_auth.HEADER_HOTKEY,
    bt.http_auth.HEADER_NONCE,
    bt.http_auth.HEADER_RECEIVER,
    bt.http_auth.HEADER_SIGNATURE,
    bt.http_auth.HEADER_CRYPTO,
    bt.http_auth.HEADER_VERSION,
)

T = TypeVar("T")


class ConfigError(ValueError):
    """A setting is missing or invalid. The message names the variable."""


class NonceStoreUnavailable(RuntimeError):
    """The shared replay store could not answer, so the pair's state is unknown."""


@dataclass(frozen=True, slots=True)
class SecretFile:
    """A mounted secret, read on demand. The repr shows only the path."""

    variable: str
    path: Path

    def read_bytes(self) -> bytes:
        try:
            data: Final = self.path.read_bytes()
        except OSError as error:
            raise ConfigError(f"{self.variable} names a file that cannot be read ({type(error).__name__})") from None
        stripped: Final = data.removesuffix(b"\r\n") if data.endswith(b"\r\n") else data.removesuffix(b"\n")
        if not stripped:
            raise ConfigError(f"{self.variable} names an empty file")
        return stripped

    def read_text(self) -> str:
        """One printable ASCII token, as for a password."""
        data: Final = self.read_bytes()
        if not data.isascii() or any(byte <= 0x20 or byte == 0x7F for byte in data):
            raise ConfigError(f"{self.variable} must name a file holding one printable ASCII token")
        return data.decode("ascii")


@dataclass(frozen=True, slots=True)
class MTLSFiles:
    cert_file: Path
    key_file: Path
    ca_file: Path


@dataclass(frozen=True, slots=True)
class RedisDirect:
    url: str
    password: SecretFile | None


@dataclass(frozen=True, slots=True)
class RedisSentinels:
    nodes: tuple[tuple[str, int], ...]
    master: str
    password: SecretFile | None
    sentinel_password: SecretFile | None


RedisTarget = RedisDirect | RedisSentinels


def _host(parts: SplitResult) -> str:
    """The host name, or "" when the port is not a valid number."""
    try:
        port: Final = parts.port
    except ValueError:
        return ""
    return parts.hostname or "" if port is None or port > 0 else ""


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _Env:
    environ: Mapping[str, str]

    def optional(self, suffix: str) -> str | None:
        value: Final = self.environ.get(PREFIX + suffix)
        return None if value is None or not value.strip() else value.strip()

    def required(self, suffix: str) -> str:
        value: Final = self.optional(suffix)
        if value is None:
            raise ConfigError(f"{PREFIX}{suffix} is required")
        return value

    def path(self, suffix: str) -> Path:
        value: Final = self.required(suffix)
        if not value.startswith("/"):
            raise ConfigError(f"{PREFIX}{suffix} must be an absolute path")
        return Path(value)

    def secret(self, suffix: str) -> SecretFile:
        return SecretFile(PREFIX + suffix, self.path(suffix))

    def optional_secret(self, suffix: str) -> SecretFile | None:
        return None if self.optional(suffix) is None else self.secret(suffix)

    def integer(self, suffix: str, default: int, low: int, high: int) -> int:
        value: Final = self.optional(suffix)
        if value is None:
            return default
        if not value.isdigit() or not low <= int(value) <= high:
            raise ConfigError(f"{PREFIX}{suffix} must be an integer from {low} to {high}")
        return int(value)

    def seconds(self, suffix: str, default: float, low: float) -> float:
        value: Final = self.optional(suffix)
        if value is None:
            return default
        try:
            number: Final = float(value)
        except ValueError:
            raise ConfigError(f"{PREFIX}{suffix} must be a finite number >= {low:g}") from None
        if not math.isfinite(number) or number < low:
            raise ConfigError(f"{PREFIX}{suffix} must be a finite number >= {low:g}")
        return number

    def token(self, suffix: str, default: str | None = None) -> str:
        """A bounded value without whitespace (namespaces, names)."""
        value: Final = self.environ.get(PREFIX + suffix)
        if value is None or value == "":
            if default is None:
                raise ConfigError(f"{PREFIX}{suffix} is required")
            return default
        if len(value) > 128 or not value.isascii() or any(c.isspace() or not c.isprintable() for c in value):
            raise ConfigError(f"{PREFIX}{suffix} must be at most 128 printable ASCII characters without whitespace")
        return value

    def hotkey(self) -> str:
        value: Final = self.optional("RECEIVER_HOTKEY") or DEFAULT_RECEIVER_HOTKEY
        if not is_bittensor_address(value):
            raise ConfigError(f"{PREFIX}RECEIVER_HOTKEY must be an SS58 address")
        return value

    def http_url(self, suffix: str) -> str:
        """An https origin (plain http only to loopback) without credentials."""
        value: Final = self.required(suffix)
        parts: Final = urlsplit(value)
        host: Final = _host(parts)
        if (
            parts.scheme not in ("https", "http")
            or (parts.scheme == "http" and not _loopback(host))
            or not host
            or parts.username is not None
            or parts.password is not None
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            raise ConfigError(f"{PREFIX}{suffix} must be an https origin without credentials, path, query or fragment")
        return value.rstrip("/")

    def redis_url(self) -> str:
        value: Final = self.required("REDIS_URL")
        parts: Final = urlsplit(value)
        if (
            parts.scheme not in ("redis", "rediss")
            or not _host(parts)
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
        ):
            raise ConfigError(
                f"{PREFIX}REDIS_URL must be a redis:// or rediss:// URL without credentials (use the password file)"
            )
        return value

    def sentinel_nodes(self, value: str) -> tuple[tuple[str, int], ...]:
        nodes: Final = tuple(_sentinel_node(item.strip()) for item in value.split(","))
        if any(node is None for node in nodes) or len(set(nodes)) != len(nodes):
            raise ConfigError(f"{PREFIX}REDIS_SENTINELS must be a comma list of distinct host:port entries")
        return tuple(node for node in nodes if node is not None)

    def redis(self) -> RedisTarget:
        sentinels: Final = self.optional("REDIS_SENTINELS")
        password: Final = self.optional_secret("REDIS_PASSWORD_FILE")
        if sentinels is None:
            for suffix in ("REDIS_SENTINEL_MASTER", "REDIS_SENTINEL_PASSWORD_FILE"):
                if self.optional(suffix) is not None:
                    raise ConfigError(f"{PREFIX}{suffix} is valid only with {PREFIX}REDIS_SENTINELS")
            return RedisDirect(url=self.redis_url(), password=password)
        if self.optional("REDIS_URL") is not None:
            raise ConfigError(f"{PREFIX}REDIS_URL and {PREFIX}REDIS_SENTINELS are mutually exclusive")
        return RedisSentinels(
            nodes=self.sentinel_nodes(sentinels),
            master=self.token("REDIS_SENTINEL_MASTER"),
            password=password,
            sentinel_password=self.optional_secret("REDIS_SENTINEL_PASSWORD_FILE"),
        )

    def nonce_namespace(self) -> str:
        value: Final = self.token("NONCE_NAMESPACE", "kubetee-gamma")
        if ":" in value:
            raise ConfigError(f"{PREFIX}NONCE_NAMESPACE must not contain ':'")
        return value


def _sentinel_node(item: str) -> tuple[str, int] | None:
    parts: Final = urlsplit(f"//{item}")
    host: Final = _host(parts)
    if not item or not host or parts.port is None or parts.username is not None or parts.password is not None:
        return None
    if parts.path or parts.query or parts.fragment:
        return None
    return host, parts.port


@dataclass(frozen=True, slots=True)
class GatewaySettings:
    """What the gateway needs. There is no management key field, by design."""

    receiver_hotkey: str
    netuid: int
    service_namespace: str
    bridge_secret: SecretFile
    redis: RedisTarget
    nonce_namespace: str
    nonce_retention_seconds: float
    reconciler_url: str
    public_base_url: str
    mtls: MTLSFiles
    reconciler_timeout_seconds: float

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "GatewaySettings":
        env: Final = _Env(os.environ if environ is None else environ)
        return cls(
            receiver_hotkey=env.hotkey(),
            netuid=env.integer("NETUID", DEFAULT_NETUID, 1, 65535),
            service_namespace=env.token("SERVICE_NAMESPACE"),
            bridge_secret=env.secret("BRIDGE_SECRET_FILE"),
            redis=env.redis(),
            nonce_namespace=env.nonce_namespace(),
            # btauth/1 accepts 10 s of age plus 2 s of skew.
            nonce_retention_seconds=env.seconds("NONCE_RETENTION_SECONDS", 60.0, 12.0),
            reconciler_url=env.http_url("RECONCILER_URL"),
            public_base_url=env.http_url("PUBLIC_BASE_URL"),
            mtls=MTLSFiles(
                cert_file=env.path("MTLS_CERT_FILE"),
                key_file=env.path("MTLS_KEY_FILE"),
                ca_file=env.path("MTLS_CA_FILE"),
            ),
            reconciler_timeout_seconds=env.seconds("RECONCILER_TIMEOUT_SECONDS", 10.0, 0.1),
        )


class RedisSetter(Protocol):
    def set(self, name: str, value: str, *, nx: bool, px: int) -> bool | None: ...


@dataclass(frozen=True, slots=True)
class RedisNonceStore:
    """A btauth/1 ``NonceStore`` shared by every replica through one Redis.

    Each pair is one ``SET key 1 NX PX retention``, so exactly one replica is told the pair is new. Any failure
    raises ``NonceStoreUnavailable``: an unknown replay state is never reported as seen or as unseen.
    """

    client: RedisSetter
    namespace: str
    retention: float

    def __post_init__(self) -> None:
        if not callable(getattr(self.client, "set", None)):
            raise ValueError("client.set must be callable")
        if (
            not isinstance(self.namespace, str)
            or not self.namespace
            or ":" in self.namespace
            or any(character.isspace() or not character.isprintable() for character in self.namespace)
        ):
            raise ValueError("namespace must be nonempty with no colon or whitespace")
        if (
            isinstance(self.retention, bool)
            or not isinstance(self.retention, (int, float))
            or not math.isfinite(self.retention)
            or self.retention <= 0
        ):
            raise ValueError("retention must be a finite positive number")

    def check_and_store(self, hotkey_ss58: str, nonce_ns: int) -> bool:
        """Atomically return true only for a pair no replica has accepted."""
        if not isinstance(hotkey_ss58, str) or not hotkey_ss58.isalnum() or not hotkey_ss58.isascii():
            raise ValueError("hotkey must be a plain SS58 address")
        if type(nonce_ns) is not int or nonce_ns < 0:
            raise ValueError("nonce must be a nonnegative integer")
        try:
            created: Final = self.client.set(
                f"{self.namespace}:nonce:{hotkey_ss58}:{nonce_ns}",
                "1",
                nx=True,
                # Rounded up: a key never expires before the declared retention.
                px=math.ceil(self.retention * 1000),
            )
        except Exception as error:
            raise NonceStoreUnavailable("the replay store did not answer") from error
        if created is True:
            return True
        if created is None or created is False:
            return False
        raise NonceStoreUnavailable("the replay store gave an unknown reply")


@dataclass(frozen=True, slots=True)
class BtauthKeyDeriver:
    """Derive a hotkey team's server-only LiteLLM key from the bridge secret. The key is never shown to callers."""

    bridge_secret: bytes = field(repr=False)
    service_namespace: str

    def __post_init__(self) -> None:
        if type(self.bridge_secret) is not bytes or len(self.bridge_secret) < 32:
            raise ValueError("a separate bridge secret of at least 32 bytes is required")
        namespace: Final = self.service_namespace
        if (
            not isinstance(namespace, str)
            or not namespace
            or len(namespace) > 128
            or any(ord(character) < 33 for character in namespace)
        ):
            raise ValueError("a bounded, non-whitespace service namespace is required")

    def key_for(self, hotkey: str) -> str:
        if not isinstance(hotkey, str) or not is_bittensor_address(hotkey):
            raise ValueError("customer hotkey must be a valid SS58 address")
        subject: Final = f"{self.service_namespace}\x00{hotkey}".encode()
        return BTAUTH_KEY_PREFIX + hmac.new(self.bridge_secret, subject, hashlib.sha256).hexdigest()


def _wire_headers(headers: Mapping[str, str]) -> Headers:
    if isinstance(headers, Headers):
        return headers
    try:
        return Headers(headers=dict(headers))
    except (AttributeError, UnicodeEncodeError):
        raise bt.http_auth.MalformedAuth("request headers must be latin-1 text") from None


async def verify_btauth(
    method: str,
    target: str,
    headers: Mapping[str, str],
    body: bytes,
    *,
    receiver_hotkey: str,
    nonce_store: RedisNonceStore,
    clock: Callable[[], int] = time.time_ns,
) -> str:
    """Verify one btauth/1 request and return the sender hotkey. Consumes the nonce.

    Bad, stale or replayed signatures raise ``bt.http_auth.AuthError`` subclasses. An unavailable nonce store
    raises ``NonceStoreUnavailable``. Every sender is SR25519: no trusted registry of other schemes exists yet.
    """
    if not isinstance(method, str) or not isinstance(target, str) or not isinstance(body, bytes):
        raise TypeError("method and target must be strings and body must be bytes")
    if not target.isascii():
        raise bt.http_auth.MalformedAuth("request target must use wire-form ASCII bytes")
    wire: Final = _wire_headers(headers)
    # The SDK reads the last value of a repeated header and the scheme check the first.
    if any(len(wire.getlist(name)) > 1 for name in _AUTH_HEADERS):
        raise bt.http_auth.MalformedAuth("a btauth/1 header is repeated")
    sender: Final = wire.get(bt.http_auth.HEADER_HOTKEY)
    if not sender:
        raise bt.http_auth.MalformedAuth(f"missing {bt.http_auth.HEADER_HOTKEY}")
    if not is_bittensor_address(sender):
        raise bt.http_auth.MalformedAuth("invalid sender hotkey SS58 address")
    caller: Final = await asyncio.to_thread(
        bt.http_auth.verify,
        wire,
        body,
        method=method,
        path=target,
        self_hotkey_ss58=receiver_hotkey,
        expected_crypto_type=CRYPTO_SR25519,
        max_age=bt.http_auth.DEFAULT_MAX_AGE,
        allowed_skew=bt.http_auth.DEFAULT_ALLOWED_SKEW,
        require_receiver=True,
        nonce_store=nonce_store,
        now_ns=clock(),
    )
    return caller.hotkey_ss58


def _password(secret: SecretFile | None) -> str | None:
    return None if secret is None else secret.read_text()


def redis_client(target: RedisTarget) -> redis.Redis:
    """A Redis client that connects on its first command. Sentinel clients follow the current primary."""
    match target:
        case RedisDirect(url=url, password=password):
            return redis.Redis.from_url(
                url,
                password=_password(password),
                socket_timeout=_REDIS_TIMEOUT_SECONDS,
                socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
            )
        case RedisSentinels(nodes=nodes, master=master, password=password, sentinel_password=sentinel_password):
            sentinel: Final = Sentinel(
                list(nodes),
                sentinel_kwargs={
                    "password": _password(sentinel_password),
                    "socket_timeout": _REDIS_TIMEOUT_SECONDS,
                    "socket_connect_timeout": _REDIS_TIMEOUT_SECONDS,
                },
            )
            return sentinel.master_for(
                master,
                password=_password(password),
                socket_timeout=_REDIS_TIMEOUT_SECONDS,
                socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
            )
    assert_never(target)


def _require_file(variable: str, path: Path) -> None:
    if not path.is_file():
        raise ConfigError(f"{PREFIX}{variable} names a file that cannot be read")


def reconciler_context(files: MTLSFiles) -> ssl.SSLContext:
    """Trust only the east-west CA and present the gateway certificate."""
    _require_file("MTLS_CA_FILE", files.ca_file)
    _require_file("MTLS_CERT_FILE", files.cert_file)
    _require_file("MTLS_KEY_FILE", files.key_file)
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        context.load_verify_locations(cafile=files.ca_file)
    except (OSError, ssl.SSLError):
        raise ConfigError(f"{PREFIX}MTLS_CA_FILE does not hold a CA certificate") from None
    try:
        context.load_cert_chain(files.cert_file, files.key_file)
    except (OSError, ssl.SSLError):
        raise ConfigError(
            f"{PREFIX}MTLS_CERT_FILE and {PREFIX}MTLS_KEY_FILE do not hold a matching certificate and key"
        ) from None
    return context


class _Once(Generic[T]):
    """Build a value on first call, then return the same value to every thread."""

    def __init__(self, make: Callable[[], T]) -> None:
        self._make = make
        self._lock = threading.Lock()
        self._value: T | None = None

    def __call__(self) -> T:
        with self._lock:
            if self._value is None:
                self._value = self._make()
            return self._value


def bindings(
    settings: GatewaySettings,
    *,
    redis_factory: Callable[[RedisTarget], RedisSetter] = redis_client,
) -> Mapping[str, object]:
    """The binding mapping of one worker. Nothing is read or connected until a binding is used."""
    nonce_store: Final = _Once(
        lambda: RedisNonceStore(
            client=redis_factory(settings.redis),
            namespace=settings.nonce_namespace,
            retention=settings.nonce_retention_seconds,
        )
    )
    deriver: Final = _Once(
        lambda: BtauthKeyDeriver(
            bridge_secret=settings.bridge_secret.read_bytes(), service_namespace=settings.service_namespace
        )
    )
    reconciler_client: Final = _Once(
        lambda: httpx.AsyncClient(
            verify=reconciler_context(settings.mtls),
            follow_redirects=False,
            # East-west only: never route through proxy variables.
            trust_env=False,
            timeout=settings.reconciler_timeout_seconds,
        )
    )

    async def verify_identity(method: str, target: str, headers: Mapping[str, str], body: bytes) -> str:
        return await verify_btauth(
            method, target, headers, body, receiver_hotkey=settings.receiver_hotkey, nonce_store=nonce_store()
        )

    def key_for_hotkey(hotkey: str) -> str:
        return deriver().key_for(hotkey)

    return MappingProxyType(
        {
            "verify_identity": verify_identity,
            "key_for_hotkey": key_for_hotkey,
            "receiver_hotkey": settings.receiver_hotkey,
            "netuid": settings.netuid,
            "reconciler_url": settings.reconciler_url,
            "reconciler_client": reconciler_client,
            "public_base_url": settings.public_base_url,
        }
    )


def build() -> Mapping[str, object]:
    """The ``KUBETEE_GAMMA_AUTH_FACTORY`` callable. Reads environment variables only."""
    return bindings(GatewaySettings.from_env())
