# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-to-gateway encryption for the JSON POST routes (``kubetee-e2ee/1``).

What it is for
--------------
A client that connects to the gateway itself needs nothing here: its TLS
connection ends inside the gateway's TEE, on a key the attestation binds. An
application that sits between its users and the gateway (a server of its own
that adds the API key) can read everything it relays, and a browser cannot
read the TLS key of its own connection. With this module the user's client
encrypts the request to a key that lives only inside the gateway's TEE, and
the application in the middle relays ciphertext.

What it is not
--------------
This is **client-to-gateway** encryption. The gateway decrypts inside its TEE,
handles the request exactly like a plain one (authentication, budgets, the
content filter on rows that are not TEE-hosted, usage and cost, the proof
headers), and sends the plaintext on to the model provider as it does today.
It is not encryption to the model.

Off unless ``KUBETEE_CLIENT_E2EE=on``. Unset or ``off``: the middleware is not
on the application, no key is made, and ``GET /v1/attestation`` ignores
``e2ee=1``. Any other value stops the start.

The wire format, the test vectors and what a client must check are in
``CLIENT-E2EE.md`` beside this file. The short form:

- Each pod makes one X25519 key at container start (``python -m
  kubetee_client_e2ee``, from ``kubetee-entrypoint.sh``) and keeps it in a file
  in guest memory that only its own workers read; the start stops unless that
  file is on a memory file system. The key never leaves the
  guest and is not derived from, or used with, the TLS key. A pod's key is
  listed in ``keyset.e2ee_keys`` of that pod's attestation when the client asks
  with ``e2ee=1``, so it is under the keyset digest the hardware report binds.
- A request opts in with ``Content-Type: application/kubetee-e2ee+json`` on
  one of the routes in ``ROUTES``: chat completions, Responses, Messages,
  embeddings, the two decision routes and image generation. Every other
  request is passed on untouched, with the same ``scope``, ``receive`` and
  ``send`` objects.
- The client makes a fresh 32-byte content key per request and wraps it to
  every pod key it holds (HPKE base mode, RFC 9180: DHKEM(X25519,
  HKDF-SHA256), HKDF-SHA256, AES-256-GCM). The body is the whole request
  JSON under AES-256-GCM with a key derived from the content key.
- Three replicas, no shared key and no pod-to-pod path: a pod that holds none
  of the keys a request names answers ``409 kubetee_e2ee_key_unknown`` and
  puts its own attestation, bound to the nonce the client sent in
  ``X-KubeTEE-E2EE-Nonce``, in that answer. The client verifies it, adds the
  key and sends the request again.
- The answer is encrypted under keys derived from the content key and 32
  random bytes the gateway chooses per response: the body of a plain answer,
  every byte of an event stream, and every response header that is not on the
  short list an application in the middle routes and bills on (the
  ``X-KubeTEE-Proof*`` headers, for one: their digests are hashes of the
  plaintext). The HTTP status and the routing and billing headers stay in
  clear; the model group and the row that answered are repeated inside, where
  the application in the middle cannot change them.
- An encrypted Responses request must say ``"store": false``: a provider keeps
  any other answer, and the gateway gives a kept answer in clear to the API key
  that made it, which is the application's in the middle.
- An encrypted request has no query string: on some routes a query can name the
  model, and nothing outside the ciphertext may change what the request asks.

Order on the application: inside btauth/1 (it verifies a signature over the
bytes on the wire, so it must see the encrypted body) and inside the client
error text middleware. For an encrypted request this module therefore does on
the plaintext answer what those two do outside it for a plain one: it applies
btauth/1's mapping of a refused key or budget to ``402 insufficient_balance``
(btauth/1 leaves the mapping on the scope of a request it authenticated), and
it runs the error text middleware once more around the application, so that
error text is cleaned before it is encrypted. The outer error text middleware
passes this module's answers as they are: this module marks them, per request,
on an object that middleware put on the scope.

A request document may be as large as any other request (``kubetee_request_size``):
512 MB with a usable key, 64 MB signed with a hotkey and without one, 1 MB
without either. That layer, outside this one, asks for the key and for memory
before it reads more than 1 MB, so a larger document that gets here has both,
and the start check refuses an application where that layer is not outside. The
memory of the opening counts in its reservation: 22 bytes for each byte of the
document, of which the opening takes at most 2.8. Once it is open the
reservation is that of a plain request with the same content (``room_for``),
before LiteLLM parses it. The content is three quarters of the document.

A document of up to 1 MB is opened before authentication (the API key travels
beside it, and anyone can encrypt to a public key). What a document can cost
is bounded before any of it is parsed: its size, the number of its strings and
the size of everything in it but the ciphertext, each found in one pass over
the bytes. The JSON parser reads at most 16 KiB, never the ciphertext, and the
ciphertext is decoded in pieces. From 256 KiB a document is opened in a worker
thread, one at a time. Those of up to 1 MB that are in the thread or wait for
it are 16 MiB together at most; past that the layer answers ``503
kubetee_e2ee_busy``. Larger ones wait on the memory reserved for them. The
thread does not run beside the event loop (one interpreter lock): it gives the
loop the lock between its steps, and no step is longer than a few milliseconds,
but for the one copy that takes the padding off (some 20 for the largest). A
document that is refused is released before its refusal is answered: a refusal
travels as its code, never as an exception whose traceback holds the document.

Nothing here logs a request, a response, a key or a nonce; a refusal logs its
code only, and a worker thread that could not be started the class of the error.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import logging
import os
import re
import stat
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import anyio
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hpke import AEAD, KDF, KEM, Suite
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import kubetee_error_text
import kubetee_request_entries
import kubetee_request_size

VERSION: Final = "kubetee-e2ee/1"
SUITE: Final = "hpke-base-x25519-hkdf-sha256-aes-256-gcm"
CONTENT_TYPE: Final = "application/kubetee-e2ee+json"
# The routes that take an encrypted request: a JSON body in, one JSON document or an event stream out.
# Each has one name, the one with ``/v1``: the path is bound into the ciphertext.
ROUTES: Final = frozenset(
    {
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/decisions"),
        ("POST", "/v1/systemone"),
        ("POST", "/v1/images/generations"),
    }
)
# A provider of the Responses API keeps every answer unless the request says ``"store": false``, and the
# gateway gives a kept answer in clear to the API key that made it (``GET /v1/responses/{id}``). In the case
# this module is for, that key is the application's in the middle.
STORING_PATH: Final = "/v1/responses"
# Members of a request with which LiteLLM changes what it sends to the provider after it has read the
# others: each can undo ``"store": false``. They are controls of LiteLLM and of client libraries, not of
# the Responses API, so a request that has one is refused whatever is in it.
REWRITING_MEMBERS: Final = frozenset({"extra_body", "kwargs", "additional_drop_params"})

MODE_ENV: Final = "KUBETEE_CLIENT_E2EE"
KEY_FILE_ENV: Final = "KUBETEE_CLIENT_E2EE_KEY_FILE"
KEY_FILE_NAME: Final = "client-e2ee.key"
PROXY_MODULE: Final = "litellm.proxy.proxy_server"

NONCE_HEADER: Final = b"x-kubetee-e2ee-nonce"
MARK_HEADER: Final = b"x-kubetee-e2ee"
KID_HEADER: Final = b"x-kubetee-e2ee-key-id"
ERROR_HEADER: Final = b"x-kubetee-e2ee-error"
# Response headers that stay in clear: what an application in the middle routes
# and bills on. Every other header of the answer travels inside the encrypted
# part (the proof digests, for one, are unsalted hashes of the plaintext), so a
# header this list does not know is sealed, not exposed.
CLEAR_HEADERS: Final = frozenset(
    {
        b"x-litellm-call-id",
        b"x-litellm-model-group",
        b"x-litellm-model-id",
        b"x-litellm-version",
        b"x-litellm-response-duration-ms",
        b"x-litellm-overhead-duration-ms",
        b"x-litellm-callback-duration-ms",
        b"retry-after",
    }
)
CLEAR_HEADER_PREFIXES: Final = (
    b"x-litellm-response-cost",
    b"x-litellm-key-",
    b"x-litellm-attempted-",
    b"x-ratelimit-",
)
# Clear headers that the encrypted part repeats. The copy in clear is for the application in the
# middle, which can change it; the client reads which model group and which row answered from the
# copy inside the encrypted part. A model alias on the key or its team sends the name in the request
# to another model while the ``model`` of the answer keeps the name the request used.
SEALED_COPIES: Final = frozenset({b"x-litellm-model-group", b"x-litellm-model-id"})
# Framing of the plaintext answer: replaced by the framing of the encrypted one.
_FRAMING_HEADERS: Final = frozenset({b"content-length", b"content-encoding", b"transfer-encoding", b"connection"})

# The largest request document: that of any request with a usable key. Its content is three quarters of
# it. The general size layer, outside this one, holds a request to its limit first (a smaller one without
# a key) and has reserved memory for it; this is the bound of this layer's own reading.
MAX_ENVELOPE: Final = kubetee_request_size.MAX_REQUEST_MB * kubetee_request_size.MB
# Everything in a document but the characters of its ciphertext: the largest valid one without
# white space is about 3 KiB (sixteen recipients). This is what the JSON parser is given.
MAX_OUTSIDE: Final = 16 * 1024
# A document of this size or more is opened in a worker thread. The thread shares the interpreter
# lock with the event loop, so it does not run beside it: what it gives is that the loop gets the
# lock between the steps of the work, and no step holds it for long: a search reads one piece of the
# document, the decoder one piece of ciphertext (joining the body and the decryption do not hold it). Below this size the whole work
# is under a millisecond and is done in place: a thread hop per request would tie small requests to
# whatever else occupies the default executor.
OFF_LOOP_FROM: Final = 256 * 1024
# One large document is opened at a time: a second thread would only take the lock from the first
# and from the event loop.
OFF_LOOP_OPENERS: Final = 1
# A document of up to this size may have been read without a key check, and no memory is reserved for it.
UNRESERVED_UP_TO: Final = kubetee_request_size.FREE_MB * kubetee_request_size.MB
# What those in the worker thread and those that wait for it may be together, in bytes; the next one is
# refused (``kubetee_e2ee_busy``). At some 3 ms for each MiB they are opened in about 50 ms, which is what
# callers with neither a key nor a signature can put before another document. The count is of those only:
# a body that is still arriving is not in it, a document that was refused is released before its refusal is
# answered (see ``_accept``), and a larger document is bounded by the memory reserved for it.
UNRESERVED_TOTAL: Final = 16 * 1024 * 1024
# A server hands over a body as it arrives, and a sender decides how: one byte at a time is one
# message of one byte each. Pieces smaller than this are put together as they are read, so that
# a body is never held as millions of small objects, nor joined out of them in one long step.
READ_PIECE: Final = 64 * 1024
# The ciphertext is decoded from base64url in pieces of this many characters (a multiple of four).
DECODE_PIECE: Final = 256 * 1024
# An answer is encrypted and encoded in pieces of this many bytes, and the event loop gets its turn between
# them: an answer with images or embeddings is megabytes. A multiple of three: base64 of a piece has no padding.
ENCODE_PIECE: Final = 768 * 1024
# A document is searched for a byte in pieces of this many bytes.
SEARCH_PIECE: Final = 1024 * 1024
# Where btauth/1 leaves its mapping of LiteLLM's own key and budget refusals (401, 402) to
# ``402 insufficient_balance`` on the scope it passes on (kubetee_gamma_hotkey_auth.NATIVE_RESPONSE_SCOPE_KEY).
# For an encrypted request the mapping runs here, on the plaintext answer: outside this layer,
# btauth/1 sees ciphertext.
BTAUTH_MAPPER: Final = "kubetee.btauth.native_response_send"
# The file systems that keep a file in memory.
MEMORY_FILE_SYSTEMS: Final = frozenset({"tmpfs", "ramfs"})
MOUNTINFO: Final = "/proc/self/mountinfo"
MAX_RECIPIENTS: Final = 16
MAX_SKEW_S: Final = 300
PAD_BLOCK: Final = 256
REPLAY_ENTRIES: Final = 100_000

KEY_LEN: Final = 32
WRAPPED_LEN: Final = 32 + KEY_LEN + 16  # enc || AES-256-GCM(content key)
_HPKE: Final = Suite(KEM.X25519, KDF.HKDF_SHA256, AEAD.AES_256_GCM)
_ZERO_SALT: Final = bytes(32)

_INFO_WRAP: Final = "kubetee-e2ee/1 key "
_INFO_REQUEST_KEY: Final = b"kubetee-e2ee/1 request key"
_INFO_REQUEST_IV: Final = b"kubetee-e2ee/1 request iv"
_INFO_REQUEST_ID: Final = b"kubetee-e2ee/1 request id"
_INFO_RESPONSE_KEY: Final = b"kubetee-e2ee/1 response key"
_INFO_RESPONSE_IV: Final = b"kubetee-e2ee/1 response iv"

CODE_MALFORMED: Final = "kubetee_e2ee_malformed"
CODE_VERSION: Final = "kubetee_e2ee_unsupported_version"
CODE_ROUTE: Final = "kubetee_e2ee_unsupported_route"
CODE_TOO_LARGE: Final = "kubetee_e2ee_too_large"
CODE_STALE: Final = "kubetee_e2ee_stale"
CODE_KEY_UNKNOWN: Final = "kubetee_e2ee_key_unknown"
CODE_DECRYPT: Final = "kubetee_e2ee_decrypt_failed"
CODE_REPLAY: Final = "kubetee_e2ee_replay"
CODE_BUSY: Final = "kubetee_e2ee_busy"

# code -> (HTTP status, fixed text). No refusal carries text from a request.
REFUSALS: Final[Mapping[str, tuple[int, str]]] = {
    CODE_MALFORMED: (400, "The encrypted request is not a valid kubetee-e2ee/1 document, or it has a query string."),
    CODE_VERSION: (400, "This gateway reads kubetee-e2ee/1 only."),
    CODE_ROUTE: (
        415,
        "Encrypted requests are accepted on POST /v1/chat/completions, /v1/responses, /v1/messages, /v1/embeddings, "
        "/v1/decisions, /v1/systemone and /v1/images/generations only.",
    ),
    CODE_TOO_LARGE: (
        413,
        "The encrypted request is larger than this gateway accepts, or holds more separate values "
        "(messages, objects, list entries) than it has memory for in one request.",
    ),
    CODE_STALE: (400, "The request time is outside the accepted window; see server_time."),
    CODE_KEY_UNKNOWN: (
        409,
        "This gateway instance holds none of the keys the request names. Verify the attestation in this "
        "answer, add its key and send the request again.",
    ),
    CODE_DECRYPT: (400, "The encrypted request could not be decrypted."),
    CODE_REPLAY: (400, "This encrypted request was already received."),
    CODE_BUSY: (
        503,
        "This gateway instance is handling as many large encrypted requests as it holds at a time. "
        "Send the request again.",
    ),
}
# The answer to a Responses request that the provider would keep. It is not a refusal of the layer above:
# the request was opened, so this is an answer like the application's own, encrypted, in the route's error form.
CODE_STORE: Final = "kubetee_e2ee_store"
STORE_ERROR: Final[Mapping[str, str]] = {
    "message": 'An encrypted request to /v1/responses must be a JSON object with "store": false, and without '
    '"background": true, "extra_body", "kwargs" and "additional_drop_params". Otherwise the provider can keep the '
    "answer, and the API key that sent the request can read it back unencrypted.",
    "type": "invalid_request_error",
    "param": "store",
    "code": CODE_STORE,
}
# What a client waits before it sends a document again after ``kubetee_e2ee_busy``, in seconds.
BUSY_RETRY_AFTER: Final = b"1"

_STATE_FLAG: Final = "kubetee_client_e2ee_installed"
_LOG: Final = logging.getLogger("LiteLLM Proxy")
_KID_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_NONCE_RE: Final = re.compile(r"^[0-9a-fA-F]{64}$")
_TS_RE: Final = re.compile(r"^[1-9][0-9]{0,11}$")
_B64URL_RE: Final = re.compile(r"^[A-Za-z0-9_-]*$")
# base64url to the standard alphabet. The signs of the standard alphabet and of padding become a
# character the strict decoder refuses: they are not base64url.
_FROM_URLSAFE: Final = bytes.maketrans(b"-_+/=", b"+/...")
_MIN_CIPHERTEXT_TEXT: Final = 23  # base64url of one padded block's worth: 17 bytes at least
_ENVELOPE_KEYS: Final = frozenset({"v", "ts", "recipients", "ct"})
_RECIPIENT_KEYS: Final = frozenset({"kid", "wk"})
# The strings of the largest valid document: four member names and three values, and two names and
# two values for each recipient. Each has two quotes.
_MAX_QUOTES: Final = 2 * (len(_ENVELOPE_KEYS) + 3 + 2 * len(_RECIPIENT_KEYS) * MAX_RECIPIENTS)
# The longest string of a valid document that is not its ciphertext: a wrapped key in base64url.
_LONGEST_OTHER_STRING: Final = -(-WRAPPED_LEN * 4 // 3)

Attest = Callable[[str], Awaitable[Mapping[str, Any] | None]]


class E2EEError(Exception):
    """A refusal of the encryption layer; ``code`` is one of ``REFUSALS``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# --- setting ----------------------------------------------------------------------


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True for ``KUBETEE_CLIENT_E2EE=on``, False when unset or ``off``; anything else is an error."""
    value: Final = (os.environ if environ is None else environ).get(MODE_ENV)
    if value is None or value == "off":
        return False
    if value == "on":
        return True
    raise RuntimeError(f"{MODE_ENV} must be on or off")


def key_file(environ: Mapping[str, str] | None = None) -> str:
    """Where the pod key is kept: beside the TLS key, in the guest-memory TLS directory."""
    env: Final = os.environ if environ is None else environ
    return env.get(KEY_FILE_ENV) or os.path.join(env.get("KUBETEE_TLS_DIR", "/etc/tls"), KEY_FILE_NAME)


def _mount_point(text: str) -> str:
    """A mount point as mountinfo writes it: space, tab, newline and backslash are octal escapes."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), text)


def file_system_of(path: str, mountinfo: str | None = None) -> str | None:
    """The type of the file system that holds ``path``'s directory, or None when it cannot be told."""
    directory: Final = os.path.realpath(os.path.dirname(os.path.abspath(path)))
    found: tuple[int, str] | None = None
    try:
        with open(mountinfo or MOUNTINFO, encoding="utf-8", errors="surrogateescape") as lines:
            for line in lines:
                mount, separator, rest = line.rstrip("\n").partition(" - ")
                fields = mount.split(" ")
                if not separator or len(fields) < 5 or not rest:
                    continue
                point = _mount_point(fields[4])
                inside = directory == point or directory.startswith(point.rstrip("/") + "/")
                # The longest mount point wins, and among equal ones the last: it lies on top.
                if inside and (found is None or len(point) >= found[0]):
                    found = (len(point), rest.split(" ", 1)[0])
    except OSError:
        return None
    return None if found is None else found[1]


def require_memory_backed(path: str, mountinfo: str | None = None) -> None:
    """Stop unless ``path`` lies on a file system that is kept in memory.

    The key must never reach a disk or a directory shared with the host: in the
    gateway's pod the TLS directory is a memory volume inside the guest. A path
    whose file system cannot be told is refused.
    """
    kind: Final = file_system_of(path, mountinfo)
    if kind not in MEMORY_FILE_SYSTEMS:
        raise RuntimeError(
            "the client E2EE key file must be on a memory file system (tmpfs); "
            f"its directory is on {kind or 'a file system that could not be determined'}"
        )


# --- the pod key --------------------------------------------------------------------


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def b64url_decode(text: object) -> bytes:
    """Unpadded base64url, strict alphabet; ``E2EEError(malformed)`` otherwise."""
    if not isinstance(text, str) or not _B64URL_RE.match(text) or len(text) % 4 == 1:
        raise E2EEError(CODE_MALFORMED)
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise E2EEError(CODE_MALFORMED) from None


@dataclass(frozen=True)
class PodKey:
    """This pod's X25519 key. ``kid`` is the SHA-256 of its DER SubjectPublicKeyInfo, in hex."""

    private: X25519PrivateKey
    spki: bytes
    kid: str

    @classmethod
    def from_private(cls, private: X25519PrivateKey) -> PodKey:
        spki: Final = private.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        return cls(private, spki, hashlib.sha256(spki).hexdigest())

    @classmethod
    def from_raw(cls, raw: bytes) -> PodKey:
        return cls.from_private(X25519PrivateKey.from_private_bytes(raw))

    def keyset_entry(self, domain: str) -> dict[str, str]:
        """The ``keyset.e2ee_keys`` entry. Strings only: the keyset is hashed as JCS.

        ``domain`` and ``spki_sha256`` are the two fields every keyset entry has
        (a verifier refuses an entry without them); ``spki_sha256`` is the key id.
        """
        return {
            "domain": domain,
            "key_type": "x25519",
            "pkix_pubkey_b64url": b64url(self.spki),
            "purpose": VERSION,
            "spki_sha256": self.kid,
            "suite": SUITE,
        }


def generate_key_file(path: str) -> PodKey:
    """Make this container's key and write its 32 raw bytes to ``path``, mode 0600.

    A key from an earlier start of the container is replaced: a key lives as
    long as one container run. The file is created new and never through a
    link.
    """
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    private: Final = X25519PrivateKey.generate()
    raw: Final = private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    descriptor: Final = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        written = 0
        while written < len(raw):
            written += os.write(descriptor, raw[written:])
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return PodKey.from_private(private)


def read_key_file(path: str) -> PodKey:
    """The key in ``path``: a regular file of this user, mode 0600, 32 bytes; anything else is an error."""
    descriptor: Final = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info: Final = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise RuntimeError("the client E2EE key file must be a regular file of this user with mode 0600")
        raw: Final = os.read(descriptor, KEY_LEN + 1)
    finally:
        os.close(descriptor)
    if len(raw) != KEY_LEN:
        raise RuntimeError("the client E2EE key file must hold exactly 32 bytes")
    return PodKey.from_raw(raw)


_POD_KEY: PodKey | None = None


def pod_key() -> PodKey:
    """This pod's key, read once per process from the key file."""
    global _POD_KEY
    if _POD_KEY is None:
        path: Final = key_file()
        require_memory_backed(path)
        _POD_KEY = read_key_file(path)
    return _POD_KEY


def keyset_entry(domain: str) -> dict[str, str] | None:
    """The entry ``GET /v1/attestation?e2ee=1`` adds to the keyset; None when the feature is off."""
    if not enabled():
        return None
    return pod_key().keyset_entry(domain)


# --- the wire format ----------------------------------------------------------------


def _hkdf(key: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(key)


def pad(content: bytes, block: int = PAD_BLOCK) -> bytes:
    """``content || 0x80 || 0x00...`` up to the next multiple of ``block`` (ISO/IEC 7816-4)."""
    return content + b"\x80" + bytes(-(len(content) + 1) % block)


def unpad(padded: bytes) -> bytes:
    """The content before the last ``0x80``; every byte after it must be zero.

    The sender chooses how much it pads, so the zero bytes are read a piece at a
    time: one search over all of them would hold the interpreter lock as long as
    it takes. The copy of the content is one step.
    """
    for end in range(len(padded), 0, -SEARCH_PIECE):
        start = max(0, end - SEARCH_PIECE)
        rest = padded[start:end].rstrip(b"\x00")
        if rest:
            if not rest.endswith(b"\x80"):
                break
            return padded[: start + len(rest) - 1]
    raise E2EEError(CODE_DECRYPT)


def wrap_info(kid: str) -> bytes:
    """The HPKE ``info`` of one wrapped content key: it names the key it is wrapped to."""
    return (_INFO_WRAP + kid).encode("ascii")


def request_aad(method: str, path: str, ts: str) -> bytes:
    return f"{VERSION}\nrequest\n{method}\n{path}\n{ts}".encode("ascii")


def response_aad(seq: int, final: bool) -> bytes:
    return f"{VERSION}\nresponse\n{seq}\n{'final' if final else 'more'}".encode("ascii")


def record_nonce(iv: bytes, seq: int) -> bytes:
    """``iv`` XOR the record number as 12 big-endian bytes."""
    return bytes(a ^ b for a, b in zip(iv, seq.to_bytes(12, "big"), strict=True))


@dataclass(frozen=True)
class OpenedRequest:
    """A decrypted request. Its ``repr`` shows neither the plaintext nor the keys: it can reach a log."""

    plaintext: bytes = field(repr=False)
    content_key: bytes = field(repr=False)
    request_id: bytes = field(repr=False)
    expires: int


def _decode_ciphertext(text: bytes | memoryview) -> bytearray:
    """The ciphertext from its unpadded base64url, one piece at a time.

    Every byte outside the base64url alphabet is refused here (``_parse_document``
    refused ``+``, ``/`` and ``=`` before, and the length).
    A piece is ``DECODE_PIECE`` characters: decoding megabytes in one call would
    hold the interpreter lock for as long as it takes, and with it the event
    loop, also from a worker thread.
    """
    decoded: Final = bytearray()
    try:
        for at in range(0, len(text), DECODE_PIECE):
            piece = bytes(text[at : at + DECODE_PIECE]).translate(_FROM_URLSAFE)
            # Only the last piece is not whole groups of four characters.
            decoded += binascii.a2b_base64(piece + b"=" * (-len(piece) % 4), strict_mode=True)
    except (binascii.Error, ValueError):
        raise E2EEError(CODE_MALFORMED) from None
    return decoded


def parse_envelope(body: bytes) -> tuple[str, list[tuple[str, bytes]], bytes]:
    """``(ts, [(kid, wrapped key)], ciphertext)`` of a request document, or ``E2EEError``."""
    ts, recipients, text = _parse_document(body)
    return ts, recipients, bytes(_decode_ciphertext(text))


def _find(body: bytes, sign: bytes, start: int, end: int) -> int:
    """``body.find(sign, start, end)`` for a ``sign`` of one byte, one piece at a time.

    A search of megabytes in one call holds the interpreter lock until it is
    done, some milliseconds for 16 MiB, and with it the event loop.
    """
    for at in range(start, end, SEARCH_PIECE):
        found = body.find(sign, at, min(at + SEARCH_PIECE, end))
        if found >= 0:
            return found
    return -1


def _members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object whose member names are all different; the parser alone would keep the last."""
    members: Final = dict(pairs)
    if len(members) != len(pairs):
        raise E2EEError(CODE_MALFORMED)
    return members


def _parse_document(body: bytes) -> tuple[str, list[tuple[str, bytes]], memoryview]:
    """``(ts, [(kid, wrapped key)], ciphertext as base64url bytes)``: everything but the large decode.

    A document is opened before authentication, so what it can cost is bounded
    before the JSON parser sees any of it. A parser builds an object for every
    value: 16 MiB of ``{},{},`` is millions of them, hundreds of milliseconds
    in one call that cannot be interrupted. The bounds, each one pass over the
    bytes at the speed of a memory scan:

    - No backslash. No string of the format needs an escape, so every quote in
      a document delimits a string, and the strings are the pairs of quotes in
      order.
    - No more quotes than the largest valid document has; the search for them
      stops at the first one too many.
    - The longest string, when it is longer than any other string of the
      format can be, is the ciphertext. It is cut out, and the document
      without it is at most ``MAX_OUTSIDE``. Only that is parsed as JSON.

    Why the string cut out is the ciphertext and nothing else: the document
    parses with an empty string where it was, and after the checks below the
    only string of a document that can be empty is the value of ``ct`` (the
    member names are fixed and none is there twice, and ``v``, ``ts``, each
    ``kid`` and each ``wk`` are refused when empty). What was cut has no quote
    and no backslash, and the decoder refuses whatever is not base64url, so it
    is the value as JSON would have read it.
    """
    size: Final = len(body)
    if _find(body, b"\\", 0, size) >= 0:
        raise E2EEError(CODE_MALFORMED)
    # Each search runs at the speed of a memory scan and the searches together pass over the
    # document once (``bytes.count`` would read it byte by byte, several times slower).
    quotes: Final[list[int]] = []
    at = _find(body, b'"', 0, size)
    while at >= 0:
        if len(quotes) == _MAX_QUOTES:
            raise E2EEError(CODE_MALFORMED)
        quotes.append(at)
        at = _find(body, b'"', at + 1, size)
    if len(quotes) % 2:
        raise E2EEError(CODE_MALFORMED)
    start = end = 0
    for opening, closing in zip(quotes[::2], quotes[1::2], strict=True):
        if closing - opening - 1 > end - start:
            start, end = opening + 1, closing
    cut: Final = end - start > _LONGEST_OTHER_STRING
    if not cut:
        start = end = 0
    # Without a string to cut, every string is short and the ciphertext is one of them.
    if len(body) - (end - start) > MAX_OUTSIDE + (0 if cut else _LONGEST_OTHER_STRING):
        raise E2EEError(CODE_MALFORMED)
    try:
        document = json.loads((body[:start] + body[end:]).decode("ascii"), object_pairs_hook=_members)
    except (ValueError, RecursionError):  # not ASCII, not JSON, or nested too deep
        raise E2EEError(CODE_MALFORMED) from None
    if not isinstance(document, dict) or not isinstance(document.get("v"), str):
        raise E2EEError(CODE_MALFORMED)
    if document["v"] != VERSION:
        raise E2EEError(CODE_VERSION)
    if document.keys() != _ENVELOPE_KEYS:
        raise E2EEError(CODE_MALFORMED)
    ts: Final = document["ts"]
    entries: Final = document["recipients"]
    if not isinstance(ts, str) or not _TS_RE.match(ts):
        raise E2EEError(CODE_MALFORMED)
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_RECIPIENTS:
        raise E2EEError(CODE_MALFORMED)
    recipients: Final[list[tuple[str, bytes]]] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != _RECIPIENT_KEYS:
            raise E2EEError(CODE_MALFORMED)
        kid = entry["kid"]
        if not isinstance(kid, str) or not _KID_RE.match(kid):
            raise E2EEError(CODE_MALFORMED)
        wrapped = b64url_decode(entry["wk"])
        if len(wrapped) != WRAPPED_LEN:
            raise E2EEError(CODE_MALFORMED)
        recipients.append((kid, wrapped))
    if len({kid for kid, _ in recipients}) != len(recipients):
        raise E2EEError(CODE_MALFORMED)
    value: Final = document["ct"]
    if not isinstance(value, str):
        raise E2EEError(CODE_MALFORMED)
    if cut:
        if value:
            raise E2EEError(CODE_MALFORMED)  # the long string was not the ciphertext
        holder = body
    else:
        holder, start, end = value.encode("ascii"), 0, len(value)
        if len(body) - end > MAX_OUTSIDE:
            raise E2EEError(CODE_MALFORMED)
    if (
        end - start < _MIN_CIPHERTEXT_TEXT
        or (end - start) % 4 == 1
        or any(_find(holder, sign, start, end) >= 0 for sign in (b"+", b"/", b"="))
    ):
        raise E2EEError(CODE_MALFORMED)
    return ts, recipients, memoryview(holder)[start:end]


def open_request(body: bytes | list[bytes], key: PodKey, *, method: str, path: str, now: float) -> OpenedRequest:
    """Decrypt a request document with this pod's key, or raise the refusal that applies.

    ``body`` may be the list of chunks as they arrived. The list is emptied
    here and each large intermediate is dropped as soon as the next one exists,
    so a large document is not held several times over. Joining the chunks is
    one step, as long as the list: the caller keeps the list short (the
    middleware reads a body into pieces of ``READ_PIECE`` or more). The time and
    the key are checked, and the content key unwrapped, before the ciphertext is
    decoded.

    This runs in a worker thread for a large document, so no step of it may
    hold the interpreter lock for long: see ``_parse_document`` and
    ``_decode_ciphertext``.
    """
    if isinstance(body, list):
        chunks: Final = body
        body = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        chunks.clear()
    ts, recipients, text = _parse_document(body)
    del body
    sent: Final = int(ts)
    if abs(sent - now) > MAX_SKEW_S:
        raise E2EEError(CODE_STALE)
    wrapped: Final = next((blob for kid, blob in recipients if kid == key.kid), None)
    if wrapped is None:
        raise E2EEError(CODE_KEY_UNKNOWN)
    try:
        content_key = _HPKE.decrypt(wrapped, key.private, info=wrap_info(key.kid))
    except Exception:  # noqa: BLE001 - one refusal for every way an unwrap fails
        raise E2EEError(CODE_DECRYPT) from None
    if len(content_key) != KEY_LEN:
        raise E2EEError(CODE_DECRYPT)
    ciphertext = _decode_ciphertext(text)
    del text
    try:
        padded = AESGCM(_hkdf(content_key, _ZERO_SALT, _INFO_REQUEST_KEY, 32)).decrypt(
            _hkdf(content_key, _ZERO_SALT, _INFO_REQUEST_IV, 12), ciphertext, request_aad(method, path, ts)
        )
    except InvalidTag:
        raise E2EEError(CODE_DECRYPT) from None
    del ciphertext
    plaintext: Final = unpad(padded)
    del padded
    return OpenedRequest(
        plaintext,
        content_key,
        _hkdf(content_key, _ZERO_SALT, _INFO_REQUEST_ID, 16),
        sent + MAX_SKEW_S + 1,
    )


def _open_in_thread(chunks: list[bytes], key: PodKey, *, method: str, path: str, now: float) -> OpenedRequest | str:
    """``open_request`` as the worker thread runs it: a refusal comes back as its code, not raised.

    An exception carries its traceback, and the traceback the frames of the
    opening with the document in them. Handed to the event loop it would keep a
    refused document in memory for as long as anything holds the exception, and
    held by the frame that waits for it, until the garbage collector next runs.
    The code holds nothing.
    """
    try:
        return open_request(chunks, key, method=method, path=path, now=now)
    except E2EEError as refusal:
        return refusal.code
    finally:
        chunks.clear()


class ResponseSealer:
    """Encrypts the records of one response, in order, each under its own nonce."""

    def __init__(self, content_key: bytes, salt: bytes) -> None:
        if len(content_key) != KEY_LEN or len(salt) != 32:
            raise ValueError("content key and salt are 32 bytes each")
        self.salt: Final = salt
        self._aead: Final = AESGCM(_hkdf(content_key, salt, _INFO_RESPONSE_KEY, 32))
        self._iv: Final = _hkdf(content_key, salt, _INFO_RESPONSE_IV, 12)
        self._seq = 0
        self._finished = False

    def record(self, content: bytes, *, final: bool = False) -> bytes:
        if self._finished:
            raise RuntimeError("the final record of this response was already made")
        seq: Final = self._seq
        self._seq += 1
        self._finished = final
        return self._aead.encrypt(record_nonce(self._iv, seq), pad(content), response_aad(seq, final))


def open_record(content_key: bytes, salt: bytes, seq: int, final: bool, record: bytes) -> bytes:
    """The client's side of ``ResponseSealer.record`` (used by the start self-test)."""
    aead: Final = AESGCM(_hkdf(content_key, salt, _INFO_RESPONSE_KEY, 32))
    iv: Final = _hkdf(content_key, salt, _INFO_RESPONSE_IV, 12)
    try:
        return unpad(aead.decrypt(record_nonce(iv, seq), record, response_aad(seq, final)))
    except InvalidTag:
        raise E2EEError(CODE_DECRYPT) from None


def seal_request(
    plaintext: bytes, keys: Mapping[str, X25519PublicKey], *, method: str, path: str, ts: str, content_key: bytes
) -> bytes:
    """The client's side of ``open_request`` (used by the start self-test)."""
    recipients: Final = [
        {"kid": kid, "wk": b64url(_HPKE.encrypt(content_key, public, info=wrap_info(kid)))}
        for kid, public in keys.items()
    ]
    ciphertext: Final = AESGCM(_hkdf(content_key, _ZERO_SALT, _INFO_REQUEST_KEY, 32)).encrypt(
        _hkdf(content_key, _ZERO_SALT, _INFO_REQUEST_IV, 12), pad(plaintext), request_aad(method, path, ts)
    )
    return json.dumps(
        {"v": VERSION, "ts": ts, "recipients": recipients, "ct": b64url(ciphertext)}, separators=(",", ":")
    ).encode("ascii")


def self_test() -> None:
    """One request and one two-record response through the wire code, with a throwaway key."""
    key: Final = PodKey.from_private(X25519PrivateKey.generate())
    other: Final = PodKey.from_private(X25519PrivateKey.generate())
    content_key: Final = os.urandom(KEY_LEN)
    plaintext: Final = b'{"model":"self-test","messages":[]}'
    method, path = next(iter(ROUTES))
    now: Final = 1_800_000_000
    document: Final = seal_request(
        plaintext,
        {other.kid: other.private.public_key(), key.kid: key.private.public_key()},
        method=method,
        path=path,
        ts=str(now),
        content_key=content_key,
    )
    opened: Final = open_request(document, key, method=method, path=path, now=now)
    if opened.plaintext != plaintext or opened.content_key != content_key:
        raise RuntimeError("client E2EE self-test: the request did not decrypt to its plaintext")
    for wrong in (
        lambda: open_request(document, key, method=method, path=path + "/x", now=now),
        lambda: open_request(document, key, method=method, path=path, now=now + MAX_SKEW_S + 1),
        lambda: open_request(document, PodKey.from_private(X25519PrivateKey.generate()), method=method, path=path, now=now),
    ):
        try:
            wrong()
        except E2EEError:
            continue
        raise RuntimeError("client E2EE self-test: a request that must be refused was accepted")
    salt: Final = os.urandom(32)
    sealer: Final = ResponseSealer(content_key, salt)
    first, last = sealer.record(b"meta"), sealer.record(b"body", final=True)
    if open_record(content_key, salt, 0, False, first) != b"meta" or open_record(content_key, salt, 1, True, last) != b"body":
        raise RuntimeError("client E2EE self-test: the response did not decrypt to its plaintext")
    try:
        open_record(content_key, salt, 1, False, last)
    except E2EEError:
        return
    raise RuntimeError("client E2EE self-test: a final record was accepted as a middle one")


# --- replay -------------------------------------------------------------------------


class SeenRequests:
    """Request ids seen by this process, each kept until its request time leaves the window.

    A request is recorded when it decrypts, before authentication, and stays
    whatever its outcome: a document is accepted once per process. Anyone can
    seal a document, so the record is bounded: when it is full of live entries
    the oldest goes, and its request could then run once more in its window
    (the answer stays unreadable without the content key).
    """

    def __init__(self, capacity: int = REPLAY_ENTRIES) -> None:
        self._capacity: Final = capacity
        self._seen: Final[OrderedDict[bytes, int]] = OrderedDict()
        self._purged_at = float("-inf")

    def add(self, request_id: bytes, expires: int, now: float) -> bool:
        """Record ``request_id``; False when it is already there (a replay)."""
        if self._seen.get(request_id, 0) > now:
            return False
        if len(self._seen) >= self._capacity:
            # The whole record is read at most once a second, however many requests arrive.
            if now - self._purged_at >= 1:
                self._purged_at = now
                for stale in [rid for rid, until in self._seen.items() if until <= now]:
                    del self._seen[stale]
            while len(self._seen) >= self._capacity:
                self._seen.popitem(last=False)
        self._seen[request_id] = expires
        self._seen.move_to_end(request_id)
        return True

    def __len__(self) -> int:
        return len(self._seen)


# --- ASGI middleware ----------------------------------------------------------------


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes | None:
    for key, value in headers:
        if key.lower() == name:
            return value
    return None


def _route_path(scope: Mapping[str, Any]) -> str:
    """The path the router matches: ``root_path`` removed, repeated slashes collapsed."""
    path = scope.get("path") or ""
    root: Final = scope.get("root_path") or ""
    if root and path.startswith(root):
        path = path[len(root) :]
    return re.sub(r"/{2,}", "/", path) or "/"


async def _is_not_kept(scope: dict[str, Any], plaintext: bytes) -> bool:
    """True for a Responses request that plainly says that its answer is not to be kept.

    LiteLLM's own reader reads the body, and leaves what it read in ``scope``. The proxy is
    given the same scope and takes it from there, as it does between its own two reads of a
    plain request. So the rule judges the very members LiteLLM will act on, with no second
    parser to disagree with it, and a body is parsed once, as on the plain route: this runs
    before the API key is checked, where a second parse would be work for anyone who asks.
    """
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from starlette.requests import Request

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": plaintext, "more_body": False}

    try:
        body: Final = await read_request_body(Request(scope, receive))
    except Exception:  # noqa: BLE001  # a body LiteLLM refuses says nothing plainly
        # A body refused for a list with too many entries is refused again when the application reads it, in
        # the words of that refusal: the application answers it, and nothing of it reaches a provider.
        return kubetee_request_entries.is_refused(scope)
    return REWRITING_MEMBERS.isdisjoint(body) and body.get("store") is False and not body.get("background")


async def _refuse_to_store(scope: Any, receive: Any, send: Any) -> None:
    """Stands in for the application when a provider would keep the answer of an encrypted request."""
    _LOG.info("kubetee_client_e2ee refused code=%s", CODE_STORE)
    body: Final = json.dumps({"error": STORE_ERROR}, separators=(",", ":")).encode("ascii")
    await send({"type": "http.response.start", "status": 400, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _media_type(headers: list[tuple[bytes, bytes]]) -> str:
    value: Final = _header(headers, b"content-type") or b""
    return value.split(b";", 1)[0].strip().lower().decode("latin-1")


class ClientE2EEMiddleware:
    """Decrypt a ``kubetee-e2ee/1`` request, run the application on it, encrypt the answer."""

    def __init__(
        self,
        app: Any,
        *,
        key: Callable[[], PodKey] = pod_key,
        attest: Attest | None = None,
        wrap_inner: Callable[[Any], Any] | None = None,
        clock: Callable[[], float] = time.time,
        rng: Callable[[int], bytes] = os.urandom,
        seen: SeenRequests | None = None,
        max_envelope: int = MAX_ENVELOPE,
    ) -> None:
        self.app = app

        async def mapped(scope: dict[str, Any], receive: Any, send: Any) -> None:
            # A request that came through btauth/1: LiteLLM's refusal of the injected key or of its
            # budget becomes ``402 insufficient_balance`` here, on the plaintext, as for a plain call.
            mapper: Final = scope.get(BTAUTH_MAPPER)
            await app(scope, receive, mapper(send) if callable(mapper) else send)

        # Error text is cleaned on the plaintext, before it is encrypted: around the application and
        # around that mapping, in the order a plain request meets them.
        self.inner: Final = wrap_inner(mapped) if wrap_inner is not None else mapped
        self._openers: Final = asyncio.Semaphore(OFF_LOOP_OPENERS)
        # The bytes of the documents nobody reserved memory for that are in the worker thread or wait for it.
        self._unreserved = 0
        self.key: Final = key
        self.attest: Final = attest
        self.clock: Final = clock
        self.rng: Final = rng
        self.seen: Final = seen if seen is not None else SeenRequests()
        self.max_envelope: Final = max_envelope

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers: Final = [(bytes(k), bytes(v)) for k, v in scope.get("headers") or []]
        if _media_type(headers) != CONTENT_TYPE:
            await self.app(scope, receive, send)
            return
        accepted: Final = await self._accept(scope, headers, receive)
        if isinstance(accepted, str):
            # Nothing of the request is held here: its document went with the frames that read it.
            # This matters for ``kubetee_e2ee_key_unknown``, whose answer waits for an attestation.
            await self._refuse(accepted, headers, send, scope)
            return
        key, opened = accepted
        inner_headers: Final = [
            (k, v)
            for k, v in headers
            if k.lower() not in (b"content-type", b"content-length", b"accept-encoding", b"transfer-encoding")
            and not k.lower().startswith(MARK_HEADER)
        ]
        inner_headers.append((b"content-type", b"application/json"))
        inner_headers.append((b"content-length", str(len(opened.plaintext)).encode("ascii")))
        delivered = False

        async def plaintext_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": opened.plaintext, "more_body": False}
            return await receive()

        responder: Final = _EncryptedResponse(
            send, ResponseSealer(opened.content_key, self.rng(32)), key.kid, lambda: _own_answer(scope)
        )
        inner_scope: Final = {**scope, "headers": inner_headers, "query_string": b""}
        kept: Final = _route_path(scope) == STORING_PATH and not await _is_not_kept(inner_scope, opened.plaintext)
        application: Final = _refuse_to_store if kept else self.inner
        await application(inner_scope, plaintext_receive, responder)

    async def _accept(
        self, scope: Mapping[str, Any], headers: list[tuple[bytes, bytes]], receive: Any
    ) -> tuple[PodKey, OpenedRequest] | str:
        """Read and open the request: the key that opened it and what it holds, or the code of its refusal.

        A refusal leaves here as its code and is answered by the caller. The
        exception that carried it ends with this frame, and with it the traceback
        that holds the frames of the opening and the document in them: answered
        from inside the ``except`` block, a refused document would stay in memory
        for as long as its answer takes.
        """
        method: Final = str(scope.get("method", ""))
        path: Final = _route_path(scope)
        try:
            if (method, path) not in ROUTES:
                raise E2EEError(CODE_ROUTE)
            if scope.get("query_string"):
                # On some routes a query can name the model (and the API version): nothing
                # outside the ciphertext may change what the request asks for.
                raise E2EEError(CODE_MALFORMED)
            if (_header(headers, b"content-encoding") or b"identity").strip().lower() != b"identity":
                # A content encoding the proxy undoes is gone before this layer (its decompression
                # middleware sits outside and removes the header); one that is still here was not undone.
                raise E2EEError(CODE_MALFORMED)
            chunks, size = await self._read(headers, receive)
            key = self.key()
            opened = await self._open(chunks, size, key, method, path)
            # What the content takes in memory shows only now. This comes before the request is
            # recorded, so that one without room can be sent again, and before anything parses it.
            no_room = await kubetee_request_size.room_for(opened.plaintext)
            if no_room is not None:
                raise E2EEError(CODE_BUSY if no_room.status == 503 else CODE_TOO_LARGE)
            # The clock is read again here, after the opening, and this one reading decides both
            # what follows: whether the request is still inside its window, and what the record
            # holds. ``open_request`` already refused a request that was outside the window when
            # its opening began. Opening a large document takes time (it may wait for the worker
            # thread), and the record keeps a request only until ``expires``: a request that was
            # fresh when its opening began and is past its window now would find the record of
            # its first run gone. It is refused as stale instead.
            now = self.clock()
            if now >= opened.expires:
                raise E2EEError(CODE_STALE)
            if not self.seen.add(opened.request_id, opened.expires, now):
                raise E2EEError(CODE_REPLAY)
            return key, opened
        except E2EEError as refusal:
            return refusal.code

    def _count(self, size: int) -> int:
        """What a document of ``size`` bytes adds to the line, or the refusal when that is too much.

        Nothing below the size that goes to the worker thread, and nothing above the
        size from which its memory is reserved outside this layer.
        """
        counted: Final = size if OFF_LOOP_FROM <= size <= UNRESERVED_UP_TO else 0
        if self._unreserved + counted > UNRESERVED_TOTAL:
            raise E2EEError(CODE_BUSY)
        return counted

    async def _open(self, chunks: list[bytes], size: int, key: PodKey, method: str, path: str) -> OpenedRequest:
        if size < OFF_LOOP_FROM:
            return open_request(chunks, key, method=method, path=path, now=self.clock())
        try:
            counted: Final = self._count(size)
        except E2EEError:
            chunks.clear()
            raise
        self._unreserved += counted
        try:
            await self._openers.acquire()
        except BaseException:
            self._unreserved -= counted
            raise
        try:
            work = asyncio.get_running_loop().run_in_executor(
                None, functools.partial(_open_in_thread, chunks, key, method=method, path=path, now=self.clock())
            )
        except BaseException as failure:
            # No thread took the document: the process is at a limit of threads or of memory, or it
            # is stopping. Nothing is attached yet that would give the place and the thread back, so
            # they are given back here. The executor may still hold the call and run it later, for
            # nobody: it then finds an empty list.
            chunks.clear()
            self._unreserved -= counted
            self._openers.release()
            if not isinstance(failure, Exception):
                raise
            _LOG.error("kubetee_client_e2ee no thread for a large document: %s", type(failure).__name__)
            raise E2EEError(CODE_BUSY) from None
        # A thread cannot be stopped. If this request is cancelled while its document is in the
        # thread, the document stays counted and the thread stays taken until the work is done.
        work.add_done_callback(functools.partial(self._opened, counted))
        try:
            opened = await asyncio.shield(work)
        except asyncio.CancelledError:
            # The memory reserved for a large document is given back when its request ends, so the
            # request ends when the thread has let go of it. The shield is for a scope of anyio, which
            # cancels until the task has ended; a second cancellation of the task itself does not wait.
            with anyio.CancelScope(shield=True):
                await asyncio.wait({work})
            raise
        finally:
            # The future keeps what the thread raised, if it raised. Held by this frame it would
            # make a cycle with the traceback, which only the garbage collector ends.
            del work
        if isinstance(opened, str):
            raise E2EEError(opened)
        return opened

    def _opened(self, counted: int, work: asyncio.Future[OpenedRequest | str]) -> None:
        self._unreserved -= counted
        self._openers.release()
        if not work.cancelled():
            work.exception()  # read here, so that a refusal nobody waits for any more is not logged

    async def _read(self, headers: list[tuple[bytes, bytes]], receive: Any) -> tuple[list[bytes], int]:
        declared: Final = _header(headers, b"content-length")
        if declared is not None and declared.isdigit():
            if int(declared) > self.max_envelope:
                raise E2EEError(CODE_TOO_LARGE)
            # One that finds no room is refused before it is read; it is checked again when it is here.
            self._count(int(declared))
        # Of two pieces that follow each other in ``chunks``, one is of ``READ_PIECE`` or more:
        # there are at most twice as many pieces as the body has ``READ_PIECE``, and one.
        chunks: Final[list[bytes]] = []
        small: Final = bytearray()
        size = 0
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                raise E2EEError(CODE_MALFORMED)
            chunk = message.get("body", b"") or b""
            size += len(chunk)
            if size > self.max_envelope:
                raise E2EEError(CODE_TOO_LARGE)
            if len(chunk) < READ_PIECE:
                small += chunk
            if small and (len(small) >= READ_PIECE or len(chunk) >= READ_PIECE or not message.get("more_body", False)):
                chunks.append(bytes(small))
                small.clear()
            if len(chunk) >= READ_PIECE:
                chunks.append(chunk)
            if not message.get("more_body", False):
                return chunks, size

    async def _refuse(
        self, code: str, headers: list[tuple[bytes, bytes]], send: Any, scope: Mapping[str, Any] | None = None
    ) -> None:
        status, text = REFUSALS[code]
        document: Final[dict[str, Any]] = {
            "error": {"message": text, "type": "kubetee_e2ee_error", "param": None, "code": code}
        }
        if code == CODE_STALE:
            document["server_time"] = str(int(self.clock()))
        if code == CODE_KEY_UNKNOWN:
            document.update(await self._own_attestation(headers))
        _LOG.info("kubetee_client_e2ee refused code=%s", code)
        encoded: Final = json.dumps(document, separators=(",", ":")).encode("utf-8")
        if scope is not None:
            # Fixed text and this instance's attestation: nothing for the error text middleware to
            # clean, and its buffer would replace an attestation larger than it.
            _own_answer(scope)
        answer_headers: Final = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(encoded)).encode("ascii")),
            (b"cache-control", b"no-store"),
            (ERROR_HEADER, code.encode("ascii")),
        ]
        if code == CODE_BUSY:
            answer_headers.append((b"retry-after", BUSY_RETRY_AFTER))
        await send({"type": "http.response.start", "status": status, "headers": answer_headers})
        await send({"type": "http.response.body", "body": encoded, "more_body": False})

    async def _own_attestation(self, headers: list[tuple[bytes, bytes]]) -> dict[str, Any]:
        """This pod's attestation with its E2EE key, bound to the nonce the request carries."""
        nonce: Final = (_header(headers, NONCE_HEADER) or b"").decode("latin-1").strip()
        if not _NONCE_RE.match(nonce):
            return {"attestation_error": "send X-KubeTEE-E2EE-Nonce (64 hex characters) to get this instance's attestation"}
        if self.attest is None:
            return {"attestation_error": "attestation unavailable"}
        try:
            payload = await self.attest(nonce.lower())
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the cause stays out of the answer and the log
            payload = None
        if not isinstance(payload, Mapping):
            return {"attestation_error": "attestation unavailable"}
        return {"attestation": payload}


def _own_answer(scope: Mapping[str, Any]) -> None:
    """Tell the error text middleware outside this layer that the answer of this request is this layer's.

    It is either encrypted (its error text was cleaned inside, on the plaintext)
    or one of this layer's refusals. The mark is an object the error text
    middleware put on the scope; only code in this process can reach it.
    """
    mark: Final = scope.get(kubetee_error_text.LAYER_ANSWER)
    if isinstance(mark, kubetee_error_text.LayerAnswer):
        mark.own = True


class _EncryptedResponse:
    """The ``send`` of one encrypted request: everything the application sends leaves encrypted."""

    def __init__(self, send: Any, sealer: ResponseSealer, kid: str, own_answer: Callable[[], None] = lambda: None) -> None:
        self._send: Final = send
        self._sealer: Final = sealer
        self._kid: Final = kid
        self._own_answer: Final = own_answer
        self._stream = False
        self._start: dict[str, Any] | None = None
        self._meta = b""
        self._body: Final[list[bytes]] = []
        self._done = False

    def _document(self, **members: str) -> dict[str, str]:
        return {"v": VERSION, "kid": self._kid, "salt": b64url(self._sealer.salt), **members}

    @staticmethod
    def _event(document: Mapping[str, str]) -> bytes:
        return b"data: " + json.dumps(document, separators=(",", ":")).encode("ascii") + b"\n\n"

    async def __call__(self, message: dict[str, Any]) -> None:
        kind: Final = message.get("type")
        if kind == "http.response.start":
            await self._on_start(message)
        elif kind == "http.response.body":
            await self._on_body(message)
        else:
            # Trailers, a file path, an early hint: nothing of the application
            # leaves this request in clear.
            raise RuntimeError("an encrypted response carries a start and body chunks only")

    async def _on_start(self, message: dict[str, Any]) -> None:
        if self._start is not None:
            raise RuntimeError("an encrypted response has one start")
        status: Final = int(message.get("status", 200))
        sealed: Final[dict[str, str]] = {}
        clear: Final[list[tuple[bytes, bytes]]] = []
        content_type = b""
        for raw_name, raw_value in message.get("headers") or []:
            name, value = bytes(raw_name).lower(), bytes(raw_value)
            if name == b"content-type":
                content_type = value
            elif name in _FRAMING_HEADERS or name.startswith(MARK_HEADER):
                continue
            else:
                in_clear = name in CLEAR_HEADERS or name.startswith(CLEAR_HEADER_PREFIXES)
                if in_clear:
                    clear.append((name, value))
                if not in_clear or name in SEALED_COPIES:
                    # A header sent twice is kept as one value, as HTTP joins it.
                    text = value.decode("latin-1")
                    key = name.decode("latin-1")
                    sealed[key] = f"{sealed[key]}, {text}" if key in sealed else text
        self._stream = content_type.split(b";", 1)[0].strip().lower() == b"text/event-stream"
        # ``kid`` is repeated outside the records for routing; this one is authenticated.
        meta: Final = {
            "status": status,
            "content_type": content_type.decode("latin-1"),
            "headers": sealed,
            "kid": self._kid,
        }
        self._meta = self._sealer.record(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        clear.append((MARK_HEADER, VERSION.encode("ascii")))
        clear.append((KID_HEADER, self._kid.encode("ascii")))
        if self._stream:
            clear.append((b"content-type", content_type))
            self._start = {**message, "headers": clear}
            self._own_answer()
            await self._send(self._start)
            await self._send(
                {
                    "type": "http.response.body",
                    "body": self._event({"t": "start", **self._document(meta=b64url(self._meta))}),
                    "more_body": True,
                }
            )
        else:
            clear.append((b"content-type", CONTENT_TYPE.encode("ascii")))
            self._start = {**message, "headers": clear}

    async def _on_body(self, message: dict[str, Any]) -> None:
        if self._start is None or self._done:
            raise RuntimeError("an encrypted response body needs a start and ends once")
        chunk: Final = message.get("body", b"") or b""
        more: Final = bool(message.get("more_body", False))
        if not self._stream:
            self._body.append(chunk)
            if more:
                return
            self._done = True
            record = self._sealer.record(b"".join(self._body), final=True)
            self._body.clear()
            # The document up to its last value, the record: that value is encoded and sent in pieces.
            document = self._document(meta=b64url(self._meta), data="")
            head, tail = json.dumps(document, separators=(",", ":")).encode("ascii")[:-2], b'"}'
            size = len(head) + -(-len(record) * 4 // 3) + len(tail)
            headers = [*self._start["headers"], (b"content-length", str(size).encode("ascii"))]
            self._own_answer()
            await self._send({**self._start, "headers": headers})
            for at in range(0, len(record), ENCODE_PIECE):
                last = at + ENCODE_PIECE >= len(record)
                text = base64.urlsafe_b64encode(memoryview(record)[at : at + ENCODE_PIECE]).rstrip(b"=")
                body = (b"" if at else head) + text + (tail if last else b"")
                await self._send({"type": "http.response.body", "body": body, "more_body": not last})
                if not last:
                    await asyncio.sleep(0)
            return
        for at in range(0, len(chunk), ENCODE_PIECE):
            if at:
                await asyncio.sleep(0)
            event = self._event({"t": "data", "d": b64url(self._sealer.record(chunk[at : at + ENCODE_PIECE]))})
            await self._send({"type": "http.response.body", "body": event, "more_body": True})
        if not more:
            self._done = True
            event = self._event({"t": "end", "d": b64url(self._sealer.record(b"", final=True))})
            await self._send({"type": "http.response.body", "body": event, "more_body": False})


# --- installation -------------------------------------------------------------------


async def _attest(nonce: str) -> Mapping[str, Any] | None:
    import kubetee_attestation

    return await kubetee_attestation.get_attestation_payload(nonce, e2ee=True)


def install(app: Any) -> bool:
    """Put the middleware innermost on ``app`` when the feature is on; True when it is there."""
    if not enabled():
        return False
    if getattr(app.state, _STATE_FLAG, False):
        return True
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the client E2EE middleware after the application has started")
    from starlette.middleware import Middleware

    kubetee_error_text.accept_layer_answers()
    # Appended, so innermost: btauth/1 (added with add_middleware, at the front)
    # and the error text middleware (kept first) stay outside it.
    app.user_middleware.append(
        Middleware(ClientE2EEMiddleware, attest=_attest, wrap_inner=kubetee_error_text.ErrorTextMiddleware)
    )
    setattr(app.state, _STATE_FLAG, True)
    return True


def assert_installed(app: Any | None = None) -> str:
    """Fail unless the application matches the setting; returns one line for the start log."""
    if app is None:
        module = sys.modules.get(PROXY_MODULE)
        if module is None:
            raise RuntimeError("the client E2EE middleware is checked after the proxy is imported")
        app = module.app
    classes: Final = [middleware.cls for middleware in app.user_middleware]
    if not enabled():
        if ClientE2EEMiddleware in classes or getattr(app.state, _STATE_FLAG, False):
            raise RuntimeError(f"the client E2EE middleware is installed although {MODE_ENV} is not on")
        return "client E2EE off"
    if getattr(app.state, _STATE_FLAG, False) is not True or classes.count(ClientE2EEMiddleware) != 1:
        raise RuntimeError("the client E2EE middleware is not installed on this application")
    position: Final = classes.index(ClientE2EEMiddleware)
    outside: Final = {cls.__name__ for cls in classes[:position]}
    if "ErrorTextMiddleware" not in outside:
        raise RuntimeError("the client E2EE middleware must sit inside the error text middleware")
    if kubetee_request_size.RequestSizeMiddleware.__name__ not in outside:
        raise RuntimeError("the client E2EE middleware must sit inside the request size middleware")
    if any(cls.__name__ == "GammaHotkeyMiddleware" for cls in classes[position + 1 :]):
        raise RuntimeError("the client E2EE middleware must sit inside btauth/1")
    import kubetee_attestation

    if "e2ee" not in inspect.signature(kubetee_attestation.get_attestation_payload).parameters:
        raise RuntimeError("the attestation route cannot list the client E2EE key")
    self_test()
    return f"client E2EE on, key {pod_key().kid}"


class _InstallAfterImport(importlib.abc.MetaPathFinder):
    """Run ``install(module.app)`` right after ``module_name`` executes (see kubetee_error_text)."""

    def __init__(self, module_name: str) -> None:
        self.module_name = module_name

    def _later_spec(self, fullname: str, path: Any, target: Any) -> importlib.machinery.ModuleSpec | None:
        finders: Final = list(sys.meta_path)
        later: Final = finders[finders.index(self) + 1 :] if self in finders else finders
        for finder in later:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                return spec
        return None

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.module_name:
            return None
        spec: Final = self._later_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        loader: Final = spec.loader
        execute: Final = loader.exec_module
        finder: Final = self

        def exec_module(module: Any) -> None:
            execute(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            install(module.app)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def install_on_import(module_name: str = PROXY_MODULE) -> None:
    """Install on ``module_name``'s ``app`` now if it is imported, else right after its import.

    Nothing is registered when the feature is off.
    """
    if not enabled():
        return
    module: Final = sys.modules.get(module_name)
    if module is not None:
        install(module.app)
        return
    if not any(
        isinstance(finder, _InstallAfterImport) and finder.module_name == module_name for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _InstallAfterImport(module_name))


def main() -> int:
    """``python -m kubetee_client_e2ee``: make this container's key when the feature is on."""
    if not enabled():
        return 0
    path: Final = key_file()
    require_memory_backed(path)
    key: Final = generate_key_file(path)
    self_test()
    print(f"kubetee: client E2EE key made in the guest, key id {key.kid}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
