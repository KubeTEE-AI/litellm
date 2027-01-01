# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""End-to-end encryption to Chutes instances for the gateway's Chutes TEE rows.

One setting, ``KUBETEE_CHUTES_E2EE``, three states:

- ``off`` (default, also when unset): the Chutes client is built exactly as before and no request is changed.
  What this module still does, all of it without a request to any host: importing it (and
  ``kubetee_chutes_evidence``) builds one TLS context from the CA bundle and registers three Prometheus counter
  families and a histogram, which stay at zero; the entrypoint's start check (``assert_installed``) builds one async and one
  sync Chutes client, reads their transport classes and closes them; the row guard asks ``http_client`` once
  per Chutes client it builds and ``response_headers`` once per response, and both answer with nothing. No
  guard of this module is installed.
- ``record``: a chat or text completion on a Chutes row tagged ``tee`` is encrypted to the key of one instance
  and sent through ``POST https://api.chutes.ai/e2e/invoke``. The evidence check of that key
  (``kubetee_chutes_evidence``) is counted and logged and does not decide anything.
- ``enforce``: the same, and a request is only ever encrypted to an instance key whose evidence check passed.
  With no such key the request fails.

**No request waits for evidence while an instance that passed is known.** In ``record`` and ``enforce`` the proxy
app checks the instances of its Chutes chat rows from its start on, beside the requests (``Ahead``,
``install_checks_ahead``); in ``enforce`` it is ready after the first checks, or ``START_LIMIT``. A request in
``enforce`` takes an admitted instance at once: where the nonces at hand are all of other instances, discovery is
asked again, ``MAX_TURNS`` times at the most, and no check of another instance is waited for. Only with no
admitted instance of the chute known, or where those answers name none of them, does it wait for a check: up to
``ROUTE_AWAY_WAIT`` where a row of another provider comes after this one, else up to ``EVIDENCE_WAIT``.
``record`` never waits.

The evidence check has three settings of its own, read in ``record`` and ``enforce`` and checked at start
(``kubetee_chutes_evidence`` says what each one means):

- ``KUBETEE_CHUTES_MIN_VM_VERSION`` (default 1.6.0): the lowest Chutes VM image admitted. A value below 1.6.0
  refuses the start unless the next setting is on.
- ``KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY`` (default off): admit instances on a VM image below 1.6.0, whose quote
  names no chute. Logged at start; each such admission is counted as ``admitted_platform_only``.
- ``KUBETEE_CHUTES_MEASUREMENTS_MAX_AGE_SECONDS`` (default 900): how old Chutes' measurement list may be when
  an instance is admitted, and how long an admission counts without a newer list that still has its
  measurement.

**``record`` is not a passive mode.** Only the evidence check is recorded without deciding; the transport is
switched exactly as in ``enforce``. Turning ``record`` on changes, for every Chutes row tagged ``tee``:

- ``/v1/chat/completions`` and ``/v1/completions`` leave through ``api.chutes.ai/e2e/invoke`` instead of
  ``llm.chutes.ai``, and a failure of the encrypted route is a failure of that row;
- embeddings, images, audio and the pass-through routes are refused by that row with a 400;
- ``/v1/responses`` and ``/v1/messages`` are refused by that row with a 400 unless LiteLLM serves them through
  chat completions: ``use_chat_completions_api: true`` on the row does that for both (below);
- the upstream's own error text of a 4xx is replaced by a fixed text.

**What a refusal does next.** In ``record`` and ``enforce`` there is no way back to the plain route: a failed
step raises a provider error with ``x-should-retry: false``, which stops the OpenAI client's own retries.
It does not stop LiteLLM's router. Where the model group has a row at a higher ``order``, the router sends the
same request there, after a 4xx as after a 5xx, in both states; that row's own trust rules then apply, and the
request never returns to Chutes in plain. So a request ``enforce`` refuses is served by the next provider, a
call the row does not carry skips it, and a client sees the refusal only where the group has no further row. A row that keeps failing with a 5xx enters LiteLLM's cooldown and is skipped for that
time. The gate for turning ``record`` on in an environment is therefore: every client of those rows uses the
carried routes, or the group has a next provider that may serve the others.

Which calls are carried (``install_guards``, ``record`` and ``enforce`` only): chat completions and text
completions, streamed or not, and the Responses API and ``/v1/messages`` where LiteLLM makes chat completions
of them. LiteLLM sends ``/v1/messages`` to the Responses API by default, so the row field
``use_chat_completions_api: true``, which makes a chat completion of every Responses call, carries both routes.
(``LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES`` does it for ``/v1/messages`` alone, on every row of
the gateway.) LiteLLM builds the text-completion client apart from the chat client, so that builder is given the
guarded client for Chutes' host. Every other call type on a Chutes ``tee`` row (the Responses API without that
field, embeddings, images, audio, pass-through and the rest) is refused before the provider handler runs: LiteLLM
reaches several of them through HTTP clients of its own.

What the client is told (``KUBETEE_PROVIDER_EVIDENCE=on``, ``kubetee_provider_evidence``): for each call the
module keeps the instances the request was encrypted to, with the result of their evidence checks, and
``provider_evidence`` gives them for the response headers. Nothing of a prompt or an answer is kept, the list
is held in memory as long as the request it is about, and nothing an upstream sends can write to it. Every instance the
prompt was sealed to is listed, one that turned the request away included. The list goes only with an answer
that holds the token of one of these instances (``_mark``). A text completion has none: LiteLLM keeps no
upstream header of it. What a stream's headers named holds the rest of its call.

The protocol, as Chutes' API and client implement it (chutes-api ``api/e2e/router.py``, chutes
``entrypoint/run.py``, chutes-e2ee-transport ``crypto.py`` and ``transport.py``):

1. Chute id: the row's upstream model name, looked up in ``GET https://llm.chutes.ai/v1/models`` (``id`` ->
   ``chute_id``; public; kept ``MODELS_TTL`` seconds, then fetched again beside the requests).
2. Discovery: ``GET https://api.chutes.ai/e2e/instances/{chute_id}`` with the row's key answers up to five
   instances, each with its ML-KEM-768 public key (``e2e_pubkey``, base64 of 1184 bytes), its launch config
   (``config_id``), the chute version it runs (``version``) and ten single-use nonces bound to that instance,
   valid ``nonce_expires_in`` seconds (60), counted from the answer on the gateway's own clock. The answer's
   ``nonce_expires_at`` is not read: it is the same lifetime as a time on Chutes' clock, so using it would only
   add a dependency on the two clocks agreeing; Chutes' own clients read ``nonce_expires_in`` too. Instances
   and nonces are kept until they expire; a nonce is taken from the pool when it is chosen and never used
   twice. Discovery is called again when no usable nonce is left, in ``enforce`` also when none of an admitted
   instance is, and by the looks beside the requests (``LOOK_EVERY``). The evidence check needs evidence for
   each (instance, key) once and keeps the result for as long as its measurement is on Chutes' list: an
   instance that comes back with another key is checked as new.
3. Request: the JSON body as the OpenAI client wrote it, plus ``e2e_response_pk`` (base64 of a fresh ML-KEM-768
   public key for this request), gzip-compressed, then
   ``mlkem_ct(1088) || nonce(12) || ChaCha20-Poly1305(key, nonce, gzip)`` with
   ``key = HKDF-SHA256(shared secret, salt = mlkem_ct[:16], info = "e2e-req-v1", 32 bytes)`` and the shared
   secret from encapsulating to the instance key. No associated data.
4. Invoke: ``POST /e2e/invoke`` with ``Authorization``, ``X-Chute-Id``, ``X-Instance-Id``, ``X-E2E-Nonce``,
   ``X-E2E-Stream: true|false``, ``X-E2E-Path: /v1/chat/completions`` and the blob as
   ``application/octet-stream``.
5. Answer, not streamed: one blob of the same layout, encapsulated to the request's response key, with info
   ``e2e-resp-v1``; inside, the gzip of the engine's JSON answer, ``usage`` included.
6. Answer, streamed: server-sent events. ``{"e2e_init": base64(mlkem_ct)}`` gives the stream key (info
   ``e2e-stream-v1``); each ``{"e2e": base64(nonce(12) || ciphertext || tag)}`` decrypts to the engine's own
   event text. The instance asks the engine for usage on every chunk and a final usage chunk, as the plain
   route does, so cost accounting reads the same fields as before. The stream is complete only when the
   encrypted ``data: [DONE]`` has arrived; a stream that ends before it is an error, not an answer. Events the
   relay sends in the clear (``usage``, ``[DONE]``) are not authenticated and are not forwarded. Each chunk is
   authenticated on its own: a chunk sent twice is refused (its nonce repeats), a chunk the relay drops or
   moves is not detected, because the protocol carries no sequence number.

ML-KEM-768, HKDF-SHA256 and ChaCha20-Poly1305 all come from ``cryptography`` (the version the base image
already locks; ML-KEM since 47.0.0, backed by OpenSSL). Nothing here implements a primitive.

Counters: ``kubetee_chutes_e2ee_requests_total{model,state,outcome}``, one count per attempt, with the model
label capped, and ``kubetee_chutes_e2ee_check_wait_seconds{model}``, a histogram of the requests that waited for a
check. Log lines for refusals hold the model, the state, the outcome and a fixed reason. Never a
prompt, an answer or a key.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import contextvars
import datetime
import gzip
import hashlib
import inspect
import json
import logging
import os
import re
import secrets
import time
import weakref
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import kubetee_checks_ahead
import kubetee_chutes_evidence as evidence
import kubetee_provider_evidence
import kubetee_served

try:  # ML-KEM needs cryptography 47 or later; "off" must not depend on it
    from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey, MLKEM768PublicKey
except ImportError:  # pragma: no cover -- the pinned base has it; assert_installed refuses record/enforce without
    MLKEM768PrivateKey = MLKEM768PublicKey = None  # type: ignore[assignment,misc]

MODE_ENV: Final = "KUBETEE_CHUTES_E2EE"
OFF: Final = "off"
RECORD: Final = "record"
ENFORCE: Final = "enforce"
MODES: Final = (OFF, RECORD, ENFORCE)


def mode_from_env() -> str:
    """The state the setting names. Unset or empty is ``off``; any other unknown value refuses the start."""
    value: Final = os.environ.get(MODE_ENV, "").strip().lower()
    if value == "":
        return OFF
    if value not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    return value


MODE: str = mode_from_env()

PLAIN_HOST: Final = "llm.chutes.ai"
API_HOST: Final = evidence.API_HOST
API_ORIGIN: Final = evidence.API_ORIGIN
INVOKE_URL: Final = f"{API_ORIGIN}/e2e/invoke"
MODELS_URL: Final = f"https://{PLAIN_HOST}/v1/models"
COVERED_PATHS: Final = frozenset({"/v1/chat/completions", "/v1/completions"})
# LiteLLM call types whose request reaches the upstream through the guarded OpenAI client. "anthropic_messages"
# sends nothing itself: it calls chat completions (carried) or the Responses API (a call type of its own, below).
CARRIED_CALL_TYPES: Final = frozenset({"completion", "acompletion", "text_completion", "atext_completion",
                                       "anthropic_messages"})
# The Responses API on a row with this field: LiteLLM sends no Responses request and makes a chat completion of
# the call, which comes through here again as one. LiteLLM reads the field where this module does, from the call.
BRIDGE_FIELD: Final = "use_chat_completions_api"
BRIDGED_CALL_TYPE: Final = "aresponses"
# The transport writes a fresh random token under this name on an answer it built and keeps the token with
# the state; LiteLLM hands the header on as "llm_provider-<name>" and response_headers() looks the token up.
# The name alone means nothing: a value this process did not issue gives no client header.
STATE_HEADER: Final = "x-kubetee-chutes-e2ee"
CLIENT_HEADER: Final = "X-KubeTEE-Upstream-E2EE"
MARKER_TTL: Final = 900.0  # seconds a token is kept for response_headers()
MAX_MARKERS: Final = 16_384
MAX_CALL_DEPTH: Final = 8  # calls inside calls that are kept apart

KEM_PUBLIC_BYTES: Final = 1184
KEM_CIPHERTEXT_BYTES: Final = 1088
AEAD_NONCE_BYTES: Final = 12
AEAD_TAG_BYTES: Final = 16
INFO_REQUEST: Final = b"e2e-req-v1"
INFO_RESPONSE: Final = b"e2e-resp-v1"
INFO_STREAM: Final = b"e2e-stream-v1"

MODELS_TTL: Final = 300.0  # seconds the model -> chute id list is kept
MODELS_RETRY: Final = 30.0  # a failed or fruitless refresh of it is not repeated for this long
MAX_MODELS_BYTES: Final = 8 * 1024 * 1024
MAX_DISCOVERY_BYTES: Final = 512 * 1024
NONCE_MARGIN: Final = 5.0  # a nonce is not used in its last seconds
MAX_NONCE_LIFETIME: Final = 75.0  # the longest Chutes keeps a nonce
MAX_POOL: Final = 512  # nonces kept per chute
REDISCOVER_AFTER: Final = 5.0  # a forced second discovery of a request needs the pool to be at least this old
# Discovery names up to five instances drawn by chance, so an answer may name none of the admitted ones.
MAX_TURNS: Final = 5  # times one request in enforce looks for an admitted instance with a nonce, a discovery call each
MAX_BARREN: Final = 5  # answers in a row without an admitted instance, all requests together, before each next call
BARREN_PAUSE: Final = 1.0  # waits this long after the last one
# How long a request waits for an evidence check when a row of another provider can take it. Within this time an
# answer already held is judged (1 to 2 seconds, Intel's collateral and the published lists included). A new evidence
# call takes far longer (17 seconds and more), so waiting on for it would only delay the other provider's answer.
ROUTE_AWAY_WAIT: Final = 3.0
DISCOVERY_BACKOFF: Final = 5.0  # after a rate-limited discovery, when the answer names no delay
DISCOVERY_FAILURE_BACKOFF: Final = 1.0
MAX_BACKOFF: Final = 60.0
MAX_ATTEMPTS: Final = 3  # instances one request is offered to
# The checks ahead of requests (``Ahead``).
LOOK_EVERY: Final = 45.0  # seconds between two looks at a model; shorter than a nonce's use, so one is always at hand
LEARN_EVERY: Final = 10.0  # the same while an evidence call runs or its answer names instances not named here yet
START_LIMIT: Final = 120.0  # the longest a start is held: one call turned away for a minute, then one answered
MAX_ANSWER_BYTES: Final = 64 * 1024 * 1024
MAX_PLAIN_BYTES: Final = 64 * 1024 * 1024
MAX_EVENT_BYTES: Final = 8 * 1024 * 1024
MAX_STREAM_CHUNKS: Final = 1_000_000  # encrypted chunks of one stream; each chunk's nonce is kept until it ends
FAST_GZIP_FROM: Final = 64 * 1024  # request JSON of this size or more is compressed at level 1
# A request body, an encrypted answer or one relay event of a stream of this size or more is parsed,
# compressed and encrypted or decrypted in a worker thread, so megabytes of JSON do not hold the event loop. Below it the work is done in place: a
# thread hop per request would tie small requests to whatever else occupies the default executor.
OFF_LOOP_FROM: Final = 256 * 1024
# What a small encrypted answer may inflate to while it is opened on the event loop. Compression can hide a
# large document in a small blob; one that inflates past this is opened in a worker thread instead.
ON_LOOP_PLAIN_BYTES: Final = 1024 * 1024
# The connection pool to Chutes' relay, shared by every client of these rows (``relay``). No cap on the
# connections in use, as before, when each request had a pool of its own: a streamed answer holds its
# connection until it ends. The idle time is httpx's own default.
RELAY_LIMITS: Final = httpx.Limits(max_connections=None, max_keepalive_connections=64, keepalive_expiry=5.0)
ERROR_BODY_BYTES: Final = 64 * 1024
ERROR_BODY_WAIT: Final = 2.0
DISCOVERY_TIMEOUT: Final = httpx.Timeout(15.0, connect=10.0)
# A nonce is opaque: Chutes issues it and Chutes checks it. The pattern only has to guarantee a value that is
# safe in a request header and bounded. Chutes' published issuer (chutesai/chutes-api 3b5609f42f84, api/e2e/router.py)
# writes 32 characters of base64url, but that source is older than the deployed API, which issues 41 characters
# with a dot (observed 2026-12-25). Chutes' own newer clients accept these characters, up to the same 128:
# chutesai/e2ee-proxy cd6ad9cc1c1c (lua/e2ee_discovery.lua) and chutesai/chutes-chat fa072f4b1fb7
# (chat/src/lib/e2e/instances.ts).
NONCE_TOKEN: Final = re.compile(r"[A-Za-z0-9_.-]{16,128}")
MODEL_LABEL: Final = re.compile(r"[A-Za-z0-9._:/@+-]{1,128}")
MAX_MODEL_LABELS: Final = 64
BYPASS_ENV: Final = "EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER"

SERVED: Final = "served"  # over E2EE, to an instance whose evidence check had passed
SERVED_UNADMITTED: Final = "served_unadmitted"  # record only: over E2EE, the instance's check had not passed
OUTCOMES: Final = (
    SERVED,
    SERVED_UNADMITTED,
    "not_covered",  # a request the encrypted route does not carry (sync client, another endpoint)
    "request_not_json",
    "chute_unresolved",
    "discovery_failed",
    "discovery_rate_limited",
    "no_instances",
    "no_admitted_instance",
    "nonce_rejected",
    "instance_at_capacity",
    "instance_unavailable",
    "upstream_account",
    "upstream_rejected_request",
    "upstream_rate_limited",
    "upstream_error",
    "upstream_unreachable",
    "encrypt_failed",
    "decrypt_failed",
    "stream_truncated",
    "stream_decrypt_failed",
    "stream_error",
    "stream_interrupted",
    "stream_closed",
    "transport_error",
)

_log: Final = logging.getLogger("kubetee.chutes_e2ee")
_counts: Final[Counter[str]] = Counter()
_labels: Final[set[str]] = set()
_waited: Final[Counter[str]] = Counter()  # by model: requests that waited for an evidence check


class Refused(Exception):
    """The encrypted route did not serve. ``outcome`` is one of ``OUTCOMES``; ``reason`` is fixed text."""

    def __init__(self, outcome: str, status: int, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.status = status
        self.reason = reason


class EncryptedStreamFailed(httpx.TransportError):
    """Raised into the client's stream read: the stream is not a complete authenticated answer."""

    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason


# --- metrics and the log line -------------------------------------------------------------------------------

def _prometheus_counter() -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    name = "kubetee_chutes_e2ee_requests"
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    if existing is not None:
        return existing
    return PromCounter(name, "Chutes requests on the encrypted route by outcome, one count per attempt.",
                       ("model", "state", "outcome"))


_prometheus: Final = _prometheus_counter()


def _prometheus_waits() -> Any:
    try:
        from prometheus_client import REGISTRY, Histogram
    except ImportError:
        return None
    name = "kubetee_chutes_e2ee_check_wait_seconds"
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
    if existing is not None:
        return existing
    return Histogram(name, "Time requests waited for an evidence check in enforce: only those that met no admitted instance.",
                     ("model",), buckets=(1, 3, 10, 30, 60))


_waits: Final = _prometheus_waits()


def _model_label(model: str | None) -> str:
    label: Final = model if isinstance(model, str) and MODEL_LABEL.fullmatch(model) else "unknown"
    if label not in _labels:
        if len(_labels) >= MAX_MODEL_LABELS:
            return "other"
        _labels.add(label)
    return label


def record_wait(model: str, seconds: float) -> None:
    """One request met no admitted instance and waited this long for a check."""
    label: Final = _model_label(model)
    _waited[label] += 1
    if _waits is not None:
        try:
            _waits.labels(model=label).observe(seconds)
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass


def record(model: str | None, state: str, outcome: str, reason: str) -> None:
    """Count the outcome; write one line for anything but a served request."""
    if outcome not in OUTCOMES:
        outcome, reason = "transport_error", "unknown outcome"
    _counts[outcome] += 1
    label = _model_label(model)
    if _prometheus is not None:
        try:
            _prometheus.labels(model=label, state=state, outcome=outcome).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass
    if outcome not in (SERVED, SERVED_UNADMITTED):
        _log.warning("chutes e2ee: model=%s state=%s outcome=%s reason=%s", label, state, outcome, reason)


def outcome_counts() -> dict[str, int]:
    return dict(_counts)


def wait_counts() -> dict[str, int]:
    return dict(_waited)


# --- the wire format ------------------------------------------------------------------------------------------

def _derive(shared_secret: bytes, kem_ciphertext: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=kem_ciphertext[:16], info=info).derive(shared_secret)


def _canonical_b64(text: object, size: int) -> bytes | None:
    """The bytes of ``text`` when it is the canonical base64 of exactly ``size`` bytes."""
    if not isinstance(text, str):
        return None
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if len(raw) == size and base64.b64encode(raw).decode() == text else None


def instance_key(e2e_pubkey: str) -> Any:
    raw: Final = _canonical_b64(e2e_pubkey, KEM_PUBLIC_BYTES)
    if raw is None or MLKEM768PublicKey is None:
        raise Refused("encrypt_failed", 502, "the instance key is not an ML-KEM-768 public key")
    try:
        return MLKEM768PublicKey.from_public_bytes(raw)
    except ValueError as error:
        raise Refused("encrypt_failed", 502, "the instance key is not an ML-KEM-768 public key") from error


def new_response_key() -> Any:
    if MLKEM768PrivateKey is None:
        raise Refused("encrypt_failed", 502, "ML-KEM-768 is not available")
    return MLKEM768PrivateKey.generate()


def seal_request(payload: Mapping[str, Any], e2e_pubkey: str, response_key: Any) -> bytes:
    """The request blob for one instance key. ``payload`` is the JSON object the OpenAI client wrote."""
    if any(isinstance(name, str) and name.startswith("e2e_") for name in payload):
        raise Refused("encrypt_failed", 502, "the request names a field reserved for the encrypted route")
    key: Final = instance_key(e2e_pubkey)
    response_public: Final = base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    body: Final = json.dumps({**payload, "e2e_response_pk": response_public}, separators=(",", ":")).encode()
    # The default level costs most of a second on a body of tens of megabytes (images); level 1 a fraction.
    plain: Final = gzip.compress(body, compresslevel=1 if len(body) >= FAST_GZIP_FROM else 9, mtime=0)
    shared, kem_ciphertext = key.encapsulate()
    nonce: Final = os.urandom(AEAD_NONCE_BYTES)
    sealed: Final = ChaCha20Poly1305(_derive(shared, kem_ciphertext, INFO_REQUEST)).encrypt(nonce, plain, None)
    return kem_ciphertext + nonce + sealed


class _OverLimit(ValueError):
    """The gzip member inflates past the limit it was opened with."""


def _gunzip(data: bytes, limit: int = MAX_PLAIN_BYTES) -> bytes:
    """One gzip member, bounded."""
    inflater: Final = zlib.decompressobj(wbits=31)
    plain: Final = inflater.decompress(data, limit)
    if inflater.unconsumed_tail or (len(plain) >= limit and not inflater.eof):
        raise _OverLimit("the gzip member is larger than the limit")
    if not inflater.eof or inflater.unused_data:
        raise ValueError("not one gzip member")
    return plain


def open_response(blob: bytes, response_key: Any, limit: int = MAX_PLAIN_BYTES) -> bytes:
    """The engine's JSON answer inside a non-streamed blob. Raises ``Refused``; ``_OverLimit`` under ``limit``."""
    if len(blob) < KEM_CIPHERTEXT_BYTES + AEAD_NONCE_BYTES + AEAD_TAG_BYTES:
        raise Refused("decrypt_failed", 502, "the answer is shorter than an encrypted blob")
    kem_ciphertext: Final = blob[:KEM_CIPHERTEXT_BYTES]
    nonce: Final = blob[KEM_CIPHERTEXT_BYTES:KEM_CIPHERTEXT_BYTES + AEAD_NONCE_BYTES]
    try:
        key = _derive(response_key.decapsulate(kem_ciphertext), kem_ciphertext, INFO_RESPONSE)
        return _gunzip(ChaCha20Poly1305(key).decrypt(nonce, blob[KEM_CIPHERTEXT_BYTES + AEAD_NONCE_BYTES:], None), limit)
    except _OverLimit as error:
        if limit < MAX_PLAIN_BYTES:
            raise
        raise Refused("decrypt_failed", 502, "the decrypted answer is larger than the limit") from error
    except (InvalidTag, ValueError, zlib.error) as error:
        raise Refused("decrypt_failed", 502, "the answer does not decrypt under the request's response key") from error


def open_answer(blob: bytes, response_key: Any, limit: int = MAX_PLAIN_BYTES) -> bytes:
    """``open_response``, and the answer is a JSON object. Raises ``Refused``; ``_OverLimit`` under ``limit``."""
    plain: Final = open_response(blob, response_key, limit)
    try:
        if not isinstance(json.loads(plain), dict):
            raise ValueError("not an object")
    except (ValueError, RecursionError) as error:
        raise Refused("decrypt_failed", 502, "the decrypted answer is not a JSON object") from error
    return plain


async def open_answer_off_loop(blob: bytes, response_key: Any) -> bytes:
    """``open_answer`` without megabytes of work on the event loop: a large blob, or a small one that inflates
    past ``ON_LOOP_PLAIN_BYTES``, is decrypted, inflated and parsed in a worker thread."""
    if len(blob) < OFF_LOOP_FROM:
        try:
            return open_answer(blob, response_key, ON_LOOP_PLAIN_BYTES)
        except _OverLimit:
            pass
    return await asyncio.to_thread(open_answer, blob, response_key)


def stream_key(init: object, response_key: Any) -> bytes:
    kem_ciphertext: Final = _canonical_b64(init, KEM_CIPHERTEXT_BYTES)
    if kem_ciphertext is None:
        raise EncryptedStreamFailed("stream_decrypt_failed", "e2e_init is not an ML-KEM-768 ciphertext")
    try:
        return _derive(response_key.decapsulate(kem_ciphertext), kem_ciphertext, INFO_STREAM)
    except ValueError as error:
        raise EncryptedStreamFailed("stream_decrypt_failed", "e2e_init does not decapsulate") from error


def open_chunk(chunk: object, key: bytes, seen: set[bytes] | None = None) -> str:
    """The text of one encrypted stream chunk. ``seen`` holds the nonces of the stream's earlier chunks."""
    try:
        raw = base64.b64decode(chunk, validate=True) if isinstance(chunk, str) else b""
        if len(raw) < AEAD_NONCE_BYTES + AEAD_TAG_BYTES:
            raise ValueError("short chunk")
        nonce = raw[:AEAD_NONCE_BYTES]
        plain = ChaCha20Poly1305(key).decrypt(nonce, raw[AEAD_NONCE_BYTES:], None).decode()
    except (InvalidTag, ValueError, binascii.Error) as error:
        raise EncryptedStreamFailed("stream_decrypt_failed", "a stream chunk does not decrypt") from error
    if seen is not None:
        # The instance draws a fresh nonce per chunk: the same nonce again is the same chunk sent again.
        if nonce in seen:
            raise EncryptedStreamFailed("stream_error", "a stream chunk was sent twice")
        if len(seen) >= MAX_STREAM_CHUNKS:
            raise EncryptedStreamFailed("stream_error", "the stream has more chunks than the limit")
        seen.add(nonce)
    return plain


class StreamDecryptor:
    """Relay events in, the engine's events out. ``done`` once the encrypted ``[DONE]`` was released."""

    def __init__(self, response_key: Any) -> None:
        self._response_key: Final = response_key
        self._key: bytes | None = None
        self._pending: Final = bytearray()  # relay bytes that have not reached their line end yet
        self._text = ""  # decrypted text that has not reached its line end yet
        self._nonces: Final[set[bytes]] = set()
        self.done = False

    def _lines(self, data: bytes) -> list[bytes]:
        """The relay lines that ``data`` completes. Only new bytes are searched for a line end."""
        self._pending.extend(data)
        if b"\n" not in data:
            return []
        *lines, rest = bytes(self._pending).split(b"\n")
        self._pending[:] = rest
        return lines

    def _within_limit(self) -> None:
        if len(self._pending) > MAX_EVENT_BYTES:
            raise EncryptedStreamFailed("stream_error", "a relay event is larger than the limit")

    def feed(self, data: bytes) -> list[bytes]:
        out: list[bytes] = []
        for line in self._lines(data):
            self._event(line, out)
        self._within_limit()
        return out

    async def feed_off_loop(self, data: bytes) -> list[bytes]:
        """``feed``, with every relay event of ``OFF_LOOP_FROM`` bytes or more handled in a worker thread.

        Parsing such an event, decoding and decrypting its chunk and splitting the text would hold the event
        loop for all other requests. One stream's events are handled one after the other, so the thread is the
        only one that touches this object while it runs.
        """
        out: list[bytes] = []
        for line in self._lines(data):
            if len(line) >= OFF_LOOP_FROM:
                await asyncio.to_thread(self._event, line, out)
            else:
                self._event(line, out)
        self._within_limit()
        return out

    def _event(self, line: bytes, out: list[bytes]) -> None:
        text: Final = line.strip()
        if not text.startswith(b"data:"):
            return
        try:
            event = json.loads(text[5:])
        except (ValueError, RecursionError):
            return  # the relay's own "[DONE]" and anything else that is not an event object
        if not isinstance(event, dict):
            return
        if "e2e_init" in event:
            if self._key is not None:
                raise EncryptedStreamFailed("stream_error", "a second e2e_init")
            self._key = stream_key(event["e2e_init"], self._response_key)
        elif "e2e" in event:
            if self._key is None:
                raise EncryptedStreamFailed("stream_error", "an encrypted chunk before e2e_init")
            plain: Final = open_chunk(event["e2e"], self._key, self._nonces)
            if self.done and plain.strip():
                raise EncryptedStreamFailed("stream_error", "an encrypted chunk after the encrypted [DONE]")
            # The instance seals the engine's output as it comes, which need not end on a line end: lines are
            # put together across chunks. Each data line goes out as one event; nothing else is in an
            # OpenAI-format stream. The end marker counts as soon as it is whole, with or without its line end.
            lines: Final = (self._text + plain).split("\n")
            self._text = lines.pop()
            if self._text.startswith("data:") and self._text[5:].strip() == "[DONE]":
                lines.append(self._text)
                self._text = ""
            if len(self._text) > MAX_EVENT_BYTES:
                raise EncryptedStreamFailed("stream_error", "a decrypted event is larger than the limit")
            for inner in lines:
                if not inner.startswith("data:"):
                    continue
                payload = inner[5:].strip()
                if payload == "[DONE]":
                    self.done = True
                out.append(b"data: " + payload.encode() + b"\n\n")
        elif "e2e_error" in event:
            raise EncryptedStreamFailed("stream_error", "the instance reported an error on the stream")
        # A "usage" event in the clear is the relay's billing copy: not authenticated, not forwarded.


# --- model -> chute id ----------------------------------------------------------------------------------------

async def fetch_models() -> dict[str, str]:
    try:
        status, _, body = await evidence.get(MODELS_URL, limit=MAX_MODELS_BYTES, timeout=DISCOVERY_TIMEOUT)
    except httpx.HTTPError as error:
        raise Refused("chute_unresolved", 502, f"the model list could not be fetched ({type(error).__name__})") from error
    if status != 200:
        raise Refused("chute_unresolved", 502, f"model list status {status}")
    try:
        listed = json.loads(body)["data"]
        return {item["id"]: item["chute_id"] for item in listed
                if isinstance(item, dict) and isinstance(item.get("id"), str)
                and isinstance(item.get("chute_id"), str) and evidence.CHUTE_ID.fullmatch(item["chute_id"])}
    except (ValueError, KeyError, TypeError) as error:
        raise Refused("chute_unresolved", 502, "the model list does not parse") from error


_LoopLock = kubetee_checks_ahead.LoopLock  # an asyncio lock per running loop


class ChuteIds:
    """The chute id of an upstream model name, from Chutes' public model list."""

    def __init__(self, fetch: Callable[[], Awaitable[dict[str, str]]] = fetch_models,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._fetch: Final = fetch
        self._clock: Final = clock
        self._ids: dict[str, str] | None = None
        self._fetched_at = 0.0
        self._retry_at = 0.0
        self._lock: Final = _LoopLock()
        self._task: asyncio.Task[None] | None = None

    def clear(self) -> None:
        self._ids = None
        self._retry_at = 0.0

    @property
    def held(self) -> bool:
        """Whether a list is held: a model it does not name is then not on Chutes' list."""
        return self._ids is not None

    async def _load(self) -> None:
        now: Final = self._clock()
        self._retry_at = now + MODELS_RETRY
        try:
            self._ids, self._fetched_at = await self._fetch(), now
        except Refused:
            if self._ids is None:
                raise
            # A chute id does not change: the list already held stays in use until the next try.

    def _refresh(self) -> None:
        """Fetch a list that is due beside the requests: the ids it holds stay in use meanwhile."""
        if self._clock() < self._retry_at or (self._task is not None and not self._task.done()
                                              and not self._task.get_loop().is_closed()):
            return
        self._task = asyncio.get_running_loop().create_task(self._load())

    async def resolve(self, model: str) -> str:
        known: Final = self._ids
        if known is not None and model in known:
            if self._clock() - self._fetched_at >= MODELS_TTL:
                self._refresh()
            return known[model]  # the usual case: no lock, no wait for a fetch
        async with self._lock.get():
            if (self._ids is None or model not in self._ids) and self._clock() >= self._retry_at:
                await self._load()
            chute_id: Final = (self._ids or {}).get(model)
        if chute_id is None:
            raise Refused("chute_unresolved", 502, "the upstream model list does not name this model")
        return chute_id


# --- discovery: instances and their single-use nonces ---------------------------------------------------------

@dataclass(frozen=True)
class Ticket:
    """One use of one instance: its id, its key and a nonce Chutes bound to it."""
    instance_id: str
    e2e_pubkey: str
    nonce: str
    expires_at: float
    config_id: str | None = None  # the launch config discovery lists for the instance
    version: str | None = None  # the chute version discovery lists for the instance


def _instance(chute_id: str, ticket: Ticket) -> evidence.Instance:
    return evidence.Instance(chute_id, ticket.instance_id, ticket.e2e_pubkey, ticket.config_id, ticket.version)


def _listed_id(value: object) -> str | None:
    """A launch config id or chute version as discovery gives it; None where it gives none that can be used."""
    return value if isinstance(value, str) and 0 < len(value.encode()) <= evidence.MAX_ID_BYTES else None


def parse_discovery(body: bytes, now: float) -> list[Ticket]:
    try:
        answer = evidence.parse_json(body, "the discovery answer")
        lifetime = answer["nonce_expires_in"]
        instances = answer["instances"]
        if type(lifetime) not in (int, float) or not 0 < lifetime or not isinstance(instances, list):
            raise ValueError("lifetime or instances")
        lifetime = min(float(lifetime), MAX_NONCE_LIFETIME)
        expires_at: Final = now + (lifetime - NONCE_MARGIN if lifetime > 2 * NONCE_MARGIN else lifetime / 2)
        tickets: list[Ticket] = []
        seen_ids: set[str] = set()
        seen_keys: set[str] = set()
        seen_nonces: set[str] = set()
        for instance in instances:
            instance_id, key, nonces = instance["instance_id"], instance["e2e_pubkey"], instance["nonces"]
            if (not isinstance(instance_id, str) or not evidence.INSTANCE_ID.fullmatch(instance_id)
                    or instance_id in seen_ids or _canonical_b64(key, KEM_PUBLIC_BYTES) is None or key in seen_keys
                    or not isinstance(nonces, list)):
                raise ValueError("instance")
            seen_ids.add(instance_id)
            seen_keys.add(key)
            config_id, version = _listed_id(instance.get("config_id")), _listed_id(instance.get("version"))
            for nonce in nonces:
                if not isinstance(nonce, str) or not NONCE_TOKEN.fullmatch(nonce) or nonce in seen_nonces:
                    raise ValueError("nonce")
                seen_nonces.add(nonce)
                tickets.append(Ticket(instance_id, key, nonce, expires_at, config_id, version))
    except (evidence.Rejected, ValueError, KeyError, TypeError) as error:
        raise Refused("discovery_failed", 502, "the discovery answer is not well formed") from error
    if not tickets:
        raise Refused("no_instances", 503, "discovery named no instance with a nonce")
    return tickets[:MAX_POOL]


def _retry_after(headers: httpx.Headers, default: float) -> float:
    value: Final = headers.get("retry-after", "")
    return min(float(value), MAX_BACKOFF) if value.isdigit() else default


async def fetch_instances(chute_id: str, api_key: str) -> bytes:
    """One discovery call. Raises ``Refused``; a rate limit carries the delay in ``retry_after``."""
    try:
        status, headers, body = await evidence.get(
            f"{API_ORIGIN}/e2e/instances/{chute_id}", headers={"Authorization": f"Bearer {api_key}"},
            limit=MAX_DISCOVERY_BYTES, timeout=DISCOVERY_TIMEOUT)
    except httpx.HTTPError as error:
        raise Refused("discovery_failed", 502, f"discovery failed ({type(error).__name__})") from error
    if status == 200:
        return body
    if status == 429:
        refused = Refused("discovery_rate_limited", 429, "discovery is rate limited")
        refused.retry_after = _retry_after(headers, DISCOVERY_BACKOFF)  # type: ignore[attr-defined]
        raise refused
    if status in (401, 402, 403):
        raise Refused("upstream_account", status, f"discovery status {status}")
    if status == 404:
        raise Refused("no_instances", 503, "the chute has no instance for the encrypted route")
    raise Refused("discovery_failed", 502, f"discovery status {status}")


@dataclass
class _Pool:
    tickets: list[Ticket] = field(default_factory=list)
    filled_at: float = float("-inf")
    named: dict[str, evidence.Instance] = field(default_factory=dict)  # the instances of the last answer
    barren: int = 0  # answers in a row that named no admitted instance
    blocked_until: float = 0.0
    blocked_by: Refused | None = None
    lock: _LoopLock = field(default_factory=_LoopLock)  # one discovery call at a time, for this chute and key


class Discovery:
    """Instances and nonces per chute and key, kept until they expire. A nonce leaves the pool when taken."""

    def __init__(self, fetch: Callable[[str, str], Awaitable[bytes]] = fetch_instances,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._fetch: Final = fetch
        self._clock: Final = clock
        self._pools: Final[dict[tuple[str, str], _Pool]] = {}

    def clear(self) -> None:
        self._pools.clear()

    def _pool(self, chute_id: str, api_key: str) -> _Pool:
        key: Final = (hashlib.sha256(api_key.encode()).hexdigest()[:16], chute_id)
        if key not in self._pools and len(self._pools) >= evidence.MAX_CHUTES:
            self._pools.pop(next(iter(self._pools)))
        return self._pools.setdefault(key, _Pool())

    def _usable(self, pool: _Pool, chute_id: str) -> dict[str, evidence.Instance]:
        now: Final = self._clock()
        pool.tickets = [ticket for ticket in pool.tickets if ticket.expires_at > now]
        return {ticket.instance_id: _instance(chute_id, ticket)
                for ticket in pool.tickets}  # the newest answer's statement of an instance wins

    async def _fill(self, pool: _Pool, chute_id: str, api_key: str,
                    admitted: Callable[[evidence.Instance], bool] | None = None) -> None:
        """One discovery call, under the pool's lock. Raises ``Refused`` and holds the next call off."""
        try:
            fresh = parse_discovery(await self._fetch(chute_id, api_key), self._clock())
        except Refused as error:
            wait = getattr(error, "retry_after", DISCOVERY_FAILURE_BACKOFF)
            pool.blocked_until, pool.blocked_by = self._clock() + wait, error
            raise
        # A nonce is only good for the key its own answer named: where a new answer names another
        # key for an instance, that instance's earlier nonces are dropped.
        keys: Final = {ticket.instance_id: ticket.e2e_pubkey for ticket in fresh}
        kept: Final = [ticket for ticket in pool.tickets
                       if keys.get(ticket.instance_id, ticket.e2e_pubkey) == ticket.e2e_pubkey]
        pool.tickets = (kept + fresh)[-MAX_POOL:]
        pool.filled_at = self._clock()
        pool.named = {ticket.instance_id: _instance(chute_id, ticket) for ticket in fresh}
        pool.barren = 0 if admitted is None or any(map(admitted, pool.named.values())) else pool.barren + 1

    async def instances(self, chute_id: str, api_key: str, *, again: bool = False,
                        admitted: Callable[[evidence.Instance], bool] | None = None,
                        without: Collection[str] = ()) -> dict[str, evidence.Instance]:
        """Every instance with a usable nonce, by id, as discovery lists it; one discovery call when there is none.

        ``again`` asks for one more call although nonces are left (no instance among them was usable).
        ``admitted``: only an instance this accepts is of use to the caller, and one is known. Then the call is
        also made when the nonces left are all of other instances, and its failure is raised. ``without``: the
        instances that turned the request away.
        """
        pool: Final = self._pool(chute_id, api_key)

        def wanted(listed: Mapping[str, evidence.Instance]) -> bool:
            if not listed:
                return True
            due: Final = again and self._clock() - pool.filled_at >= REDISCOVER_AFTER
            if admitted is None:
                return due
            good: Final = {instance_id for instance_id, instance in {**pool.named, **listed}.items() if admitted(instance)}
            if any(instance_id in listed and instance_id not in without for instance_id in good):
                return False
            if any(instance_id not in without for instance_id in good):
                return True  # their nonces are used up, and a new answer brings ten for each
            return due or (not good and (pool.barren < MAX_BARREN or self._clock() - pool.filled_at >= BARREN_PAUSE))

        listed = self._usable(pool, chute_id)
        if not wanted(listed):
            return listed  # nonces are left: no lock, no wait behind a discovery call
        async with pool.lock.get():  # this chute and key only: another chute's discovery does not wait here
            listed = self._usable(pool, chute_id)
            if not wanted(listed):
                return listed  # the call this one waited behind filled the pool
            required: Final = not listed or (admitted is not None and not without)
            if self._clock() < pool.blocked_until:
                if required and pool.blocked_by is not None:
                    raise Refused(pool.blocked_by.outcome, pool.blocked_by.status, pool.blocked_by.reason)
                return listed
            try:
                await self._fill(pool, chute_id, api_key, admitted)
            except Refused:
                if required:
                    raise
            return self._usable(pool, chute_id)

    async def look(self, chute_id: str, api_key: str, age: float) -> dict[str, evidence.Instance]:
        """The instances with a usable nonce, after a discovery call where the last answer is ``age`` seconds old."""
        pool: Final = self._pool(chute_id, api_key)
        async with pool.lock.get():
            if self._clock() - pool.filled_at >= age and self._clock() >= pool.blocked_until:
                await self._fill(pool, chute_id, api_key)
            return self._usable(pool, chute_id)

    def take(self, chute_id: str, api_key: str, instance_id: str, e2e_pubkey: str) -> Ticket | None:
        """Remove and return one unexpired nonce of this instance that was issued with this key.

        ``e2e_pubkey`` is the key the caller checked: a nonce issued with any other key is never returned,
        so a request is sealed only to the key that was checked. A nonce is never handed out again.
        """
        pool: Final = self._pool(chute_id, api_key)
        now: Final = self._clock()
        for index, ticket in enumerate(pool.tickets):
            if ticket.instance_id == instance_id and ticket.e2e_pubkey == e2e_pubkey and ticket.expires_at > now:
                return pool.tickets.pop(index)
        return None


CHUTE_IDS: Final = ChuteIds()
DISCOVERY: Final = Discovery()


def reset() -> None:
    """Forget every cached list, nonce and evidence answer (tests)."""
    CHUTE_IDS.clear()
    DISCOVERY.clear()
    _calls.clear()
    evidence.ADMISSIONS.clear()


# --- the connection pool to the relay --------------------------------------------------------------------------

@dataclass
class _Relay:
    loop: asyncio.AbstractEventLoop
    transport: httpx.AsyncHTTPTransport


_relay: _Relay | None = None


def relay() -> httpx.AsyncHTTPTransport:
    """The transport every encrypted request is sent through: one connection pool per event loop.

    The row guard builds an OpenAI client per request, so a transport of that client's own would open a TCP
    and TLS connection to ``api.chutes.ai`` for every request. Sharing the pool is safe here: every such
    client uses the same TLS context (``evidence.TLS``, TLS 1.3, the public CA bundle, no client certificate)
    and the same host; the row's key, the chute, the instance and the nonce travel as headers of each request
    and nothing is bound to the connection; requests are HTTP/1.1, one at a time per connection. Closing a
    request's client leaves this pool, and an answer still streaming over it, alone.
    """
    global _relay
    loop = asyncio.get_running_loop()
    if _relay is None or _relay.loop is not loop:
        old = _relay
        _relay = _Relay(loop, httpx.AsyncHTTPTransport(verify=evidence.TLS, limits=RELAY_LIMITS))
        if old is not None and old.loop.is_running():
            asyncio.run_coroutine_threadsafe(old.transport.aclose(), old.loop)
    return _relay.transport


async def aclose() -> None:
    """Close the pool of the running loop (tests, shutdown)."""
    global _relay
    if _relay is not None and _relay.loop is asyncio.get_running_loop():
        old, _relay = _relay, None
        await old.transport.aclose()


# --- the transports -------------------------------------------------------------------------------------------

_MESSAGES: Final = {
    400: "The upstream provider rejected the request. Its error text is not available on the encrypted route.",
    401: "The upstream provider did not accept the gateway's credential.",
    402: "The upstream provider did not accept the gateway's account.",
    403: "The upstream provider did not accept the gateway's credential.",
    429: "The upstream provider is at capacity or rate limited. Try again later.",
}
_DEFAULT_MESSAGE: Final = "The upstream provider could not serve the request over the encrypted route."


def _error_response(request: httpx.Request, state: str, status: int, outcome: str) -> httpx.Response:
    body: Final = {"error": {"message": _MESSAGES.get(status, _DEFAULT_MESSAGE), "type": "upstream_error",
                             "code": f"chutes_e2ee_{outcome}"}}
    return httpx.Response(status, headers={"content-type": "application/json", "x-should-retry": "false"},
                          content=json.dumps(body).encode(), request=request)


def _plain_call(request: httpx.Request) -> bool:
    """A call to the plain route that would carry content (anything but listing models)."""
    return request.url.host == PLAIN_HOST and not (request.method == "GET" and request.url.path == "/v1/models")


def _covered(request: httpx.Request) -> bool:
    return request.method == "POST" and request.url.host == PLAIN_HOST and request.url.path in COVERED_PATHS


def _request_fields(body: bytes) -> tuple[dict[str, Any], str, bool]:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError) as error:
        raise Refused("request_not_json", 502, "the request body is not JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
        raise Refused("request_not_json", 502, "the request body is not a JSON object that names a model")
    return payload, payload["model"], payload.get("stream") is True


async def _detail(response: httpx.Response) -> str:
    """The ``detail`` of a relay error, read with a limit and a deadline. Used to classify, never forwarded."""
    chunks: list[bytes] = []
    size = 0
    try:
        async with asyncio.timeout(ERROR_BODY_WAIT):
            async for chunk in response.stream:
                size += len(chunk)
                if size > ERROR_BODY_BYTES:
                    break
                chunks.append(chunk)
    except (httpx.HTTPError, TimeoutError):
        pass
    finally:
        await response.aclose()
    try:
        detail = json.loads(b"".join(chunks)).get("detail")
    except (ValueError, AttributeError, RecursionError):
        return ""
    return detail if isinstance(detail, str) else ""


def _refusal_for(status: int, detail: str) -> tuple[Refused, bool, bool]:
    """How a relay error ends the attempt: the refusal, whether another instance may be tried, and whether
    this instance is left out of the next try."""
    if status == 403 and detail.startswith("Invalid, expired, or already-used nonce"):
        return Refused("nonce_rejected", 502, "the relay did not accept the nonce"), True, False
    if status == 429 and detail.startswith("Instance is at maximum capacity"):
        return Refused("instance_at_capacity", 429, "the instance is at capacity"), True, True
    if status == 410 or (status == 502 and detail.startswith("Instance requires key exchange")) or (
            status == 404 and detail.startswith("Instance not found")):
        return Refused("instance_unavailable", 503, "the instance is no longer available"), True, True
    if status == 400:
        return Refused("upstream_rejected_request", 400, "status 400"), False, False
    if status in (401, 402, 403):
        return Refused("upstream_account", status, f"status {status}"), False, False
    if status == 429:
        return Refused("upstream_rate_limited", 429, "status 429"), False, False
    return Refused("upstream_error", status if 500 <= status <= 599 else 502, f"status {status}"), False, False


class DecryptedStream(httpx.AsyncByteStream):
    """The byte stream of the answer the transport builds for a streamed request."""

    def __init__(self, upstream: httpx.Response, response_key: Any, on_end: Callable[[str, str], None],
                 served: str) -> None:
        self._upstream: Final = upstream
        self._decryptor: Final = StreamDecryptor(response_key)
        self._on_end: Final = on_end
        self._served: Final = served
        self._ended = False

    def _end(self, outcome: str, reason: str) -> None:
        if not self._ended:
            self._ended = True
            self._on_end(outcome, reason)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for data in self._upstream.stream:
                events = await self._decryptor.feed_off_loop(data)
                if self._decryptor.done:
                    # The answer is complete from here. Counted before the end marker is handed over: the
                    # OpenAI client stops reading at [DONE] and closes the response.
                    self._end(self._served, "the encrypted [DONE] arrived")
                for event in events:
                    yield event
            if not self._decryptor.done:
                raise EncryptedStreamFailed("stream_truncated", "the stream ended before the encrypted [DONE]")
        except EncryptedStreamFailed as error:
            self._end(error.outcome, error.reason)
            raise
        except httpx.HTTPError as error:
            self._end("stream_interrupted", type(error).__name__)
            raise

    async def aclose(self) -> None:
        self._end("stream_closed", "closed before the encrypted [DONE]")
        await self._upstream.aclose()


OTHER_PROVIDER: Final = kubetee_checks_ahead.OTHER_PROVIDER  # set for each provider call by ``install_guards``


class Patience:
    """How long one request may still wait for evidence checks, and how long it did."""

    def __init__(self, seconds: float) -> None:
        self._now: Final = asyncio.get_running_loop().time
        self._until = self._now() + seconds
        self.waited: float | None = None  # None: it never met a lack of an admitted instance

    def end(self) -> None:
        self._until = float("-inf")

    @property
    def over(self) -> bool:
        return self._now() >= self._until

    @contextlib.contextmanager
    def waiting(self) -> Iterator[float]:
        """The seconds left, for one wait."""
        began: Final = self._now()
        try:
            yield max(0.0, self._until - began)
        finally:
            self.waited = (self.waited or 0.0) + self._now() - began


class E2EETransport(httpx.AsyncHTTPTransport):
    """The async transport of a Chutes TEE row's client when the setting is ``record`` or ``enforce``."""

    def __init__(self, *args: Any, api_key: str | None = None, mode: str | None = None,
                 chute_ids: ChuteIds | None = None, discovery: Discovery | None = None,
                 admissions: evidence.Admissions | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._api_key: Final = api_key or ""
        self._mode: Final = MODE if mode is None else mode
        self._chute_ids: Final = CHUTE_IDS if chute_ids is None else chute_ids
        self._discovery: Final = DISCOVERY if discovery is None else discovery
        self._admissions: Final = evidence.ADMISSIONS if admissions is None else admissions

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not _covered(request):
            if not _plain_call(request):
                return await super().handle_async_request(request)
            record(None, self._mode, "not_covered", "an endpoint the encrypted route does not carry")
            return _error_response(request, self._mode, 502, "not_covered")
        model: str | None = None
        try:
            body = await request.aread()
            if len(body) >= OFF_LOOP_FROM:  # parsing megabytes of JSON would hold the event loop
                payload, model, stream = await asyncio.to_thread(_request_fields, body)
            else:
                payload, model, stream = _request_fields(body)
            return await self._serve(request, payload, model, stream)
        except Refused as error:
            record(model, self._mode, error.outcome, error.reason)
            return _error_response(request, self._mode, error.status, error.outcome)
        except httpx.HTTPError as error:
            # The encrypted route could not be reached. The client sees a connection error, as before.
            record(model, self._mode, "upstream_unreachable", type(error).__name__)
            raise
        except Exception as error:  # noqa: BLE001 -- any other failure is a refusal, never the plain route
            record(model, self._mode, "transport_error", type(error).__name__)
            return _error_response(request, self._mode, 502, "transport_error")

    async def _choose(self, chute_id: str, api_key: str, turned_away: set[str],
                      only: Collection[Exchange] | None = None, patience: Patience | None = None) -> tuple[Ticket, Exchange]:
        """A nonce for one instance, and that instance with the result of its key's evidence check.

        ``only``: the instances a client was already told of (``pinned``); no other one is taken, and none that
        has lost the admission it was told of.

        In enforce an admitted instance is taken at once wherever one is known: where the nonces at hand are all of
        other instances, discovery is asked again, up to ``MAX_TURNS`` times. The request waits for an evidence check
        (``patience``) only with no admitted instance of the chute known, or, in the last turn, where discovery
        names none of those that are.
        """
        enforce: Final = self._mode == ENFORCE
        told: Final = None if only is None else {
            (exchange.instance.instance_id, exchange.instance.e2e_pubkey) for exchange in only}

        def usable(instance: evidence.Instance) -> bool:
            return (told is None or (instance.instance_id, instance.e2e_pubkey) in told) and self._admissions.admitted(instance)

        unadmitted = False
        turns: Final = MAX_TURNS if enforce else 2
        for turn in range(1, turns + 1):
            serves = enforce and self._admissions.serves(chute_id)
            instances = await self._discovery.instances(
                chute_id, api_key, again=turn > 1, admitted=usable if serves else None, without=turned_away)
            candidates = [instance_id for instance_id in instances if instance_id not in turned_away]
            offered = [instances[instance_id] for instance_id in candidates]
            if patience is not None and not patience.over and (not serves or (turn == turns and only is None)):
                with patience.waiting() as seconds:
                    admissions = await self._admissions.check_many(offered, wait=seconds)
            else:
                admissions = await self._admissions.check_many(offered, wait=False)
            if only is not None:
                candidates = [instance_id for instance_id in candidates if any(
                    (named.instance.instance_id, named.instance.e2e_pubkey) == (instance_id, instances[instance_id].e2e_pubkey)
                    and (admissions[instance_id].ok or not named.admission.ok) for named in only)]
            admitted = [instance_id for instance_id in candidates if admissions[instance_id].ok]
            unadmitted = unadmitted or len(admitted) < len(candidates)
            for group in (admitted, [] if enforce else candidates):
                while group:
                    instance_id = group.pop(secrets.randbelow(len(group)))
                    # The nonce must have been issued with the key that was just checked.
                    ticket = self._discovery.take(chute_id, api_key, instance_id, instances[instance_id].e2e_pubkey)
                    if ticket is not None:
                        return ticket, Exchange(instances[instance_id], admissions[instance_id])
        if enforce and unadmitted:
            raise Refused("no_admitted_instance", 503, "no instance passed its evidence check")
        raise Refused("no_instances", 503, "no instance with a usable nonce is left")

    def _invoke(self, request: httpx.Request, api_key: str, chute_id: str, ticket: Ticket, stream: bool,
                blob: bytes) -> httpx.Request:
        headers: Final = {
            "Authorization": f"Bearer {api_key}",
            "X-Chute-Id": chute_id,
            "X-Instance-Id": ticket.instance_id,
            "X-E2E-Nonce": ticket.nonce,
            "X-E2E-Stream": "true" if stream else "false",
            "X-E2E-Path": request.url.path,
            "Content-Type": "application/octet-stream",
            "Accept-Encoding": "identity",  # the events are parsed as they arrive
        }
        agent: Final = request.headers.get("user-agent")
        if agent:
            headers["User-Agent"] = agent
        return httpx.Request("POST", INVOKE_URL, headers=headers, content=blob, extensions={
            name: value for name, value in request.extensions.items() if name == "timeout"})

    async def _serve(self, request: httpx.Request, payload: dict[str, Any], model: str, stream: bool) -> httpx.Response:
        api_key: Final = self._api_key or request.headers.get("authorization", "").removeprefix("Bearer ")
        large: Final = len(request.content) >= OFF_LOOP_FROM
        chute_id: Final = await self._chute_ids.resolve(model)
        turned_away: set[str] = set()
        only: Final = pinned()
        refusal: Refused | None = None
        patience: Final = None if self._mode != ENFORCE else Patience(
            min(ROUTE_AWAY_WAIT, self._admissions.limit) if OTHER_PROVIDER.get() else self._admissions.limit)
        for _ in range(MAX_ATTEMPTS):
            try:
                ticket, exchange = await self._choose(chute_id, api_key, turned_away, only, patience)
            except Refused as error:
                if refusal is not None and error.outcome in ("no_instances", "no_admitted_instance"):
                    raise refusal from None  # every instance turned the request away: say why the last one did
                raise
            finally:
                if patience is not None and patience.waited is not None:
                    record_wait(model, patience.waited)
                    patience.waited = None
            response_key = new_response_key()
            if large:  # serialising, compressing and encrypting megabytes would hold the event loop
                blob = await asyncio.to_thread(seal_request, payload, ticket.e2e_pubkey, response_key)
            else:
                blob = seal_request(payload, ticket.e2e_pubkey, response_key)
            note_exchange(exchange, answered=False)  # sent or not, the prompt is now sealed to this instance
            response = await relay().handle_async_request(self._invoke(request, api_key, chute_id, ticket, stream, blob))
            if response.status_code == 200:
                answer = await self._answer(request, response, response_key, model, stream, exchange)
                note_exchange(exchange, answered=True)
                return answer
            refusal, another, leave_out = _refusal_for(response.status_code, await _detail(response))
            if not another:
                raise refusal
            record(model, self._mode, refusal.outcome, refusal.reason)
            if leave_out:
                turned_away.add(ticket.instance_id)
            if patience is not None and refusal.outcome != "instance_unavailable":
                patience.end()  # an admitted instance is there and busy: a check of another one is not waited for
        assert refusal is not None  # noqa: S101 -- MAX_ATTEMPTS is at least one
        raise refusal

    async def _answer(self, request: httpx.Request, response: httpx.Response, response_key: Any, model: str,
                      stream: bool, exchange: Exchange) -> httpx.Response:
        served: Final = SERVED if exchange.admission.ok else SERVED_UNADMITTED
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            await response.aclose()
            raise Refused("decrypt_failed", 502, "the answer arrived content-encoded")
        headers: Final = {name: value for name, value in response.headers.items() if name.startswith("x-ratelimit-")}
        headers[STATE_HEADER] = _mark(self._mode, exchange)
        if stream:
            headers["content-type"] = "text/event-stream"
            return httpx.Response(200, headers=headers, request=request, stream=DecryptedStream(
                response, response_key, lambda outcome, reason: record(model, self._mode, outcome, reason), served))
        chunks: list[bytes] = []
        size = 0
        try:
            async for chunk in response.stream:
                size += len(chunk)
                if size > MAX_ANSWER_BYTES:
                    raise Refused("decrypt_failed", 502, "the answer is larger than the limit")
                chunks.append(chunk)
        finally:
            await response.aclose()
        plain: Final = await open_answer_off_loop(b"".join(chunks), response_key)
        record(model, self._mode, served, "decrypted")
        headers["content-type"] = "application/json"
        return httpx.Response(200, headers=headers, content=plain, request=request)


class RefusingSyncTransport(httpx.HTTPTransport):
    """The sync transport of the same rows. The proxy serves through async clients; a sync call is refused."""

    def __init__(self, *args: Any, mode: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._mode: Final = MODE if mode is None else mode

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if _plain_call(request):
            record(None, self._mode, "not_covered", "sync client: the encrypted route is async only")
            return _error_response(request, self._mode, 502, "not_covered")
        return super().handle_request(request)


def http_client(*, is_async: bool, tags: set[str], api_key: str | None) -> httpx.AsyncClient | httpx.Client | None:
    """The HTTP client of a Chutes row, or None where today's client stays: ``off``, or a row without ``tee``."""
    if MODE == OFF or "tee" not in tags:
        return None
    if is_async:
        return httpx.AsyncClient(transport=E2EETransport(verify=evidence.TLS, api_key=api_key))
    return httpx.Client(transport=RefusingSyncTransport(verify=evidence.TLS))


# --- the marker of an answer the transport built ---------------------------------------------------------------

_markers: Final[dict[str, tuple[str, float, Exchange]]] = {}  # token -> (state, monotonic expiry, who answered), oldest first


def _mark(state: str, exchange: Exchange) -> str:
    """A fresh token for one answer the transport built, kept with its state and the instance that answered."""
    now: Final = time.monotonic()
    while _markers and (len(_markers) >= MAX_MARKERS or next(iter(_markers.values()))[1] <= now):
        del _markers[next(iter(_markers))]
    token: Final = secrets.token_urlsafe(24)
    _markers[token] = (state, now + MARKER_TTL, exchange)
    return token


def marker_state(token: object) -> str | None:
    """The state the transport served under, for a token it issued and still keeps; else None."""
    entry: Final = _marker(token)
    return entry[0] if entry is not None else None


def _marker(token: object) -> tuple[str, float, Exchange] | None:
    entry: Final = _markers.get(token) if isinstance(token, str) else None
    return entry if entry is not None and entry[1] > time.monotonic() else None


def response_headers(response: object, data: Mapping[str, Any] | None = None) -> dict[str, str]:
    """``X-KubeTEE-Upstream-E2EE: record|enforce`` for a response the encrypted route served; else nothing.

    Nothing while the setting is off. On, the response must carry a token this process's transport issued
    for the answer it built: an upstream that sends the header itself does not know one. ``data``: the call's
    request data, for the routes whose answer LiteLLM hands on without its upstream headers (``kubetee_served``).
    """
    if MODE == OFF:
        return {}
    state: Final = marker_state(kubetee_served.upstream_headers(data, response).get(STATE_HEADER))
    return {CLIENT_HEADER: state} if state in (RECORD, ENFORCE) else {}


# --- the instances of one call, for the client (kubetee_provider_evidence) ------------------------------------

@dataclass(frozen=True)
class Exchange:
    """One instance a request was encrypted to, and the result of its evidence check at that moment."""
    instance: evidence.Instance
    admission: evidence.Admission

    def facts(self, answered: bool) -> dict[str, Any]:
        """What a client needs to ask Chutes for this instance's evidence itself and to check it.

        The key goes out whole: a quote binds the hash of a nonce and the key, and Chutes' public evidence
        does not carry the key, so with its hash alone nobody could check a quote. It is a public key.
        """
        check: Final = self.admission.check
        stated: dict[str, Any] | None = None
        if check is not None:
            stated = {"nonce": check.nonce, "checked_at": datetime.datetime.fromtimestamp(
                int(check.asked_at), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            if check.measurement is not None:
                stated.update(quote_sha256=check.quote_sha256, vm_version=check.vm_version, measurement={
                    "mrtd": check.measurement[0], "rtmrs": list(check.measurement[1])})
        named: Final = self.instance
        return {"chute_id": named.chute_id, "chute_version": named.version, "config_id": named.config_id,
                "instance_id": named.instance_id, "e2e_pubkey": named.e2e_pubkey,
                "e2e_pubkey_sha256": hashlib.sha256(named.e2e_pubkey.encode()).hexdigest(),
                "admitted": self.admission.ok, "outcome": self.admission.outcome, "answered": answered, "check": stated}


@dataclass
class _Call:
    exchanges: dict[Exchange, bool] = field(default_factory=dict)  # in order; whether the instance answered
    complete: bool = True  # every exchange is listed
    named: bool = False  # a stream's headers have gone out with the list


# By the call id the gateway generates for every request (kubetee_privacy: a client cannot choose it). The
# transport writes here and an upstream has no way to: nothing of its answer is read. A record lives as long as
# the request: LiteLLM makes one logging object for it before the first provider call, passes it to every one
# (each round of a tool loop, each fallback, a stream started again) and holds it until the answer has been sent.
# Neither time nor the number of other calls ends a record: a call that lost one would go on with a new, shorter
# list and leave out an instance that had the prompt.
_calls: Final[weakref.WeakValueDictionary[str, _Call]] = weakref.WeakValueDictionary()
_held: Final[weakref.WeakKeyDictionary[Any, _Call]] = weakref.WeakKeyDictionary()  # by the logging object
# The calls being made, outermost first: id, the task that made it and its record. LiteLLM makes calls inside calls (a tool
# loop, a search, a bridge), most of them under the same id; one under its own id counts for the calls around it
# too. A server can start a connection's next request in the context of the one before, so a call whose task has
# ended is not around this one.
_Link = tuple[str, "weakref.ref[asyncio.Task[Any]] | None", _Call]
_call_ids: Final[contextvars.ContextVar[tuple[_Link, ...]]] = contextvars.ContextVar("kubetee_chutes_call_ids", default=())


def _records() -> bool:
    return kubetee_provider_evidence.MODE != kubetee_provider_evidence.OFF


def _this_task() -> weakref.ref[asyncio.Task[Any]] | None:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # no running loop
        return None
    return None if task is None else weakref.ref(task)


def _around(link: _Link) -> bool:
    if link[1] is None:
        return True
    task: Final = link[1]()
    return task is not None and not task.done()


def note_call(kwargs: Mapping[str, Any]) -> None:
    """A model call is about to be made: which client call it belongs to."""
    call_id: Final = kwargs.get("litellm_call_id")
    request: Final = kwargs.get("litellm_logging_obj")
    if not _records() or not isinstance(call_id, str) or not call_id or request is None:
        return
    call: Final = _calls.get(call_id) or _Call()
    _calls[call_id] = _held[request] = call
    chain: Final = [link for link in _call_ids.get() if link[0] != call_id and _around(link)]
    kept: Final = chain[-(MAX_CALL_DEPTH - 1):]
    for link in chain[:-(MAX_CALL_DEPTH - 1)]:
        if link[2].named:
            kept.insert(0, link)  # what its headers say still has to hold
        else:
            link[2].complete = False
    _call_ids.set((*kept, (call_id, _this_task(), call)))


def note_exchange(exchange: Exchange, *, answered: bool) -> None:
    """A request of the current call was encrypted to this instance (and, the second time, answered by it)."""
    if not _records():
        return
    for _, _, call in _call_ids.get():
        call.exchanges[exchange] = answered or call.exchanges.get(exchange, False)


@contextlib.contextmanager
def apart() -> Iterator[None]:
    """A model call made in here is of no call around it (``kubetee_provider_evidence.apart``)."""
    token: Final = _call_ids.set(())
    try:
        yield
    finally:
        _call_ids.reset(token)


def pinned() -> Collection[Exchange] | None:
    """The instances the client of the current call was told of in a stream's headers; None where it was not.

    Headers cannot be taken back. What the same call still sends (a tool loop, a stream LiteLLM starts again)
    stays on those instances, or fails.
    """
    held: Final = [set(call.exchanges) for _, _, call in _call_ids.get() if call.named]
    return set.intersection(*held) if held else None


def leaves_named_instances(kwargs: Mapping[str, Any]) -> bool:
    """Whether this provider call would take a stream whose headers name its instances to a row without them.

    ``pinned`` holds the encrypted route to those instances. A row that does not use that route (another
    provider, or a Chutes row without ``tee``) is not to get the call at all, nor one made inside it under an id
    of its own.
    """
    call_id: Final = kwargs.get("litellm_call_id")
    own: Final = _calls.get(call_id) if isinstance(call_id, str) else None
    if not (own is not None and own.named) and not any(link[2].named for link in _call_ids.get() if _around(link)):
        return False
    return _api_host(kwargs.get("api_base")) != PLAIN_HOST or "tee" not in _row_tags(kwargs)


def hold_stream(call_id: str) -> bool:
    """Hold the rest of the call to its list, which goes out in a stream's headers now (``pinned``,
    ``leaves_named_instances``); False where there is no list."""
    call: Final = _calls.get(call_id)
    if call is None:
        return False
    call.named = True
    return True


def provider_evidence(call_id: str, answer: Mapping[str, str]) -> kubetee_provider_evidence.ProviderEvidence | None:
    """The instances this call's request was encrypted to; None where the encrypted route did not serve it.

    ``answer``: the upstream headers of the answer that is served. They have to hold the token the transport
    gave the answer of one of these instances: the same call can have an answer of another row as well.
    None too where the list would leave an instance out (calls inside calls deeper than ``MAX_CALL_DEPTH``).
    """
    marker: Final = _marker(answer.get(STATE_HEADER))
    call: Final = _calls.get(call_id)
    if MODE == OFF or marker is None or call is None or not call.complete or marker[2] not in call.exchanges:
        return None
    refused: Final = [item.admission.outcome for item in call.exchanges if not item.admission.ok]
    platform_only: Final = any(item.admission.outcome == evidence.ADMITTED_PLATFORM_ONLY for item in call.exchanges)
    if refused:
        label = f"instance not admitted: {refused[0]}"
    elif platform_only:
        label = ("tdx platform verified by this gateway, its quote names no chute: "
                 f"{evidence.ADMITTED_PLATFORM_ONLY}")
    else:
        label = f"tdx instance verified by this gateway: {evidence.ADMITTED}"
    return kubetee_provider_evidence.ProviderEvidence(
        provider="chutes", kind="chutes-e2ee/1", tee="tdx", verified=not refused, label=label,
        facts={"host": evidence.API_HOST, "state": MODE, "exchanges": [
            item.facts(answered) for item, answered in call.exchanges.items()]})


# --- calls LiteLLM would send around the guarded client -------------------------------------------------------

GUARD_MARK: Final = "_kubetee_chutes_e2ee_guard"
TEXT_CLIENT_BUILDERS: Final = (("build_async_openai_client", True), ("build_openai_client", False))
UNCARRIED_MESSAGE: Final = ("This endpoint is not available for this model: its requests are carried over the "
                            "provider's encrypted route for chat completions and completions only.")
NAMED_MESSAGE: Final = ("The stream is not continued on another provider or row: its response headers name the "
                        "TEE instances that serve it. Retry the request.")
_CALL_TYPE: Final = re.compile(r"[a-z_]{1,48}")


_api_host = kubetee_checks_ahead.host_of


def _row_tags(kwargs: Mapping[str, Any]) -> set[str]:
    """The row's own tags as the router passes them with a call. Never the request's ``tags``."""
    info = kwargs.get("model_info")
    if not isinstance(info, Mapping):
        metadata = kwargs.get("litellm_metadata") or kwargs.get("metadata")
        info = metadata.get("model_info") if isinstance(metadata, Mapping) else None
    values: Final = info.get("tags") if isinstance(info, Mapping) else None
    return {tag for tag in values if isinstance(tag, str)} if isinstance(values, (list, tuple, set, frozenset)) else set()


def uncarried_call(kwargs: Mapping[str, Any], call_type: object) -> str | None:
    """The call type, when this LiteLLM call would reach a Chutes ``tee`` row outside what the route carries.

    A call to Chutes' host whose row tags are not known is treated as a ``tee`` row.
    """
    if MODE == OFF or _api_host(kwargs.get("api_base")) != PLAIN_HOST:
        return None
    name: Final = str(getattr(call_type, "value", call_type))
    if name in CARRIED_CALL_TYPES or (name == BRIDGED_CALL_TYPE and kwargs.get(BRIDGE_FIELD) is True):
        return None
    tags: Final = _row_tags(kwargs)
    if tags and "tee" not in tags:
        return None  # a Chutes row the setting does not govern
    return name if _CALL_TYPE.fullmatch(name) else "other"


def other_provider(kwargs: Mapping[str, Any]) -> bool:
    """Whether a refusal of this Chutes call goes on to another provider (``kubetee_checks_ahead.other_provider``)."""
    return (MODE == ENFORCE and _api_host(kwargs.get("api_base")) == PLAIN_HOST
            and kubetee_checks_ahead.other_provider(kwargs))


def install_guards(build_client: Callable[..., Any], *, mode: str | None = None) -> bool:
    """Close the ways LiteLLM reaches a Chutes ``tee`` row without the chat client. ``record``/``enforce`` only.

    - The text-completion handler builds its OpenAI clients itself: for Chutes' host it gets the guarded
      client (``build_client``), so ``/v1/completions`` is carried like chat completions.
    - Any other call type on such a row is refused before LiteLLM's provider handler runs (the Responses
      API, where LiteLLM also sends ``/v1/messages`` by default, uses an HTTP client of LiteLLM's own).

    Off, nothing is installed and LiteLLM's functions stay as they are. Returns whether guards are in place.
    """
    if (MODE if mode is None else mode) == OFF:
        return False
    import litellm
    import litellm.utils as utils
    from litellm.llms.openai.completion import handler as text

    original_hook: Final = utils.async_pre_call_deployment_hook
    if not getattr(original_hook, GUARD_MARK, False):
        async def guarded_hook(kwargs: Mapping[str, Any], call_type: Any, *args: Any, **more: Any) -> Any:
            refused: Final = uncarried_call(kwargs, call_type)
            if refused is not None:
                model: Final = str(kwargs.get("model") or "").removeprefix("openai/")
                record(model, MODE, "not_covered", f"call type {refused}")
                raise litellm.BadRequestError(message=UNCARRIED_MESSAGE, model=model, llm_provider="openai")
            if leaves_named_instances(kwargs):
                raise litellm.BadRequestError(message=NAMED_MESSAGE, model=str(kwargs.get("model") or ""),
                                              llm_provider="openai")
            note_call(kwargs)
            OTHER_PROVIDER.set(other_provider(kwargs))
            return await original_hook(kwargs, call_type, *args, **more)
        setattr(guarded_hook, GUARD_MARK, True)
        guarded_hook._kubetee_original = original_hook  # type: ignore[attr-defined]
        utils.async_pre_call_deployment_hook = guarded_hook

    for name, is_async in TEXT_CLIENT_BUILDERS:
        original = getattr(text, name)
        if getattr(original, GUARD_MARK, False):
            continue

        def guarded_builder(*args: Any, _original: Any = original, _is_async: bool = is_async, **kwargs: Any) -> Any:
            if MODE == OFF:
                return _original(*args, **kwargs)
            given: Final = inspect.signature(_original).bind(*args, **kwargs).arguments
            if _api_host(given.get("api_base")) != PLAIN_HOST:
                return _original(*args, **kwargs)
            passed: Final = {key: given[key] for key in ("api_key", "api_base", "timeout", "organization", "litellm_params")
                             if key in given}
            if given.get("max_retries") is not None:
                passed["max_retries"] = given["max_retries"]
            return build_client(is_async=_is_async, **passed)
        setattr(guarded_builder, GUARD_MARK, True)
        guarded_builder._kubetee_original = original  # type: ignore[attr-defined]
        setattr(text, name, guarded_builder)
    return True


# --- the checks ahead of requests -----------------------------------------------------------------------------

def chat_rows() -> set[tuple[str, str]]:
    """The upstream model and key of every Chutes ``tee`` chat row the router holds now and has not blocked."""
    rows: Final[set[tuple[str, str]]] = set()
    for model, params, _ in kubetee_checks_ahead.chat_rows(PLAIN_HOST):
        key = params.get("api_key")
        if isinstance(key, str) and key.startswith("os.environ/"):
            key = os.environ.get(key.removeprefix("os.environ/"), "")
        if isinstance(key, str) and key:
            rows.add((model, key))
    return rows


class Ahead(kubetee_checks_ahead.Ahead[tuple[str, str]]):
    """Checks the instances of every Chutes chat model this process serves, beside the requests and before them.

    It looks at a model every ``LOOK_EVERY`` seconds: a discovery call where no request made one lately, and a check
    of each instance named that has no result yet or whose next try is due. An evidence call is made only for these,
    so none is made while every instance named is admitted, and never sooner than ``kubetee_chutes_evidence`` allows:
    after a 429 the look comes when the delay Chutes stated is over. A start is held until each model has an admitted
    instance or a check that says it has none.
    """

    name = "chutes e2ee"
    start_limit = START_LIMIT

    def __init__(self, rows: Callable[[], Collection[tuple[str, str]]] = chat_rows, chute_ids: ChuteIds | None = None,
                 discovery: Discovery | None = None, admissions: evidence.Admissions | None = None) -> None:
        super().__init__(rows)
        self._chute_ids: Final = CHUTE_IDS if chute_ids is None else chute_ids
        self._discovery: Final = DISCOVERY if discovery is None else discovery
        self._admissions: Final = evidence.ADMISSIONS if admissions is None else admissions
        self._chutes: Final[dict[tuple[str, str], str | None]] = {}  # None: Chutes serves no instance for the row

    async def stop(self) -> None:
        await super().stop()
        await self._admissions.stop()

    def label(self, row: tuple[str, str]) -> str:
        return _model_label(row[0])

    def settled(self, row: tuple[str, str]) -> bool:
        if row not in self._chutes:
            return False
        chute_id: Final = self._chutes[row]
        return chute_id is None or self._admissions.settled(chute_id)

    def left(self, row: tuple[str, str]) -> None:
        self._chutes.pop(row, None)

    def failed(self, row: tuple[str, str], error: Exception) -> tuple[str, float]:
        if not isinstance(error, Refused):
            return type(error).__name__, LOOK_EVERY
        if (error.outcome in ("no_instances", "upstream_account")
                or (error.outcome == "chute_unresolved" and self._chute_ids.held)):
            self._chutes.setdefault(row, None)
            return error.outcome, LOOK_EVERY
        return error.outcome, LEARN_EVERY

    async def look(self, row: tuple[str, str]) -> float:
        model, api_key = row
        chute_id: Final = await self._chute_ids.resolve(model)
        instances: Final = await self._discovery.look(
            chute_id, api_key, LEARN_EVERY / 2 if self._admissions.learning(chute_id) else LOOK_EVERY / 2)
        self._chutes[row] = chute_id
        await self._admissions.check_many(list(instances.values()), wait=False)
        if self._admissions.learning(chute_id):
            return LEARN_EVERY
        wait: Final = self._admissions.next_call_in(chute_id)
        if wait > 0 and not self._admissions.serves(chute_id):  # after a 429 or a failed call: once the next may be made
            return min(LOOK_EVERY, wait)
        return LOOK_EVERY


def install_checks_ahead(proxy: Any) -> None:
    """The proxy app checks the instances of its Chutes rows from its start on; in enforce it is ready after the
    first checks, or ``START_LIMIT``. Off, the app stays as it is."""
    if MODE != OFF:
        kubetee_checks_ahead.install(proxy, "chutes", lambda: Ahead(), hold=MODE == ENFORCE)


def assert_checks_ahead(app: Any) -> None:
    """Raise unless the proxy app checks the instances ahead of requests, in ``record`` and ``enforce``."""
    if MODE != OFF and not kubetee_checks_ahead.installed(app, "chutes"):
        raise RuntimeError("kubetee_chutes_e2ee: the proxy app does not check the Chutes instances ahead of requests")


def assert_guards() -> None:
    """Raise unless the guards are installed, act, and LiteLLM still passes through the places they stand in."""
    import litellm.utils as utils
    from litellm.llms.openai.completion import handler as text

    hook: Final = utils.async_pre_call_deployment_hook
    builders: Final = {name: getattr(text, name) for name, _ in TEXT_CLIENT_BUILDERS}
    missing: Final = [name for name, patched in {"async_pre_call_deployment_hook": hook, **builders}.items()
                      if not getattr(patched, GUARD_MARK, False)]
    if missing:
        raise RuntimeError(f"kubetee_chutes_e2ee: guard not installed: {', '.join(missing)}")
    # The base still calls what is guarded, by the names that are replaced.
    if "await async_pre_call_deployment_hook(" not in inspect.getsource(utils.client):
        raise RuntimeError("kubetee_chutes_e2ee: LiteLLM's async call wrapper no longer runs the deployment hook")
    handler: Final = inspect.getsource(text.OpenAITextCompletion)
    for name, _ in TEXT_CLIENT_BUILDERS:
        if f"else {name}(" not in handler:
            raise RuntimeError(f"kubetee_chutes_e2ee: LiteLLM's text-completion handler no longer builds with {name}")
    row: Final = {"api_base": f"https://{PLAIN_HOST}/v1", "model": "openai/assert-installed-TEE",
                  "model_info": {"tags": ["origin=chutes", "tee"]}}
    if uncarried_call(row, "aresponses") != "aresponses" or uncarried_call(row, "acompletion") is not None:
        raise RuntimeError("kubetee_chutes_e2ee: the call-type rule does not hold for a Chutes TEE row")
    from litellm.responses import main as responses
    if (getattr(responses, "_bridges_to_chat_completions", lambda *_: False)(object(), True) is not True
            or f'kwargs.pop("{BRIDGE_FIELD}"' not in inspect.getsource(responses)):
        raise RuntimeError(f"kubetee_chutes_e2ee: LiteLLM's Responses API no longer follows {BRIDGE_FIELD}")
    for (name, is_async), expected in zip(TEXT_CLIENT_BUILDERS, (E2EETransport, RefusingSyncTransport)):
        client = builders[name](api_key="assert-installed", api_base=row["api_base"], litellm_params=row)
        try:
            carried = isinstance(client._client._transport, expected)
        finally:
            asyncio.run(client.close()) if is_async else client.close()
        if not carried:
            raise RuntimeError(f"kubetee_chutes_e2ee: the text-completion client from {name} lacks the encrypted transport")


def self_test() -> None:
    """One round trip of the wire format with the installed ``cryptography``; raises when it cannot run."""
    if MLKEM768PrivateKey is None:
        raise RuntimeError("kubetee_chutes_e2ee: the installed cryptography has no ML-KEM-768")
    instance: Final = MLKEM768PrivateKey.generate()
    response_key: Final = new_response_key()
    blob: Final = seal_request({"model": "self-test"}, base64.b64encode(
        instance.public_key().public_bytes_raw()).decode(), response_key)
    kem_ciphertext: Final = blob[:KEM_CIPHERTEXT_BYTES]
    key: Final = _derive(instance.decapsulate(kem_ciphertext), kem_ciphertext, INFO_REQUEST)
    plain: Final = json.loads(_gunzip(ChaCha20Poly1305(key).decrypt(
        blob[KEM_CIPHERTEXT_BYTES:KEM_CIPHERTEXT_BYTES + AEAD_NONCE_BYTES],
        blob[KEM_CIPHERTEXT_BYTES + AEAD_NONCE_BYTES:], None)))
    if plain.get("model") != "self-test" or _canonical_b64(plain.get("e2e_response_pk"), KEM_PUBLIC_BYTES) is None:
        raise RuntimeError("kubetee_chutes_e2ee: the wire format self-test failed")


def assert_installed(build_client: Callable[..., Any]) -> None:
    """The Chutes client the guard builds matches the setting; ``record`` and ``enforce`` can run."""
    mode: Final = mode_from_env()
    params: Final = {"model_info": {"tags": ["origin=chutes", "tee"]}}
    built: Final = {is_async: build_client(is_async=is_async, api_base=f"https://{PLAIN_HOST}/v1",
                                           api_key="assert-installed", litellm_params=params,
                                           model="assert-installed-TEE") for is_async in (True, False)}
    try:
        transports = {is_async: client._client._transport for is_async, client in built.items()}
    finally:
        asyncio.run(built[True].close())
        built[False].close()
    if mode == OFF:
        if type(transports[True]) is not httpx.AsyncHTTPTransport or type(transports[False]) is not httpx.HTTPTransport:
            raise RuntimeError(f"kubetee_chutes_e2ee: {MODE_ENV} is off and the Chutes client is not the plain one")
        return
    if not isinstance(transports[True], E2EETransport) or not isinstance(transports[False], RefusingSyncTransport):
        raise RuntimeError(f"kubetee_chutes_e2ee: {MODE_ENV}={mode} and the Chutes client lacks the encrypted transport")
    if os.environ.get(BYPASS_ENV, "").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError(f"kubetee_chutes_e2ee: {BYPASS_ENV} routes chat around the encrypted transport")
    assert_guards()
    self_test()
    try:
        minimum = evidence.minimum_vm_version()  # the published lists are fetched at run time, not here
        evidence.list_max_age()
        platform_only = evidence.allow_platform_only()
    except ValueError as error:
        raise RuntimeError(f"kubetee_chutes_e2ee: {error}") from error
    if platform_only:
        _log.warning("chutes e2ee: %s is on: an instance on a VM image from %s and below 1.6.0, whose quote names "
                     "no chute, is admitted as platform-only", evidence.PLATFORM_ONLY_ENV, ".".join(map(str, minimum)))
    if not evidence.quote_verifier_available():
        if mode == ENFORCE:
            raise RuntimeError("kubetee_chutes_e2ee: enforce needs the shared TDX quote module (kubetee_tdx_quote)")
        _log.warning("chutes e2ee: the shared TDX quote module is not installed; evidence checks record "
                     "quote_verifier_unavailable")
        return
    try:
        evidence.assert_tcb_policy()
    except ValueError as error:
        raise RuntimeError(f"kubetee_chutes_e2ee: {error}") from error
