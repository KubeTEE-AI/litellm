# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Chutes end-to-end encryption (kubetee_chutes_e2ee): off, record and enforce.

The network is a local stand-in for Chutes (chutes_e2ee_support.FakeChutes): the public model list, discovery
with single-use nonces bound to an instance, the /e2e/invoke relay with its error answers, an instance that
opens the request and seals the answer, the chute's evidence route, and the published measurement
list and image digests. It is written from the documented framing,
apart from the module under test. fixtures/chutes_e2ee/wire-vectors.json holds blobs sealed by another
ML-KEM-768 implementation (PQClean, the one Chutes' client uses), so the wire format is checked across two
libraries. No request leaves the test container.
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import gzip
import ipaddress
import itertools
import json
import logging
import re
import secrets
import ssl
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.x509.oid import NameOID

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import (  # noqa: E402
    API_KEY, CHUTE_ID, EVENTS, MODEL, PUBLISHED, REGISTERS, Clock, FakeChutes, FakeInstance,
)

import kubetee_chutes_e2ee as e2ee  # noqa: E402

evidence = support.evidence
VECTORS = json.loads((support.FIXTURES / "wire-vectors.json").read_text())
PROMPT = "SECRET-PROMPT"
BODY = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}]}
CAPACITY = "Instance is at maximum capacity, try again later"
BAD_NONCE = "Invalid, expired, or already-used nonce"
NOT_LISTED = {"registers": ("00" * 48, *REGISTERS[1:])}


@pytest.fixture
def chutes(monkeypatch):
    fake = FakeChutes()
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: fake(request))
    monkeypatch.delenv(e2ee.MODE_ENV, raising=False)
    monkeypatch.delenv(e2ee.BYPASS_ENV, raising=False)
    for name in (evidence.MIN_VM_VERSION_ENV, evidence.PLATFORM_ONLY_ENV, evidence.LIST_MAX_AGE_ENV):
        monkeypatch.delenv(name, raising=False)
    # The shared quote module arrives with another change: by default a test runs as in a tree without it, and
    # the quote is read, not verified. Tests of the real module say so (support.with_real_quote_module).
    support.without_quote_module(monkeypatch)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier))
    monkeypatch.setattr(e2ee, "CHUTE_IDS", e2ee.ChuteIds())
    monkeypatch.setattr(e2ee, "DISCOVERY", e2ee.Discovery())
    for counter in (e2ee._counts, e2ee._labels, e2ee._waited, evidence._counts, evidence._gpu_counts):
        counter.clear()
    return fake


def request(body: Any = BODY, path: str = "/v1/chat/completions", method: str = "POST") -> httpx.Request:
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return httpx.Request(method, f"https://llm.chutes.ai{path}", content=content, headers={
        "authorization": f"Bearer {API_KEY}", "content-type": "application/json", "user-agent": "AsyncOpenAI/Python 2.33.0",
    }, extensions={"timeout": {"connect": 5.0, "read": 600.0, "write": 600.0, "pool": 600.0}})


async def send(transport: e2ee.E2EETransport, body: Any = BODY, path: str = "/v1/chat/completions") -> tuple[httpx.Response, bytes]:
    response = await transport.handle_async_request(request(body, path))
    try:
        return response, await response.aread()
    finally:
        await response.aclose()


def transport(mode: str = e2ee.RECORD, **kwargs: Any) -> e2ee.E2EETransport:
    return e2ee.E2EETransport(api_key=API_KEY, mode=mode, **kwargs)


async def checked() -> None:
    """Wait for the evidence check a request started in the background."""
    tasks = {state.task for state in evidence.ADMISSIONS._states.values() if state.task is not None}
    if tasks:
        await asyncio.wait(tasks)


def error_code(data: bytes) -> str:
    return json.loads(data)["error"]["code"]


def payloads(data: bytes) -> list[str]:
    return [line[5:].strip() for line in data.decode().splitlines() if line.startswith("data:")]


# --- the wire format ------------------------------------------------------------------------------------------

def test_a_request_blob_sealed_by_another_ml_kem_library_opens_with_this_one():
    instance = FakeInstance("vector", seed=bytes.fromhex(VECTORS["instance_seed"]))
    opened = instance.open(base64.b64decode(VECTORS["request"]["blob"]))
    response_key = MLKEM768PrivateKey.from_seed_bytes(bytes.fromhex(VECTORS["response_seed"]))
    assert opened.pop("e2e_response_pk") == base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    assert opened == VECTORS["request"]["payload"]


def test_answers_sealed_by_another_ml_kem_library_open_with_the_modules_functions():
    response_key = MLKEM768PrivateKey.from_seed_bytes(bytes.fromhex(VECTORS["response_seed"]))
    assert e2ee.open_response(base64.b64decode(VECTORS["response"]["blob"]), response_key).decode() == VECTORS["response"]["plain"]
    key = e2ee.stream_key(VECTORS["stream"]["e2e_init"], response_key)
    assert [e2ee.open_chunk(chunk, key) for chunk in VECTORS["stream"]["chunks"]] == VECTORS["stream"]["plain"]
    decryptor = e2ee.StreamDecryptor(response_key)
    relay = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in (
        {"e2e_init": VECTORS["stream"]["e2e_init"]}, *({"e2e": chunk} for chunk in VECTORS["stream"]["chunks"])))
    out = b"".join(b"".join(decryptor.feed(piece)) for piece in support.pieces(relay, 61))
    assert decryptor.done and out == "".join(VECTORS["stream"]["plain"]).encode()


def test_the_request_blob_has_the_documented_layout_and_carries_the_body_unchanged():
    instance = FakeInstance("layout")
    response_key = e2ee.new_response_key()
    body = {**BODY, "temperature": 0.25, "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
            "note": "unicode é中 \U0001f600"}
    blob = e2ee.seal_request(body, instance.e2e_pubkey, response_key)
    assert len(blob) > 1088 + 12 + 16 and PROMPT.encode() not in blob
    opened = instance.open(blob)  # ML-KEM ciphertext, 12-byte nonce, ChaCha20-Poly1305 of the gzip, HKDF "e2e-req-v1"
    assert opened.pop("e2e_response_pk") == base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    assert opened == body
    # Each request has its own response key, encapsulation and AEAD nonce.
    assert e2ee.seal_request(body, instance.e2e_pubkey, response_key) != blob
    e2ee.self_test()


def test_a_large_request_is_compressed_at_the_fast_level_and_opens_the_same(monkeypatch):
    levels: list[int] = []
    compress = gzip.compress
    monkeypatch.setattr(e2ee.gzip, "compress", lambda data, compresslevel=9, **more: levels.append(compresslevel)
                        or compress(data, compresslevel=compresslevel, **more))
    instance, response_key = FakeInstance("big"), e2ee.new_response_key()
    large = {"model": MODEL, "messages": [{"role": "user", "content": "x" * e2ee.FAST_GZIP_FROM}]}
    for body, level in ((BODY, 9), (large, 1)):
        opened = instance.open(e2ee.seal_request(body, instance.e2e_pubkey, response_key))
        assert opened.pop("e2e_response_pk") and opened == body and levels.pop() == level


@pytest.mark.parametrize("key", ["", "AAAA", base64.b64encode(bytes(1183)).decode(), base64.b64encode(bytes(1184)).decode() + "\n", None])
def test_an_instance_key_that_is_not_an_ml_kem_768_key_is_refused(key):
    with pytest.raises(e2ee.Refused) as raised:
        e2ee.seal_request(BODY, key, e2ee.new_response_key())
    assert raised.value.outcome == "encrypt_failed"


def test_a_request_that_names_a_reserved_field_is_refused():
    with pytest.raises(e2ee.Refused):
        e2ee.seal_request({**BODY, "e2e_response_pk": "mine"}, FakeInstance("i").e2e_pubkey, e2ee.new_response_key())


def test_an_answer_that_was_changed_or_is_for_another_request_does_not_open():
    response_key = e2ee.new_response_key()
    public = base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    sealed = FakeInstance.seal(b'{"ok": true}', public)
    assert e2ee.open_response(sealed, response_key) == b'{"ok": true}'
    for index in (0, 500, 1087, 1088, 1099, 1100, len(sealed) - 1):  # the encapsulation, the nonce, the body, the tag
        changed = bytearray(sealed)
        changed[index] ^= 1
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.open_response(bytes(changed), response_key)
        assert raised.value.outcome == "decrypt_failed"
    for other in (sealed[:-1], sealed[:1100], b"", sealed + b"\x00"):
        with pytest.raises(e2ee.Refused):
            e2ee.open_response(other, response_key)
    with pytest.raises(e2ee.Refused):
        e2ee.open_response(sealed, e2ee.new_response_key())


def relay_lines(response_key: Any, chunks: list[str] = EVENTS) -> list[bytes]:
    return FakeInstance.stream(chunks, base64.b64encode(response_key.public_key().public_bytes_raw()).decode())


@pytest.mark.parametrize(("build", "outcome"), [
    (lambda lines: lines[1:], "stream_error"),  # an encrypted chunk before e2e_init
    (lambda lines: [lines[0], lines[0], *lines[1:]], "stream_error"),  # a second e2e_init
    (lambda lines: [lines[0], b'data: {"e2e_error": "boom"}\n\n'], "stream_error"),
    (lambda lines: [b'data: {"e2e_init": "AAAA"}\n\n'], "stream_decrypt_failed"),
    (lambda lines: [lines[0], b'data: {"e2e": "AAAA"}\n\n'], "stream_decrypt_failed"),
    (lambda lines: [lines[0], b'data: {"e2e": 7}\n\n'], "stream_decrypt_failed"),
    (lambda lines: [*lines, lines[1]], "stream_error"),  # content after the encrypted [DONE]
    (lambda lines: [lines[0], lines[1], lines[1], *lines[2:]], "stream_error"),  # a chunk sent twice
    (lambda lines: [*lines[:3], lines[1], *lines[3:]], "stream_error"),  # an earlier chunk sent again later
    (lambda lines: [lines[0], b"data: " + b"x" * (e2ee.MAX_EVENT_BYTES + 1)], "stream_error"),
])
def test_a_stream_that_breaks_the_framing_fails(build, outcome):
    response_key = e2ee.new_response_key()
    decryptor = e2ee.StreamDecryptor(response_key)
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        for line in build([line for line in relay_lines(response_key) if b'"usage": {' not in line[:20]]):
            decryptor.feed(line)
    assert raised.value.outcome == outcome


def test_a_stream_chunk_from_another_stream_does_not_decrypt():
    response_key = e2ee.new_response_key()
    mine, other = relay_lines(response_key), relay_lines(response_key)
    decryptor = e2ee.StreamDecryptor(response_key)
    decryptor.feed(mine[0])
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        decryptor.feed(next(line for line in other[1:] if b'"e2e"' in line))
    assert raised.value.outcome == "stream_decrypt_failed"


def test_a_stream_chunk_sent_twice_is_refused_by_its_nonce():
    response_key = e2ee.new_response_key()
    lines = [line for line in relay_lines(response_key) if b'"e2e' in line]  # e2e_init, then the encrypted chunks
    decryptor = e2ee.StreamDecryptor(response_key)
    decryptor.feed(lines[0])
    decryptor.feed(lines[1])
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        decryptor.feed(lines[1])
    assert (raised.value.outcome, raised.value.reason) == ("stream_error", "a stream chunk was sent twice")
    # open_chunk keeps the nonces it is given, and a stream has a bounded number of chunks.
    key = e2ee.stream_key(json.loads(lines[0][5:])["e2e_init"], response_key)
    chunk = json.loads(lines[1][5:])["e2e"]
    seen: set[bytes] = set()
    assert e2ee.open_chunk(chunk, key, seen) == e2ee.open_chunk(chunk, key) and len(seen) == 1
    with pytest.raises(e2ee.EncryptedStreamFailed, match="sent twice"):
        e2ee.open_chunk(chunk, key, seen)
    with pytest.raises(e2ee.EncryptedStreamFailed, match="more chunks than the limit"):
        e2ee.open_chunk(chunk, key, LimitReached())


class LimitReached(set):
    """A nonce set that is already at the stream's chunk limit."""

    def __len__(self) -> int:
        return e2ee.MAX_STREAM_CHUNKS


def test_engine_output_sealed_in_pieces_that_do_not_end_on_a_line_end_is_put_together():
    response_key = e2ee.new_response_key()
    text = "".join(EVENTS)
    pieces = [text[index:index + 37] for index in range(0, len(text), 37)]  # cuts inside JSON and inside line ends
    decryptor = e2ee.StreamDecryptor(response_key)
    out = b"".join(b"".join(decryptor.feed(line)) for line in FakeInstance.stream(pieces, base64.b64encode(
        response_key.public_key().public_bytes_raw()).decode(), usage_in_clear=False))
    assert decryptor.done and out == text.encode()
    # A stream that stops inside an event has not delivered it, and is not done.
    half = e2ee.StreamDecryptor(response_key)
    lines = FakeInstance.stream([EVENTS[0][:40]], base64.b64encode(response_key.public_key().public_bytes_raw()).decode())
    assert b"".join(b"".join(half.feed(line)) for line in lines) == b"" and not half.done


def test_events_the_relay_sends_in_the_clear_are_not_forwarded_and_do_not_end_the_stream():
    response_key = e2ee.new_response_key()
    decryptor = e2ee.StreamDecryptor(response_key)
    lines = relay_lines(response_key)
    out = decryptor.feed(lines[0] + b'data: {"usage": {"total_tokens": 999999}}\n\n' + b"data: [DONE]\n\n" + b": comment\n\n"
                         + b'data: "text"\n\n' + b"data: not json\n\n")
    assert out == [] and not decryptor.done


# --- discovery ------------------------------------------------------------------------------------------------

def discovery_answer(**changes: Any) -> bytes:
    instance = FakeInstance("instance-0")
    answer = {"instances": [{"instance_id": "instance-0", "e2e_pubkey": instance.e2e_pubkey,
                             "nonces": ["n" * 20 + str(index) for index in range(3)]}], "nonce_expires_in": 60}
    answer.update(changes)
    return json.dumps(answer).encode()


def test_a_discovery_answer_gives_one_ticket_per_nonce_with_a_margin_before_expiry():
    tickets = e2ee.parse_discovery(discovery_answer(), now=1000.0)
    assert [(ticket.instance_id, ticket.nonce, ticket.expires_at) for ticket in tickets] == [
        ("instance-0", "n" * 20 + str(index), 1055.0) for index in range(3)]
    # A longer lifetime than Chutes keeps a nonce is not believed.
    assert e2ee.parse_discovery(discovery_answer(nonce_expires_in=3600), now=0.0)[0].expires_at == 70.0


@pytest.mark.parametrize("body", [
    b"not json", b"[]", b"{}", discovery_answer(nonce_expires_in=0), discovery_answer(nonce_expires_in="60"),
    discovery_answer(nonce_expires_in=True), discovery_answer(instances={}),
    discovery_answer(instances=[{"instance_id": "a b", "e2e_pubkey": FakeInstance("x").e2e_pubkey, "nonces": ["n" * 20]}]),
    discovery_answer(instances=[{"instance_id": "a", "e2e_pubkey": "AAAA", "nonces": ["n" * 20]}]),
    discovery_answer(instances=[{"instance_id": "a", "e2e_pubkey": FakeInstance("x").e2e_pubkey, "nonces": ["n" * 20, "n" * 20]}]),
    discovery_answer(instances=[{"instance_id": "a", "e2e_pubkey": FakeInstance("x").e2e_pubkey, "nonces": ["short"]}]),
    discovery_answer(instances=[{"instance_id": "a", "e2e_pubkey": FakeInstance("x").e2e_pubkey, "nonces": "n" * 20}]),
    discovery_answer(instances=[{"instance_id": "a", "e2e_pubkey": FakeInstance("x").e2e_pubkey}]),
    b'{"instances": [], "nonce_expires_in": 60, "nonce_expires_in": 61}',
])
def test_a_discovery_answer_that_is_not_well_formed_is_refused(body):
    with pytest.raises(e2ee.Refused) as raised:
        e2ee.parse_discovery(body, now=0.0)
    assert raised.value.outcome == "discovery_failed"


def with_nonces(*nonces: Any) -> bytes:
    one = json.loads(discovery_answer())["instances"][0]
    return discovery_answer(instances=[{**one, "nonces": list(nonces)}])


@pytest.mark.parametrize("nonce", [
    "V1StGXR8_Z5jdHi6B-myT0aQ9LkWc3Ep.7f3a91c2",  # what the deployed API issues: 41 characters, one a dot
    "V1StGXR8_Z5jdHi6B-myT0aQ9LkWc3Ep",  # what Chutes' published source issues: token_urlsafe(24)
    support.issued_nonce(), "n" * 16, "." * 128,
])
def test_a_nonce_in_the_deployed_or_the_published_shape_is_accepted(nonce):
    (ticket,) = e2ee.parse_discovery(with_nonces(nonce), now=0.0)
    assert ticket.nonce == nonce
    httpx.Request("POST", e2ee.INVOKE_URL, headers={"X-E2E-Nonce": nonce})  # it goes out as it came


NEAR = "V1StGXR8_Z5jdHi6B-myT0aQ9LkWc3Ep.7f3a91c2"


@pytest.mark.parametrize("nonce", [
    "", "n" * 15, "n" * 129, None, 7, [NEAR], NEAR + "\r\nX-Injected: 1", NEAR + "\n", "\n" + NEAR, NEAR + " ", " " + NEAR,
    NEAR.replace(".", " "), NEAR.replace(".", "\t"), NEAR.replace(".", "\x00"), NEAR.replace(".", ":"), NEAR.replace(".", ","),
    NEAR.replace(".", ";"), NEAR.replace(".", "/"), NEAR.replace(".", "+"), NEAR.replace(".", "="), NEAR.replace(".", "~"),
    NEAR.replace(".", "%2E"), NEAR.replace(".", "\u00b7"), NEAR.replace(".", "\uff0e"), NEAR.replace("1", "\u0661"),
], ids=repr)
def test_a_nonce_close_to_the_shape_is_refused_with_the_whole_answer(nonce):
    for nonces in ((nonce,), (NEAR, nonce)):
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.parse_discovery(with_nonces(*nonces), now=0.0)
        assert raised.value.outcome == "discovery_failed"


def test_a_nonce_seen_twice_is_refused_within_an_instance_and_across_instances():
    one = json.loads(discovery_answer())["instances"][0]
    two = {"instance_id": "instance-1", "e2e_pubkey": FakeInstance("instance-1").e2e_pubkey}
    for instances in ([{**one, "nonces": [NEAR, NEAR]}], [{**one, "nonces": [NEAR]}, {**two, "nonces": [NEAR]}]):
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.parse_discovery(discovery_answer(instances=instances), now=0.0)
        assert raised.value.outcome == "discovery_failed"
    tickets = e2ee.parse_discovery(discovery_answer(instances=[
        {**one, "nonces": [NEAR]}, {**two, "nonces": [NEAR + "0"]}]), now=0.0)
    assert [(ticket.instance_id, ticket.nonce) for ticket in tickets] == [("instance-0", NEAR), ("instance-1", NEAR + "0")]


@pytest.mark.parametrize("expires_at", [0, 1, 4102444800, "2026-12-24T00:00:00Z", None])
def test_the_lifetime_is_counted_here_whatever_time_chutes_clock_states(expires_at):
    (ticket, *_) = e2ee.parse_discovery(discovery_answer(nonce_expires_at=expires_at), now=1000.0)
    assert ticket.expires_at == 1055.0


def test_two_instances_with_one_id_or_one_key_are_refused_and_none_is_no_instances():
    one = json.loads(discovery_answer())["instances"][0]
    for second in ({**one, "nonces": ["m" * 20]}, {**one, "instance_id": "instance-1", "nonces": ["m" * 20]}):
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.parse_discovery(discovery_answer(instances=[one, second]), now=0.0)
        assert raised.value.outcome == "discovery_failed"
    for empty in ([], [{**one, "nonces": []}]):
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.parse_discovery(discovery_answer(instances=empty), now=0.0)
        assert (raised.value.outcome, raised.value.status) == ("no_instances", 503)


def test_a_discovery_answer_carries_each_instances_launch_config_and_chute_version():
    one = json.loads(discovery_answer())["instances"][0]
    for listed, expected in (({"config_id": "config-1", "version": "version-1"}, ("config-1", "version-1")),
                             ({"config_id": None, "version": None}, (None, None)),
                             ({"config_id": 7, "version": ["v"]}, (None, None)),  # not text: read as not listed
                             ({"config_id": "", "version": "v" * 300}, (None, None))):
        entry = {key: value for key, value in one.items() if key not in ("config_id", "version")}
        tickets = e2ee.parse_discovery(discovery_answer(instances=[{**entry, **listed}]), now=0.0)
        assert {(ticket.config_id, ticket.version) for ticket in tickets} == {expected}
    bare = {key: value for key, value in one.items() if key not in ("config_id", "version")}
    assert {(ticket.config_id, ticket.version) for ticket in e2ee.parse_discovery(
        discovery_answer(instances=[bare]), now=0.0)} == {(None, None)}  # an answer without the two fields still parses


def answer_naming(instance: FakeInstance, tag: str) -> bytes:
    return json.dumps({"nonce_expires_in": 60, "instances": [{
        "instance_id": instance.instance_id, "e2e_pubkey": instance.e2e_pubkey,
        "nonces": [f"{tag}-nonce-{index:02d}-padpadpad" for index in range(10)]}]}).encode()


async def test_a_nonce_is_only_used_with_the_key_its_own_discovery_answer_named():
    """Two discovery answers name one instance id with two keys: a request is sealed to the checked key only."""
    earlier, checked = FakeInstance("instance-0"), FakeInstance("instance-0")
    clock = Clock()
    answers = [answer_naming(earlier, "first"), answer_naming(checked, "second")]
    calls: list[str] = []

    async def fetch(chute_id: str, _: str) -> bytes:
        calls.append(chute_id)
        return answers[min(len(calls), 2) - 1]

    class OnlyTheSecondKey:
        """Stands for the evidence check: the instance's evidence binds the second key and nothing else."""

        limit = 45.0

        def serves(self, _: str) -> bool:
            return False

        async def check_many(self, instances: list[evidence.Instance], *, wait: bool | float) -> Any:
            assert all(instance.chute_id == CHUTE_ID for instance in instances)
            return {instance.instance_id: evidence.Admission(
                instance.e2e_pubkey == checked.e2e_pubkey,
                "admitted" if instance.e2e_pubkey == checked.e2e_pubkey else "report_data_key_mismatch", "")
                for instance in instances}

    discovery = e2ee.Discovery(fetch=fetch, clock=clock)
    link = transport(e2ee.ENFORCE, discovery=discovery, admissions=OnlyTheSecondKey())
    with pytest.raises(e2ee.Refused) as raised:
        await link._choose(CHUTE_ID, API_KEY, set())
    assert raised.value.outcome == "no_admitted_instance" and len(calls) == 1
    # A nonce is handed out for the key it was issued with, and for no other.
    assert discovery.take(CHUTE_ID, API_KEY, "instance-0", checked.e2e_pubkey) is None
    clock.advance(e2ee.REDISCOVER_AFTER + 1)
    ticket, exchange = await link._choose(CHUTE_ID, API_KEY, set())
    assert exchange.admission.ok and exchange.instance.e2e_pubkey == ticket.e2e_pubkey and len(calls) == 2
    assert ticket.e2e_pubkey == checked.e2e_pubkey and ticket.nonce.startswith("second-")
    # What the request is sealed to opens with the checked key, not with the earlier one.
    blob = e2ee.seal_request(BODY, ticket.e2e_pubkey, e2ee.new_response_key())
    assert checked.open(blob)["messages"] == BODY["messages"]
    with pytest.raises(Exception):  # noqa: B017, PT011 -- the AEAD refuses under the other key
        earlier.open(blob)
    # The earlier answer's nonces left the pool when the new answer named another key.
    pool = discovery._pool(CHUTE_ID, API_KEY)
    assert len(pool.tickets) == 9 and all(item.e2e_pubkey == checked.e2e_pubkey for item in pool.tickets)
    assert discovery.take(CHUTE_ID, API_KEY, "instance-0", earlier.e2e_pubkey) is None


def test_take_matches_the_instance_and_the_key_when_one_pool_holds_two_keys():
    one, other = FakeInstance("instance-0"), FakeInstance("instance-0")
    clock = Clock()
    discovery = e2ee.Discovery(clock=clock)
    pool = discovery._pool(CHUTE_ID, API_KEY)
    pool.tickets = [e2ee.Ticket("instance-0", one.e2e_pubkey, "nonce-of-the-first-key", clock() + 50),
                    e2ee.Ticket("instance-0", other.e2e_pubkey, "nonce-of-the-other-key", clock() + 50)]
    assert discovery.take(CHUTE_ID, API_KEY, "instance-0", other.e2e_pubkey).nonce == "nonce-of-the-other-key"
    assert discovery.take(CHUTE_ID, API_KEY, "instance-0", other.e2e_pubkey) is None
    assert discovery.take(CHUTE_ID, API_KEY, "instance-1", one.e2e_pubkey) is None
    assert discovery.take(CHUTE_ID, API_KEY, "instance-0", one.e2e_pubkey).nonce == "nonce-of-the-first-key"


async def test_a_slow_discovery_holds_neither_another_chute_nor_a_request_that_has_nonces():
    other_chute = "22222222-2222-5333-8444-555555555555"
    clock, hold = Clock(), asyncio.Event()

    async def fetch(chute_id: str, _: str) -> bytes:
        if chute_id == CHUTE_ID:
            await hold.wait()
        return discovery_answer()

    discovery = e2ee.Discovery(fetch=fetch, clock=clock)
    waiting = asyncio.create_task(discovery.instances(CHUTE_ID, API_KEY))
    await asyncio.sleep(0)
    # Another chute's discovery is answered while this one waits on Chutes.
    assert await asyncio.wait_for(discovery.instances(other_chute, API_KEY), 1) and not waiting.done()
    hold.set()
    assert await waiting
    # With nonces left, a request does not wait behind a second discovery call that is under way.
    hold.clear()
    clock.advance(e2ee.REDISCOVER_AFTER + 1)
    forced = asyncio.create_task(discovery.instances(CHUTE_ID, API_KEY, again=True))
    await asyncio.sleep(0)
    assert await asyncio.wait_for(discovery.instances(CHUTE_ID, API_KEY), 1) and not forced.done()
    hold.set()
    assert await forced


async def test_two_requests_without_nonces_share_one_discovery_call(chutes):
    discovery = e2ee.Discovery()
    listed = await asyncio.gather(*(discovery.instances(CHUTE_ID, API_KEY) for _ in range(5)))
    assert chutes.calls["discovery"] == 1 and all(item == listed[0] for item in listed)


async def test_instances_and_nonces_are_kept_and_each_nonce_is_used_once(chutes):
    link = transport()
    for _ in range(12):
        response, _ = await send(link)
        assert response.status_code == 200
    sent = [item.headers["x-e2e-nonce"] for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert len(sent) == 12 == len(set(sent)) and chutes.used == sent
    assert chutes.calls["discovery"] == 1 and chutes.calls["models"] == 1  # 30 nonces came with the one answer
    for _ in range(18):
        await send(link)
    assert chutes.calls["discovery"] == 1 and not chutes.nonces  # all 30 used, none twice
    await send(link)
    assert chutes.calls["discovery"] == 2  # only now is discovery asked again


async def test_a_nonce_past_its_lifetime_is_never_sent(chutes):
    clock = Clock()
    link = transport(discovery=e2ee.Discovery(clock=clock))
    await send(link)
    first_batch = set(chutes.nonces) | set(chutes.used)
    clock.advance(54)
    await send(link)
    assert chutes.calls["discovery"] == 1
    clock.advance(2)  # 56 s after the answer: its nonces had 60 s and the margin is 5
    await send(link)
    assert chutes.calls["discovery"] == 2 and chutes.used[-1] not in first_batch
    assert len(set(chutes.used)) == 3


async def test_a_nonce_the_relay_rejects_is_replaced_by_a_fresh_one(chutes):
    chutes.invoke_any = [(403, BAD_NONCE)]
    response, data = await send(transport())
    assert response.status_code == 200 and json.loads(data) == chutes.answer
    nonces = [item.headers["x-e2e-nonce"] for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert len(nonces) == 2 == len(set(nonces))
    assert len(chutes.blobs) == 1  # the rejected attempt was not processed; the second has its own encapsulation
    assert e2ee.outcome_counts() == {"nonce_rejected": 1, "served_unadmitted": 1}


async def test_a_request_whose_nonces_are_all_rejected_fails_and_never_uses_the_plain_route(chutes):
    chutes.invoke_any = [(403, BAD_NONCE)] * 10
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_nonce_rejected")
    assert response.headers["x-should-retry"] == "false" and e2ee.STATE_HEADER not in response.headers
    assert chutes.calls["invoke"] == e2ee.MAX_ATTEMPTS and chutes.calls["plain"] == 0
    assert len({item.headers["x-e2e-nonce"] for item in chutes.requests if item.url.path == "/e2e/invoke"}) == 3


async def test_an_instance_at_capacity_is_left_out_and_another_one_serves(chutes):
    chutes.invoke_errors = {"instance-0": [(429, CAPACITY)] * 9, "instance-1": [(429, CAPACITY)] * 9}
    for _ in range(6):
        response, _ = await send(transport(discovery=e2ee.Discovery()))
        assert response.status_code == 200 and chutes.invoked[-1] == "instance-2"
    attempts = chutes.invoked
    assert all(len(set(attempts[index:index + 2])) == 2 for index in range(len(attempts) - 1) if attempts[index] != "instance-2")


async def test_every_instance_at_capacity_is_a_429_and_never_the_plain_route(chutes):
    chutes.invoke_any = [(429, CAPACITY)] * 9
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (429, "chutes_e2ee_instance_at_capacity")
    assert sorted(chutes.invoked) == ["instance-0", "instance-1", "instance-2"] and chutes.calls["plain"] == 0
    assert e2ee.outcome_counts() == {"instance_at_capacity": 4}  # three attempts and the request


@pytest.mark.parametrize(("status", "detail"), [(410, "Instance is no longer active"),
                                                (502, "Instance requires key exchange, try a different instance"),
                                                (404, "Instance not found")])
async def test_an_instance_that_left_is_replaced(chutes, status, detail):
    chutes.invoke_errors = {"instance-0": [(status, detail)] * 9, "instance-2": [(status, detail)] * 9}
    for _ in range(4):
        response, _ = await send(transport(discovery=e2ee.Discovery()))
        assert response.status_code == 200 and chutes.invoked[-1] == "instance-1"


@pytest.mark.parametrize(("status", "detail", "expected", "code"), [
    (400, "SECRET-UPSTREAM-DETAIL", 400, "upstream_rejected_request"),
    (401, "Invalid token", 401, "upstream_account"),
    (402, "Quota exceeded", 402, "upstream_account"),
    (403, "Chute access denied", 403, "upstream_account"),
    (429, "Rate limit exceeded", 429, "upstream_rate_limited"),
    (404, "Chute not found", 502, "upstream_error"),
    (500, "Instance returned status 500", 500, "upstream_error"),
    (503, "Chute is disabled", 503, "upstream_error"),
    (302, "elsewhere", 502, "upstream_error"),
])
async def test_an_upstream_error_keeps_its_status_and_gets_a_fixed_text(chutes, status, detail, expected, code):
    chutes.invoke_any = [(status, detail)]
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (expected, f"chutes_e2ee_{code}")
    assert detail.encode() not in data and json.loads(data)["error"]["type"] == "upstream_error"
    assert response.headers["x-should-retry"] == "false"
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0  # no second attempt, no other route


async def test_a_rate_limited_discovery_is_an_error_and_is_not_asked_again_before_its_delay(chutes):
    clock = Clock()
    link = transport(discovery=e2ee.Discovery(clock=clock))
    chutes.discovery_status = (429, {"retry-after": "7"})
    for _ in range(3):
        response, data = await send(link)
        assert (response.status_code, error_code(data)) == (429, "chutes_e2ee_discovery_rate_limited")
    assert chutes.calls["discovery"] == 1 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    chutes.discovery_status = None
    clock.advance(6)
    assert (await send(link))[0].status_code == 429 and chutes.calls["discovery"] == 1
    clock.advance(2)
    assert (await send(link))[0].status_code == 200 and chutes.calls["discovery"] == 2


async def test_a_rate_limited_discovery_does_not_stop_requests_that_still_have_nonces(chutes):
    clock = Clock()
    link = transport(discovery=e2ee.Discovery(clock=clock))
    await send(link)
    chutes.discovery_status = (429, {})
    for _ in range(29):
        assert (await send(link))[0].status_code == 200
    assert chutes.calls["discovery"] == 1
    assert (await send(link))[0].status_code == 429 and chutes.calls["discovery"] == 2


@pytest.mark.parametrize(("status", "expected", "code"), [(401, 401, "upstream_account"), (402, 402, "upstream_account"),
                                                         (404, 503, "no_instances"), (500, 502, "discovery_failed")])
async def test_a_failed_discovery_is_an_error(chutes, status, expected, code):
    chutes.discovery_status = (status, {})
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (expected, f"chutes_e2ee_{code}")
    assert chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0


async def test_an_unreachable_encrypted_route_is_a_connection_error_not_the_plain_route(chutes, monkeypatch):
    async def down(_transport: Any, item: httpx.Request) -> httpx.Response:
        if item.url.path == "/e2e/invoke":
            raise httpx.ConnectError("down")
        return await chutes(item)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", down)
    with pytest.raises(httpx.ConnectError):
        await send(transport())
    assert chutes.calls["plain"] == 0 and e2ee.outcome_counts() == {"upstream_unreachable": 1}


# --- model -> chute id ----------------------------------------------------------------------------------------

async def test_the_chute_id_comes_from_the_public_model_list_and_is_kept(chutes):
    clock = Clock()
    ids = e2ee.ChuteIds(clock=clock)
    link = transport(chute_ids=ids)
    for _ in range(3):
        await send(link)
    assert chutes.calls["models"] == 1
    listing = next(item for item in chutes.requests if item.url.path == "/v1/models")
    assert "authorization" not in listing.headers  # the public list needs no key
    assert all(item.headers["x-chute-id"] == CHUTE_ID for item in chutes.requests if item.url.path == "/e2e/invoke")
    # A list that is due is fetched beside the request, which goes on with the id already known.
    clock.advance(e2ee.MODELS_TTL + 1)
    await send(link)
    await asyncio.wait({ids._task})
    await send(link)
    assert chutes.calls["models"] == 2


async def test_a_model_the_list_does_not_name_fails_and_never_uses_the_plain_route(chutes):
    clock = Clock()
    link = transport(chute_ids=e2ee.ChuteIds(clock=clock))
    for _ in range(3):
        response, data = await send(link, {**BODY, "model": "unit/Unknown-TEE"})
        assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_chute_unresolved")
    assert chutes.calls == {"models": 1, "discovery": 0, "invoke": 0, "evidence": 0, "plain": 0, "measurements": 0, "digests": 0,
                            "instance_evidence": 0}
    # A model that appears later is found after the retry delay, not on every request.
    chutes.models["unit/Unknown-TEE"] = CHUTE_ID
    clock.advance(e2ee.MODELS_RETRY + 1)
    assert (await send(link, {**BODY, "model": "unit/Unknown-TEE"}))[0].status_code == 200


async def test_a_model_list_that_fails_keeps_the_ids_already_known(chutes, monkeypatch):
    clock = Clock()
    link = transport(chute_ids=e2ee.ChuteIds(clock=clock))
    await send(link)
    del chutes.models[MODEL]
    chutes.models = {}
    monkeypatch.setattr(e2ee, "MAX_MODELS_BYTES", 1)  # the list no longer fits: the fetch fails
    clock.advance(e2ee.MODELS_TTL + 1)
    assert (await send(link))[0].status_code == 200
    fresh = transport(chute_ids=e2ee.ChuteIds())
    response, data = await send(fresh)
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_chute_unresolved")


# --- the transport: a request and its answer ------------------------------------------------------------------

async def test_a_request_goes_encrypted_to_one_instance_and_the_answer_comes_back_as_the_engine_wrote_it(chutes):
    body = {**BODY, "temperature": 0.2, "max_tokens": 64, "top_p": 0.9, "seed": 7, "stop": ["END"],
            "response_format": {"type": "json_object"}, "tool_choice": "auto",
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            "reasoning_effort": "low", "logprobs": True, "user": "u-1"}
    response, data = await send(transport(), body)
    assert response.status_code == 200 and data == json.dumps(chutes.answer).encode()
    assert response.headers["content-type"] == "application/json"
    assert e2ee.marker_state(response.headers[e2ee.STATE_HEADER]) == "record"
    assert response.headers[e2ee.STATE_HEADER] not in e2ee.MODES and response.headers["x-ratelimit-remaining-requests"] == "41"
    (invoke,) = [item for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert str(invoke.url) == "https://api.chutes.ai/e2e/invoke" and invoke.method == "POST"
    assert invoke.headers["x-e2e-path"] == "/v1/chat/completions" and invoke.headers["x-e2e-stream"] == "false"
    assert invoke.headers["x-instance-id"] in {"instance-0", "instance-1", "instance-2"}
    assert invoke.headers["user-agent"] == "AsyncOpenAI/Python 2.33.0" and "x-e2ee-usage-passthrough" not in invoke.headers
    assert invoke.extensions["timeout"]["read"] == 600.0  # the request's own timeouts
    # Nothing of the request is readable on the wire; the instance reads exactly what the client sent.
    assert PROMPT.encode() not in invoke.content and b"lookup" not in invoke.content
    (opened,) = chutes.opened
    assert opened.pop("e2e_response_pk") and opened == body
    assert chutes.calls["plain"] == 0


async def test_a_large_request_is_sealed_off_the_event_loop_and_served(chutes, monkeypatch):
    sealed_in_thread: list[str] = []
    to_thread = asyncio.to_thread

    async def spy(function: Any, *args: Any) -> Any:
        sealed_in_thread.append(function.__name__)
        return await to_thread(function, *args)
    monkeypatch.setattr(e2ee.asyncio, "to_thread", spy)
    await send(transport())
    assert sealed_in_thread == []  # a small request and a small answer stay on the event loop
    large = {**BODY, "messages": [{"role": "user", "content": "y" * e2ee.OFF_LOOP_FROM}]}
    response, _ = await send(transport(), large)
    # The body is parsed, then serialised, compressed and encrypted, in worker threads; the small answer is not.
    assert response.status_code == 200 and sealed_in_thread == ["_request_fields", "seal_request"]
    opened = dict(chutes.opened[-1])
    assert opened.pop("e2e_response_pk") and opened == large


@pytest.mark.parametrize(("content", "why"), [
    (lambda: secrets.token_urlsafe(e2ee.OFF_LOOP_FROM + 4096), "a blob of the size limit or more"),
    (lambda: "z" * (e2ee.ON_LOOP_PLAIN_BYTES + 1), "a small blob that inflates past what is opened in place"),
], ids=["large-blob", "small-blob-large-document"])
async def test_a_large_answer_is_opened_off_the_event_loop_and_served(chutes, monkeypatch, content, why):
    in_thread: list[str] = []
    to_thread = asyncio.to_thread

    async def spy(function: Any, *args: Any) -> Any:
        in_thread.append(function.__name__)
        return await to_thread(function, *args)
    monkeypatch.setattr(e2ee.asyncio, "to_thread", spy)
    chutes.answer = {**support.ANSWER, "choices": [{"index": 0, "finish_reason": "stop",
                                                    "message": {"role": "assistant", "content": content()}}]}
    response, data = await send(transport())
    # Decrypted, inflated and checked to be a JSON object in a worker thread; the small request was not.
    assert response.status_code == 200 and in_thread == ["open_answer"], why
    assert data == json.dumps(chutes.answer).encode()
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}
    await checked()


async def test_a_large_stream_chunk_is_decrypted_off_the_event_loop_and_served(chutes, monkeypatch):
    in_thread: list[tuple[str, int]] = []
    to_thread = asyncio.to_thread

    async def spy(function: Any, *args: Any) -> Any:
        in_thread.append((function.__name__, len(args[0])))
        return await to_thread(function, *args)
    monkeypatch.setattr(e2ee.asyncio, "to_thread", spy)
    large = secrets.token_urlsafe(e2ee.OFF_LOOP_FROM)  # one chunk whose relay event is past the threshold
    chutes.events = [support.chunk({"role": "assistant", "content": ""}, support.usage(0)),
                     support.chunk({"content": large}, support.usage(1)),
                     support.chunk({"content": "-END"}, support.usage(2)),
                     support.chunk({}, support.usage(3), finish="stop"), "data: [DONE]", "\n\n"]
    response, data = await send(transport(), {**BODY, "stream": True})
    assert response.status_code == 200 and data == "".join(chutes.events).encode()
    # Only the event of the large chunk went to a worker thread; the small ones were handled in place.
    assert [name for name, _ in in_thread] == ["_event"] and in_thread[0][1] >= e2ee.OFF_LOOP_FROM
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}
    await checked()


async def test_the_stream_decryptor_gives_the_same_events_in_place_and_off_the_loop():
    response_key = e2ee.new_response_key()
    public = base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    events = [support.chunk({"content": "z" * e2ee.OFF_LOOP_FROM}, support.usage(1)),
              support.chunk({"content": "tail"}, support.usage(2)), "data: [DONE]", "\n\n"]
    lines = b"".join(FakeInstance.stream(events, public))
    for size in (97, 65536, len(lines)):
        in_place, off_loop = e2ee.StreamDecryptor(response_key), e2ee.StreamDecryptor(response_key)
        first: list[bytes] = []
        second: list[bytes] = []
        for piece in support.pieces(lines, size):
            first += in_place.feed(piece)
            second += await off_loop.feed_off_loop(piece)
        assert first == second and b"".join(first) == "".join(events[:3]).encode() + b"\n\n"
        assert in_place.done and off_loop.done
    # A relay event past the size limit is refused before its line end arrives, on both paths.
    for feed in (e2ee.StreamDecryptor(response_key).feed, e2ee.StreamDecryptor(response_key).feed_off_loop):
        with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
            result = feed(b"data: " + b"x" * (e2ee.MAX_EVENT_BYTES + 1))
            if asyncio.iscoroutine(result):
                await result
        assert raised.value.outcome == "stream_error" and "larger than the limit" in raised.value.reason


def test_an_answer_is_opened_within_the_limit_it_is_given():
    response_key = e2ee.new_response_key()
    public = base64.b64encode(response_key.public_key().public_bytes_raw()).decode()
    sealed = FakeInstance.seal(json.dumps({"text": "z" * 4096}).encode(), public)
    assert len(sealed) < 1400  # compression hides the size of the document
    assert json.loads(e2ee.open_answer(sealed, response_key))["text"] == "z" * 4096
    with pytest.raises(e2ee._OverLimit):  # the caller opens it again in a worker thread
        e2ee.open_answer(sealed, response_key, 1024)
    # Past the largest answer the route carries it is refused, wherever it is opened.
    huge = FakeInstance.seal(b" " * (e2ee.MAX_PLAIN_BYTES + 1), public)
    with pytest.raises(e2ee.Refused) as raised:
        e2ee.open_answer(huge, response_key)
    assert raised.value.outcome == "decrypt_failed" and "larger than the limit" in raised.value.reason
    # An answer that is not a JSON object is refused in both places.
    for limit in (e2ee.ON_LOOP_PLAIN_BYTES, e2ee.MAX_PLAIN_BYTES):
        with pytest.raises(e2ee.Refused) as raised:
            e2ee.open_answer(FakeInstance.seal(b"[1, 2]", public), response_key, limit)
        assert raised.value.outcome == "decrypt_failed"


# --- one connection pool to the relay ---------------------------------------------------------------------------

async def test_every_encrypted_request_goes_through_one_shared_pool(chutes, monkeypatch):
    """The row guard builds a client per request. Their encrypted requests share one transport, which a
    client's close does not close; the requests the route does not rewrite stay on the client's own."""
    sent: list[tuple[str, Any]] = []

    async def spy(used: Any, request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, used))
        return await chutes(request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", spy)
    monkeypatch.setattr(e2ee, "MODE", e2ee.RECORD)
    closed: list[Any] = []
    close = httpx.AsyncHTTPTransport.aclose

    async def closing(used: Any) -> None:
        closed.append(used)
        await close(used)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "aclose", closing)
    own: list[Any] = []
    for _ in range(3):
        client = e2ee.http_client(is_async=True, tags={"origin=chutes", "tee"}, api_key=API_KEY)
        own.append(client._transport)
        response = await client.post("https://llm.chutes.ai/v1/chat/completions", json=BODY)
        assert response.status_code == 200
        assert (await client.get("https://llm.chutes.ai/v1/models")).status_code == 200  # not rewritten
        await client.aclose()
    invokes = [used for path, used in sent if path == "/e2e/invoke"]
    pool = e2ee.relay()
    assert len(invokes) == 3 and all(used is pool for used in invokes)
    assert type(pool) is httpx.AsyncHTTPTransport and all(used is not pool for used in own)
    assert [used for path, used in sent if path == "/v1/models" and used in own] == own
    # Each client closed its own transport and never the shared one.
    assert closed == own
    # The pool: no cap on the connections in use, idle ones kept for httpx's default time.
    assert e2ee.RELAY_LIMITS == httpx.Limits(max_connections=None, max_keepalive_connections=64, keepalive_expiry=5.0)
    assert e2ee.relay() is pool
    await checked()
    await e2ee.aclose()
    assert closed == [*own, pool] and e2ee.relay() is not pool


async def test_the_shared_pool_keeps_its_connection_across_requests_and_client_closes(monkeypatch, tmp_path):
    """Over real sockets (loopback TLS 1.3): three requests, each next to a per-request client that is built
    and closed as the row guard's are, use one connection."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "relay.test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                   .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
                   .not_valid_after(now + datetime.timedelta(hours=1))
                   .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
                   .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
                   .sign(key, hashes.SHA256()))
    (tmp_path / "cert.pem").write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    (tmp_path / "key.pem").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    served = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    served.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    trusted = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # verifies the chain and the name, as evidence.TLS does
    trusted.load_verify_locations(cafile=str(tmp_path / "cert.pem"))
    trusted.minimum_version = ssl.TLSVersion.TLSv1_3
    connections: list[str] = []
    bodies: list[bytes] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer.get_extra_info("ssl_object").version())
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).lower()
                bodies.append(await reader.readexactly(int(re.search(rb"content-length: (\d+)", head).group(1))))
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/octet-stream\r\ncontent-length: 2\r\n\r\nok")
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0, ssl=served)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(evidence, "TLS", trusted)
    monkeypatch.setattr(e2ee, "MODE", e2ee.RECORD)
    await e2ee.aclose()
    try:
        for index in range(3):
            client = e2ee.http_client(is_async=True, tags={"tee"}, api_key=API_KEY)  # one per request
            response = await e2ee.relay().handle_async_request(httpx.Request(
                "POST", f"https://127.0.0.1:{port}/e2e/invoke", content=b"blob-%d" % index))
            assert response.status_code == 200 and await response.aread() == b"ok"
            await response.aclose()
            await client.aclose()
        assert connections == ["TLSv1.3"] and bodies == [b"blob-0", b"blob-1", b"blob-2"]
    finally:
        await e2ee.aclose()
        server.close()
        await server.wait_closed()


async def test_an_instance_that_restarts_with_a_new_key_is_checked_as_new_and_served(chutes, monkeypatch):
    """The same instance id with a new key: nothing the old key passed counts for it, and it is served once an
    answer binds it, which is asked for as soon as the chute may be asked again."""
    clock = Clock()
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier,
                                                                    clock=lambda: support.time_now() + clock.now))
    clock.now = 0.0
    chutes.instances = chutes.instances[:1]
    link = transport(e2ee.ENFORCE, discovery=e2ee.Discovery(clock=clock))
    response, _ = await send(link)
    assert response.status_code == 200 and chutes.calls["evidence"] == 1
    before = chutes.instances[0]
    chutes.instances[0] = FakeInstance("instance-0")  # it restarted
    assert chutes.instances[0].e2e_pubkey != before.e2e_pubkey
    clock.advance(chutes.nonce_lifetime + 1)  # the nonces issued with the earlier key have run out
    response, data = await send(link)
    # The answer held is the old guest's: it says nothing about the new key, and the chute was asked a minute ago.
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    # Discovery was asked for the instance known as admitted, MAX_TURNS times at the most.
    assert chutes.calls["evidence"] == 1 and chutes.calls["discovery"] == 1 + e2ee.MAX_TURNS and chutes.calls["invoke"] == 1
    clock.advance(evidence.EVIDENCE_FLOOR)
    response, _ = await send(link)
    assert response.status_code == 200 and chutes.calls["evidence"] == 2 and chutes.calls["instance_evidence"] == 0
    assert evidence.outcome_counts() == {"admitted": 2}  # a restart is not counted as a mismatch
    assert len(chutes.opened) == 2  # the stand-in opened the second request with the new key
    # Both keys of that instance id are now verified, each once: a third request asks for no evidence.
    response, _ = await send(link)
    assert response.status_code == 200 and chutes.calls["evidence"] == 2


async def test_tool_calls_reasoning_and_usage_come_back_unchanged(chutes):
    chutes.answer = support.TOOL_ANSWER
    response, data = await send(transport())
    answer = json.loads(data)
    assert data == json.dumps(support.TOOL_ANSWER).encode()
    assert answer["choices"][0]["message"]["tool_calls"][0]["function"] == {"name": "lookup", "arguments": '{"city":"Oslo"}'}
    assert answer["choices"][0]["message"]["reasoning_content"] == "SECRET-REASONING"
    assert answer["usage"] == {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29, "prompt_tokens_details": {"cached_tokens": 4}}


async def test_text_completions_use_the_same_route_with_their_own_path(chutes):
    response, _ = await send(transport(), {"model": MODEL, "prompt": PROMPT}, "/v1/completions")
    assert response.status_code == 200
    assert chutes.requests[-1].headers["x-e2e-path"] == "/v1/completions"


async def test_a_stream_comes_back_event_for_event_as_the_plain_route_gives_it(chutes):
    body = {**BODY, "stream": True, "stream_options": {"include_usage": True}}
    response, data = await send(transport(), body)
    assert response.status_code == 200 and response.headers["content-type"] == "text/event-stream"
    assert e2ee.marker_state(response.headers[e2ee.STATE_HEADER]) == "record"
    assert chutes.requests[-1].headers["x-e2e-stream"] == "true"
    plain = await chutes(request(body))  # what the plain route answers for the same engine output
    assert payloads(data) == payloads(await plain.aread()) and data == "".join(EVENTS).encode()
    events = payloads(data)
    assert events[-1] == "[DONE]" and json.loads(events[-2])["usage"] == support.usage(7)  # the final usage chunk
    assert all("usage" in json.loads(event) for event in events[:-1])
    assert b"in the clear" not in data and b"e2e" not in data  # the relay's own copies are not forwarded
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}


def change_chunk(number: int):
    def tamper(data: bytes) -> bytes:
        marker = b'{"e2e": "'
        position = -1
        for _ in range(number):
            position = data.index(marker, position + 1)
        at = position + len(marker) + 24
        return data[:at] + (b"B" if data[at:at + 1] != b"B" else b"C") + data[at + 1:]
    return tamper


async def test_a_changed_answer_is_an_error_without_content(chutes):
    def tamper(data: bytes) -> bytes:
        changed = bytearray(data)
        changed[1200] ^= 1
        return bytes(changed)
    chutes.tamper = tamper
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_decrypt_failed")
    assert b"SECRET" not in data and chutes.calls["plain"] == 0 and chutes.calls["invoke"] == 1
    assert e2ee.outcome_counts() == {"decrypt_failed": 1}


async def test_an_answer_that_decrypts_to_something_else_than_a_json_object_is_an_error(chutes):
    chutes.answer = ["not", "an", "object"]
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_decrypt_failed")


async def test_a_changed_stream_chunk_ends_the_stream_with_an_error(chutes):
    chutes.tamper = change_chunk(3)
    response = await transport().handle_async_request(request({**BODY, "stream": True}))
    seen = b""
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        async for piece in response.aiter_raw():
            seen += piece
    await response.aclose()
    assert raised.value.outcome == "stream_decrypt_failed"
    assert len(payloads(seen)) == 2 and b"[DONE]" not in seen  # what was authenticated before it, and no end marker
    assert e2ee.outcome_counts() == {"stream_decrypt_failed": 1} and chutes.streams[0].closed


async def test_a_stream_chunk_the_relay_sends_twice_ends_the_stream_with_an_error(chutes):
    def twice(data: bytes) -> bytes:
        lines = data.split(b"\n\n")
        index = next(number for number, line in enumerate(lines) if b'"e2e":' in line)
        return b"\n\n".join([*lines[:index + 1], lines[index], *lines[index + 1:]])
    chutes.tamper = twice
    response = await transport().handle_async_request(request({**BODY, "stream": True}))
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        async for _ in response.aiter_raw():
            pass
    await response.aclose()
    assert (raised.value.outcome, raised.value.reason) == ("stream_error", "a stream chunk was sent twice")
    assert e2ee.outcome_counts() == {"stream_error": 1} and chutes.calls["plain"] == 0


@pytest.mark.parametrize("cut", [1, 4, 9])
async def test_a_stream_cut_before_the_encrypted_done_is_an_error_not_an_answer(chutes, cut):
    chutes.cut_stream_after = cut
    chutes.tamper = lambda data: data + b"data: [DONE]\n\n"  # the relay's own end marker is not the instance's
    response = await transport().handle_async_request(request({**BODY, "stream": True}))
    seen = b""
    with pytest.raises(e2ee.EncryptedStreamFailed) as raised:
        async for piece in response.aiter_raw():
            seen += piece
    await response.aclose()
    assert raised.value.outcome == "stream_truncated" and isinstance(raised.value, httpx.TransportError)
    assert b"[DONE]" not in seen and e2ee.outcome_counts() == {"stream_truncated": 1}


async def test_a_connection_lost_mid_stream_and_a_reader_that_stops_are_counted(chutes):
    chutes.stream_failure = httpx.ReadError("reset")
    chutes.cut_stream_after = 4
    response = await transport().handle_async_request(request({**BODY, "stream": True}))
    with pytest.raises(httpx.ReadError):
        async for _ in response.aiter_raw():
            pass
    await response.aclose()
    chutes.stream_failure = chutes.cut_stream_after = None
    response = await transport().handle_async_request(request({**BODY, "stream": True}))
    await response.aclose()  # the client went away before reading
    assert e2ee.outcome_counts() == {"stream_interrupted": 1, "stream_closed": 1}
    assert all(stream.closed for stream in chutes.streams)


async def test_only_chat_and_text_completions_are_carried_and_nothing_else_goes_in_the_clear(chutes):
    link = transport()
    for path, body in (("/v1/embeddings", {"model": MODEL, "input": PROMPT}), ("/v1/responses", BODY),
                       ("/v1/chat/completions/extra", BODY)):
        response, data = await send(link, body, path)
        assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_not_covered")
    response = await link.handle_async_request(request(b"", "/v1/chat/completions", method="GET"))
    assert response.status_code == 502
    assert chutes.requests == []  # refused before any network call
    listing = await link.handle_async_request(request(b"", "/v1/models", method="GET"))  # listing models carries no content
    assert listing.status_code == 200 and chutes.calls == {"models": 1, "discovery": 0, "invoke": 0, "evidence": 0, "plain": 0, "measurements": 0, "digests": 0,
                            "instance_evidence": 0}
    assert e2ee.outcome_counts() == {"not_covered": 4}


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"messages": []}', b'{"model": 7}', b"\xff\xfe"])
async def test_a_request_body_that_is_not_a_json_object_with_a_model_is_refused(chutes, body):
    response, data = await send(transport(), body)
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_request_not_json")
    assert chutes.requests == []


async def test_an_unexpected_failure_is_a_refusal_never_the_plain_route(chutes, monkeypatch):
    def broken(*_: Any, **__: Any) -> bytes:
        raise RuntimeError("SECRET-DETAIL")
    monkeypatch.setattr(e2ee, "seal_request", broken)
    response, data = await send(transport())
    assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_transport_error")
    assert b"SECRET" not in data and chutes.calls["plain"] == 0 and chutes.calls["invoke"] == 0


def test_the_sync_client_of_such_a_row_refuses_requests(chutes, monkeypatch):
    seen: list[httpx.Request] = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda _transport, item: seen.append(item) or httpx.Response(200, content=b"{}"))
    sync = e2ee.RefusingSyncTransport(mode=e2ee.ENFORCE)
    response = sync.handle_request(request())
    assert (response.status_code, error_code(response.content)) == (502, "chutes_e2ee_not_covered")
    assert e2ee.STATE_HEADER not in response.headers and seen == []
    assert sync.handle_request(request(b"", "/v1/models", method="GET")).status_code == 200 and len(seen) == 1


# --- record and enforce ---------------------------------------------------------------------------------------

async def test_record_serves_at_once_and_counts_the_evidence_check(chutes, caplog):
    link = transport(e2ee.RECORD)
    with caplog.at_level(logging.INFO):
        response, _ = await send(link)  # does not wait for the evidence check
        assert response.status_code == 200 and e2ee.outcome_counts() == {"served_unadmitted": 1}
        await checked()
        for _ in range(6):
            assert (await send(link))[0].status_code == 200
    assert e2ee.outcome_counts() == {"served_unadmitted": 1, "served": 6}
    # One evidence call for the chute, with a nonce of the gateway's own; it is not repeated.
    assert chutes.calls["evidence"] == 1 and evidence.HEX64.fullmatch(chutes.evidence_nonces[0])
    assert chutes.calls["measurements"] == 1 and chutes.calls["digests"] == 1 and chutes.calls["instance_evidence"] == 0
    assert evidence.outcome_counts() == {"admitted": 3}
    assert "outcome=admitted reason=VM image 1.6.0" in caplog.text and "gpu=gpu_nonce_bound" in caplog.text


async def test_record_serves_over_the_encrypted_route_when_every_evidence_check_fails(chutes, caplog):
    chutes.evidence_rows = {instance.instance_id: NOT_LISTED for instance in chutes.instances}
    link = transport(e2ee.RECORD)
    with caplog.at_level(logging.INFO):
        await send(link)
        await checked()
        for _ in range(9):
            response, data = await send(link)
            assert response.status_code == 200 and json.loads(data) == chutes.answer
    assert e2ee.outcome_counts() == {"served_unadmitted": 10}
    assert chutes.calls["invoke"] == 10 and chutes.calls["plain"] == 0 and chutes.calls["evidence"] == 1
    failed = evidence.outcome_counts()["measurement_not_listed"]
    assert failed == 3  # one count per instance, not one per request
    # The list was fetched once: a copy less than a minute old is not fetched again for a quote it does not list.
    assert chutes.calls["measurements"] == 1
    lines = [item.getMessage() for item in caplog.records if "measurement_not_listed" in item.getMessage()]
    assert len(lines) == failed and all(line.startswith("chutes evidence: instance=instance-") for line in lines)
    # Instance id, outcome and reason only, in what the two modules write.
    written = "\n".join(item.getMessage() for item in caplog.records if item.name.startswith("kubetee."))
    assert "measurement_not_listed" in written
    for secret in (PROMPT, "SECRET-ANSWER", API_KEY, chutes.evidence_nonces[0], *chutes.used,
                   *(instance.e2e_pubkey[:32] for instance in chutes.instances)):
        assert secret not in written
    # No other logger saw the prompt, the answer or the key either.
    for secret in (PROMPT, "SECRET-ANSWER", API_KEY):
        assert secret not in caplog.text


async def test_record_prefers_instances_whose_check_passed(chutes):
    chutes.evidence_rows = {"instance-0": NOT_LISTED, "instance-2": {"report_data": bytes(64)}}
    link = transport(e2ee.RECORD)
    await send(link)
    await checked()
    del chutes.invoked[:]
    for _ in range(9):
        await send(link)
    assert set(chutes.invoked) == {"instance-1"}
    # With its nonces used up the others still serve, in record.
    for _ in range(3):
        assert (await send(link))[0].status_code == 200
    assert e2ee.outcome_counts()["served"] in {9, 10} and chutes.calls["plain"] == 0


async def test_enforce_waits_for_the_check_and_serves_admitted_instances(chutes):
    link = transport(e2ee.ENFORCE)
    for _ in range(5):
        response, data = await send(link)
        assert response.status_code == 200 and e2ee.marker_state(response.headers[e2ee.STATE_HEADER]) == "enforce"
    assert e2ee.outcome_counts() == {"served": 5} and chutes.calls["evidence"] == 1
    # The measurement list, then the chute's evidence, came before the first encrypted request.
    order = [item.url.path.rsplit("/", 1)[-1] for item in chutes.requests if item.url.host == "api.chutes.ai"]
    assert order.index("measurements") < order.index("evidence") < order.index("invoke")


async def test_the_evidence_route_asking_for_a_key_shows_under_an_outcome_of_its_own(chutes, caplog):
    chutes.evidence_status = 401
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        response, _ = await send(transport(e2ee.RECORD))
        await checked()
    assert response.status_code == 200 and e2ee.outcome_counts() == {"served_unadmitted": 1}
    assert evidence.outcome_counts() == {"evidence_unauthorized": 3} and chutes.calls["evidence"] == 1
    assert "outcome=evidence_unauthorized reason=the evidence route refuses a call without a key (status 401)" in caplog.text
    # The same failure under enforce serves nothing.
    evidence.ADMISSIONS.clear()
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance") and chutes.calls["plain"] == 0


async def test_enforce_uses_no_instance_the_evidence_answer_lists_as_failed_or_excluded(chutes):
    chutes.evidence_failed, chutes.evidence_excluded = {"instance-0"}, {"instance-1"}
    chutes.evidence_labels = {"instance-2": None}  # the row that is there says nothing about whose it is
    link = transport(e2ee.ENFORCE)
    for _ in range(8):
        assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-2"} and chutes.calls["evidence"] == 1
    assert evidence.outcome_counts() == {"admitted": 1, "evidence_instance_failed": 1, "evidence_instance_excluded": 1}


async def test_enforce_serves_vm_image_1_6_instances_whose_quote_binds_their_workload(chutes):
    chutes.vm_16 = True
    link = transport(e2ee.ENFORCE)
    for _ in range(5):
        assert (await send(link))[0].status_code == 200
    await checked()
    assert evidence.outcome_counts() == {"admitted": 3} and chutes.calls["digests"] == 1
    # Discovery carried each instance's launch config and chute version to the check.
    listed = await link._discovery.instances(CHUTE_ID, API_KEY)
    assert {(item.config_id, item.version) for item in listed.values()} == {
        (chutes.config_ids[instance_id], chutes.chute_version) for instance_id in listed}


@pytest.mark.parametrize(("change", "outcome"), [
    ("config", "workload_config_mismatch"),  # discovery lists another launch config than the quote binds
    ("no config", "workload_config_mismatch"),
    ("version", "image_digest_mismatch"),  # the instance's chute version publishes another image
    ("no version", "image_digest_mismatch"),
    ("unpublished", "image_digest_mismatch"),
    ("digests fail", "image_digests_unavailable"),
    ("no workload", "workload_missing"),
    ("switches", "nvswitch_count_mismatch"),
])
async def test_enforce_refuses_a_1_6_instance_whose_workload_is_not_the_one_listed(chutes, change, outcome):
    chutes.vm_16 = True
    if change == "config":
        chutes.evidence_rows = {instance.instance_id: {"workload": {**chutes.workload_of(instance.instance_id),
                                                                     "config_id": "another-config"}}
                                for instance in chutes.instances}
    elif change == "no config":
        chutes.config_ids = dict.fromkeys(chutes.config_ids)  # discovery lists none; the quotes bind the real ones
        chutes.evidence_rows = {instance.instance_id: {"workload": {
            "image_digest": support.IMAGE_DIGEST, "chute_id": CHUTE_ID, "config_id": "launch-config-x"}}
            for instance in chutes.instances}
    elif change == "version":
        chutes.chute_version = "another-version"
    elif change == "no version":
        chutes.chute_version = None
    elif change == "unpublished":
        chutes.published_digests = {}
    elif change == "digests fail":
        chutes.digests_status = 429
    elif change == "no workload":
        chutes.evidence_rows = {instance.instance_id: {"shown_workload": None} for instance in chutes.instances}
    else:
        chutes.evidence_rows = {instance.instance_id: {"switches": [{"evidence": "x"}]} for instance in chutes.instances}
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert evidence.outcome_counts() == {outcome: 3} and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0


async def test_enforce_refuses_instances_on_a_vm_image_before_1_6_unless_platform_only_is_allowed(chutes, monkeypatch):
    chutes.vm_16 = False  # the instances run 1.5.0, which Chutes lists and whose quote names no chute
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert evidence.outcome_counts() == {"vm_version_below_minimum": 3} and chutes.calls["invoke"] == 0
    # A lower minimum alone is not accepted: nothing is admitted and no guest is asked for a quote.
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "1.4.0")
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier))
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert evidence.outcome_counts() == {"vm_version_below_minimum": 3, "verifier_error": 3}
    assert chutes.calls["evidence"] == 1 and chutes.calls["invoke"] == 0
    # With the platform-only setting as well they are served, and each admission is counted under its own name.
    support.allow_platform_only(monkeypatch)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier))
    for _ in range(4):
        assert (await send(transport(e2ee.ENFORCE)))[0].status_code == 200
    await checked()
    assert evidence.outcome_counts()["admitted_platform_only"] == 3 and "admitted" not in evidence.outcome_counts()
    assert e2ee.outcome_counts()["served"] == 4 and chutes.calls["digests"] == 0


async def test_enforce_stops_using_an_instance_whose_measurement_chutes_withdraws(chutes, monkeypatch):
    clock = Clock()
    started = support.time_now() - clock()
    admissions = evidence.Admissions(verify_quote=support.shell_quote_verifier, clock=lambda: started + clock(),
                                     listed=evidence.PublishedList(clock=clock))
    monkeypatch.setattr(evidence, "ADMISSIONS", admissions)
    chutes.evidence_rows = {"instance-2": {"registers": support.registers(PUBLISHED[7])}}  # another 1.6.0 host class
    link = transport(e2ee.ENFORCE, discovery=e2ee.Discovery(clock=clock))
    assert (await send(link))[0].status_code == 200
    await checked()
    turns = itertools.count()
    with monkeypatch.context() as draw:  # each instance in turn: 12 random draws miss one of the three in 2 runs of 100
        draw.setattr(e2ee.secrets, "randbelow", lambda size: next(turns) % size)
        for _ in range(11):
            assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-0", "instance-1", "instance-2"} and chutes.calls["measurements"] == 1
    # Chutes withdraws the image two of the three run. Once the list has been read again, at the latest one age
    # limit later, those two get no request: they were dropped and their new evidence matches nothing.
    chutes.measurements = [entry for entry in PUBLISHED if entry is not support.REFERENCE_16]
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE + 1)
    del chutes.invoked[:]
    for _ in range(8):  # one discovery answer carries ten nonces per instance
        assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-2"} and chutes.calls["measurements"] == 2
    await checked()  # the new checks of the two ran behind the requests, which the third instance served
    assert evidence.outcome_counts() == {"admitted": 3, "measurement_withdrawn": 2, "measurement_not_listed": 2}
    assert chutes.calls["evidence"] == 2 and e2ee.outcome_counts() == {"served": 20}
    # When the list cannot be read at all past the limit, nothing is served: an admission does not outlive it.
    chutes.measurements_status = 503
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE + 1)
    response, data = await send(link)
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert chutes.calls["evidence"] == 2  # and no guest is asked for a quote that could not be judged
    chutes.measurements_status = 200
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    assert (await send(link))[0].status_code == 200 and chutes.invoked[-1] == "instance-2"


async def test_record_does_not_wait_for_the_measurement_list(chutes, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(
        verify_quote=support.shell_quote_verifier, listed=evidence.PublishedList(clock=clock)))
    link = transport(e2ee.RECORD)
    await send(link)
    await checked()
    assert (await send(link))[0].status_code == 200 and e2ee.outcome_counts() == {"served_unadmitted": 1, "served": 1}
    # Past the age limit the list is fetched in the background: the request that finds it old is served at once
    # and counted as not admitted; the next one finds the list read and the same admissions in force.
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE + 1)
    assert (await send(link))[0].status_code == 200 and e2ee.outcome_counts() == {"served_unadmitted": 2, "served": 1}
    await asyncio.wait({evidence.ADMISSIONS.listed._task})
    assert (await send(link))[0].status_code == 200 and e2ee.outcome_counts() == {"served_unadmitted": 2, "served": 2}
    assert chutes.calls["measurements"] == 2 and chutes.calls["evidence"] == 1


@pytest.mark.parametrize("failure", [503, "not json", "empty"])
async def test_enforce_fails_closed_and_record_serves_when_the_measurement_list_cannot_be_fetched(chutes, failure):
    if failure == 503:
        chutes.measurements_status = 503
    else:
        chutes.measurements = "not a list" if failure == "not json" else []
    for _ in range(3):
        response, data = await send(transport(e2ee.ENFORCE))
        assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    # Nothing is admitted, no guest was asked for a quote, and the list is not asked for again within the minute.
    assert chutes.calls["invoke"] == 0 and chutes.calls["evidence"] == 0 and chutes.calls["measurements"] == 1
    assert evidence.outcome_counts() == {"measurements_unavailable": 3}
    response, _ = await send(transport(e2ee.RECORD))  # record counts it and serves over the encrypted route
    assert response.status_code == 200 and e2ee.outcome_counts()["served_unadmitted"] == 1
    assert chutes.calls["plain"] == 0


async def test_enforce_never_encrypts_to_a_key_that_is_not_the_one_in_the_quote(chutes):
    other = FakeInstance("someone-else")
    chutes.evidence_rows = {"instance-1": {"e2e_pubkey": other.e2e_pubkey}}
    link = transport(e2ee.ENFORCE)
    for _ in range(20):
        assert (await send(link))[0].status_code == 200
        await checked()
    assert set(chutes.invoked) == {"instance-0", "instance-2"}
    assert evidence.outcome_counts()["report_data_binding_mismatch"] == 1
    # When discovery names only that instance, the request fails.
    chutes.discovery_sample = [chutes.by_id("instance-1")]
    response, data = await send(transport(e2ee.ENFORCE, discovery=e2ee.Discovery()))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert "instance-1" not in chutes.invoked and chutes.calls["plain"] == 0


@pytest.mark.parametrize(("changes", "outcome"), [
    (NOT_LISTED, "measurement_not_listed"),
    ({"report_data": bytes(64)}, "report_data_cert_mismatch"),  # wrong report data
    ({"body_nonce": "00" * 32}, "nonce_mismatch"),
    ({"signature": base64.b64encode(bytes(256)).decode()}, "signature_invalid"),
])
async def test_enforce_fails_the_request_when_no_instance_passes(chutes, changes, outcome):
    chutes.evidence_rows = {instance.instance_id: changes for instance in chutes.instances}
    link = transport(e2ee.ENFORCE)
    for _ in range(3):
        response, data = await send(link)
        assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
        assert response.headers["x-should-retry"] == "false"
    assert chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0 and chutes.calls["evidence"] == 1
    assert evidence.outcome_counts() == {outcome: 3} and e2ee.outcome_counts() == {"no_admitted_instance": 3}


async def test_enforce_admits_nothing_when_the_quote_does_not_verify(chutes, monkeypatch):
    # The module's own verifier, in a tree without the shared quote module (the fixture's state).
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions())
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert set(evidence.outcome_counts()) == {"quote_verifier_unavailable"} and chutes.calls["invoke"] == 0

    async def rejects(_: bytes) -> evidence.Quote:
        raise evidence.Rejected("quote_invalid", "from the quote library")
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=rejects))
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert evidence.outcome_counts()["quote_invalid"] == 3 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0


async def test_enforce_with_the_real_quote_module_admits_no_quote_it_refuses(chutes, monkeypatch):
    """With the shared quote module in the tree the module's own verifier is the real one. The stand-in's rows
    carry a shell with the registers, not a TDX quote: the real verifier refuses it and nothing is sent."""
    support.with_real_quote_module(monkeypatch)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions())
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert evidence.outcome_counts() == {"quote_invalid": 3}
    assert chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    # Record counts the same refusals and serves over the encrypted route.
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions())
    response, _ = await send(transport(e2ee.RECORD))
    await checked()
    assert response.status_code == 200 and chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0
    assert evidence.outcome_counts()["quote_invalid"] == 6


@pytest.mark.parametrize(("status", "outcome"), [(429, "evidence_rate_limited"), (500, "evidence_fetch_failed")])
async def test_enforce_fails_when_the_evidence_route_does_not_answer_and_does_not_ask_again_at_once(chutes, status, outcome):
    chutes.evidence_status = status
    link = transport(e2ee.ENFORCE)
    for _ in range(4):
        response, data = await send(link)
        assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    # One call for the chute, not repeated within its delay.
    assert chutes.calls["evidence"] == 1 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    assert evidence.outcome_counts() == {outcome: 3}


async def test_enforce_waits_once_per_request_for_an_evidence_route_that_does_not_answer(chutes, monkeypatch):
    never = asyncio.Event()

    async def hangs(_: str, __: str) -> bytes:
        await never.wait()
        return b""
    waits: list[float] = []
    real_wait = asyncio.wait

    async def counted(tasks: Any, timeout: float | None = None, **more: Any) -> Any:
        waits.append(timeout)
        return await real_wait(tasks, timeout=timeout, **more)
    monkeypatch.setattr(evidence.asyncio, "wait", counted)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(fetch=hangs, verify_quote=support.shell_quote_verifier, wait=0.05))
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    # The request waited once, for the evidence checks. (The evidence call, a task of its own, had waited for the
    # first fetch of the measurement list before it asked Chutes.)
    assert waits.count(evidence.LIST_WAIT) == 1 and chutes.calls["measurements"] == 1
    by_request = [wait for wait in waits if wait != evidence.LIST_WAIT]
    assert len(by_request) == 1 and 0 < by_request[0] <= 0.05 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    assert evidence.outcome_counts() == {}  # a check that has not ended is not an outcome yet
    for item in (*evidence.ADMISSIONS._states.values(), *evidence.ADMISSIONS._chutes.values()):
        item.task.cancel()
    await asyncio.sleep(0)


async def test_enforce_skips_an_instance_the_evidence_does_not_name(chutes):
    chutes.evidence_missing = {"instance-0", "instance-1"}
    link = transport(e2ee.ENFORCE)
    for _ in range(10):
        assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-2"}
    # Its ten nonces are used and those left are of the two others: discovery is asked at once and brings new ones.
    assert (await send(link))[0].status_code == 200 and chutes.invoked[-1] == "instance-2"
    assert chutes.calls["discovery"] == 2 and chutes.calls["evidence"] == 1


# --- the setting, the client the guard builds, and the response header ---------------------------------------

@pytest.mark.parametrize(("value", "mode"), [(None, "off"), ("", "off"), ("off", "off"), (" Record ", "record"), ("ENFORCE", "enforce")])
def test_the_setting_has_three_states_and_off_is_the_default(monkeypatch, value, mode):
    monkeypatch.delenv(e2ee.MODE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(e2ee.MODE_ENV, value)
    assert e2ee.mode_from_env() == mode


@pytest.mark.parametrize("value", ["on", "true", "1", "enforced", "record,enforce"])
def test_an_unknown_value_of_the_setting_stops_the_start(monkeypatch, value):
    monkeypatch.setenv(e2ee.MODE_ENV, value)
    with pytest.raises(ValueError):
        e2ee.mode_from_env()


def test_the_module_is_off_as_imported():
    assert e2ee.MODE == "off"
    assert e2ee.http_client(is_async=True, tags={"tee", "origin=chutes"}, api_key="k") is None
    assert e2ee.http_client(is_async=False, tags={"tee"}, api_key="k") is None


def test_what_still_runs_with_the_setting_off(monkeypatch):
    """What the module docstring lists for ``off``: one TLS context and three counter families from the import,
    two clients built and closed by the start check; no request, no guard, no connection pool."""
    import redpill_tee
    from prometheus_client import REGISTRY
    keep_litellm_functions(monkeypatch)
    monkeypatch.setenv(e2ee.MODE_ENV, "off")
    monkeypatch.setattr(e2ee, "MODE", "off")
    monkeypatch.setattr(e2ee, "_relay", None)
    assert isinstance(evidence.TLS, ssl.SSLContext)
    assert {"kubetee_chutes_e2ee_requests_total", "kubetee_chutes_evidence_outcomes_total",
            "kubetee_chutes_gpu_evidence_outcomes_total"} <= set(REGISTRY._names_to_collectors)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda *_: pytest.fail("a request was sent"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *_: pytest.fail("a request was sent"))
    built: list[Any] = []

    def build(**kwargs: Any) -> Any:
        built.append(redpill_tee.build_public_upstream_client(**kwargs))
        return built[-1]
    before = guarded_functions()
    counts = (dict(e2ee.outcome_counts()), dict(evidence.outcome_counts()))
    e2ee.assert_installed(build)
    assert [type(client).__name__ for client in built] == ["AsyncOpenAI", "OpenAI"]
    assert all(client.is_closed() for client in built)
    assert [type(client._client._transport) for client in built] == [httpx.AsyncHTTPTransport, httpx.HTTPTransport]
    assert e2ee._relay is None and guarded_functions() == before
    assert (dict(e2ee.outcome_counts()), dict(evidence.outcome_counts())) == counts


def chutes_client(is_async: bool = True, tee: bool = True):
    import redpill_tee
    tags = ["origin=chutes", "tee"] if tee else ["origin=chutes"]
    return redpill_tee.build_public_upstream_client(
        is_async=is_async, api_base="https://llm.chutes.ai/v1", api_key=API_KEY,
        litellm_params={"model_info": {"tags": tags}}, model=MODEL if tee else "unit/Model")


def test_off_builds_the_client_as_before(monkeypatch):
    import redpill_tee
    monkeypatch.setattr(e2ee, "MODE", "off")
    consulted: list[dict[str, Any]] = []
    real = e2ee.http_client
    monkeypatch.setattr(e2ee, "http_client", lambda **kwargs: consulted.append(kwargs) or real(**kwargs))
    for is_async, plain in ((True, httpx.AsyncHTTPTransport), (False, httpx.HTTPTransport)):
        client = chutes_client(is_async)
        assert type(client._client._transport) is plain  # the exact class, no subclass
        assert str(client.base_url) == "https://llm.chutes.ai/v1/" and client.api_key == API_KEY
    assert len(consulted) == 2 and all(real(**kwargs) is None for kwargs in consulted)
    e2ee.assert_installed(redpill_tee.build_public_upstream_client)


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_on_puts_the_encrypted_transport_on_chutes_tee_rows_only(monkeypatch, mode):
    import redpill_tee
    monkeypatch.setattr(e2ee, "MODE", mode)
    assert isinstance(chutes_client(True)._client._transport, e2ee.E2EETransport)
    assert isinstance(chutes_client(False)._client._transport, e2ee.RefusingSyncTransport)
    assert chutes_client(True)._client._transport._mode == mode
    assert type(chutes_client(True, tee=False)._client._transport) is httpx.AsyncHTTPTransport  # a row without the tee tag
    for upstream, base, tags in ((redpill_tee.REDPILL, redpill_tee.TEE_API_BASE, ["origin=redpill", "tee"]),
                                 (redpill_tee.SAYGM, redpill_tee.SAYGM.api_base, ["origin=saygm", "tee"])):
        other = redpill_tee.build_public_upstream_client(is_async=True, api_base=base, api_key="k",
                                                         litellm_params={"model_info": {"tags": tags}}, model="x-tee")
        assert not isinstance(other._client._transport, e2ee.E2EETransport), upstream


def stand_in_quote_module(monkeypatch) -> types.ModuleType:
    module = types.ModuleType("kubetee_tdx_quote")
    module.library = lambda: object()
    module.verify, module.QuoteRejected, module.CollateralCache = None, Exception, object

    def parse_policy(raw: str) -> dict[str, Any]:
        value = json.loads(raw)
        if not isinstance(value, dict) or "allow_status" not in value:
            raise ValueError("policy")
        return value

    module.parse_policy = parse_policy
    monkeypatch.setitem(sys.modules, "kubetee_tdx_quote", module)
    return module


def keep_litellm_functions(monkeypatch) -> None:
    """LiteLLM's functions the guards replace come back as they were when the test ends."""
    import litellm.utils as utils
    from litellm.llms.openai.completion import handler as text
    for owner, name in ((utils, "async_pre_call_deployment_hook"), (text, "build_async_openai_client"),
                        (text, "build_openai_client")):
        monkeypatch.setattr(owner, name, getattr(owner, name))


def guarded_functions() -> tuple[Any, Any, Any]:
    import litellm.utils as utils
    from litellm.llms.openai.completion import handler as text
    return utils.async_pre_call_deployment_hook, text.build_async_openai_client, text.build_openai_client


def test_off_installs_no_guard_and_leaves_litellm_as_it_is(monkeypatch):
    import redpill_tee
    keep_litellm_functions(monkeypatch)
    before = guarded_functions()
    assert not any(getattr(item, e2ee.GUARD_MARK, False) for item in before)
    monkeypatch.setattr(e2ee, "MODE", "off")
    assert e2ee.install_guards(lambda **_: pytest.fail("no client is built")) is False
    redpill_tee.apply_redpill_tee_trust()  # the row guard asks, and off answers with nothing
    assert guarded_functions() == before
    # Record installs them once; a second call changes nothing more.
    monkeypatch.setattr(e2ee, "MODE", "record")
    assert e2ee.install_guards(redpill_tee.build_public_upstream_client) is True
    installed = guarded_functions()
    assert all(getattr(item, e2ee.GUARD_MARK, False) for item in installed)
    assert e2ee.install_guards(redpill_tee.build_public_upstream_client) is True and guarded_functions() == installed


CHUTES_TEE = {"api_base": "https://llm.chutes.ai/v1", "model": f"openai/{MODEL}", "model_info": {"tags": ["origin=chutes", "tee"]}}


@pytest.mark.parametrize(("mode", "kwargs", "call_type", "expected"), [
    ("record", CHUTES_TEE, "aresponses", "aresponses"),
    ("enforce", CHUTES_TEE, "aembedding", "aembedding"),
    ("record", CHUTES_TEE, types.SimpleNamespace(value="allm_passthrough_route"), "allm_passthrough_route"),
    ("record", CHUTES_TEE, "Not A Call Type", "other"),
    ("record", CHUTES_TEE, None, "other"),
    # What the encrypted route carries.
    ("record", CHUTES_TEE, "acompletion", None),
    ("record", CHUTES_TEE, "atext_completion", None),
    ("record", CHUTES_TEE, "anthropic_messages", None),
    # The Responses API on a row whose calls LiteLLM turns into chat completions; no other value, no other call.
    ("record", {**CHUTES_TEE, "use_chat_completions_api": True}, "aresponses", None),
    ("enforce", {**CHUTES_TEE, "use_chat_completions_api": True}, "aresponses", None),
    ("record", {**CHUTES_TEE, "use_chat_completions_api": False}, "aresponses", "aresponses"),
    ("record", {**CHUTES_TEE, "use_chat_completions_api": "true"}, "aresponses", "aresponses"),
    ("record", {**CHUTES_TEE, "use_chat_completions_api": True}, "aembedding", "aembedding"),
    ("record", {**CHUTES_TEE, "use_chat_completions_api": True}, "acompact_responses", "acompact_responses"),
    # Off, another host, and a Chutes row the setting does not govern.
    ("off", CHUTES_TEE, "aresponses", None),
    ("record", {**CHUTES_TEE, "api_base": "https://tee.redpill.ai/v1"}, "aresponses", None),
    ("record", {**CHUTES_TEE, "api_base": None}, "aresponses", None),
    ("record", {**CHUTES_TEE, "model_info": {"tags": ["origin=chutes"]}}, "aresponses", None),
    # The row's tags as the router passes them in the metadata.
    ("record", {"api_base": "https://llm.chutes.ai/v1", "litellm_metadata": {"model_info": {"tags": ["origin=chutes", "tee"]}}}, "aresponses", "aresponses"),
    ("record", {"api_base": "https://llm.chutes.ai/v1", "metadata": {"model_info": {"tags": ["origin=chutes"]}}}, "aresponses", None),
    # Tags that are not known count as a TEE row; the request's own "tags" are not the row's.
    ("record", {"api_base": "https://llm.chutes.ai/v1"}, "aresponses", "aresponses"),
    ("record", {"api_base": "https://llm.chutes.ai/v1", "tags": ["not-tee"]}, "aresponses", "aresponses"),
    ("record", {"api_base": "https://llm.chutes.ai/v1", "model_info": {"tags": "tee"}}, "aresponses", "aresponses"),
])
def test_which_calls_to_a_chutes_tee_row_are_refused(monkeypatch, mode, kwargs, call_type, expected):
    monkeypatch.setattr(e2ee, "MODE", mode)
    assert e2ee.uncarried_call(kwargs, call_type) == expected


def test_the_text_completion_client_is_the_guarded_one_for_chutes_and_litellms_own_elsewhere(monkeypatch):
    import redpill_tee
    from litellm.llms.openai.completion import handler as text
    keep_litellm_functions(monkeypatch)
    monkeypatch.setattr(e2ee, "MODE", "record")
    assert e2ee.install_guards(lambda **kwargs: redpill_tee.build_redpill_tee_client(**kwargs))
    row = {"model_info": {"tags": ["origin=chutes", "tee"]}}
    carried = text.build_async_openai_client(api_key="k", api_base="https://llm.chutes.ai/v1", timeout=5.0, max_retries=None,
                                             organization=None, litellm_params=row, static_key_http_client_factory=lambda: None)
    assert isinstance(carried._client._transport, e2ee.E2EETransport) and carried.max_retries == 2
    sync = text.build_openai_client(api_key="k", api_base="https://llm.chutes.ai/v1", litellm_params=row)
    assert isinstance(sync._client._transport, e2ee.RefusingSyncTransport)
    # A row on Chutes' host that the row guard does not know is refused, not given LiteLLM's own client.
    with pytest.raises(ValueError, match="Chutes"):
        text.build_async_openai_client(api_key="k", api_base="https://llm.chutes.ai/v1", litellm_params={})
    # A row on another host, and Chutes while the setting is off, get a client without the encrypted route.
    for mode, base, params in (("record", "https://api.example.test/v1", {}), ("off", "https://llm.chutes.ai/v1", row)):
        monkeypatch.setattr(e2ee, "MODE", mode)
        plain = text.build_async_openai_client(api_key="k", api_base=base, litellm_params=params)
        assert not isinstance(plain._client._transport, e2ee.E2EETransport)


def test_the_start_check_refuses_a_base_that_no_longer_bridges(monkeypatch):
    import redpill_tee

    from litellm.responses import main as responses
    keep_litellm_functions(monkeypatch)
    monkeypatch.setattr(e2ee, "MODE", "record")
    e2ee.install_guards(redpill_tee.build_public_upstream_client)
    e2ee.assert_guards()
    monkeypatch.setattr(responses, "_bridges_to_chat_completions", lambda *_args: False)
    with pytest.raises(RuntimeError, match="use_chat_completions_api"):
        e2ee.assert_guards()


def test_the_start_check_matches_the_setting(monkeypatch, caplog):
    import redpill_tee
    build = redpill_tee.build_public_upstream_client
    support.without_quote_module(monkeypatch)  # the start check of a tree without the shared quote module, first
    keep_litellm_functions(monkeypatch)

    def state(mode: str) -> None:
        monkeypatch.setenv(e2ee.MODE_ENV, mode)
        monkeypatch.setattr(e2ee, "MODE", mode)

    # The setting says record and the clients are plain (or the reverse): the gateway does not start.
    monkeypatch.setenv(e2ee.MODE_ENV, "record")
    monkeypatch.setattr(e2ee, "MODE", "off")
    with pytest.raises(RuntimeError, match="lacks the encrypted transport"):
        e2ee.assert_installed(build)
    monkeypatch.setenv(e2ee.MODE_ENV, "off")
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    with pytest.raises(RuntimeError, match="is off and the Chutes client is not the plain one"):
        e2ee.assert_installed(build)

    state("record")
    # Record without the guards for text completions and the other call types: the gateway does not start.
    with pytest.raises(RuntimeError, match="guard not installed: async_pre_call_deployment_hook, build_async_openai_client, build_openai_client"):
        e2ee.assert_installed(build)
    assert e2ee.install_guards(build)
    with caplog.at_level(logging.WARNING, logger="kubetee.chutes_e2ee"):
        e2ee.assert_installed(build)  # record runs without the quote module and says what it will record
    assert "quote_verifier_unavailable" in caplog.text
    state("enforce")
    with pytest.raises(RuntimeError, match="enforce needs the shared TDX quote module"):
        e2ee.assert_installed(build)
    stand_in_quote_module(monkeypatch)
    e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allow_status": ["UpToDate"]}')
    e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, "not a policy")
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_TCB_POLICY does not parse"):
        e2ee.assert_installed(build)
    monkeypatch.delenv(evidence.TCB_POLICY_ENV)
    # A minimum VM image version that does not parse, or the setting that routes chat around the transport.
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "newest")
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_MIN_VM_VERSION is not a version"):
        e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "1.6.0")
    e2ee.assert_installed(build)
    # A minimum below 1.6.0 admits instances whose quote names no chute: the gateway does not start with it
    # unless the platform-only setting is on as well, and then says so at start.
    for below in ("1.5.0", "1.4.0"):
        monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, below)
        with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_MIN_VM_VERSION is below 1.6.0.*KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY=1"):
            e2ee.assert_installed(build)
    caplog.clear()
    monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, "1")
    with caplog.at_level(logging.WARNING, logger="kubetee.chutes_e2ee"):
        e2ee.assert_installed(build)
    assert ("KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY is on: an instance on a VM image from 1.4.0 and below 1.6.0, whose "
            "quote names no chute, is admitted as platform-only") in caplog.text
    monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, "yes")
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY must be 1 or 0"):
        e2ee.assert_installed(build)
    monkeypatch.delenv(evidence.MIN_VM_VERSION_ENV)
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_ALLOW_PLATFORM_ONLY must be 1 or 0"):
        e2ee.assert_installed(build)  # also with the default minimum: a setting that does not parse is not ignored
    monkeypatch.delenv(evidence.PLATFORM_ONLY_ENV)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kubetee.chutes_e2ee"):
        e2ee.assert_installed(build)
    assert "platform-only" not in caplog.text  # off by default
    # The age limit of the measurement list.
    monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, "30")
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_MEASUREMENTS_MAX_AGE_SECONDS must be whole seconds from 120 to 86400"):
        e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, "300")
    e2ee.assert_installed(build)
    monkeypatch.delenv(evidence.LIST_MAX_AGE_ENV)
    monkeypatch.setenv(e2ee.BYPASS_ENV, "true")
    with pytest.raises(RuntimeError, match=e2ee.BYPASS_ENV):
        e2ee.assert_installed(build)
    state("off")
    e2ee.assert_installed(build)  # off does not look at any of it


def test_the_start_check_lets_enforce_start_with_the_real_quote_module(monkeypatch):
    """In a tree with the shared quote module and its library, enforce starts without a stand-in."""
    import redpill_tee
    build = redpill_tee.build_public_upstream_client
    support.with_real_quote_module(monkeypatch)
    keep_litellm_functions(monkeypatch)
    monkeypatch.setenv(e2ee.MODE_ENV, "enforce")
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    assert e2ee.install_guards(build)
    e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allow_status": ["UpToDate"], "reject_advisories": []}')
    e2ee.assert_installed(build)
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, "not a policy")
    with pytest.raises(RuntimeError, match="KUBETEE_CHUTES_TCB_POLICY does not parse"):
        e2ee.assert_installed(build)


def test_the_response_header_needs_a_token_the_transport_issued(monkeypatch):
    def response(headers: Any) -> Any:
        return types.SimpleNamespace(_hidden_params={"additional_headers": headers})
    name = f"llm_provider-{e2ee.STATE_HEADER}"
    monkeypatch.setattr(e2ee, "MODE", "record")
    recorded, enforced = e2ee._mark("record", None), e2ee._mark("enforce", None)
    assert recorded != enforced and len(recorded) >= 32
    assert e2ee.response_headers(response({name: recorded})) == {"X-KubeTEE-Upstream-E2EE": "record"}
    assert e2ee.response_headers(response({name: enforced})) == {"X-KubeTEE-Upstream-E2EE": "enforce"}
    # What an upstream can put under that name: a state word, a guess, a changed token.
    for sent in ("record", "enforce", "off", "yes", "", secrets.token_urlsafe(24), recorded + "x", recorded[:-1], None, 7, ["record"]):
        assert e2ee.response_headers(response({name: sent})) == {}, sent
    for other in ({}, None, {"llm_provider-x-other": recorded}, {e2ee.STATE_HEADER: recorded}):
        assert e2ee.response_headers(response(other)) == {}
    for shapeless in (None, object(), types.SimpleNamespace(_hidden_params=None), {"additional_headers": {name: recorded}}):
        assert e2ee.response_headers(shapeless) == {}
    # Off: nothing, whatever the response carries.
    monkeypatch.setattr(e2ee, "MODE", "off")
    assert e2ee.response_headers(response({name: recorded})) == {}
    # A token is kept for a bounded time, and a bounded number of them.
    monkeypatch.setattr(e2ee, "MODE", "record")
    now = e2ee.time.monotonic()
    monkeypatch.setattr(e2ee.time, "monotonic", lambda: now + e2ee.MARKER_TTL + 1)
    assert e2ee.response_headers(response({name: recorded})) == {} and e2ee.marker_state(enforced) is None
    monkeypatch.setattr(e2ee, "MAX_MARKERS", 4)
    issued = [e2ee._mark("record", None) for _ in range(9)]
    assert len(e2ee._markers) <= 4 and e2ee.marker_state(issued[-1]) == "record" and e2ee.marker_state(issued[0]) is None


def test_counters_take_known_outcomes_and_a_bounded_set_of_models(caplog):
    e2ee._counts.clear()
    e2ee._labels.clear()
    with caplog.at_level(logging.WARNING, logger="kubetee.chutes_e2ee"):
        for index in range(e2ee.MAX_MODEL_LABELS + 3):
            e2ee.record(f"vendor/model-{index}", "enforce", "decrypt_failed", "fixed text")
        e2ee.record("bad label\nwith a line", "record", "made up", "x")
        e2ee.record(None, "record", "served", "not logged")
    assert len(e2ee._labels) == e2ee.MAX_MODEL_LABELS
    assert caplog.text.count("model=other") == 4 and "with a line" not in caplog.text
    assert e2ee.outcome_counts() == {"decrypt_failed": e2ee.MAX_MODEL_LABELS + 3, "transport_error": 1, "served": 1}
    assert "not logged" not in caplog.text
    assert "chutes e2ee: model=vendor/model-0 state=enforce outcome=decrypt_failed reason=fixed text" in caplog.text


async def test_refusals_log_the_model_the_state_and_the_outcome_only(chutes, caplog):
    chutes.evidence_rows = {instance.instance_id: NOT_LISTED for instance in chutes.instances}
    with caplog.at_level(logging.INFO):
        await send(transport(e2ee.ENFORCE))
        chutes.invoke_any = [(400, "SECRET-UPSTREAM-DETAIL")]
        await send(transport(e2ee.RECORD))
        chutes.tamper = lambda data: data[:-1]
        await send(transport(e2ee.RECORD))
    lines = [item.getMessage() for item in caplog.records if item.name == "kubetee.chutes_e2ee"]
    assert lines == [
        f"chutes e2ee: model={MODEL} state=enforce outcome=no_admitted_instance reason=no instance passed its evidence check",
        f"chutes e2ee: model={MODEL} state=record outcome=upstream_rejected_request reason=status 400",
        f"chutes e2ee: model={MODEL} state=record outcome=decrypt_failed reason=the answer does not decrypt under the request's response key",
    ]
    written = "\n".join(item.getMessage() for item in caplog.records if item.name.startswith("kubetee."))
    for secret in ("SECRET", API_KEY, *chutes.used, *chutes.evidence_nonces):
        assert secret not in written
    assert "SECRET" not in caplog.text and API_KEY not in caplog.text


# --- the real router path: the row keeps its name, its price and its OpenAI-shaped answers ---------------------

@pytest.fixture
def router(chutes, monkeypatch):
    """A real Router with a Chutes TEE row and the row guard applied; only the network is replaced."""
    import redpill_tee

    from litellm.router import Router

    monkeypatch.setenv("CHUTES_API_KEY", API_KEY)
    redpill_tee.apply_redpill_tee_trust()
    # The setting is fixed when a gateway starts. These tests switch it per test, so the guards that record and
    # enforce install are put in place here, and LiteLLM's own functions come back when the test ends.
    keep_litellm_functions(monkeypatch)
    assert e2ee.install_guards(lambda **kwargs: redpill_tee.build_redpill_tee_client(**kwargs), mode="record")
    return Router(model_list=[{
        "model_name": "unit-tee",
        "litellm_params": {"model": f"openai/{MODEL}", "api_base": redpill_tee.CHUTES.api_base,
                           "api_key": "os.environ/CHUTES_API_KEY", "num_retries": 0,
                           "input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002},
        "model_info": {"id": "unit-row", "tags": ["origin=chutes", "tee"], "allow_fail_open": False,
                       "upstream_tracking": "receipt-forwarded-unverified"},
    }])


MESSAGES = [{"role": "user", "content": PROMPT}]
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


async def complete(router, **kwargs: Any) -> Any:
    return await router.acompletion(model="unit-tee", messages=MESSAGES, num_retries=0, **kwargs)


def marker_of(response: Any) -> Any:
    return (response._hidden_params.get("additional_headers") or {}).get(f"llm_provider-{e2ee.STATE_HEADER}")


def state_of(response: Any) -> Any:
    """The state the transport served this response under, by the token it issued; None for any other response."""
    return e2ee.marker_state(marker_of(response))


async def test_off_sends_the_same_request_to_the_plain_route_as_before(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "off")
    response = await complete(router, temperature=0.2, tools=TOOLS)
    assert response.choices[0].message.content == "SECRET-ANSWER"
    (sent,) = chutes.requests  # one request, to the plain route: no model list, discovery, evidence or invoke
    assert (sent.method, str(sent.url)) == ("POST", "https://llm.chutes.ai/v1/chat/completions")
    assert json.loads(sent.content) == {"model": MODEL, "messages": MESSAGES, "temperature": 0.2, "tools": TOOLS}
    assert sent.headers["authorization"] == f"Bearer {API_KEY}"
    assert not [name for name in sent.headers if name.startswith(("x-e2e", "x-chute", "x-instance"))]
    assert state_of(response) is None and e2ee.response_headers(response) == {}
    assert e2ee.outcome_counts() == {} and evidence.outcome_counts() == {}
    # Nothing was fetched from Chutes' API: no measurement list, no image digests, no evidence.
    assert all(item.url.host != "api.chutes.ai" for item in chutes.requests)
    assert evidence.ADMISSIONS.listed.fetches == 0 and evidence.ADMISSIONS.digests.fetches == 0
    # The same bytes the OpenAI client writes for this call when the module is not consulted at all.
    monkeypatch.setattr(e2ee, "http_client", lambda **_: None)
    await complete(router, temperature=0.2, tools=TOOLS)
    again = chutes.requests[-1]
    assert again.content == sent.content and str(again.url) == str(sent.url)
    stable = lambda item: {name: value for name, value in item.headers.items() if name != "x-stainless-retry-count"}  # noqa: E731
    assert stable(again) == stable(sent)


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_the_router_answer_is_the_same_object_as_on_the_plain_route_with_usage_and_cost(router, chutes, monkeypatch, mode):
    chutes.answer = support.TOOL_ANSWER
    monkeypatch.setattr(e2ee, "MODE", "off")
    plain = await complete(router, temperature=0.2, tools=TOOLS)
    plain_request = json.loads(chutes.requests[-1].content)
    monkeypatch.setattr(e2ee, "MODE", mode)
    response = await complete(router, temperature=0.2, tools=TOOLS)
    assert chutes.calls["plain"] == 1 and chutes.calls["invoke"] == 1
    # The instance received the request the plain route would have received.
    opened = dict(chutes.opened[-1])
    assert opened.pop("e2e_response_pk") and opened == plain_request
    # Name, tool calls, reasoning and usage are those of the plain route.
    assert response.model_dump() == plain.model_dump()
    message = response.choices[0].message
    assert message.tool_calls[0].function.name == "lookup" and message.reasoning_content == "SECRET-REASONING"
    assert response.usage.prompt_tokens == 20 and response.usage.completion_tokens == 9
    # Usage reaches cost accounting: 20 input and 9 output tokens at the row's own prices.
    assert response._hidden_params["response_cost"] == pytest.approx(20 * 0.000001 + 9 * 0.000002)
    assert response._hidden_params["response_cost"] == pytest.approx(plain._hidden_params["response_cost"])
    assert response._hidden_params["model_id"] == "unit-row"
    # One header says which state served it; the plain answer has none.
    assert state_of(response) == mode and state_of(plain) is None
    import redpill_tee
    hook = redpill_tee.redpill_tee_logger.async_post_call_response_headers_hook
    assert await hook(data={}, user_api_key_dict=None, response=response) == {"X-KubeTEE-Upstream-E2EE": mode}
    assert await hook(data={}, user_api_key_dict=None, response=plain) is None


def chunk_view(chunk: Any) -> dict[str, Any]:
    return chunk.model_dump(exclude={"id", "created"})


async def test_the_router_stream_gives_the_same_chunks_as_the_plain_route_with_usage(router, chutes, monkeypatch):
    options = {"stream": True, "stream_options": {"include_usage": True}, "tools": TOOLS}
    monkeypatch.setattr(e2ee, "MODE", "off")
    plain_stream = await complete(router, **options)
    plain = [chunk async for chunk in plain_stream]
    monkeypatch.setattr(e2ee, "MODE", "record")
    stream = await complete(router, **options)
    chunks = [chunk async for chunk in stream]
    assert chutes.calls["plain"] == 1 and chutes.calls["invoke"] == 1
    assert [chunk_view(chunk) for chunk in chunks] == [chunk_view(chunk) for chunk in plain]
    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert text == "SECRET-ANSWER"
    assert any(getattr(chunk.choices[0].delta, "reasoning_content", None) == "SECRET-REASONING" for chunk in chunks if chunk.choices)
    assert any(chunk.choices[0].delta.tool_calls and chunk.choices[0].delta.tool_calls[0].function.name == "lookup"
               for chunk in chunks if chunk.choices)
    usages = [chunk.usage for chunk in chunks if getattr(chunk, "usage", None)]
    assert usages and (usages[-1].prompt_tokens, usages[-1].completion_tokens, usages[-1].total_tokens) == (11, 7, 18)
    assert state_of(stream) == "record" and state_of(plain_stream) is None
    assert e2ee.response_headers(stream) == {"X-KubeTEE-Upstream-E2EE": "record"}
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}  # counted as served although the client stops at [DONE]


async def test_a_router_stream_cut_mid_answer_raises_and_is_not_retried_elsewhere(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "record")
    chutes.cut_stream_after = 6
    seen: list[Any] = []
    with pytest.raises(Exception) as raised:  # noqa: PT011 -- LiteLLM's own stream error type
        stream = await complete(router, stream=True)
        async for chunk in stream:
            seen.append(chunk)
    assert not isinstance(raised.value, AssertionError)
    assert e2ee.outcome_counts().get("stream_truncated") == 1
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0


async def test_a_router_request_with_no_admitted_instance_fails_with_a_provider_error(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    chutes.evidence_rows = {instance.instance_id: NOT_LISTED for instance in chutes.instances}
    with pytest.raises(Exception) as raised:  # noqa: PT011 -- LiteLLM maps the 503 to its own exception
        await complete(router)
    assert getattr(raised.value, "status_code", None) == 503
    assert "encrypted route" in str(raised.value) and "SECRET" not in str(raised.value)
    assert chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0 and chutes.calls["evidence"] == 1


async def test_a_router_request_on_a_changed_answer_fails_and_is_not_sent_anywhere_else(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "record")
    chutes.tamper = lambda data: data[:-3] + bytes(3)
    with pytest.raises(Exception) as raised:  # noqa: PT011
        await complete(router)
    assert getattr(raised.value, "status_code", None) in {500, 502} and "SECRET" not in str(raised.value)
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0


# --- a second provider behind the Chutes row ------------------------------------------------------------------
# The router walks the ``order`` levels of the group when a call fails. The refusal's ``x-should-retry: false``
# speaks to the OpenAI client's own retries; it does not stop that walk.

OTHER_PROVIDER = "https://inference.phala.com/v1"


@pytest.fixture
def two_providers(router, chutes, monkeypatch):
    """The Chutes row at order 1 and another TEE provider's row at order 2, under the gateway's router settings."""
    import redpill_tee

    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.router import Router

    monkeypatch.setenv("PHALA_AI_API_KEY", "other-key")
    plain: list[httpx.Request] = []

    async def network(_transport: Any, item: httpx.Request) -> httpx.Response:
        if item.url.host != "inference.phala.com":
            return await chutes(item)
        plain.append(item)
        body = json.loads(await item.aread())
        if item.url.path.endswith("/responses"):
            return httpx.Response(200, json={
                "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "unit/model",
                "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                            "content": [{"type": "output_text", "text": "OTHER", "annotations": []}]}],
                "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}, request=item)
        if body.get("stream"):
            text = "".join([support.chunk({"role": "assistant", "content": "OTHER"}, support.usage(1)),
                            support.chunk({}, support.usage(1), finish="stop"), "data: [DONE]\n\n"])
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text.encode(), request=item)
        answer = {**support.ANSWER, "choices": [{"index": 0, "finish_reason": "stop",
                                                 "message": {"role": "assistant", "content": "OTHER"}}]}
        return httpx.Response(200, json=answer, request=item)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)  # LiteLLM's own for /v1/responses

    def row(order: int, row_id: str, model: str, base: str, key: str, origin: str) -> dict[str, Any]:
        return {"model_name": "unit-tee",
                "litellm_params": {"model": f"openai/{model}", "api_base": base, "api_key": f"os.environ/{key}",
                                   "num_retries": 0, "order": order},
                "model_info": {"id": row_id, "tags": [f"origin={origin}", "tee"], "allow_fail_open": False,
                               "upstream_tracking": "receipt-forwarded-unverified"}}
    both = Router(model_list=[row(1, "chutes-row", MODEL, redpill_tee.CHUTES.api_base, "CHUTES_API_KEY", "chutes"),
                              row(2, "other-row", "unit/model", OTHER_PROVIDER, "PHALA_AI_API_KEY", "phala")],
                  num_retries=3, cooldown_time=5, allowed_fails=3, enable_pre_call_checks=True)
    return both, plain


async def ask_both(router: Any, **kwargs: Any) -> Any:
    return await router.acompletion(model="unit-tee", messages=MESSAGES, **kwargs)


def served_by(response: Any) -> str:
    return response._hidden_params["model_id"]


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_the_first_provider_serves_while_the_encrypted_route_works(two_providers, chutes, monkeypatch, mode):
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", mode)
    response = await ask_both(both)
    assert served_by(response) == "chutes-row" and state_of(response) == mode
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0 and other == []


@pytest.mark.parametrize("stream", [False, True])
async def test_a_request_enforce_refuses_goes_to_the_next_provider_and_never_to_chutes_in_plain(
        two_providers, chutes, monkeypatch, stream):
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    chutes.evidence_rows = {instance.instance_id: NOT_LISTED for instance in chutes.instances}
    response = await ask_both(both, stream=stream)
    assert served_by(response) == "other-row"
    if stream:
        assert "".join([chunk.choices[0].delta.content or "" async for chunk in response if chunk.choices]) == "OTHER"
    else:
        assert response.choices[0].message.content == "OTHER"
    assert len(other) == 1 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    assert e2ee.outcome_counts() == {"no_admitted_instance": 1}  # tried once: the row asks for no retry
    assert state_of(response) is None and e2ee.response_headers(response) == {}  # not marked as encrypted to Chutes


async def test_a_request_with_a_next_provider_waits_the_short_limit_only(two_providers, chutes, monkeypatch):
    """The router's own rows say whether another provider follows."""
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    monkeypatch.setattr(e2ee, "ROUTE_AWAY_WAIT", 0.05)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier, wait=1.0))
    chutes.evidence_gate = asyncio.Event()  # the evidence route does not answer
    now = asyncio.get_running_loop().time
    waits = []
    for known in (True, False):
        proxy = types.SimpleNamespace(llm_router=both if known else None)
        monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
        began = now()
        assert served_by(await ask_both(both)) == "other-row"
        waits.append(now() - began)
    assert waits[0] < 0.9 and waits[1] >= 1.0 and len(other) == 2
    assert e2ee.wait_counts() == {MODEL: 2} and chutes.calls["invoke"] == 0
    chutes.evidence_gate.set()
    await checked()
    assert served_by(await ask_both(both)) == "chutes-row" and e2ee.wait_counts() == {MODEL: 2}


FAILURES = {
    "discovery fails": lambda chutes: setattr(chutes, "discovery_status", (502, {})),
    "discovery is rate limited": lambda chutes: setattr(chutes, "discovery_status", (429, {})),
    "the account is refused": lambda chutes: setattr(chutes, "discovery_status", (401, {})),
    "the relay answers 500": lambda chutes: setattr(chutes, "invoke_any", [(500, "x")] * 9),
    "the relay answers 400": lambda chutes: setattr(chutes, "invoke_any", [(400, "x")] * 9),
    "the answer does not decrypt": lambda chutes: setattr(chutes, "tamper", lambda data: data[:-3] + bytes(3)),
}


@pytest.mark.parametrize("failure", sorted(FAILURES))
@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_a_failure_of_the_encrypted_route_goes_to_the_next_provider_in_both_states(
        two_providers, chutes, monkeypatch, mode, failure):
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", mode)
    FAILURES[failure](chutes)
    response = await ask_both(both)
    assert served_by(response) == "other-row" and len(other) == 1 and chutes.calls["plain"] == 0


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_a_stream_cut_before_any_text_is_served_by_the_next_provider_and_a_later_cut_is_an_error(
        two_providers, chutes, monkeypatch, mode):
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", mode)
    chutes.cut_stream_after = 1
    stream = await ask_both(both, stream=True)
    assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]) == "OTHER"
    assert len(other) == 1 and chutes.calls["plain"] == 0
    # Once part of the answer went out, nobody else continues it.
    chutes.cut_stream_after = 6
    with pytest.raises(Exception, match="stream_truncated"):
        async for _ in await ask_both(both, stream=True):
            pass
    assert len(other) == 1 and chutes.calls["plain"] == 0 and chutes.calls["invoke"] == 2


async def test_with_every_provider_failing_the_client_gets_an_error_and_chutes_no_plain_request(
        two_providers, chutes, monkeypatch):
    both, _ = two_providers
    monkeypatch.setattr(e2ee, "MODE", "enforce")
    chutes.evidence_rows = {instance.instance_id: NOT_LISTED for instance in chutes.instances}
    sent: list[str] = []

    async def network(_transport: Any, item: httpx.Request) -> httpx.Response:
        if item.url.host != "inference.phala.com":
            return await chutes(item)
        sent.append(item.url.path)
        return httpx.Response(503, json={"error": {"message": "down"}}, request=item)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    for _ in range(6):  # past the failures that send a row into cooldown
        with pytest.raises(Exception):  # noqa: B017, PT011 -- LiteLLM's own exception types
            await ask_both(both)
    assert sent and chutes.calls["plain"] == 0 and chutes.calls["invoke"] == 0


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_messages_and_responses_go_to_the_next_provider_when_there_is_one(two_providers, chutes, monkeypatch, mode):
    """The Chutes row refuses these call types with a 400 before anything is sent. The router walks on after a
    400 too, so a client sees the 400 only where the group has no further order level."""
    both, other = two_providers
    monkeypatch.setattr(e2ee, "MODE", mode)
    for call in ("messages", "responses"):
        assert "OTHER" in json.dumps(await UNCARRIED[call](both), default=str)
    assert [item.url.path for item in other] == ["/v1/responses"] * 2 and chutes.requests == []
    assert e2ee.outcome_counts() == {"not_covered": 2}


# --- the calls LiteLLM does not send through the chat client --------------------------------------------------

@pytest.mark.parametrize("mode", ["off", "record", "enforce"])
async def test_an_upstream_that_sends_the_marker_header_itself_gets_no_client_header(router, chutes, monkeypatch, mode):
    import redpill_tee
    chutes.plain_headers = {e2ee.STATE_HEADER: "enforce"}
    monkeypatch.setattr(e2ee, "MODE", "off")
    response = await complete(router)  # served by the plain route, whose answer names the header itself
    assert chutes.calls["plain"] == 1 and marker_of(response) == "enforce"
    monkeypatch.setattr(e2ee, "MODE", mode)
    hook = redpill_tee.redpill_tee_logger.async_post_call_response_headers_hook
    assert e2ee.response_headers(response) == {}
    assert await hook(data={}, user_api_key_dict=None, response=response) is None


async def text(router, **kwargs: Any) -> Any:
    return await router.atext_completion(model="unit-tee", prompt=PROMPT, num_retries=0, **kwargs)


@pytest.mark.parametrize("mode", ["record", "enforce"])
async def test_a_router_text_completion_is_carried_over_the_encrypted_route(router, chutes, monkeypatch, mode):
    monkeypatch.setattr(e2ee, "MODE", mode)
    response = await text(router, max_tokens=8)
    assert response.choices[0].text == "SECRET-ANSWER"
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0
    (invoke,) = [item for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert invoke.headers["x-e2e-path"] == "/v1/completions" and invoke.headers["x-e2e-stream"] == "false"
    assert PROMPT.encode() not in invoke.content
    opened = dict(chutes.opened[-1])
    assert opened.pop("e2e_response_pk") and opened["model"] == MODEL and opened["max_tokens"] == 8
    assert PROMPT in json.dumps(opened["prompt"])
    # Usage and the charge at the row's prices, as for chat.
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (5, 3)
    assert response._hidden_params["response_cost"] == pytest.approx(5 * 0.000001 + 3 * 0.000002)
    assert e2ee.outcome_counts() == {"served" if mode == "enforce" else "served_unadmitted": 1}
    # LiteLLM hands no upstream response header on for a text completion, so the client header is a chat
    # completion's; the counter above is the record for both.


async def test_a_router_text_completion_stream_is_carried_and_gives_the_plain_routes_chunks(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "off")
    plain = [chunk async for chunk in await text(router, stream=True)]
    assert chutes.calls["plain"] == 1
    monkeypatch.setattr(e2ee, "MODE", "record")
    stream = await text(router, stream=True)
    chunks = [chunk async for chunk in stream]
    assert chutes.calls["plain"] == 1 and chutes.calls["invoke"] == 1  # nothing more on the plain route
    (invoke,) = [item for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert invoke.headers["x-e2e-path"] == "/v1/completions" and invoke.headers["x-e2e-stream"] == "true"
    assert [chunk_view(chunk) for chunk in chunks] == [chunk_view(chunk) for chunk in plain]
    assert "".join(chunk.choices[0].text or "" for chunk in chunks if chunk.choices) == "SECRET-ANSWER"
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}


async def test_a_router_text_completion_stream_cut_mid_answer_raises(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "record")
    chutes.cut_stream_after = 2
    with pytest.raises(Exception) as raised:  # noqa: PT011 -- LiteLLM's own stream error type
        async for _ in await text(router, stream=True):
            pass
    assert not isinstance(raised.value, AssertionError)
    assert e2ee.outcome_counts().get("stream_truncated") == 1 and chutes.calls["plain"] == 0


UNCARRIED = {
    "responses": lambda router: router.aresponses(model="unit-tee", input=PROMPT, num_retries=0),
    # LiteLLM sends /v1/messages on an OpenAI-compatible row to the upstream's Responses API by default.
    "messages": lambda router: router.aanthropic_messages(model="unit-tee", messages=MESSAGES, max_tokens=16, num_retries=0),
    "embedding": lambda router: router.aembedding(model="unit-tee", input=[PROMPT], num_retries=0),
    "image": lambda router: router.aimage_generation(model="unit-tee", prompt=PROMPT, num_retries=0),
}


@pytest.mark.parametrize("mode", ["record", "enforce"])
@pytest.mark.parametrize("call", sorted(UNCARRIED))
async def test_a_router_call_the_route_does_not_carry_is_refused_before_anything_is_sent(router, chutes, monkeypatch, caplog, mode, call):
    monkeypatch.setattr(e2ee, "MODE", mode)
    with caplog.at_level(logging.WARNING, logger="kubetee.chutes_e2ee"), pytest.raises(Exception) as raised:  # noqa: PT011
        await UNCARRIED[call](router)
    assert getattr(raised.value, "status_code", None) == 400, repr(raised.value)
    assert e2ee.UNCARRIED_MESSAGE in str(raised.value) and "SECRET" not in str(raised.value)
    assert chutes.requests == []  # nothing left the gateway: no plain route, no model list, no discovery
    assert e2ee.outcome_counts() == {"not_covered": 1}
    assert f"model={MODEL} state={mode} outcome=not_covered reason=call type a" in caplog.text and "SECRET" not in caplog.text


async def test_messages_served_through_chat_completions_is_carried(router, chutes, monkeypatch):
    import litellm
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    monkeypatch.setattr(e2ee, "MODE", "record")
    response = await router.aanthropic_messages(model="unit-tee", messages=MESSAGES, max_tokens=16, num_retries=0)
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0
    (invoke,) = [item for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert invoke.headers["x-e2e-path"] == "/v1/chat/completions" and PROMPT.encode() not in invoke.content
    assert "SECRET-ANSWER" in json.dumps(response, default=str)
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}


@pytest.fixture
def bridged(router, chutes, monkeypatch):
    """The Chutes row with ``use_chat_completions_api``, through the row guard, and LiteLLM's other HTTP client."""
    import redpill_tee

    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport
    from litellm.router import Router

    async def network(_transport: Any, item: httpx.Request) -> httpx.Response:
        return await chutes(item)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", network)
    params = {"model": f"openai/{MODEL}", "api_base": redpill_tee.CHUTES.api_base, "num_retries": 0,
              "api_key": "os.environ/CHUTES_API_KEY", "use_chat_completions_api": True}
    info = {"id": "bridged-row", "tags": ["origin=chutes", "tee"], "allow_fail_open": False,
            "upstream_tracking": "receipt-forwarded-unverified"}
    redpill_tee.validate_public_upstream_deployment(params, info)  # what the admin API runs on the row
    return Router(model_list=[{"model_name": "unit-tee", "litellm_params": params, "model_info": info}])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["record", "enforce"])
@pytest.mark.parametrize("call", ["responses", "messages"])
async def test_a_row_that_bridges_to_chat_completions_carries_responses_and_messages(bridged, chutes, monkeypatch, call, mode, stream):
    monkeypatch.setattr(e2ee, "MODE", mode)
    if call == "responses":
        answer = await bridged.aresponses(model="unit-tee", input=PROMPT, num_retries=0, stream=stream)
    else:
        answer = await bridged.aanthropic_messages(model="unit-tee", messages=MESSAGES, max_tokens=16, num_retries=0, stream=stream)
    read = "".join([str(event) async for event in answer]) if stream else json.dumps(answer, default=str)
    assert "SECRET" in read and "ANSWER" in read
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0
    (invoke,) = [item for item in chutes.requests if item.url.path == "/e2e/invoke"]
    assert invoke.headers["x-e2e-path"] == "/v1/chat/completions" and PROMPT.encode() not in invoke.content
    assert invoke.headers["x-e2e-stream"] == ("true" if stream else "false")
    assert PROMPT in json.dumps(chutes.opened[-1]["messages"])


async def test_a_request_that_asks_for_the_bridge_itself_is_carried_or_refused_and_never_plain(router, chutes, monkeypatch):
    """The field on the request, not on the row: LiteLLM reads the same value, so the call is a chat completion."""
    monkeypatch.setattr(e2ee, "MODE", "record")
    await router.aresponses(model="unit-tee", input=PROMPT, num_retries=0, use_chat_completions_api=True)
    assert chutes.calls["invoke"] == 1 and chutes.calls["plain"] == 0


async def test_off_leaves_the_other_call_types_to_litellm(router, chutes, monkeypatch):
    monkeypatch.setattr(e2ee, "MODE", "off")
    stream = await text(router, stream=True)  # the plain route, through LiteLLM's own client, as before
    assert "".join(chunk.choices[0].text or "" for chunk in [item async for item in stream] if chunk.choices) == "SECRET-ANSWER"
    (sent,) = chutes.requests
    assert (sent.method, str(sent.url)) == ("POST", "https://llm.chutes.ai/v1/completions")
    assert e2ee.outcome_counts() == {}
