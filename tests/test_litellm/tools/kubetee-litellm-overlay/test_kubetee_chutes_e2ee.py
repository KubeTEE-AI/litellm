"""Chutes end-to-end encryption (kubetee_chutes_e2ee): off, record and enforce.

The network is a local stand-in for Chutes (chutes_e2ee_support.FakeChutes): the public model list, discovery
with single-use nonces bound to an instance, the /e2e/invoke relay with its error answers, an instance that
opens the request and seals the answer, and the evidence route. It is written from the documented framing,
apart from the module under test. fixtures/chutes_e2ee/wire-vectors.json holds blobs sealed by another
ML-KEM-768 implementation (PQClean, the one Chutes' client uses), so the wire format is checked across two
libraries. No request leaves the test container.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import API_KEY, CHUTE_ID, EVENTS, MODEL, REGISTERS, Clock, FakeChutes, FakeInstance  # noqa: E402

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
    monkeypatch.delitem(sys.modules, "kubetee_tdx_quote", raising=False)
    # The quote is read, not verified, in these tests: the shared quote module is not in the test image.
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(verify_quote=support.shell_quote_verifier))
    monkeypatch.setattr(e2ee, "CHUTE_IDS", e2ee.ChuteIds())
    monkeypatch.setattr(e2ee, "DISCOVERY", e2ee.Discovery())
    for counter in (e2ee._counts, e2ee._labels, evidence._counts, evidence._gpu_counts):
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
    task = evidence.ADMISSIONS._chutes[CHUTE_ID].task
    if task is not None:
        await task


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
    assert response.headers["x-should-retry"] == "false" and response.headers[e2ee.STATE_HEADER] == "record"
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
    clock.advance(e2ee.MODELS_TTL + 1)
    await send(link)
    assert chutes.calls["models"] == 2


async def test_a_model_the_list_does_not_name_fails_and_never_uses_the_plain_route(chutes):
    clock = Clock()
    link = transport(chute_ids=e2ee.ChuteIds(clock=clock))
    for _ in range(3):
        response, data = await send(link, {**BODY, "model": "unit/Unknown-TEE"})
        assert (response.status_code, error_code(data)) == (502, "chutes_e2ee_chute_unresolved")
    assert chutes.calls == {"models": 1, "discovery": 0, "invoke": 0, "evidence": 0, "plain": 0}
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
    assert response.headers[e2ee.STATE_HEADER] == "record" and response.headers["x-ratelimit-remaining-requests"] == "41"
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
    assert response.headers[e2ee.STATE_HEADER] == "record"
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
    assert listing.status_code == 200 and chutes.calls == {"models": 1, "discovery": 0, "invoke": 0, "evidence": 0, "plain": 0}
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
    assert response.headers[e2ee.STATE_HEADER] == "enforce" and seen == []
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
    assert chutes.calls["evidence"] == 1 and evidence.HEX64.fullmatch(chutes.evidence_nonces[0])
    assert set(evidence.outcome_counts()) == {"evidence_pending", "admitted"}
    assert "outcome=admitted reason=measurement" in caplog.text and "gpu=gpu_nonce_bound" in caplog.text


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
    assert 1 <= failed <= 3  # one count per instance the requests met, not one per request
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
        assert response.status_code == 200 and response.headers[e2ee.STATE_HEADER] == "enforce"
    assert e2ee.outcome_counts() == {"served": 5} and chutes.calls["evidence"] == 1
    # The evidence request came before the first encrypted request.
    order = [item.url.path.rsplit("/", 1)[-1] for item in chutes.requests if item.url.host == "api.chutes.ai"]
    assert order.index("evidence") < order.index("invoke")


async def test_enforce_never_encrypts_to_a_key_that_is_not_the_one_in_the_quote(chutes):
    other = FakeInstance("someone-else")
    chutes.evidence_rows = {"instance-1": {"e2e_pubkey": other.e2e_pubkey}}
    link = transport(e2ee.ENFORCE)
    for _ in range(20):
        assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-0", "instance-2"}
    assert evidence.outcome_counts()["report_data_key_mismatch"] == 1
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
    # The module's own verifier: the shared quote module is not installed in this image.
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


@pytest.mark.parametrize(("status", "outcome"), [(429, "evidence_rate_limited"), (500, "evidence_fetch_failed")])
async def test_enforce_fails_when_the_evidence_route_does_not_answer_and_asks_once_a_minute(chutes, status, outcome):
    chutes.evidence_status = status
    link = transport(e2ee.ENFORCE)
    for _ in range(4):
        response, data = await send(link)
        assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert chutes.calls["evidence"] == 1 and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    assert outcome in evidence.outcome_counts()


async def test_enforce_waits_once_per_request_for_an_evidence_route_that_does_not_answer(chutes, monkeypatch):
    never = asyncio.Event()

    async def hangs(_: str, __: str) -> bytes:
        await never.wait()
        return b""
    waits: list[float] = []
    real_wait = asyncio.wait

    async def counted(tasks: Any, timeout: float | None = None) -> Any:
        waits.append(timeout)
        return await real_wait(tasks, timeout=timeout)
    monkeypatch.setattr(evidence.asyncio, "wait", counted)
    monkeypatch.setattr(evidence, "ADMISSIONS", evidence.Admissions(fetch=hangs, verify_quote=support.shell_quote_verifier, wait=0.05))
    response, data = await send(transport(e2ee.ENFORCE))
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")
    assert waits == [0.05] and chutes.calls["invoke"] == 0 and chutes.calls["plain"] == 0
    assert evidence.outcome_counts() == {"evidence_pending": 3}
    evidence.ADMISSIONS._chutes[CHUTE_ID].task.cancel()
    await asyncio.sleep(0)


async def test_enforce_skips_an_instance_the_evidence_does_not_name(chutes):
    chutes.evidence_missing = {"instance-0", "instance-1"}
    link = transport(e2ee.ENFORCE)
    for _ in range(10):
        assert (await send(link))[0].status_code == 200
    assert set(chutes.invoked) == {"instance-2"}
    response, data = await send(link)  # its ten nonces are used; discovery is asked once more, then the request fails
    assert chutes.calls["discovery"] == 1  # (the pool is younger than the wait before a second discovery)
    assert (response.status_code, error_code(data)) == (503, "chutes_e2ee_no_admitted_instance")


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

    def parse_policy(raw: str) -> dict[str, Any]:
        value = json.loads(raw)
        if not isinstance(value, dict) or "allow_status" not in value:
            raise ValueError("policy")
        return value

    module.parse_policy = parse_policy
    monkeypatch.setitem(sys.modules, "kubetee_tdx_quote", module)
    return module


def test_the_start_check_matches_the_setting(monkeypatch, caplog):
    import redpill_tee
    build = redpill_tee.build_public_upstream_client
    monkeypatch.delitem(sys.modules, "kubetee_tdx_quote", raising=False)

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
    # A measurement list that is not the pinned one, or the setting that routes chat around the transport.
    monkeypatch.setenv(evidence.MEASUREMENTS_SHA256_ENV, "00" * 32)
    monkeypatch.setattr(evidence, "_references", None)
    with pytest.raises(RuntimeError, match="not the pinned one"):
        e2ee.assert_installed(build)
    monkeypatch.delenv(evidence.MEASUREMENTS_SHA256_ENV)
    monkeypatch.setattr(evidence, "_references", None)
    monkeypatch.setenv(e2ee.BYPASS_ENV, "true")
    with pytest.raises(RuntimeError, match=e2ee.BYPASS_ENV):
        e2ee.assert_installed(build)
    state("off")
    e2ee.assert_installed(build)  # off does not look at any of it


def test_the_response_header_names_the_state_only_for_responses_the_encrypted_route_served():
    def response(headers: Any) -> Any:
        return types.SimpleNamespace(_hidden_params={"additional_headers": headers})
    name = f"llm_provider-{e2ee.STATE_HEADER}"
    assert e2ee.response_headers(response({name: "record"})) == {"X-KubeTEE-Upstream-E2EE": "record"}
    assert e2ee.response_headers(response({name: "enforce"})) == {"X-KubeTEE-Upstream-E2EE": "enforce"}
    for other in ({}, {name: "off"}, {name: "yes"}, {name: None}, None, {"llm_provider-x-other": "record"}):
        assert e2ee.response_headers(response(other)) == {}
    for shapeless in (None, object(), types.SimpleNamespace(_hidden_params=None), {"additional_headers": {name: "record"}}):
        assert e2ee.response_headers(shapeless) == {}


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


def state_of(response: Any) -> Any:
    return (response._hidden_params.get("additional_headers") or {}).get(f"llm_provider-{e2ee.STATE_HEADER}")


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
