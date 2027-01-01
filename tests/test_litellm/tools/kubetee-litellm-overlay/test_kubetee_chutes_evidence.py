# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The evidence check of a Chutes instance key (kubetee_chutes_evidence).

Fixtures:

- ``evidence-rows.json``: two real rows of Chutes' public evidence route, fetched without a key on 2026-12-17
  with a known nonce, from instances on VM images 1.4.1 and 1.5.0 (one per name the signed body gives the
  quote). They prove every check but the instance-key binding, which needs a discovery answer (a keyed call).
- ``tdx-measurements.json``: ten verbatim entries of Chutes' published measurement list, fetched without a key
  on 2026-12-18, VM images 1.4.0 to 1.6.0, among them the two the real rows match.
- A VM image 1.6.0 row is **built from the formula of Chutes' verification guide** (sek8s
  ``docs/tee-verification.md`` at tag v1.6.0), not captured: no public chute ran 1.6.0 on 2026-12-18. The
  builder (``chutes_e2ee_support.EvidenceSigner.row``) is written apart from the module under test, and one
  known answer below was computed with ``openssl dgst``.

Synthetic rows use a test RSA key and a TDX v4 quote shell carrying the registers. The quote itself is verified
by the overlay's shared quote module, which is not in this test image: the tests inject a reader of the quote's
registers in its place, and test the adapter against a stand-in module. The module arrives with another change
than this one: by default every test runs as in a tree without it (``support.without_quote_module``), a test
of the adapter installs the stand-in, and the tests at the end of the adapter section run against the real
module and its library where the tree has them, and are skipped where it does not.
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import datetime
import gc
import hashlib
import json
import logging
import ssl
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import (  # noqa: E402
    API_KEY, CHUTE_ID, CHUTE_VERSION, CONFIG_ID, IMAGE_DIGEST, PUBLISHED, REGISTERS, REGISTERS_16, WORKLOAD, Clock,
    EvidenceSigner, FakeChutes, FakeInstance,
)

evidence = support.evidence
REAL = json.loads((support.FIXTURES / "evidence-rows.json").read_text())
NONCE = "ab" * 32
NOW = 1_800_000_000.0
MINIMUM = (1, 4, 0)
OTHER_CHUTE = "99999999-2222-5333-8444-555555555555"
SIGNER = EvidenceSigner()
REAL_QUOTE = base64.b64decode(REAL["evidence"][0]["quote"])  # a real TDX quote (public attestation evidence)
INSTANCE = FakeInstance("instance-a")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    evidence._counts.clear()
    evidence._gpu_counts.clear()
    for name in (evidence.MIN_VM_VERSION_ENV, evidence.PLATFORM_ONLY_ENV, evidence.LIST_MAX_AGE_ENV, evidence.TCB_POLICY_ENV):
        monkeypatch.delenv(name, raising=False)
    support.without_quote_module(monkeypatch)


def who(instance: FakeInstance = INSTANCE, **changes: Any) -> evidence.Instance:
    """The instance as discovery lists it."""
    listed = {"chute_id": CHUTE_ID, "instance_id": instance.instance_id, "e2e_pubkey": instance.e2e_pubkey,
              "config_id": CONFIG_ID, "version": CHUTE_VERSION, **changes}
    return evidence.Instance(**listed)


async def check(row: dict[str, Any], nonce: str = NONCE, now: float | None = None, verify=support.shell_quote_verifier):
    """Checks 1 to 5: the row alone."""
    return await evidence.check_row(row, nonce, support.time_now() if now is None else now, verify)


async def admit_row(row: dict[str, Any], *, instance: evidence.Instance | None = None, nonce: str = NONCE,
                    now: float | None = None, verify=support.shell_quote_verifier, listed: Any = None,
                    digests: Any = None, minimum: tuple[int, int, int] = MINIMUM):
    """Every check on one row: the matched entry and the supplemental GPU outcome."""
    checked = await check(row, nonce, now, verify)
    return await evidence.admit_row(row, checked, instance or who(), nonce, listed or support.references(),
                                    digests or support.digests(), minimum)


async def outcome(row: dict[str, Any], **kwargs: Any) -> str:
    with pytest.raises(evidence.Rejected) as raised:
        await admit_row(row, **kwargs)
    return raised.value.outcome


class Source:
    """A published list or digest list that counts its fetches and can be made to fail."""

    def __init__(self, body: Any) -> None:
        self.body, self.calls, self.failure, self.gate = body, 0, None, None

    async def __call__(self, *_: Any) -> bytes:
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.failure is not None:
            raise self.failure
        return self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode()


# --- the minimum VM image version -----------------------------------------------------------------------------

def test_the_minimum_vm_image_is_1_6_and_a_lower_one_needs_the_platform_only_setting(monkeypatch):
    assert evidence.DEFAULT_MIN_VM_VERSION == "1.6.0" and evidence.minimum_vm_version() == (1, 6, 0) == evidence.WORKLOAD_FROM
    assert min(evidence.vm_version(item["version"]) for item in PUBLISHED) == (1, 4, 0)  # Chutes lists older images
    for raw, expected in (("1.6.0", (1, 6, 0)), (" 1.6.1 ", (1, 6, 1)), ("", (1, 6, 0)), ("2.0.10", (2, 0, 10))):
        monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, raw)
        assert evidence.minimum_vm_version() == expected
    for raw in ("1.6", "latest", "v1.6.0", "1.6.0-rc1", "1.6.0.1", "1,6,0"):
        monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, raw)
        with pytest.raises(ValueError, match=evidence.MIN_VM_VERSION_ENV):
            evidence.minimum_vm_version()
    # Below 1.6.0 the quote names no chute: such a minimum is not accepted unless the second setting is on.
    for platform_only in (None, "", "0", "false", " FALSE "):
        if platform_only is None:
            monkeypatch.delenv(evidence.PLATFORM_ONLY_ENV, raising=False)
        else:
            monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, platform_only)
        assert evidence.allow_platform_only() is False
        for raw in ("1.5.99", "1.5.0", "1.4.0", "0.0.1"):
            monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, raw)
            with pytest.raises(ValueError, match=f"below 1.6.0.*{evidence.PLATFORM_ONLY_ENV}=1"):
                evidence.minimum_vm_version()
    for platform_only in ("1", "true", " TRUE "):
        monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, platform_only)
        assert evidence.allow_platform_only() is True
        for raw, expected in (("1.5.0", (1, 5, 0)), ("1.4.0", (1, 4, 0)), ("1.6.0", (1, 6, 0))):
            monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, raw)
            assert evidence.minimum_vm_version() == expected
        monkeypatch.delenv(evidence.MIN_VM_VERSION_ENV)
        assert evidence.minimum_vm_version() == (1, 6, 0)  # the second setting alone lowers nothing
    for platform_only in ("yes", "on", "2", "allow", "1.4.0"):
        monkeypatch.setenv(evidence.PLATFORM_ONLY_ENV, platform_only)
        with pytest.raises(ValueError, match=f"{evidence.PLATFORM_ONLY_ENV} must be 1 or 0"):
            evidence.allow_platform_only()
        monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "1.5.0")
        with pytest.raises(ValueError, match=evidence.PLATFORM_ONLY_ENV):
            evidence.minimum_vm_version()
        monkeypatch.delenv(evidence.MIN_VM_VERSION_ENV)


def test_the_age_limit_of_the_measurement_list_is_a_setting_in_whole_seconds(monkeypatch):
    assert evidence.list_max_age() == evidence.DEFAULT_LIST_MAX_AGE == 900.0
    assert evidence.MIN_LIST_MAX_AGE == 2 * evidence.REFERENCE_REFETCH  # the fetch limit stays once a minute
    for raw, expected in (("120", 120.0), (" 3600 ", 3600.0), ("86400", 86400.0), ("", 900.0)):
        monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, raw)
        assert evidence.list_max_age() == expected
    for raw in ("119", "0", "86401", "999999", "15m", "900.5", "-900", "1e3", "never"):
        monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, raw)
        with pytest.raises(ValueError, match=evidence.LIST_MAX_AGE_ENV):
            evidence.list_max_age()


def test_a_published_version_is_read_as_three_numbers_ignoring_a_suffix():
    assert evidence.vm_version("1.6.0") == (1, 6, 0) and evidence.vm_version("1.10.2-dev.3") == (1, 10, 2)
    assert (1, 10, 0) > (1, 6, 0)  # compared as numbers, not as text
    for unreadable in ("1.6", "1.6.0.1", "one", "", None, 16, "1.6.0-", ["1.6.0"]):
        assert evidence.vm_version(unreadable) is None


# --- the published measurement list ---------------------------------------------------------------------------

def test_the_published_list_parses_in_the_shape_chutes_serves():
    listed = evidence.References.parse(json.dumps(PUBLISHED).encode())
    assert len(listed) == len(PUBLISHED) == 10 and listed.skipped == 0
    reference = listed.match(REGISTERS[0].lower(), tuple(value.lower() for value in REGISTERS[1:]))  # the list is upper case
    assert reference == evidence.Reference("1.5.0", (1, 5, 0), 8, None, ("b300",))
    assert listed.match(*_split(REGISTERS_16)) == evidence.Reference("1.6.0", (1, 6, 0), 8, 0, ("b300",))
    assert listed.match(*_split(support.registers(support.REFERENCE_16_SWITCHES))).nvswitch_count == 4
    assert listed.match("00" * 48, tuple(REGISTERS[1:])) is None
    # Entries before 1.6.0 do not record their NVSwitches; every 1.6.0 entry does.
    assert all((item["nvswitch_count"] is None) == (evidence.vm_version(item["version"]) < (1, 6, 0)) for item in PUBLISHED)


def _split(registers: tuple[str, ...]) -> tuple[str, tuple[str, str, str, str]]:
    return registers[0], tuple(registers[1:])


@pytest.mark.parametrize("body", [b"not json", b"[]", b'[{"mrtd": "00"}]', b'{"a": 1}', b'[1, "two", null]',
                                  b'{"measurements": []}'])
def test_a_list_that_does_not_parse_is_refused(body):
    with pytest.raises(evidence.Rejected) as raised:
        evidence.References.parse(body)
    assert raised.value.outcome == "measurements_unavailable"


def test_an_entry_that_cannot_be_read_matches_nothing_and_the_others_stay():
    good, other = PUBLISHED[3], PUBLISHED[5]
    broken = [{**other, "version": "latest"}, {**other, "rtmr2": "zz" * 48}, {key: value for key, value in other.items() if key != "mrtd"},
              "text", {**other, "rtmr0": other["rtmr0"][:-2]}]
    listed = evidence.References.parse(json.dumps([good, *broken]).encode())
    assert len(listed) == 1 and listed.skipped == 5
    assert listed.match(*_split(support.registers(good))) is not None
    assert listed.match(*_split(support.registers(other))) is None
    # A count that is not a number is read as not recorded.
    listed = evidence.References.parse(json.dumps([{**other, "nvswitch_count": "4", "gpu_count": True}]).encode())
    assert listed.match(*_split(support.registers(other))) == evidence.Reference("1.6.0", (1, 6, 0), 0, None, ("b300",))


def test_one_register_set_listed_for_two_vm_images_is_taken_for_neither():
    entry = PUBLISHED[5]  # a 1.6.0 entry
    for copies in ([entry, {**entry, "version": "1.5.0"}], [{**entry, "version": "1.5.0"}, entry, entry]):
        listed = evidence.References.parse(json.dumps([PUBLISHED[3], *copies]).encode())
        assert listed.match(*_split(support.registers(entry))) is None and len(listed) == 1
    # The same image listed for two host classes that measure the same: one entry, the count only where they agree.
    listed = evidence.References.parse(json.dumps([entry, {**entry, "nvswitch_count": 4, "gpu_count": 4,
                                                           "expected_gpus": ["h200"]}]).encode())
    assert listed.match(*_split(support.registers(entry))) == evidence.Reference("1.6.0", (1, 6, 0), 8, None, ("b300", "h200"))


async def idle(listed: evidence.PublishedList) -> None:
    """Let a fetch that a use started in the background end."""
    if listed._task is not None:
        await asyncio.wait({listed._task})


async def test_the_list_is_fetched_on_first_use_and_again_when_a_quote_matches_no_entry():
    source, clock = Source(PUBLISHED[:6]), Clock()
    listed = evidence.PublishedList(fetch=source, clock=clock)
    assert source.calls == 0  # nothing is fetched until a quote is judged
    for _ in range(50):
        assert (await listed.match(*_split(REGISTERS))).version == "1.5.0"
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE / 2)
    assert (await listed.match(*_split(REGISTERS_16))).version == "1.6.0" and source.calls == 1  # up to half its age limit
    # A quote that matches no entry fetches the list again: an image published since is then known.
    newer = support.registers(PUBLISHED[8])
    source.body = PUBLISHED
    assert (await listed.match(*_split(newer))).version == "1.6.0" and source.calls == 2
    # ... at most once a minute.
    unknown = ("00" * 48, tuple(REGISTERS[1:]))
    for _ in range(5):
        with pytest.raises(evidence.Rejected) as raised:
            await listed.match(*unknown)
        assert raised.value.outcome == "measurement_not_listed"
    assert source.calls == 2
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    with pytest.raises(evidence.Rejected):
        await listed.match(*unknown)
    assert source.calls == 3 and listed.fetches == 3 and listed.serial == 3


async def test_the_list_is_fetched_again_ahead_of_its_age_limit_and_is_not_used_past_it(monkeypatch):
    source, clock = Source(PUBLISHED[:6]), Clock()
    listed = evidence.PublishedList(fetch=source, clock=clock)
    limit = evidence.DEFAULT_LIST_MAX_AGE
    first = await listed.current()
    assert (source.calls, listed.serial, listed.fresh) == (1, 1, True)
    # From half the limit a use starts a fetch and does not wait for it: it is answered from the copy held.
    source.body, source.gate = PUBLISHED, asyncio.Event()
    clock.advance(limit / 2 + 1)
    for _ in range(5):
        assert await listed.current() is first
    await asyncio.sleep(0)
    assert source.calls == 2 and listed.serial == 1  # one fetch, still running
    source.gate.set()
    await idle(listed)
    second = await listed.current()
    assert second is not first and len(second) == 10 and (source.calls, listed.serial) == (2, 2)
    # A fetch ahead of the limit that fails changes nothing: the copy held serves while it is within the limit,
    source.gate, source.failure = None, httpx.ConnectError("no route")
    clock.advance(limit / 2 + 1)
    for _ in range(5):
        assert await listed.current() is second
        await idle(listed)
    assert source.calls == 3  # ... and the fetch is tried again once a minute at most,
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    assert await listed.current() is second
    await idle(listed)
    assert source.calls == 4 and listed.fresh
    # ... and past the limit the copy held is not used: nothing is matched against it.
    clock.advance(limit / 2)
    assert not listed.fresh
    for use in (listed.current, listed.ensure, lambda: listed.match(*_split(REGISTERS_16))):
        with pytest.raises(evidence.Rejected) as raised:
            await use()
        assert (raised.value.outcome, raised.value.reason) == ("measurements_unavailable", "ConnectError")
    assert source.calls == 5 and listed.serial == 2  # one more try, by the use that needed it
    source.failure = None
    with pytest.raises(evidence.Rejected):
        await listed.current()  # not again within the minute
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    assert len(await listed.current()) == 10 and (source.calls, listed.serial, listed.fresh) == (6, 3, True)
    # The limit is the setting; one that does not parse leaves nothing in force.
    monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, "120")
    clock.advance(59)
    assert listed.fresh and source.calls == 6
    clock.advance(62)
    assert not listed.fresh
    monkeypatch.setenv(evidence.LIST_MAX_AGE_ENV, "soon")
    assert not listed.in_force(clock())
    with pytest.raises(evidence.Rejected) as raised:
        await listed.current()
    assert raised.value.outcome == "measurements_unavailable"


async def test_a_use_that_is_cancelled_does_not_stop_the_fetch_others_wait_for():
    source = Source(PUBLISHED)
    source.gate = asyncio.Event()
    listed = evidence.PublishedList(fetch=source)
    first, second = asyncio.create_task(listed.current()), asyncio.create_task(listed.current())
    await asyncio.sleep(0.01)
    first.cancel()
    await asyncio.sleep(0.01)
    source.gate.set()
    assert len(await second) == 10 and source.calls == 1
    with pytest.raises(asyncio.CancelledError):
        await first


@pytest.mark.parametrize("failure", [
    evidence.Rejected("measurements_unavailable", "measurement list fetch status 503"),
    httpx.ConnectError("no route"), RuntimeError("SECRET-DETAIL"), "not json", "empty"])
async def test_a_list_fetch_that_fails_admits_nothing(failure):
    source, clock = Source(PUBLISHED), Clock()
    if isinstance(failure, str):
        source.body = b"not json" if failure == "not json" else b"[]"
    else:
        source.failure = failure
    listed = evidence.PublishedList(fetch=source, clock=clock)
    for _ in range(3):
        with pytest.raises(evidence.Rejected) as raised:
            await listed.match(*_split(REGISTERS))
        assert raised.value.outcome == "measurements_unavailable" and "SECRET" not in raised.value.reason
        with pytest.raises(evidence.Rejected) as raised:
            await listed.ensure()
        assert raised.value.outcome == "measurements_unavailable"
    assert source.calls == 1  # not asked again within the minute
    source.failure, source.body = None, PUBLISHED
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    assert (await listed.match(*_split(REGISTERS))).version == "1.5.0" and source.calls == 2


async def test_a_refetch_that_fails_refuses_the_quote_that_asked_and_keeps_what_was_listed():
    source, clock = Source(PUBLISHED[:6]), Clock()
    listed = evidence.PublishedList(fetch=source, clock=clock)
    assert (await listed.match(*_split(REGISTERS))).version == "1.5.0"
    source.failure = httpx.ReadTimeout("slow")
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    with pytest.raises(evidence.Rejected) as raised:
        await listed.match(*_split(support.registers(PUBLISHED[8])))  # in no copy held: the refetch fails
    assert raised.value.outcome == "measurements_unavailable" and source.calls == 2
    assert (await listed.match(*_split(REGISTERS))).version == "1.5.0" and source.calls == 2  # still from memory
    await listed.ensure()
    assert source.calls == 2


async def test_concurrent_quotes_share_one_fetch_of_the_list():
    source = Source(PUBLISHED)
    source.gate = asyncio.Event()
    listed = evidence.PublishedList(fetch=source)
    waiting = [asyncio.create_task(listed.match(*_split(REGISTERS))) for _ in range(8)]
    waiting.append(asyncio.create_task(listed.ensure()))
    await asyncio.sleep(0.01)
    source.gate.set()
    await asyncio.gather(*waiting)
    assert source.calls == 1


# --- the published image digests ------------------------------------------------------------------------------

OTHER_DIGEST = "sha256:" + "cd" * 32


async def test_the_digest_list_is_fetched_once_and_reused_for_every_chute_and_instance():
    source, clock = Source(support.digest_page({CHUTE_ID: {CHUTE_VERSION: IMAGE_DIGEST, "older": OTHER_DIGEST},
                                                OTHER_CHUTE: {"v": OTHER_DIGEST}})), Clock()
    digests = evidence.PublishedDigests(fetch=source, clock=clock)
    assert source.calls == 0
    for _ in range(20):
        await digests.check(CHUTE_ID, CHUTE_VERSION, IMAGE_DIGEST)
        await digests.check(CHUTE_ID, "older", OTHER_DIGEST)
        await digests.check(OTHER_CHUTE, "v", OTHER_DIGEST)
    clock.advance(86400)
    await digests.check(CHUTE_ID, CHUTE_VERSION, IMAGE_DIGEST)
    assert source.calls == 1


@pytest.mark.parametrize(("chute_id", "version", "digest"), [
    (CHUTE_ID, CHUTE_VERSION, OTHER_DIGEST),  # not the digest published for this version
    (CHUTE_ID, "a version that is not published", IMAGE_DIGEST),
    (OTHER_CHUTE, CHUTE_VERSION, IMAGE_DIGEST),  # a chute the list does not name (a private chute is not listed)
    (CHUTE_ID, "older", IMAGE_DIGEST),  # the digest of another version of the chute
])
async def test_a_digest_that_is_not_the_published_one_is_refused_and_refetches_once_a_minute(chute_id, version, digest):
    source, clock = Source(support.digest_page({CHUTE_ID: {CHUTE_VERSION: IMAGE_DIGEST, "older": OTHER_DIGEST}})), Clock()
    digests = evidence.PublishedDigests(fetch=source, clock=clock)
    for _ in range(4):
        with pytest.raises(evidence.Rejected) as raised:
            await digests.check(chute_id, version, digest)
        assert raised.value.outcome == "image_digest_mismatch"
    assert source.calls == 1
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    with pytest.raises(evidence.Rejected):
        await digests.check(chute_id, version, digest)
    assert source.calls == 2
    # A chute whose image was just updated is in the next copy.
    source.body = support.digest_page({chute_id: {version: digest}})
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    await digests.check(chute_id, version, digest)
    assert source.calls == 3


@pytest.mark.parametrize("failure", [
    evidence.Rejected("image_digests_unavailable", "image digest fetch status 429"), httpx.ConnectError("no route"),
    RuntimeError("SECRET-DETAIL"), b"not json", b'{"items": []}', b'{"total": 1, "limit": 0, "items": []}',
    b'{"total": 1, "limit": 1000, "items": {}}'])
async def test_a_digest_fetch_that_fails_admits_nothing(failure):
    source, clock = Source(support.digest_page({CHUTE_ID: {CHUTE_VERSION: IMAGE_DIGEST}})), Clock()
    good = source.body
    if isinstance(failure, bytes):
        source.body = failure
    else:
        source.failure = failure
    digests = evidence.PublishedDigests(fetch=source, clock=clock)
    for _ in range(3):
        with pytest.raises(evidence.Rejected) as raised:
            await digests.check(CHUTE_ID, CHUTE_VERSION, IMAGE_DIGEST)
        assert raised.value.outcome == "image_digests_unavailable" and "SECRET" not in raised.value.reason
    assert source.calls == 1  # the route is rate limited per client address: not asked again within the minute
    source.failure, source.body = None, good
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    await digests.check(CHUTE_ID, CHUTE_VERSION, IMAGE_DIGEST)
    assert source.calls == 2


async def test_the_digest_list_is_read_page_by_page_up_to_a_limit():
    chutes = {f"{index:08d}-2222-5333-8444-555555555555": {"v": OTHER_DIGEST} for index in range(5)}
    pages: list[int] = []

    async def fetch(page: int) -> bytes:
        pages.append(page)
        ids = list(chutes)[page * 2:page * 2 + 2]
        return json.dumps({**support.digest_page({chute_id: chutes[chute_id] for chute_id in ids}, limit=2),
                           "total": len(chutes), "page": page}).encode()

    digests = evidence.PublishedDigests(fetch=fetch)
    await digests.check(list(chutes)[4], "v", OTHER_DIGEST)
    assert pages == [0, 1, 2]

    async def endless(page: int) -> bytes:
        return json.dumps({"total": 10 ** 9, "page": page, "limit": 1, "items": []}).encode()

    with pytest.raises(evidence.Rejected) as raised:
        await evidence.PublishedDigests(fetch=endless).check(CHUTE_ID, "v", OTHER_DIGEST)
    assert raised.value.outcome == "image_digests_unavailable"


def test_a_digest_item_that_cannot_be_read_publishes_nothing():
    page = {"total": 4, "page": 0, "limit": 1000, "items": [
        {"chute_id": CHUTE_ID, "versions": [{"version": "v1", "image_digest": IMAGE_DIGEST},
                                            {"version": "v2", "image_digest": "md5:abcd"},
                                            {"version": 3, "image_digest": IMAGE_DIGEST}, {"version": "v4"}]},
        {"chute_id": "not a chute id", "versions": [{"version": "v", "image_digest": IMAGE_DIGEST}]},
        {"chute_id": OTHER_CHUTE, "versions": "none"}, "text"]}
    listed, limit, total = evidence.parse_digest_page(json.dumps(page).encode())
    assert listed == {CHUTE_ID: {"v1": IMAGE_DIGEST}} and (limit, total) == (1000, 4)


# --- real rows of the public evidence route -------------------------------------------------------------------

def signed_body(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(base64.b64decode(row["attested_body"]))


def test_the_real_fixture_covers_both_names_of_the_quote_and_holds_only_evidence():
    names = [next(name for name in ("tdx_quote", "quote") if name in signed_body(row)["evidence"]) for row in REAL["evidence"]]
    assert sorted(names) == ["quote", "tdx_quote"]
    for row in REAL["evidence"]:
        assert set(row) == {"tee_type", "instance_id", "quote", "certificate", "signature", "attested_body"}
        assert set(signed_body(row)) == {"evidence", "nonce"}
        assert set(signed_body(row)["evidence"]) <= {"tdx_quote", "quote", "nvtrust_evidence"}


@pytest.mark.parametrize("row", REAL["evidence"], ids=lambda row: row["instance_id"][:8])
async def test_real_rows_of_vm_images_before_1_6_pass_every_check_before_the_key_binding(row):
    checked = await check(row, REAL["nonce"], REAL["fetched_at"])
    reference = await support.references().match(checked.quote.mrtd, checked.quote.rtmrs)
    # The entries Chutes publishes today for these machines: VM images that bind no workload.
    assert reference.version in {"1.4.1", "1.5.0"} and reference.nvswitch_count is None
    assert reference.vm_version >= MINIMUM and reference.expected_gpus == ("pro_6000",)
    # Each real GPU report carries REPORTDATA[0:32] (n, before 1.6.0) as its SPDM nonce.
    gpus = signed_body(row)["evidence"]["nvtrust_evidence"]
    assert evidence.gpu_supplemental(gpus, checked.quote.report_data[:32], reference) == "gpu_nonce_bound"
    # The key these instances publish is not known here (discovery is a keyed call): any other key is refused.
    listed = {"instance": who(instance_id=row["instance_id"]), "nonce": REAL["nonce"], "now": REAL["fetched_at"]}
    assert await outcome(row, **listed) == "report_data_key_mismatch"
    # A minimum above the image's version refuses it although Chutes lists it.
    expected = "vm_version_below_minimum" if reference.version == "1.4.1" else "report_data_key_mismatch"
    assert await outcome(row, minimum=(1, 5, 0), **listed) == expected
    assert await outcome(row, minimum=(1, 6, 0), **listed) == "vm_version_below_minimum"
    # The real row is bound to the nonce it was asked with, and to nothing else.
    assert await outcome(row, nonce=NONCE, now=REAL["fetched_at"]) == "nonce_mismatch"
    # Outside the evidence certificate's validity it is refused.
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"] + 3 * 365 * 86400) == "certificate_invalid"
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"] - 3 * 365 * 86400) == "certificate_invalid"


async def test_a_real_row_with_one_changed_byte_fails_its_signature():
    row = dict(REAL["evidence"][0])
    body = bytearray(base64.b64decode(row["attested_body"]))
    body[body.index(b'"nonce"') + 12] ^= 1
    row["attested_body"] = base64.b64encode(bytes(body)).decode()
    assert await outcome(row, nonce=REAL["nonce"], now=REAL["fetched_at"]) == "signature_invalid"


async def test_a_real_row_signed_by_another_key_fails_the_report_data_binding():
    """The signature must come from the key REPORTDATA[32:64] names: a copy re-signed by another key is refused."""
    row = dict(REAL["evidence"][0])
    other = EvidenceSigner()
    body = base64.b64decode(row["attested_body"])
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    row["certificate"] = base64.b64encode(other.certificate.public_bytes(serialization.Encoding.DER)).decode()
    row["signature"] = base64.b64encode(other.key.sign(body, padding.PKCS1v15(), hashes.SHA256())).decode()
    assert await outcome(row, nonce=REAL["nonce"]) == "report_data_cert_mismatch"


# --- synthetic rows of a VM image before 1.6.0: every refusal -------------------------------------------------

def row(**changes: Any) -> dict[str, Any]:
    return SIGNER.row(INSTANCE.instance_id, NONCE, INSTANCE.e2e_pubkey, **changes)


async def test_a_row_of_a_vm_image_before_1_6_passes_and_binds_the_instance_key():
    for name in ("tdx_quote", "quote"):
        built = row(quote_name=name)
        assert built["workload"] is None and built["nvswitch_evidence_raw"] == ""  # as Chutes returns such a row
        reference, gpu = await admit_row(built)
        assert (reference.version, gpu) == ("1.5.0", "gpu_nonce_bound")
        checked = await check(built)
        assert checked.quote.report_data[:32] == evidence.key_binding(NONCE, INSTANCE.e2e_pubkey)
    assert await outcome(row(), instance=who(FakeInstance(INSTANCE.instance_id))) == "report_data_key_mismatch"


async def rejecting(outcome_name: str):
    async def verify(_: bytes) -> evidence.Quote:
        raise evidence.Rejected(outcome_name, "from the quote library")
    return verify


@pytest.mark.parametrize(("changes", "expected"), [
    ({"tee_type": "sev-snp"}, "tee_type_unsupported"),
    ({"tee_type": "snp"}, "tee_type_unsupported"),  # an AMD row, as include_amd=true would return it
    ({"tee_type": None}, "tee_type_unsupported"),
    ({"certificate": "AAAA"}, "certificate_invalid"),
    ({"certificate": "not base64!"}, "evidence_malformed"),
    ({"signature": base64.b64encode(bytes(256)).decode()}, "signature_invalid"),
    ({"signature": None}, "evidence_malformed"),  # a row without signature and attested_body is not accepted
    ({"attested_body": None}, "evidence_malformed"),
    ({"attested_body": base64.b64encode(b'{"evidence": {}, "nonce": "x"}').decode()}, "signature_invalid"),
    ({"body_nonce": "cd" * 32}, "nonce_mismatch"),
    ({"quote": base64.b64encode(support.quote_shell(bytes(64))).decode()}, "quote_mismatch"),  # not the signed quote
    ({"quote": None}, "quote_mismatch"),
    ({"report_data": bytes(64)}, "report_data_cert_mismatch"),
    ({"report_data": hashlib.sha256(b"x").digest() + hashlib.sha256(b"another key").digest()}, "report_data_cert_mismatch"),
    ({"registers": ("00" * 48, *REGISTERS[1:])}, "measurement_not_listed"),
    ({"registers": (*REGISTERS[:4], "11" * 48)}, "measurement_not_listed"),
    ({"shown_workload": WORKLOAD}, "workload_unexpected"),  # a workload the guest of such an image did not bind
    ({"shown_workload": {}}, "workload_unexpected"),
], ids=lambda value: value if isinstance(value, str) else None)
async def test_a_row_that_fails_one_check_is_refused_with_that_outcome(changes, expected):
    assert await outcome(row(**changes)) == expected


async def test_an_image_below_the_minimum_is_refused_although_chutes_lists_it():
    oldest = row(registers=support.registers(support.REFERENCE_14))
    assert (await admit_row(oldest))[0].version == "1.4.0"
    assert await outcome(oldest, minimum=(1, 4, 1)) == "vm_version_below_minimum"
    assert await outcome(row(), minimum=(1, 6, 0)) == "vm_version_below_minimum"
    assert (await admit_row(row(), minimum=(1, 5, 0)))[0].version == "1.5.0"


async def test_a_body_that_names_the_quote_twice_is_refused():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    base = row()
    quote = base["quote"]
    for body in (json.dumps({"evidence": {"tdx_quote": quote, "quote": quote}, "nonce": NONCE}).encode(),
                 b'{"evidence": {"tdx_quote": "%s"}, "nonce": "%s", "nonce": "%s"}' % (quote.encode(), b"00" * 32, NONCE.encode())):
        base["attested_body"] = base64.b64encode(body).decode()
        base["signature"] = base64.b64encode(SIGNER.key.sign(body, padding.PKCS1v15(), hashes.SHA256())).decode()
        assert await outcome(base) in {"quote_mismatch", "evidence_malformed"}


@pytest.mark.parametrize("name", ["quote_invalid", "collateral_unavailable", "tcb_policy", "td_debug", "td_attributes"])
async def test_a_quote_the_library_rejects_is_refused_with_its_outcome(name):
    assert await outcome(row(), verify=await rejecting(name)) == name


async def test_a_weak_or_expired_evidence_key_is_refused():
    weak = EvidenceSigner(bits=1024)
    assert await outcome(weak.row("i", NONCE, INSTANCE.e2e_pubkey)) == "certificate_invalid"
    expired = EvidenceSigner(not_after=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1))
    assert await outcome(expired.row("i", NONCE, INSTANCE.e2e_pubkey)) == "certificate_invalid"


def gpu(arch: str = "BLACKWELL", head: bytes = b"\x11\xe0\x01\xff", nonce: bytes | None = None) -> dict[str, str]:
    binding = evidence.key_binding(NONCE, INSTANCE.e2e_pubkey) if nonce is None else nonce
    return {"arch": arch, "certificate": "", "evidence": base64.b64encode(head + binding + bytes(8)).decode()}


GPU_CASES = [
    ([gpu()] * 8, "gpu_nonce_bound"),
    (None, "gpu_absent"),
    ([], "gpu_absent"),
    ([gpu()] * 9, "gpu_count_out_of_range"),  # the matched image is for eight GPUs
    ([gpu(arch="HOPPER")], "gpu_arch_mismatch"),
    ([gpu(nonce=bytes(32))], "gpu_nonce_mismatch"),
    ([gpu(head=b"\x11\x60\x01\xff")], "gpu_malformed"),
    ([{"arch": "BLACKWELL", "evidence": "!"}], "gpu_malformed"),
    ({"not": "a list"}, "gpu_malformed"),
    (["text"], "gpu_malformed"),
]


@pytest.mark.parametrize(("gpus", "expected"), GPU_CASES, ids=lambda value: value if isinstance(value, str) else None)
async def test_gpu_evidence_is_read_as_a_supplement_and_never_decides(gpus, expected):
    assert (await admit_row(row(gpus=gpus)))[1] == expected  # the row passes whatever the GPU evidence says
    assert (await admit_row(row16(gpus=gpus)))[1] == expected  # and on 1.6.0, read from the string the quote binds


# --- VM image 1.6.0: the quote binds the workload (rows built from the guide's formula) ------------------------

def row16(**changes: Any) -> dict[str, Any]:
    return row(**{"registers": REGISTERS_16, "workload": WORKLOAD, **changes})


def test_the_workload_binding_equals_a_known_answer_of_the_guides_formula():
    """SHA256(n || d || c || k || g || s), 192 bytes hashed; the expected value was computed with openssl dgst."""
    n = hashlib.sha256(b"n").digest()
    workload = evidence.Workload("sha256:6105d6cc76af400325e94d588ce511be5bfdbb73b437dc51eca43917d7a43e3d",
                                 "11111111-2222-5333-8444-555555555555", "launch-config-0001")
    bound = evidence.workload_binding(n, workload, '[{"arch": "BLACKWELL"}]', "[]")
    assert bound.hex() == "c7d88c4a8b6408268952fcb9b6b2289b15f1a1f247c445b3458f802c61617237"
    assert n.hex() == "1b16b1df538ba12dc3f97edbb85caa7050d46c148134290feba80f8236c83db9"
    # The strings are hashed as given: the same evidence re-serialised is another value.
    assert evidence.workload_binding(n, workload, '[{"arch":"BLACKWELL"}]', "[]") != bound
    assert evidence.workload_binding(n, workload, '[{"arch": "BLACKWELL"}]', "") != bound


async def test_a_1_6_row_passes_and_binds_the_key_the_workload_and_the_evidence():
    for name in ("tdx_quote", "quote"):
        built = row16(quote_name=name)
        reference, gpu_outcome = await admit_row(built)
        assert (reference.version, reference.nvswitch_count, gpu_outcome) == ("1.6.0", 0, "gpu_nonce_bound")
        checked = await check(built)
        n = evidence.key_binding(NONCE, INSTANCE.e2e_pubkey)
        # REPORTDATA[0:32] is no longer n: the check as it was before would refuse this row.
        assert checked.quote.report_data[:32] != n
        assert checked.quote.report_data[:32] == support.workload_report_data(
            n, WORKLOAD, built["gpu_evidence_raw"], built["nvswitch_evidence_raw"])
        assert set(signed_body(built)["evidence"]) == {name, "gpu_evidence", "nvswitch_evidence", "workload"}
    # An empty NVSwitch string is read as no NVSwitch, as Chutes' reference tool reads it.
    assert (await admit_row(row16(switches="")))[0].version == "1.6.0"


SWITCHED = {"registers": support.registers(support.REFERENCE_16_SWITCHES), "gpus": [gpu(arch="HOPPER")]}


async def test_the_nvswitch_evidence_has_exactly_the_devices_the_matched_entry_lists():
    reference, gpu_outcome = await admit_row(row16(**SWITCHED, switches=[{"evidence": "x"}] * 4))
    assert (reference.nvswitch_count, gpu_outcome) == (4, "gpu_nonce_bound")
    for count in (0, 3, 5):
        assert await outcome(row16(**SWITCHED, switches=[{"evidence": "x"}] * count)) == "nvswitch_count_mismatch"
    assert await outcome(row16(switches=[{"evidence": "x"}])) == "nvswitch_count_mismatch"  # a host class without any
    # An entry that does not record its NVSwitches is refused on 1.6.0, not read as none.
    for unlisted in ({**support.REFERENCE_16, "nvswitch_count": None},
                     {key: value for key, value in support.REFERENCE_16.items() if key != "nvswitch_count"}):
        assert await outcome(row16(), listed=support.references([unlisted])) == "nvswitch_count_unlisted"


@pytest.mark.parametrize(("changes", "expected"), [
    # The version comes from the matched measurement, never from the presence of a workload.
    ({"shown_workload": None}, "workload_missing"),
    ({"workload": None}, "workload_missing"),  # a 1.6.0 measurement whose quote binds the nonce and key alone
    ({"registers": REGISTERS}, "workload_unexpected"),  # a workload-bound quote on a 1.5.0 measurement
    # What the row shows is not what the quote binds.
    ({"shown_workload": {**WORKLOAD, "chute_id": OTHER_CHUTE}}, "report_data_binding_mismatch"),
    ({"shown_workload": {**WORKLOAD, "config_id": "another-config"}}, "report_data_binding_mismatch"),
    ({"shown_workload": {**WORKLOAD, "image_digest": OTHER_DIGEST}}, "report_data_binding_mismatch"),
    ({"gpu_evidence_raw": "[]"}, "report_data_binding_mismatch"),
    ({"nvswitch_evidence_raw": "[ ]"}, "report_data_binding_mismatch"),  # the same list, serialised again
    ({"nvswitch_evidence_raw": ""}, "report_data_binding_mismatch"),
    ({"report_data": "n only"}, "report_data_binding_mismatch"),  # REPORTDATA[0:32] in the layout before 1.6.0
    # The quote binds a workload, and it is not the one asked for.
    ({"workload": {**WORKLOAD, "chute_id": OTHER_CHUTE}}, "workload_chute_mismatch"),
    ({"workload": {**WORKLOAD, "config_id": "another-config"}}, "workload_config_mismatch"),
    ({"workload": {**WORKLOAD, "image_digest": OTHER_DIGEST}}, "image_digest_mismatch"),
    # Not in the documented shape.
    ({"shown_workload": "text"}, "evidence_malformed"),
    ({"shown_workload": {}}, "evidence_malformed"),
    ({"shown_workload": {**WORKLOAD, "image_digest": "md5:" + "ab" * 16}}, "evidence_malformed"),
    ({"shown_workload": {**WORKLOAD, "image_digest": IMAGE_DIGEST.upper()}}, "evidence_malformed"),
    ({"shown_workload": {**WORKLOAD, "config_id": ""}}, "evidence_malformed"),
    ({"shown_workload": {**WORKLOAD, "chute_id": 7}}, "evidence_malformed"),
    ({"gpu_evidence_raw": None}, "evidence_malformed"),
    ({"gpu_evidence_raw": [gpu()]}, "evidence_malformed"),  # the legacy list where the string is read
    ({"nvswitch_evidence_raw": None}, "evidence_malformed"),
    ({"switches": "{}"}, "evidence_malformed"),  # bound by the quote, and not a list
    ({"switches": "not json"}, "evidence_malformed"),
    ({"tee_type": "snp"}, "tee_type_unsupported"),
], ids=lambda value: value if isinstance(value, str) else None)
async def test_a_1_6_row_that_fails_one_check_is_refused_with_that_outcome(changes, expected):
    if changes.get("report_data") == "n only":
        changes = {"report_data": evidence.key_binding(NONCE, INSTANCE.e2e_pubkey) + SIGNER.spki_sha256}
    assert await outcome(row16(**changes)) == expected


@pytest.mark.parametrize(("listed", "expected"), [
    ({"e2e_pubkey": FakeInstance("other").e2e_pubkey}, "report_data_binding_mismatch"),  # not the key the quote binds
    ({"chute_id": OTHER_CHUTE}, "workload_chute_mismatch"),  # the quote is for another chute than the one asked for
    ({"config_id": "another-config"}, "workload_config_mismatch"),
    ({"config_id": None}, "workload_config_mismatch"),  # discovery lists no launch config for the instance
    ({"config_id": ""}, "workload_config_mismatch"),
    ({"version": None}, "image_digest_mismatch"),  # discovery lists no chute version for the instance
    ({"version": "a version that is not published"}, "image_digest_mismatch"),
])
async def test_a_1_6_row_is_checked_against_what_discovery_lists_for_the_instance(listed, expected):
    assert await outcome(row16(), instance=who(**listed)) == expected
    # Before 1.6.0 the quote binds none of it, and none of it is asked of discovery.
    if "e2e_pubkey" not in listed:
        assert (await admit_row(row(), instance=who(**listed)))[0].version == "1.5.0"


async def test_a_1_6_row_needs_the_published_digest_and_a_failing_fetch_admits_nothing():
    failing = Source(None)
    failing.failure = evidence.Rejected("image_digests_unavailable", "image digest fetch status 429")
    assert await outcome(row16(), digests=evidence.PublishedDigests(fetch=failing)) == "image_digests_unavailable"
    unlisted = support.digests({OTHER_CHUTE: {CHUTE_VERSION: IMAGE_DIGEST}})  # a private chute is not in the list
    assert await outcome(row16(), digests=unlisted) == "image_digest_mismatch"
    # A row before 1.6.0 never asks for the digests.
    assert (await admit_row(row(), digests=evidence.PublishedDigests(fetch=failing)))[0].version == "1.5.0"
    assert failing.calls == 1


async def test_the_minimum_can_require_1_6_and_then_only_workload_bound_instances_pass():
    assert (await admit_row(row16(), minimum=(1, 6, 0)))[0].version == "1.6.0"
    assert await outcome(row(), minimum=(1, 6, 0)) == "vm_version_below_minimum"
    assert await outcome(row16(), minimum=(1, 6, 1)) == "vm_version_below_minimum"


# --- the adapter to the shared quote module -------------------------------------------------------------------

async def test_without_the_shared_quote_module_no_quote_verifies():
    assert not evidence.quote_verifier_available()
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"\x04\x00")
    assert raised.value.outcome == "quote_verifier_unavailable"
    assert await outcome(row(), verify=evidence.shared_quote_verifier) == "quote_verifier_unavailable"
    assert await outcome(row16(), verify=evidence.shared_quote_verifier) == "quote_verifier_unavailable"


def stand_in_quote_module(monkeypatch, result: Any = None, rejected: tuple[str, str] | None = None) -> types.ModuleType:
    """A module with the interface the shared quote module gives its callers."""
    module = types.ModuleType("kubetee_tdx_quote")

    class QuoteRejected(Exception):
        def __init__(self, outcome: str, reason: str) -> None:
            super().__init__(reason)
            self.outcome, self.reason = outcome, reason

    class CollateralCache:
        """Stands for the shared module's cache class; ``COLLATERAL`` is the one its other callers use."""

    async def verify(raw_quote: bytes, now: float | None = None, policy: Any = None, collateral: Any = None) -> Any:
        module.calls.append((raw_quote, policy))
        module.collaterals.append(collateral)
        if rejected:
            raise QuoteRejected(*rejected)
        return result

    module.calls, module.collaterals = [], []
    module.QuoteRejected, module.verify = QuoteRejected, verify
    module.CollateralCache, module.COLLATERAL = CollateralCache, CollateralCache()
    module.parse_policy = lambda raw: {"parsed": json.loads(raw)}
    module.library = lambda: object()
    monkeypatch.setitem(sys.modules, "kubetee_tdx_quote", module)
    return module


async def test_the_adapter_reads_report_data_and_registers_from_the_shared_module(monkeypatch):
    verified = types.SimpleNamespace(report_data=bytearray(range(64)), mrtd="aa" * 48, rtmr0="00" * 48, rtmr1="01" * 48,
                                     rtmr2="02" * 48, rtmr3="03" * 48, tcb_status="UpToDate")
    module = stand_in_quote_module(monkeypatch, verified)
    assert evidence.quote_verifier_available()
    quote = await evidence.shared_quote_verifier(b"raw quote")
    assert quote == evidence.Quote(bytes(range(64)), "aa" * 48, ("00" * 48, "01" * 48, "02" * 48, "03" * 48), "UpToDate")
    assert module.calls == [(b"raw quote", None)]  # no setting: the shared module's own default policy
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allowed_tcb_statuses": ["UpToDate"]}')
    await evidence.shared_quote_verifier(b"raw quote")
    assert module.calls[-1][1] == {"parsed": {"allowed_tcb_statuses": ["UpToDate"]}}


VERIFIED = types.SimpleNamespace(report_data=bytes(64), mrtd="aa" * 48, rtmr0="00" * 48, rtmr1="01" * 48,
                                 rtmr2="02" * 48, rtmr3="03" * 48, tcb_status="UpToDate")


async def test_chutes_quotes_are_verified_with_a_collateral_cache_of_their_own(monkeypatch):
    module = stand_in_quote_module(monkeypatch, VERIFIED)
    await evidence.shared_quote_verifier(b"one")
    await evidence.shared_quote_verifier(b"two")
    first, second = module.collaterals
    # One cache for every Chutes quote, of the shared module's class, and not the one its other callers use.
    assert first is second and type(first) is module.CollateralCache and first is not module.COLLATERAL
    other = stand_in_quote_module(monkeypatch, VERIFIED)  # the shared module, loaded anew: a cache of its class
    await evidence.shared_quote_verifier(b"three")
    assert type(other.collaterals[0]) is other.CollateralCache and other.collaterals[0] is not first


@pytest.mark.parametrize("name", ["verify", "QuoteRejected", "parse_policy", "library", "CollateralCache"])
async def test_a_shared_module_without_a_name_this_check_uses_is_unavailable(monkeypatch, name):
    module = stand_in_quote_module(monkeypatch, VERIFIED)
    assert evidence.quote_verifier_available() and evidence._SHARED_NAMES == (
        "verify", "QuoteRejected", "parse_policy", "library", "CollateralCache")
    delattr(module, name)
    assert not evidence.quote_verifier_available()
    if name == "CollateralCache":
        with pytest.raises(evidence.Rejected) as raised:
            await evidence.shared_quote_verifier(b"raw quote")
        assert raised.value.outcome == "quote_verifier_unavailable"


@pytest.mark.parametrize(("shared", "expected"), [
    ("quote_invalid", "quote_invalid"), ("collateral_unavailable", "collateral_unavailable"),
    ("collateral_expired", "collateral_unavailable"), ("tcb_policy", "tcb_policy"), ("td_debug", "td_debug"),
    ("td_attributes", "td_attributes"), ("something new", "quote_invalid"),
])
async def test_the_adapter_maps_the_shared_modules_refusals(monkeypatch, shared, expected):
    stand_in_quote_module(monkeypatch, rejected=(shared, "reason from the library"))
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"raw quote")
    assert raised.value.outcome == expected


async def test_a_quote_library_that_is_missing_under_the_shared_module_is_unavailable(monkeypatch):
    module = stand_in_quote_module(monkeypatch)

    async def verify(*_: Any, **__: Any) -> Any:
        raise ImportError("dcap_qvl")

    module.verify = verify
    module.library = verify  # raises when called
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"raw quote")
    assert raised.value.outcome == "quote_verifier_unavailable"


async def test_without_a_policy_setting_a_platform_with_intel_advisories_is_refused(monkeypatch):
    """Chutes' guide: the status is UpToDate and no advisory applies. A policy setting states its own list."""
    listed = types.SimpleNamespace(**{**vars(VERIFIED), "advisory_ids": ("INTEL-SA-00837",)})
    module = stand_in_quote_module(monkeypatch, listed)
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(b"raw quote")
    assert raised.value.outcome == "tcb_policy" and "INTEL" not in raised.value.reason
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allow_status": ["UpToDate"], "reject_advisories": []}')
    assert (await evidence.shared_quote_verifier(b"raw quote")).tcb_status == "UpToDate"
    assert module.calls[-1][1] == {"parsed": {"allow_status": ["UpToDate"], "reject_advisories": []}}
    monkeypatch.delenv(evidence.TCB_POLICY_ENV)
    stand_in_quote_module(monkeypatch, types.SimpleNamespace(**{**vars(VERIFIED), "advisory_ids": ()}))
    assert (await evidence.shared_quote_verifier(b"raw quote")).tcb_status == "UpToDate"


# The tests below run against the shared quote module of the tree under test and its library, and are skipped
# in a tree without them. The test container has no network: no collateral is fetched.

async def test_the_real_quote_module_has_the_names_and_fields_this_check_reads(monkeypatch):
    shared = support.with_real_quote_module(monkeypatch)
    assert evidence.quote_verifier_available()
    assert all(hasattr(shared, name) for name in evidence._SHARED_NAMES)
    fields = {field.name for field in dataclasses.fields(shared.VerifiedQuote)}
    assert {"report_data", "mrtd", "rtmr0", "rtmr1", "rtmr2", "rtmr3", "tcb_status", "advisory_ids"} <= fields
    assert {"quote_invalid", "collateral_unavailable"} <= set(evidence.OUTCOMES)
    # Chutes quotes get a collateral cache of the module's class that is not the one its other callers use.
    own = evidence._own_collateral(shared)
    assert type(own) is shared.CollateralCache and own is not shared.COLLATERAL
    # The policy setting is read by the shared module's own parser.
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, '{"allow_status": ["UpToDate"], "reject_advisories": []}')
    evidence.assert_tcb_policy()
    monkeypatch.setenv(evidence.TCB_POLICY_ENV, "not a policy")
    with pytest.raises(ValueError, match="does not parse"):
        evidence.assert_tcb_policy()
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(REAL_QUOTE)
    assert raised.value.outcome == "tcb_policy"


@pytest.mark.parametrize("raw", [b"", b"\x04\x00", support.quote_shell(bytes(64))], ids=["empty", "header", "shell"])
async def test_the_real_quote_module_refuses_what_is_not_a_tdx_quote(monkeypatch, raw):
    support.with_real_quote_module(monkeypatch)
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(raw)
    assert raised.value.outcome == "quote_invalid"


async def test_a_real_quote_whose_collateral_cannot_be_fetched_is_not_verified(monkeypatch):
    """A real TDX quote, the real module, and no way to Intel's collateral: the check does not pass."""
    shared = support.with_real_quote_module(monkeypatch)
    fetched: list[bytes] = []

    async def no_collateral(raw_quote: bytes) -> str:
        fetched.append(raw_quote)
        raise OSError("no network")
    monkeypatch.setattr(evidence, "_collateral", (shared, shared.CollateralCache(fetch=no_collateral)))
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.shared_quote_verifier(REAL_QUOTE)
    assert raised.value.outcome == "collateral_unavailable" and fetched == [REAL_QUOTE]
    row = REAL["evidence"][0]
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.check_row(row, REAL["nonce"], REAL["fetched_at"], evidence.shared_quote_verifier)
    assert raised.value.outcome == "collateral_unavailable"


# --- admissions -----------------------------------------------------------------------------------------------

class Evidence:
    """The chute's evidence route: one signed row per instance, over the caller's nonce."""

    def __init__(self, instances: int = 3) -> None:
        self.instances = [FakeInstance(f"instance-{index}") for index in range(instances)]
        self.signer = EvidenceSigner()
        self.asked: list[tuple[str, str]] = []  # chute id, nonce
        self.changes: dict[str, dict[str, Any]] = {}
        self.missing: set[str] = set()  # left out of the answer
        self.answer: dict[str, Any] = {}  # members of the answer that replace the route's own
        self.failure: evidence.Rejected | None = None
        self.gate: asyncio.Event | None = None
        self.vm_16 = True  # False: VM image 1.5.0, whose quote binds no workload
        self.running = self.most_running = 0

    @property
    def nonces(self) -> list[str]:
        return [nonce for _, nonce in self.asked]

    def row(self, instance: FakeInstance, nonce: str) -> dict[str, Any]:
        changes = dict(self.changes.get(instance.instance_id, {}))
        if self.vm_16:
            changes = {"registers": REGISTERS_16, "workload": WORKLOAD, **changes}
        shown_id = changes.pop("instance_id", instance.instance_id)
        return self.signer.row(shown_id, nonce, changes.pop("e2e_pubkey", instance.e2e_pubkey), **changes)

    async def __call__(self, chute_id: str, nonce: str) -> bytes:
        self.asked.append((chute_id, nonce))
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        listed = list(self.instances)  # the instances of the chute when the call began
        try:
            if self.gate is not None:
                await self.gate.wait()
            await asyncio.sleep(0)
        finally:
            self.running -= 1
        if self.failure is not None:
            raise self.failure
        rows = [self.row(instance, nonce) for instance in reversed(listed) if instance.instance_id not in self.missing]
        return json.dumps({"evidence": rows, "failed_instance_ids": [], "excluded_instance_ids": [], **self.answer}).encode()


def admissions_for(source: Any, clock: Clock | None = None, **changes: Any) -> evidence.Admissions:
    """Admissions over this evidence route. With a clock, the measurement list runs on the same one."""
    listed = support.references() if clock is None else evidence.PublishedList(fetch=Source(PUBLISHED), clock=clock)
    settings = {"fetch": source, "verify_quote": support.shell_quote_verifier, "listed": listed,
                "digests": support.digests(), "wait": 5.0, **changes}
    if clock is not None:
        settings["clock"] = clock
    return evidence.Admissions(**settings)


@pytest.fixture
def chute():
    source = Evidence()
    clock = Clock(support.time_now())
    return source, clock, admissions_for(source, clock)


async def admit(admissions: evidence.Admissions, instance: FakeInstance, wait: bool = True, **listed: Any) -> evidence.Admission:
    return await admissions.check(who(instance, **listed), wait=wait)


async def settle(admissions: evidence.Admissions) -> None:
    for state in list(admissions._states.values()):
        if state.task is not None:
            await asyncio.wait({state.task})


async def outcomes_together(admissions: evidence.Admissions, instances: list[FakeInstance]) -> list[str]:
    """The outcome of each instance of one discovery answer, once every check has ended."""
    named = [who(instance) for instance in instances]
    await admissions.check_many(named, wait=False)
    await settle(admissions)
    results = await admissions.check_many(named, wait=False)
    return [results[instance.instance_id].outcome for instance in instances]


FLOOR = evidence.EVIDENCE_FLOOR


async def test_one_call_with_a_fresh_nonce_admits_every_instance_of_the_chute(chute):
    source, _, admissions = chute
    first = await admit(admissions, source.instances[0])
    assert first == evidence.Admission(True, "admitted", "VM image 1.6.0")
    assert source.asked == [(CHUTE_ID, source.nonces[0])] and evidence.HEX64.fullmatch(source.nonces[0])
    # The instances discovery names later are checked on the answer held: no guest is asked for a second quote.
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert len(source.asked) == 1
    assert admissions.listed.fetches == 1 and admissions.digests.fetches == 1  # each list once, for all three
    # Another process, or a restart, asks with a nonce of its own.
    assert (await admit(admissions_for(source), source.instances[0])).ok and len(set(source.nonces)) == 2


async def test_the_row_is_found_by_the_key_its_quote_binds_and_never_by_its_label(chute):
    source, _, admissions = chute
    # No label at all, another instance's label, and a label no instance has: the binding still finds each row.
    source.changes = {"instance-0": {"instance_id": None}, "instance-1": {"instance_id": "instance-2"},
                      "instance-2": {"instance_id": "instance-1"}}
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["admitted"] * 3
    # An instance whose own row binds another key is not admitted by carrying the right label, nor by the rows of
    # the others: the check of the row that names it says why.
    other = Evidence()
    other.changes["instance-1"] = {"e2e_pubkey": FakeInstance("someone-else").e2e_pubkey}
    assert await outcomes_together(admissions_for(other), other.instances) == [
        "admitted", "report_data_binding_mismatch", "admitted"]


async def test_a_row_that_only_claims_the_binding_is_not_admitted():
    """The first look at a quote reads REPORTDATA without verifying it. What admits is the verified quote."""
    source = Evidence(instances=1)

    async def another_quote(raw: bytes) -> evidence.Quote:  # the hardware signed for other report data
        return dataclasses.replace(await support.shell_quote_verifier(raw), report_data=bytes(32) + source.signer.spki_sha256)
    admissions = admissions_for(source, verify_quote=another_quote)
    assert (await admit(admissions, source.instances[0])).outcome == "report_data_binding_mismatch"


def with_rows(source: Any, change: Any) -> Any:
    """The source's answer with its rows changed by ``change(rows)``."""
    async def fetch(chute_id: str, nonce: str) -> bytes:
        answer = json.loads(await source(chute_id, nonce))
        return json.dumps({**answer, "evidence": change(answer["evidence"])}).encode()
    return fetch


FORGED = {"signature": base64.b64encode(bytes(256)).decode()}


@pytest.mark.parametrize("junk_first", [True, False])
async def test_a_junk_row_that_claims_the_key_does_not_refuse_the_genuine_one(junk_first):
    source = Evidence(instances=1)

    def beside(rows: list[Any]) -> list[Any]:
        junk = [{**rows[0], **FORGED}] * 20  # they fail before their quote is verified, so they cost none of the cap
        return junk + rows if junk_first else rows + junk
    admissions = admissions_for(with_rows(source, beside))
    assert (await admit(admissions, source.instances[0])).ok and evidence.outcome_counts() == {"admitted": 1}


async def test_the_quote_verifications_one_check_may_cost_are_bounded():
    source, verified = Evidence(instances=1), []

    async def refuses(raw: bytes) -> evidence.Quote:
        verified.append(raw)
        raise evidence.Rejected("quote_invalid", "from the quote library")
    admissions = admissions_for(with_rows(source, lambda rows: rows * 50), verify_quote=refuses)
    assert (await admit(admissions, source.instances[0])).outcome == "quote_invalid"
    assert len(verified) == evidence.MAX_QUOTES_PER_KEY == 4


@pytest.mark.parametrize("copies_the_id", [False, True])
async def test_self_signed_junk_rows_ahead_of_the_genuine_one_do_not_use_up_its_verifications(copies_the_id):
    source, genuine, verified = Evidence(instances=1), [], []
    (instance,) = source.instances

    async def junk_first(chute_id: str, nonce: str) -> bytes:
        rows = json.loads(await source(chute_id, nonce))["evidence"]
        genuine.append(base64.b64decode(rows[0]["quote"]))
        junk = [EvidenceSigner().row(instance.instance_id if copies_the_id else f"junk-{index}", nonce, instance.e2e_pubkey,
                                     registers=REGISTERS_16, workload=WORKLOAD) for index in range(evidence.MAX_QUOTES_PER_KEY)]
        return json.dumps({"evidence": junk + rows}).encode()

    async def verifier(raw: bytes) -> evidence.Quote:
        verified.append(raw)
        if raw not in genuine:
            raise evidence.Rejected("quote_invalid", "from the quote library")
        return await support.shell_quote_verifier(raw)
    outcome = (await admit(admissions_for(junk_first, verify_quote=verifier), instance)).outcome
    if copies_the_id:  # nothing cheap tells these from the genuine row: the bound holds and the instance is refused
        assert outcome == "quote_invalid" and len(verified) == evidence.MAX_QUOTES_PER_KEY
    else:
        assert outcome == "admitted" and verified == genuine


async def test_other_requests_run_between_the_rows_of_an_answer():
    source, turns = Evidence(instances=1), []
    admissions = admissions_for(with_rows(source, lambda rows: [{**rows[0], **FORGED}] * 100))
    checks = asyncio.create_task(admit(admissions, source.instances[0]))
    while not checks.done():
        turns.append(1)
        await asyncio.sleep(0)
    assert checks.result().outcome == "signature_invalid" and len(turns) >= 100


@pytest.mark.parametrize("large", [False, True])
async def test_a_large_answer_and_a_large_row_are_read_off_the_event_loop(large, monkeypatch):
    source, threads = Evidence(instances=1), {}

    def watched(owner: Any, name: str) -> None:
        work = getattr(owner, name)

        def run(*args: Any) -> Any:
            threads[name] = threading.get_ident()
            return work(*args)
        monkeypatch.setattr(owner, name, run)
    watched(evidence, "parse_answer")
    watched(evidence, "_open_row")
    watched(evidence.Answer, "rows_for")
    body = base64.b64encode(bytes(evidence.OFF_LOOP_FROM if large else 64)).decode()
    admissions = admissions_for(with_rows(source, lambda rows: [{**rows[0], "attested_body": body}]))
    assert (await admit(admissions, source.instances[0])).outcome == "signature_invalid"
    assert set(threads) == {"parse_answer", "_open_row", "rows_for"}
    assert all((thread != threading.get_ident()) is large for thread in threads.values())


async def test_with_no_passing_row_the_genuine_rows_failure_is_the_one_reported():
    source = Evidence(instances=1)
    source.vm_16 = False
    admissions = admissions_for(with_rows(source, lambda rows: [{**rows[0], **FORGED}, *rows]))
    assert (await admit(admissions, source.instances[0])).outcome == "vm_version_below_minimum"

    async def no_collateral(_: bytes) -> evidence.Quote:
        raise evidence.Rejected("collateral_unavailable", "from the quote library")
    admissions = admissions_for(with_rows(source, lambda rows: [{**rows[0], **FORGED}, *rows]), verify_quote=no_collateral)
    assert (await admit(admissions, source.instances[0])).outcome == "collateral_unavailable"


@pytest.mark.parametrize("what", ["collateral_unavailable", "image_digests_unavailable"])
async def test_an_answer_that_could_not_be_judged_is_used_again_without_asking_the_guests(what):
    source, clock = Evidence(), Clock(support.time_now())
    down = True

    async def verifier(raw: bytes) -> evidence.Quote:
        if down and what == "collateral_unavailable":
            raise evidence.Rejected(what, "from the quote library")
        return await support.shell_quote_verifier(raw)
    admissions = admissions_for(source, clock, verify_quote=verifier)
    check = admissions.digests.check

    async def digests(*args: Any) -> None:
        if down and what == "image_digests_unavailable":
            raise evidence.Rejected(what, "image digest fetch status 503")
        await check(*args)
    admissions.digests.check = digests
    assert await outcomes_together(admissions, source.instances) == [what] * 3
    down = False
    clock.advance(evidence.RETRY_FIRST + 1)  # sooner than the chute may be asked again
    assert evidence.RETRY_FIRST + 1 < FLOOR
    assert await outcomes_together(admissions, source.instances) == ["admitted"] * 3 and len(source.asked) == 1


async def test_a_replayed_answer_over_another_nonce_admits_nothing():
    source = Evidence()
    recorded = await source(CHUTE_ID, NONCE)

    async def replay(_: str, __: str) -> bytes:
        return recorded
    assert await outcomes_together(admissions_for(replay), source.instances) == ["nonce_mismatch"] * 3


@pytest.mark.parametrize(("member", "expected"), [("failed_instance_ids", "evidence_instance_failed"),
                                                  ("excluded_instance_ids", "evidence_instance_excluded")])
async def test_an_instance_the_answer_lists_without_evidence_has_an_outcome_of_its_own(chute, member, expected):
    source, _, admissions = chute
    source.missing, source.answer = {"instance-1"}, {member: ["instance-1"]}
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["admitted", expected, "admitted"]
    # Listed there and present as a row: not admitted either.
    source.missing = set()
    admissions = admissions_for(source)
    assert (await admit(admissions, source.instances[1])).outcome == expected
    assert evidence.outcome_counts() == {"admitted": 2, expected: 2}


async def test_an_instance_named_after_the_call_began_waits_for_the_next_answer(chute):
    source, clock, admissions = chute
    source.gate = asyncio.Event()
    first = asyncio.create_task(admit(admissions, source.instances[0]))
    await asyncio.sleep(0.01)
    clock.advance(1)
    late = FakeInstance("instance-late")  # it started while Chutes was gathering evidence
    source.instances.append(late)
    second = asyncio.create_task(admit(admissions, late))
    await asyncio.sleep(0.01)
    source.gate.set()
    # The answer leaves it out, which says nothing about it: pending, and not counted as missing.
    assert (await first).ok and (await second).outcome == "evidence_pending" and len(source.asked) == 1
    assert evidence.outcome_counts() == {"admitted": 1}
    clock.advance(FLOOR - 2)
    assert (await admit(admissions, late)).outcome == "evidence_pending" and len(source.asked) == 1
    clock.advance(2)
    assert (await admit(admissions, late)).ok and len(source.asked) == 2


async def test_an_admitted_instance_is_never_asked_for_evidence_again(chute):
    source, clock, admissions = chute
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert len(source.asked) == 1
    source.failure = evidence.Rejected("evidence_fetch_failed", "status 500")  # the route would now fail
    source.signer = EvidenceSigner()  # and another answer would be signed by another key
    for seconds in (1, 599, 601, 901, 86400, 365 * 86400):  # past the old renewal and expiry points, and far beyond
        clock.advance(seconds)
        for _ in range(20):
            for wait in (True, False):
                assert all([(await admit(admissions, instance, wait=wait)).ok for instance in source.instances])
            await idle(admissions.listed)
    await settle(admissions)
    # The measurement list was read again as it aged (the instances' measurement is still on it); no guest was
    # asked for a second quote.
    assert len(source.asked) == 1 and admissions.listed.fetches == 6 and admissions.digests.fetches == 1
    assert evidence.outcome_counts() == {"admitted": 3}  # one result per instance, counted once


async def test_an_instance_that_comes_back_with_another_key_is_checked_as_new(chute):
    source, clock, admissions = chute
    known = source.instances[0]
    assert (await admit(admissions, known)).ok
    clock.advance(1)
    other = FakeInstance(known.instance_id)  # the same instance id, another key
    # The answer held was gathered before discovery named that key: it neither admits it nor counts against it.
    assert (await admit(admissions, other)).outcome == "evidence_pending" and len(source.asked) == 1
    assert (await admit(admissions, known)).ok and evidence.outcome_counts() == {"admitted": 1}
    # A newer answer whose quote still binds the first key refuses the other one.
    clock.advance(FLOOR)
    assert (await admit(admissions, other)).outcome == "report_data_binding_mismatch" and len(source.asked) == 2
    assert (await admit(admissions, known)).ok  # the key that was verified did not vouch for the new one
    # Where the instance really restarted with that key, the next answer binds it.
    source.instances[0] = other
    clock.advance(FLOOR + 1)
    assert (await admit(admissions, other)).ok and len(source.asked) == 3
    assert evidence.outcome_counts() == {"report_data_binding_mismatch": 1, "admitted": 2}


@pytest.mark.parametrize(("changes", "expected"), [
    ({"report_data": bytes(64)}, "report_data_cert_mismatch"),
    ({"registers": ("00" * 48, *REGISTERS[1:])}, "measurement_not_listed"),
    ({"body_nonce": "cd" * 32}, "nonce_mismatch"),
    ({"tee_type": "snp"}, "tee_type_unsupported"),
    ({"workload": None}, "workload_missing"),
    ({"registers": REGISTERS, "workload": None}, "vm_version_below_minimum"),  # VM image 1.5.0, which Chutes lists
])
async def test_one_failing_row_refuses_that_instance_and_no_other(chute, changes, expected):
    source, _, admissions = chute
    source.changes["instance-1"] = changes
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["admitted", expected, "admitted"]


async def test_a_quote_that_fails_verification_admits_nothing():
    source = Evidence()
    admissions = admissions_for(source, verify_quote=await rejecting("quote_invalid"))
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == ["quote_invalid"] * 3
    # The module's own verifier, in a tree without the shared quote module (the fixture's state).
    default = evidence.Admissions(fetch=source, listed=support.references())
    assert (await admit(default, source.instances[0])).outcome == "quote_verifier_unavailable"


async def test_a_quote_the_real_quote_module_refuses_admits_nothing(monkeypatch):
    """With the shared quote module in the tree, the module's own verifier is the real one: a row whose quote
    is not a TDX quote (the test rows carry a shell with the registers) is refused as ``quote_invalid``."""
    support.with_real_quote_module(monkeypatch)
    source = Evidence()
    default = evidence.Admissions(fetch=source, listed=support.references())
    assert [(await admit(default, instance)).outcome for instance in source.instances] == ["quote_invalid"] * 3
    assert evidence.outcome_counts() == {"quote_invalid": 3}


async def test_vm_image_1_6_instances_are_admitted_with_their_workload(chute):
    source, _, admissions = chute
    assert await admit(admissions, source.instances[0]) == evidence.Admission(True, "admitted", "VM image 1.6.0")
    assert (await admit(admissions, source.instances[1])).ok
    assert admissions.digests.fetches == 1 and admissions.listed.fetches == 1  # each list once, for both instances
    # The instance discovery lists under another launch config, chute version or chute is not the one attested.
    refused = await admit(admissions, source.instances[2], config_id="another-config")
    assert (refused.ok, refused.outcome) == (False, "workload_config_mismatch")
    for listed, expected in (({"version": "another-version"}, "image_digest_mismatch"),
                             ({"chute_id": OTHER_CHUTE}, "workload_chute_mismatch")):
        fresh = admissions_for(source)
        assert (await admit(fresh, source.instances[2], **listed)).outcome == expected


async def test_the_minimum_vm_image_setting_is_read_at_each_check(chute, monkeypatch):
    source, _, admissions = chute
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "2.0.0")
    assert (await admit(admissions, source.instances[0])).outcome == "vm_version_below_minimum"
    monkeypatch.delenv(evidence.MIN_VM_VERSION_ENV)
    assert (await admit(admissions, source.instances[1])).ok
    for unaccepted in ("newest", "1.5.0"):  # not a version; below 1.6.0 without the platform-only setting
        monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, unaccepted)
        admission = await admit(admissions_for(source), source.instances[2])
        assert (admission.outcome, admission.reason) == (
            "verifier_error", "the minimum VM image version setting is not accepted")
    assert len(source.asked) == 1  # with a setting that is not accepted no evidence is asked for


async def test_an_instance_on_a_vm_image_before_1_6_is_refused_unless_platform_only_is_allowed(chute, monkeypatch, caplog):
    source, _, admissions = chute
    source.vm_16 = False  # every instance runs VM image 1.5.0, which Chutes lists and whose quote names no chute
    refused = await admit(admissions, source.instances[0])
    assert (refused.ok, refused.outcome, refused.reason) == (False, "vm_version_below_minimum", "VM image 1.5.0 is below the minimum")
    # The two settings together admit it; each such admission is counted and logged under a name of its own.
    support.allow_platform_only(monkeypatch)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        assert await admit(admissions, source.instances[1]) == evidence.Admission(True, "admitted_platform_only", "VM image 1.5.0")
    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [(
        logging.WARNING,
        "chutes evidence: instance=instance-1 outcome=admitted_platform_only reason=VM image 1.5.0 gpu=gpu_nonce_bound")]
    assert (await admit(admissions, source.instances[1])).ok and len(source.asked) == 1
    assert admissions.digests.fetches == 0  # such a quote binds no image digest to compare
    # A workload shown on such a row was not computed by the guest.
    source.changes["instance-2"] = {"shown_workload": WORKLOAD}
    assert (await admit(admissions_for(source), source.instances[2])).outcome == "workload_unexpected"
    # An instance on 1.6.0 is admitted as before under the same settings, and counted as such.
    source.vm_16, source.changes = True, {}
    assert await admit(admissions_for(source), source.instances[2]) == evidence.Admission(True, "admitted", "VM image 1.6.0")
    assert evidence.outcome_counts() == {"vm_version_below_minimum": 1, "admitted_platform_only": 1,
                                         "workload_unexpected": 1, "admitted": 1}
    # Without the second setting the lower minimum is not accepted, and nothing is admitted under it.
    monkeypatch.delenv(evidence.PLATFORM_ONLY_ENV)
    asked = len(source.asked)
    assert (await admit(admissions_for(source), source.instances[0])).outcome == "verifier_error" and len(source.asked) == asked


def withdrawing(source: Any, clock: Clock, **changes: Any) -> tuple[Source, evidence.Admissions]:
    published = Source(PUBLISHED)
    return published, admissions_for(source, clock, listed=evidence.PublishedList(fetch=published, clock=clock), **changes)


WITHOUT_16 = [entry for entry in PUBLISHED if entry is not support.REFERENCE_16]
OTHER_16 = support.registers(PUBLISHED[7])  # another host class on VM image 1.6.0, without NVSwitches


async def test_an_admitted_instance_whose_measurement_leaves_the_list_is_dropped_and_checked_as_new():
    source, clock = Evidence(), Clock(support.time_now())
    published, admissions = withdrawing(source, clock)
    source.changes["instance-2"] = {"registers": OTHER_16}
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert (len(source.asked), published.calls) == (1, 1)
    published.body = WITHOUT_16  # Chutes withdraws the image two of the instances run
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE / 2)
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert published.calls == 1  # nothing has been fetched since: the list held is the one in force
    # The next use past half the age limit fetches the list; from then on the two are not admitted.
    clock.advance(2)
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    await idle(admissions.listed)
    assert published.calls == 2
    outcomes = [(await admit(admissions, instance)).outcome for instance in source.instances]
    assert outcomes == ["measurement_not_listed", "measurement_not_listed", "admitted"]
    # Each was dropped, then checked as a new instance on one new answer, and its quote matched nothing.
    assert len(source.asked) == 2
    assert evidence.outcome_counts() == {"admitted": 3, "measurement_withdrawn": 2, "measurement_not_listed": 2}
    for wait in (True, False):
        assert [(await admit(admissions, instance, wait=wait)).ok for instance in source.instances] == [False, False, True]
    assert len(source.asked) == 2 and published.calls == 2
    # Listed again, they pass a new evidence check once the chute may be asked again.
    published.body = PUBLISHED
    clock.advance(FLOOR + 1)
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert len(source.asked) == 3 and evidence.outcome_counts()["admitted"] == 5


async def test_an_admitted_instance_whose_vm_image_falls_below_the_minimum_is_dropped(monkeypatch):
    source, clock = Evidence(), Clock(support.time_now())
    published, admissions = withdrawing(source, clock)
    assert (await admit(admissions, source.instances[0])).ok
    monkeypatch.setenv(evidence.MIN_VM_VERSION_ENV, "1.6.1")
    assert (await admit(admissions, source.instances[0])).ok  # held to the list in force, not to the setting alone
    clock.advance(evidence.DEFAULT_LIST_MAX_AGE + 1)
    assert (await admit(admissions, source.instances[0])).outcome == "vm_version_below_minimum"
    assert evidence.outcome_counts() == {"admitted": 1, "measurement_withdrawn": 1, "vm_version_below_minimum": 1}


async def test_without_a_list_within_the_age_limit_nothing_is_admitted_and_admitted_instances_do_not_count():
    source, clock = Evidence(instances=4), Clock(support.time_now())
    published, admissions = withdrawing(source, clock)
    known, new = source.instances[:3], source.instances[3]
    assert all([(await admit(admissions, instance)).ok for instance in known])
    published.failure = httpx.ConnectError("no route")
    limit = evidence.DEFAULT_LIST_MAX_AGE
    # A fetch ahead of the limit that fails: the list held is still in force.
    clock.advance(limit / 2 + 1)
    assert all([(await admit(admissions, instance)).ok for instance in known])
    await idle(admissions.listed)
    assert published.calls == 2
    # Past the limit, with the fetch still failing: admitted instances do not count, and no new one is admitted.
    clock.advance(limit / 2)
    for instance in known:
        admission = await admit(admissions, instance)
        assert (admission.ok, admission.outcome) == (False, "measurements_unavailable")
    refused = await admit(admissions, new)
    assert (refused.ok, refused.outcome, refused.reason) == (False, "measurements_unavailable", "ConnectError")
    assert len(source.asked) == 1 and published.calls == 3  # no guest was asked; one fetch within the minute
    # A use that does not wait for checks does not wait for the list either: it starts the fetch and answers.
    clock.advance(evidence.REFERENCE_REFETCH + 1)
    published.gate = asyncio.Event()
    answers = await asyncio.wait_for(asyncio.gather(*(admit(admissions, instance, wait=False) for instance in known)), 1)
    assert [answer.outcome for answer in answers] == ["measurements_unavailable"] * 3
    await asyncio.sleep(0)
    assert published.calls == 4
    # Once the list is fetched, the same admissions count again without a new evidence request.
    published.failure = None
    published.gate.set()
    await idle(admissions.listed)
    assert all([(await admit(admissions, instance, wait=False)).ok for instance in known])
    assert len(source.asked) == 1
    clock.advance(evidence.RETRY_FIRST + 1)
    assert (await admit(admissions, new)).ok and len(source.asked) == 2
    assert evidence.outcome_counts() == {"admitted": 4, "measurements_unavailable": 1}


async def test_a_list_that_cannot_be_fetched_admits_no_instance_and_asks_none_for_evidence():
    source, clock = Evidence(), Clock(support.time_now())
    failing = Source(PUBLISHED)
    failing.failure = httpx.ConnectError("no route")
    admissions = admissions_for(source, clock, listed=evidence.PublishedList(fetch=failing, clock=clock))
    results = await admissions.check_many([who(instance) for instance in source.instances], wait=True)
    assert {(result.ok, result.outcome) for result in results.values()} == {(False, "measurements_unavailable")}
    assert source.asked == [] and failing.calls == 1
    # Once the list answers, the instances are checked after their retry delay. No guest had been asked, so the
    # floor between two evidence calls does not hold them back.
    failing.failure = None
    clock.advance(evidence.RETRY_FIRST + 1)
    assert all([(await admit(admissions, instance)).ok for instance in source.instances])
    assert len(source.asked) == 1 and failing.calls == 2


async def repeats(chute: Any, outcome_name: str) -> list[float]:
    """The delays between six evidence calls of steady use, each with this outcome."""
    source, clock, admissions = chute
    delays = []
    for _ in range(6):
        assert (await admit(admissions, source.instances[0])).outcome == outcome_name
        asked = len(source.asked)
        waited = 0.0
        while len(source.asked) == asked:
            clock.advance(15)
            waited += 15
            assert (await admit(admissions, source.instances[0])).outcome == outcome_name
        delays.append(waited)
    return delays


async def test_a_failed_check_is_repeated_later_with_a_growing_delay(chute):
    source, *_ = chute
    source.changes["instance-0"] = {"workload": None}
    # Doubling from a minute to fifteen, above the floor.
    assert await repeats(chute, "workload_missing") == [FLOOR, 120.0, 240.0, 480.0, 900.0, 900.0]


async def test_a_failed_call_is_repeated_at_the_floor_and_not_held_against_the_instance(chute):
    source, clock, admissions = chute
    source.failure = evidence.Rejected("evidence_fetch_failed", "evidence fetch status 502")
    assert await repeats(chute, "evidence_fetch_failed") == [FLOOR] * 6
    source.failure = None
    clock.advance(FLOOR)
    assert (await admit(admissions, source.instances[0])).ok
    clock.advance(1)
    source.failure = evidence.Rejected("evidence_fetch_failed", "evidence fetch status 502")
    assert (await admit(admissions, source.instances[0])).ok  # and stays admitted


@pytest.mark.parametrize("outcome_name", ["evidence_fetch_failed", "evidence_unauthorized"])
async def test_a_failed_call_is_the_outcome_of_every_instance_that_waited_for_it(chute, outcome_name):
    source, _, admissions = chute
    source.failure = evidence.Rejected(outcome_name, "from the route")
    results = await admissions.check_many([who(instance) for instance in source.instances], wait=True)
    assert {result.outcome for result in results.values()} == {outcome_name} and len(source.asked) == 1
    assert evidence.outcome_counts() == {outcome_name: 3}


async def test_a_rate_limited_call_is_repeated_after_the_stated_delay_and_not_held_against_the_instance(chute):
    source, clock, admissions = chute
    limited = evidence.Rejected("evidence_rate_limited", "the evidence route is rate limited")
    limited.retry_after = 45.0
    source.failure = limited
    for turned_away in range(1, 6):  # as many processes behind one address may be, each minute
        assert (await admit(admissions, source.instances[0])).outcome == "evidence_rate_limited"
        assert len(source.asked) == turned_away
        clock.advance(44)
        assert (await admit(admissions, source.instances[0])).outcome == "evidence_rate_limited"
        assert len(source.asked) == turned_away
        clock.advance(2)
    source.failure = None
    assert (await admit(admissions, source.instances[0])).ok and len(source.asked) == 6  # no delay grew meanwhile
    # A delay of nothing is not taken at its word.
    source, clock = Evidence(), Clock(support.time_now())
    admissions = admissions_for(source, clock)
    limited.retry_after = 0.0
    source.failure = limited
    await admit(admissions, source.instances[0])
    clock.advance(evidence.MIN_PAUSE - 1)
    await admit(admissions, source.instances[0])
    assert len(source.asked) == 1


async def test_a_vm_image_below_the_minimum_is_asked_for_again_once_an_hour(chute):
    """The same guest and key cannot get out of that refusal, so its evidence is not asked for every quarter hour."""
    source, clock, admissions = chute
    source.vm_16 = False
    start = clock()
    asked_at = []
    while clock() - start < 3 * 3600:
        for instance in source.instances:
            assert (await admit(admissions, instance)).outcome == "vm_version_below_minimum"
        while len(asked_at) < len(source.asked):
            asked_at.append(clock() - start)
        clock.advance(20)
    assert asked_at == [0.0, 3600.0, 7200.0]  # three instances, one call between them


async def test_refusals_that_come_due_at_different_times_share_one_answer():
    source, clock = Evidence(instances=4), Clock(support.time_now())
    admissions = admissions_for(source, clock)
    source.changes = {instance.instance_id: {"tee_type": "snp"} for instance in source.instances}
    for instance in source.instances:  # discovery names them one after the other
        await admit(admissions, instance)
        clock.advance(100)
    clock.advance(4 * 3600)  # well into the longest delay
    for _ in range(50):
        for instance in source.instances:
            await admit(admissions, instance)
        clock.advance(20)
    before = len(source.asked)
    for _ in range(4 * 180):  # four hours of steady use
        for instance in source.instances:
            await admit(admissions, instance)
        clock.advance(20)
    assert len(source.asked) - before <= 4 * 3600 / evidence.RETRY_MAX  # one per RETRY_MAX, not one per instance


def chute_number(index: int) -> str:
    return f"{index:08d}-2222-5333-8444-555555555555"


async def test_evidence_calls_are_bounded_per_minute_and_in_flight_over_all_chutes():
    source, clock = Evidence(instances=1), Clock(support.time_now())
    (instance,) = source.instances
    source.changes["instance-0"] = {"workload": None}
    admissions = admissions_for(source, clock, per_minute=3)
    outcomes = [(await admit(admissions, instance, chute_id=chute_number(index))).outcome for index in range(8)]
    assert outcomes == ["workload_missing"] * 3 + ["evidence_pending"] * 5 and len(source.asked) == 3
    clock.advance(59)
    assert (await admit(admissions, instance, chute_id=chute_number(3))).outcome == "evidence_pending"
    clock.advance(2)
    assert (await admit(admissions, instance, chute_id=chute_number(3))).outcome == "workload_missing"
    assert len(source.asked) == 4
    # In flight: no more than EVIDENCE_CONCURRENCY chutes are gathering evidence for this process at once.
    busy = Evidence(instances=1)
    busy.gate = asyncio.Event()
    admissions = admissions_for(busy, per_minute=100, wait=0.05)
    for index in range(12):
        assert (await admit(admissions, busy.instances[0], wait=False, chute_id=chute_number(index))).outcome == "evidence_pending"
    await asyncio.sleep(0.01)
    assert busy.running == evidence.EVIDENCE_CONCURRENCY == 8
    busy.gate.set()
    await settle(admissions)
    assert busy.most_running == 8


async def test_the_answers_held_are_bounded_in_number_and_age(chute, monkeypatch):
    source, clock, admissions = chute
    monkeypatch.setattr(evidence, "MAX_ANSWERS", 2)
    alive = answers_alive(monkeypatch)
    for index in range(4):
        await admit(admissions, source.instances[0], chute_id=chute_number(index))
    held = [chute_id for chute_id, item in admissions._chutes.items() if item.answer is not None]
    assert held == [chute_number(2), chute_number(3)] and len(alive()) == 2
    # An instance discovery names later is checked on the answer held while it is no older than ANSWER_KEPT.
    clock.advance(evidence.ANSWER_KEPT)
    await admit(admissions, source.instances[1], chute_id=chute_number(3))
    assert len(source.asked) == 4
    clock.advance(1)
    await admit(admissions, source.instances[2], chute_id=chute_number(3))
    assert len(source.asked) == 5


def answers_alive(monkeypatch) -> Any:
    """What is left in memory of the answers parsed from now on, whoever holds them."""
    seen: list[Any] = []
    parse = evidence.parse_answer

    def watched(*args: Any) -> evidence.Answer:
        answer = parse(*args)
        seen.append(weakref.ref(answer))
        return answer
    monkeypatch.setattr(evidence, "parse_answer", watched)
    return lambda: [answer for answer in (reference() for reference in seen) if answer is not None]


@pytest.mark.parametrize("refused", [False, True])
async def test_an_answer_let_go_leaves_memory(refused, monkeypatch):
    """Without a garbage collection: nothing may hold it, not a finished task and not a caught exception."""
    source, clock = Evidence(instances=1), Clock(support.time_now())
    if refused:
        source.changes["instance-0"] = {"workload": None}
    else:  # rows that name no chute serve all thirty
        source.vm_16 = False
        support.allow_platform_only(monkeypatch)
    admissions, alive = admissions_for(source, clock, per_minute=100), answers_alive(monkeypatch)
    gc.collect()
    gc.disable()
    try:
        for index in range(30):
            assert (await admit(admissions, source.instances[0], chute_id=chute_number(index))).ok is not refused
        await settle(admissions)
        await asyncio.sleep(0)
        assert len(source.asked) == 30 and len(alive()) == evidence.MAX_ANSWERS == 8
        assert admissions._calls == set() and all(item.task is None for item in admissions._chutes.values())
        # Past their age all of them go, on a use of one chute that needs no evidence itself.
        clock.advance(evidence.ANSWER_KEPT + 1)
        await admit(admissions, source.instances[0], wait=False, chute_id=chute_number(0))
        if not refused:
            assert alive() == [] and len(source.asked) == 30
        else:
            assert all(answer.asked_at >= clock() for answer in alive())
        await settle(admissions)
    finally:
        gc.enable()


async def test_a_call_that_never_connects_also_holds_off_the_next_one(chute):
    source, clock, admissions = chute
    source.failure = evidence.Rejected("evidence_fetch_failed", "evidence fetch failed (ConnectError)")
    assert (await admit(admissions, source.instances[0])).outcome == "evidence_fetch_failed" and len(source.asked) == 1
    source.failure = None
    clock.advance(evidence.RETRY_FIRST + 1)  # the instance may be checked again, the chute not yet asked
    await admit(admissions, source.instances[0], wait=False)
    await settle(admissions)
    assert len(source.asked) == 1
    clock.advance(FLOOR - evidence.RETRY_FIRST)
    assert (await admit(admissions, source.instances[0])).ok and len(source.asked) == 2


async def test_a_call_that_is_never_made_costs_nothing_of_the_minute(monkeypatch):
    source, clock, failing = Evidence(instances=1), Clock(support.time_now()), Source(PUBLISHED)
    source.vm_16 = False  # rows that name no chute serve them all
    support.allow_platform_only(monkeypatch)
    failing.failure = evidence.Rejected("measurements_unavailable", "measurement list fetch status 503")
    admissions = admissions_for(source, clock, per_minute=2, listed=evidence.PublishedList(failing, clock=clock))
    (instance,) = source.instances
    assert (await admit(admissions, instance, chute_id=chute_number(0))).outcome == "measurements_unavailable"
    clock.advance(evidence.REFERENCE_REFETCH - 5)
    for index in range(1, 6):  # the outage is still on for every other chute; none of them asks its guests
        assert (await admit(admissions, instance, chute_id=chute_number(index))).outcome == "measurements_unavailable"
    failing.failure = None
    clock.advance(10)
    assert (await admit(admissions, instance, chute_id=chute_number(6))).ok
    assert (await admit(admissions, instance, chute_id=chute_number(7))).ok and len(source.asked) == 2
    assert (await admit(admissions, instance, chute_id=chute_number(8))).outcome == "evidence_pending"  # the bound holds


async def test_concurrent_uses_share_one_evidence_call_per_chute(chute):
    source, clock, admissions = chute
    source.gate = asyncio.Event()
    waiting = [asyncio.create_task(admit(admissions, instance)) for instance in source.instances for _ in range(4)]
    await asyncio.sleep(0.01)
    # Without waiting, the result is "pending" while the check runs.
    pending = await admit(admissions, source.instances[0], wait=False)
    assert (pending.outcome, pending.reason) == ("evidence_pending", "the evidence check of this instance is running")
    # One call in flight, however long it takes and whoever gives up on it.
    waiting.pop(0).cancel()
    clock.advance(10 * FLOOR)
    await admit(admissions, FakeInstance("instance-9"), wait=False)
    await asyncio.sleep(0.01)
    assert (source.running, len(source.asked)) == (1, 1)
    source.gate.set()
    assert all(admission.ok for admission in await asyncio.gather(*waiting))
    assert source.most_running == 1 and len(source.asked) == 1


async def test_a_use_waits_for_the_first_instance_that_passes_and_no_longer_than_the_limit():
    source = Evidence()
    never = asyncio.Event()
    verified: list[bytes] = []

    async def verifier(raw: bytes) -> evidence.Quote:
        verified.append(raw)
        if len(verified) == 1:  # the verification of the first instance's quote hangs
            await never.wait()
        return await support.shell_quote_verifier(raw)
    admissions = admissions_for(source, wait=30.0, verify_quote=verifier)
    started = asyncio.get_running_loop().time()
    results = await admissions.check_many([who(instance) for instance in source.instances], wait=True)
    assert asyncio.get_running_loop().time() - started < 5  # it did not wait for the check that hangs
    assert results["instance-0"].outcome == "evidence_pending" and (results["instance-1"].ok or results["instance-2"].ok)
    # With none that passes, the wait ends at the limit.
    hanging = Evidence()
    hanging.gate = asyncio.Event()
    admissions = admissions_for(hanging, wait=0.05)
    assert (await admit(admissions, hanging.instances[0])).outcome == "evidence_pending"
    # With every check ended and none passed, it ends at once.
    failing = Evidence()
    failing.failure = evidence.Rejected("evidence_fetch_failed", "evidence fetch status 502")
    admissions = admissions_for(failing, wait=30.0)
    started = asyncio.get_running_loop().time()
    results = await admissions.check_many([who(instance) for instance in failing.instances], wait=True)
    assert asyncio.get_running_loop().time() - started < 5
    assert {result.outcome for result in results.values()} == {"evidence_fetch_failed"}
    never.set()
    hanging.gate.set()


async def test_an_instance_left_out_of_the_answer_and_answers_that_cannot_be_read(chute):
    source, _, admissions = chute
    source.missing = {"instance-2"}
    assert [(await admit(admissions, instance)).outcome for instance in source.instances] == [
        "admitted", "admitted", "evidence_missing"]
    for body in (b"not json", b"[]", b'"text"', b"{}", b'{"evidence": {}}', b'{"evidence": null}', b'{"evidence": []}{}',
                 b'{"evidence": [], "evidence": []}', b'{"evidence": [], "failed_instance_ids": "instance-0"}',
                 b'{"evidence": [], "excluded_instance_ids": {}}', b'{"evidence": [' + b"{}," * 128 + b"{}]}"):
        async def fetch(_: str, __: str, body: bytes = body) -> bytes:
            return body
        assert (await admit(admissions_for(fetch), source.instances[0])).outcome == "evidence_malformed", body

    async def empty(_: str, __: str) -> bytes:
        return b'{"evidence": []}'
    assert (await admit(admissions_for(empty), source.instances[0])).outcome == "evidence_missing"

    async def crash(_: str, __: str) -> bytes:
        raise RuntimeError("SECRET-DETAIL")
    admission = await admit(admissions_for(crash), source.instances[0])
    assert (admission.outcome, admission.reason) == ("verifier_error", "RuntimeError")


async def test_a_row_that_cannot_be_read_does_not_stop_the_others():
    source = Evidence()
    bad_rows: list[Any] = [
        None, 7, "row", [], {}, {"quote": 7}, {"quote": "not base64", "instance_id": ["x"]}, {"quote": "BAA="},
        {"quote": "", "workload": {"image_digest": "x"}}, {"instance_id": "instance-1", "quote": None, "workload": []},
        {"workload": WORKLOAD, "gpu_evidence_raw": "\ud800", "nvswitch_evidence_raw": "[]"}]

    async def fetch(chute_id: str, nonce: str) -> bytes:
        answer = json.loads(await source(chute_id, nonce))
        return json.dumps({**answer, "evidence": bad_rows + answer["evidence"]}).encode()
    admissions = admissions_for(fetch)
    assert [(await admit(admissions, instance)).ok for instance in source.instances] == [True] * 3


async def test_a_large_answer_is_parsed_off_the_event_loop(monkeypatch):
    source, threads = Evidence(), []
    parse = evidence.parse_answer

    def watched(*args: Any) -> evidence.Answer:
        threads.append(threading.current_thread() is threading.main_thread())
        return parse(*args)
    monkeypatch.setattr(evidence, "parse_answer", watched)
    assert (await admit(admissions_for(source), source.instances[0])).ok
    source.answer = {"padding": "x" * evidence.OFF_LOOP_FROM}
    assert (await admit(admissions_for(source), source.instances[0])).ok
    assert threads == [True, False]


def test_the_first_look_at_a_quote_reads_both_layouts_and_nothing_else():
    """REPORTDATA at its offset in a v4 quote and, six bytes later, in a v5 one; a real v4 quote among them."""
    data = bytes(range(64))
    v4 = support.quote_shell(data)
    v5 = b"\x05\x00" + v4[2:48] + bytes(6) + v4[48:]
    for raw, expected in ((v4, data[:32]), (v5, data[:32]), (v4[:-1], b""), (b"\x03\x00" + v4[2:], b""), (b"", b"")):
        assert evidence._claimed_report_data(support.b64(raw)) == expected
    row = REAL["evidence"][0]
    spki = hashlib.sha256(evidence.x509.load_der_x509_certificate(base64.b64decode(row["certificate"])).public_key().public_bytes(
        evidence.serialization.Encoding.DER, evidence.serialization.PublicFormat.SubjectPublicKeyInfo)).digest()
    assert evidence._claimed_report_data(row["quote"]) == REAL_QUOTE[568:600] and REAL_QUOTE[600:632] == spki


async def test_the_states_kept_are_bounded(chute, monkeypatch):
    source, _, admissions = chute
    monkeypatch.setattr(evidence, "MAX_INSTANCES", 2)
    for instance in source.instances:
        assert (await admit(admissions, instance)).ok
    assert len(admissions._states) == 2  # the least recently used left; it is verified again when it is used again
    assert (await admit(admissions, source.instances[0])).ok and evidence.outcome_counts() == {"admitted": 4}
    monkeypatch.setattr(evidence, "MAX_CHUTES", 2)
    for index in range(4):
        await admit(admissions, source.instances[0], chute_id=chute_number(index))
    assert list(admissions._chutes) == [chute_number(2), chute_number(3)]


async def test_one_log_line_per_instance_and_outcome_with_nothing_but_id_outcome_and_reason(chute, caplog):
    source, _, admissions = chute
    source.changes["instance-1"] = {"registers": ("00" * 48, *REGISTERS[1:])}
    source.changes["instance-2"] = {"gpus": [gpu(arch="HOPPER")]}
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        for _ in range(4):
            for instance in source.instances:
                await admit(admissions, instance)
    lines = [record.getMessage() for record in caplog.records]
    assert lines[0] == "chutes evidence: measurement list fetched: entries=10 unreadable=0"  # once, at the first check
    assert sorted(lines[1:]) == sorted([
        "chutes evidence: image digest list fetched: chutes=1",
        f"chutes evidence: answer: chute={CHUTE_ID} rows=3 failed=0 excluded=0",  # one line per call
        "chutes evidence: instance=instance-0 outcome=admitted reason=VM image 1.6.0 gpu=gpu_nonce_bound",
        "chutes evidence: instance=instance-1 outcome=measurement_not_listed reason=MRTD and RTMRs are not in the published measurement list gpu=gpu_not_checked",
        "chutes evidence: instance=instance-2 outcome=admitted reason=VM image 1.6.0 gpu=gpu_arch_mismatch",
    ])
    assert evidence.outcome_counts() == {"admitted": 2, "measurement_not_listed": 1}
    assert evidence.gpu_outcome_counts() == {"gpu_nonce_bound": 1, "gpu_not_checked": 1, "gpu_arch_mismatch": 1}
    text = caplog.text
    assert source.nonces[0] not in text and source.instances[0].e2e_pubkey[:40] not in text and "attested" not in text
    assert API_KEY not in text and CONFIG_ID not in text


def test_the_log_line_and_counters_take_only_known_outcomes_and_plain_text(caplog):
    with caplog.at_level(logging.INFO, logger="kubetee.chutes_evidence"):
        evidence.record("instance\nforged outcome=admitted", "made up", "x", gpu="made up")
        evidence.record("i-1", "quote_invalid", "bad\nline \"quoted\" {json}")
    assert evidence.outcome_counts() == {"verifier_error": 1, "quote_invalid": 1}
    assert evidence.gpu_outcome_counts() == {"gpu_malformed": 1, "gpu_not_checked": 1}
    assert [record.getMessage() for record in caplog.records] == [
        "chutes evidence: instance=- outcome=verifier_error reason=unknown outcome gpu=gpu_malformed",
        "chutes evidence: instance=i-1 outcome=quote_invalid reason=bad?line ?quoted? ?json? gpu=gpu_not_checked",
    ]


def test_every_outcome_the_check_raises_is_a_known_outcome():
    source = (support.OVERLAY / "kubetee_chutes_evidence.py").read_text()
    import re
    raised = set(re.findall(r'Rejected\(\s*"([a-z_]+)"', source))
    assert raised and raised <= set(evidence.OUTCOMES)
    assert len(set(evidence.OUTCOMES)) == len(evidence.OUTCOMES)


# --- the requests to Chutes -----------------------------------------------------------------------------------

@pytest.fixture
def network(monkeypatch):
    fake = FakeChutes()
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda _transport, request: fake(request))
    return fake


async def test_the_evidence_request_names_the_chute_and_carries_a_nonce_and_no_key(network):
    body = await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    (request,) = network.requests
    assert str(request.url) == f"https://api.chutes.ai/chutes/{CHUTE_ID}/evidence?nonce={NONCE}&include_amd=false"
    assert "authorization" not in request.headers and request.headers["accept-encoding"] == "identity"
    answer = evidence.parse_answer(body, 1, NONCE, 0.0)
    assert len(answer.rows) == 3 and answer.failed == answer.excluded == frozenset()
    await evidence.aclose()


@pytest.mark.parametrize(("status", "expected"), [
    (429, "evidence_rate_limited"), (500, "evidence_fetch_failed"), (502, "evidence_fetch_failed"),
    (404, "evidence_missing"), (400, "evidence_fetch_failed"),
    (401, "evidence_unauthorized"), (403, "evidence_unauthorized")])  # apart: a route that asks for a key
async def test_an_evidence_request_that_fails_is_an_outcome(network, status, expected):
    network.evidence_status = status
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    assert raised.value.outcome == expected and expected in evidence.OUTCOMES


async def test_no_cookie_set_on_the_authenticated_discovery_reaches_the_keyless_evidence_request(monkeypatch):
    requests: list[httpx.Request] = []

    async def sets_a_cookie(_transport: Any, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={}, request=request, headers=[
            ("set-cookie", "session=SECRET; Path=/; Secure; HttpOnly"), ("set-cookie", "all=SECRET; Domain=chutes.ai; Path=/")])
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", sets_a_cookie)
    for _ in range(2):
        await evidence.get(f"{evidence.API_ORIGIN}/e2e/instances/{CHUTE_ID}", headers={"authorization": f"Bearer {API_KEY}"})
        await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    assert [("authorization" in item.headers, "cookie" in item.headers) for item in requests] == [(True, False), (False, False)] * 2
    assert not list(evidence.client().cookies.jar)
    await evidence.aclose()


async def test_an_evidence_call_ends_at_its_deadline_however_slowly_the_answer_comes(network, monkeypatch):
    monkeypatch.setattr(evidence, "EVIDENCE_DEADLINE", 0.05)
    network.evidence_gate = asyncio.Event()  # never set
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    assert (raised.value.outcome, raised.value.reason) == ("evidence_fetch_failed", "evidence fetch failed (TimeoutError)")


@pytest.mark.parametrize(("headers", "expected"), [({"retry-after": "17"}, 17.0), ({}, evidence.RATE_LIMIT_PAUSE),
                                                   ({"retry-after": "86400"}, evidence.MAX_PAUSE),
                                                   ({"retry-after": "soon"}, evidence.RATE_LIMIT_PAUSE)])
async def test_a_rate_limited_evidence_request_carries_the_delay_chutes_states(network, headers, expected):
    network.evidence_status = (429, headers)
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    assert raised.value.retry_after == expected


async def test_an_evidence_answer_over_the_size_limit_or_a_bad_request_is_refused(network, monkeypatch):
    monkeypatch.setattr(evidence, "MAX_EVIDENCE_BYTES", 100)
    with pytest.raises(evidence.Rejected) as raised:
        await evidence.fetch_chute_evidence(CHUTE_ID, NONCE)
    assert raised.value.outcome == "evidence_fetch_failed"
    sent = len(network.requests)
    for chute_id, nonce in (("../instances", NONCE), (CHUTE_ID + "/x", NONCE), (CHUTE_ID, "short"), (CHUTE_ID, NONCE.upper())):
        with pytest.raises(evidence.Rejected) as raised:
            await evidence.fetch_chute_evidence(chute_id, nonce)
        assert raised.value.outcome == "verifier_error"
    assert len(network.requests) == sent


async def test_the_published_lists_are_fetched_from_chutes_api_without_a_key(network, monkeypatch):
    listed = evidence.References.parse(await evidence.fetch_measurements())
    assert len(listed) == 10
    digests, limit, total = evidence.parse_digest_page(await evidence.fetch_digest_page(0))
    assert digests == {CHUTE_ID: {CHUTE_VERSION: IMAGE_DIGEST}} and (limit, total) == (1000, 1)
    urls = [str(request.url) for request in network.requests]
    assert urls == ["https://api.chutes.ai/servers/tdx/measurements",
                    "https://api.chutes.ai/chutes/image_digests?page=0&limit=1000"]
    assert all("authorization" not in request.headers for request in network.requests)
    # A status that is not 200, or an answer over the size limit, is "unavailable".
    network.measurements_status, network.digests_status = 503, 429
    for fetch, expected in ((evidence.fetch_measurements(), "measurements_unavailable"),
                            (evidence.fetch_digest_page(0), "image_digests_unavailable")):
        with pytest.raises(evidence.Rejected) as raised:
            await fetch
        assert raised.value.outcome == expected
    network.measurements_status = network.digests_status = 200
    monkeypatch.setattr(evidence, "MAX_MEASUREMENTS_BYTES", 100)
    monkeypatch.setattr(evidence, "MAX_DIGESTS_BYTES", 10)
    for fetch, expected in ((evidence.fetch_measurements(), "measurements_unavailable"),
                            (evidence.fetch_digest_page(0), "image_digests_unavailable")):
        with pytest.raises(evidence.Rejected) as raised:
            await fetch
        assert raised.value.outcome == expected


@pytest.mark.parametrize("vm_16", [False, True])
async def test_the_whole_check_over_the_wire(network, vm_16, monkeypatch):
    """Evidence, the measurement list and (on 1.6.0) the image digests, each fetched as the module fetches them."""
    network.vm_16 = vm_16
    if not vm_16:
        support.allow_platform_only(monkeypatch)
    admissions = evidence.Admissions(verify_quote=support.shell_quote_verifier, wait=5.0)
    assert network.requests == []  # constructing it fetches nothing
    for instance in network.instances:
        listed = evidence.Instance(CHUTE_ID, instance.instance_id, instance.e2e_pubkey,
                                   network.config_ids[instance.instance_id], network.chute_version)
        admission = await admissions.check(listed, wait=True)
        assert admission == (evidence.Admission(True, "admitted", "VM image 1.6.0") if vm_16 else
                             evidence.Admission(True, "admitted_platform_only", "VM image 1.5.0"))
    assert network.calls == {"models": 0, "discovery": 0, "invoke": 0, "evidence": 1, "plain": 0, "measurements": 1,
                             "digests": 1 if vm_16 else 0, "instance_evidence": 0}
    # The list comes first: guests are asked for a quote only once it can be judged.
    assert network.requests[0].url.path == "/servers/tdx/measurements"
    for instance in network.instances * 3:
        listed = evidence.Instance(CHUTE_ID, instance.instance_id, instance.e2e_pubkey,
                                   network.config_ids[instance.instance_id], network.chute_version)
        assert (await admissions.check(listed, wait=True)).ok
    assert network.calls["evidence"] == 1 and network.calls["measurements"] == 1
    await evidence.aclose()


async def test_lists_that_chutes_does_not_serve_admit_nothing_over_the_wire(network):
    network.measurements_status = 503
    admissions = evidence.Admissions(verify_quote=support.shell_quote_verifier, wait=5.0)
    instance = network.instances[0]
    listed = evidence.Instance(CHUTE_ID, instance.instance_id, instance.e2e_pubkey, network.config_ids[instance.instance_id],
                               network.chute_version)
    assert (await admissions.check(listed, wait=True)).outcome == "measurements_unavailable"
    assert network.calls["evidence"] == 0
    network.measurements_status, network.digests_status, network.vm_16 = 200, 429, True
    fresh = evidence.Admissions(verify_quote=support.shell_quote_verifier, wait=5.0)
    assert (await fresh.check(listed, wait=True)).outcome == "image_digests_unavailable"
    await evidence.aclose()


def test_the_fetch_client_requires_tls_1_3():
    assert evidence.TLS.minimum_version == ssl.TLSVersion.TLSv1_3
    assert evidence.TLS.verify_mode == ssl.CERT_REQUIRED and evidence.TLS.check_hostname
