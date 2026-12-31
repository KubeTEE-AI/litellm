# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The Chutes instances are checked ahead of requests, and no request waits for a check while an instance that
passed is known (kubetee_checks_ahead, kubetee_chutes_e2ee.Ahead, kubetee_chutes_evidence).

The clock is the event loop's and it is virtual (``virtual_time``). Chutes is a stand-in with several models; nothing
opens a connection.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import random
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import chutes_e2ee_support as support  # noqa: E402
from chutes_e2ee_support import API_KEY, FakeInstance  # noqa: E402
from virtual_time import virtual  # noqa: E402

import kubetee_checks_ahead as checks_ahead  # noqa: E402
import kubetee_chutes_e2ee as e2ee  # noqa: E402

evidence = support.evidence
EPOCH = support.time_now()
SIGNER = support.EvidenceSigner()
OLD_IMAGE = {"registers": support.registers(support.published("1.5.0", "b300")), "workload": None}
AT_ONCE = 1.0  # a discovery call or two (0.3 seconds each here) are not a wait for a check


class Model:
    """One chute: its instances, those the evidence answer lists as failed, those on an old VM image."""

    def __init__(self, index: int, instances: int, *, failed: int = 0, old: int = 0, takes: float = 20.0) -> None:
        self.name, self.chute_id = f"unit/model-{index}-TEE", f"{index:08d}-2222-5333-8444-555555555555"
        self.takes, self.serial, self.instances = takes, 0, []
        for _ in range(instances):
            self.add()
        names = [instance.instance_id for instance in self.instances]
        self.failed, self.old = set(names[:failed]), set(names[failed:failed + old])

    def add(self) -> FakeInstance:
        self.instances.append(FakeInstance(f"{self.chute_id[:8]}-{self.serial}"))
        self.serial += 1
        return self.instances[-1]

    def row(self, instance: FakeInstance, nonce: str) -> dict[str, Any]:
        workload = {"image_digest": support.IMAGE_DIGEST, "chute_id": self.chute_id, "config_id": "c-" + instance.instance_id}
        changes = OLD_IMAGE if instance.instance_id in self.old else {"registers": support.REGISTERS_16, "workload": workload}
        return SIGNER.row(instance.instance_id, nonce, instance.e2e_pubkey, **changes)


class Chutes:
    """Discovery names at most five instances drawn by chance; evidence is answered once per address, chute and minute."""

    def __init__(self, *models: Model) -> None:
        self.models = {model.name: model for model in models}
        self.chance, self.answered, self.nonces = random.Random(7), {}, {}
        self.calls: list[tuple[str, str, str, float]] = []  # route, address, chute, when
        self.away: Callable[[float], bool] = lambda _: False  # the evidence route does not answer
        self.busy: dict[str, int] = {}  # instance -> requests it turns away
        self.served: list[str] = []

    def chute(self, chute_id: str) -> Model:
        return next(model for model in self.models.values() if model.chute_id == chute_id)

    def count(self, route: str, since: float = 0.0) -> int:
        return sum(call[0] == route and call[3] >= since for call in self.calls)

    async def invoke(self, _: Any, request: httpx.Request) -> httpx.Response:
        name, model = request.headers["x-instance-id"], self.chute(request.headers["x-chute-id"])
        assert self.nonces.pop(request.headers["x-e2e-nonce"], None) == name
        await asyncio.sleep(0.1)
        instance = next((item for item in model.instances if item.instance_id == name), None)
        if instance is None:
            return support.FakeChutes._json(request, {"detail": "Instance not found"}, 404)
        if self.busy.get(name, 0):
            self.busy[name] -= 1
            return support.FakeChutes._json(request, {"detail": "Instance is at maximum capacity, try again later"}, 429)
        payload = instance.open(await request.aread())
        self.served.append(name)
        return httpx.Response(200, request=request, headers={"content-type": "application/octet-stream"}, stream=support.Chunks(
            [FakeInstance.seal(json.dumps(support.ANSWER).encode(), payload["e2e_response_pk"])]))


class Copy:
    """One gateway process: its own memory, and the address it asks from."""

    def __init__(self, chutes: Chutes, address: str = "a", mode: str = e2ee.ENFORCE, verify: Any = support.shell_quote_verifier) -> None:
        self.chutes, self.mode = chutes, mode
        now = asyncio.get_running_loop().time

        async def ask(chute_id: str, nonce: str) -> bytes:
            at, model = now(), chutes.chute(chute_id)
            chutes.calls.append(("evidence", address, chute_id, at))
            await asyncio.sleep(0.3)
            if chutes.away(at):
                raise evidence.Rejected("evidence_fetch_failed", "evidence fetch status 502")
            since = at - chutes.answered.get((address, chute_id), float("-inf"))
            if since < 60:
                chutes.calls.append(("limited", address, chute_id, at))
                limited = evidence.Rejected("evidence_rate_limited", "the evidence route is rate limited")
                limited.retry_after = 61 - since
                raise limited
            chutes.answered[address, chute_id] = at
            named = [instance for instance in model.instances if instance.instance_id not in model.failed]
            await asyncio.sleep(model.takes)
            return json.dumps({"evidence": [model.row(instance, nonce) for instance in named],
                               "failed_instance_ids": sorted(model.failed), "excluded_instance_ids": []}).encode()

        async def discover(chute_id: str, key: str) -> bytes:
            assert key == API_KEY
            chutes.calls.append(("discovery", address, chute_id, now()))
            await asyncio.sleep(0.3)
            instances = chutes.chute(chute_id).instances
            listed = []
            for instance in chutes.chance.sample(instances, min(5, len(instances))):
                nonces = [support.issued_nonce() for _ in range(10)]
                chutes.nonces.update(dict.fromkeys(nonces, instance.instance_id))
                listed.append({"instance_id": instance.instance_id, "e2e_pubkey": instance.e2e_pubkey, "nonces": nonces,
                               "config_id": "c-" + instance.instance_id, "version": support.CHUTE_VERSION})
            return json.dumps({"instances": listed, "nonce_expires_in": 60}).encode()

        async def names() -> dict[str, str]:
            await asyncio.sleep(0.3)
            return {model.name: model.chute_id for model in chutes.models.values()}

        async def measurements() -> bytes:
            await asyncio.sleep(0.3)
            return json.dumps(support.PUBLISHED).encode()

        async def digests(_: int) -> bytes:
            await asyncio.sleep(0.3)
            return json.dumps(support.digest_page({model.chute_id: {support.CHUTE_VERSION: support.IMAGE_DIGEST}
                                                   for model in chutes.models.values()})).encode()
        self.admissions = evidence.Admissions(
            fetch=ask, verify_quote=verify, clock=lambda: EPOCH + now(), listed=evidence.PublishedList(measurements, clock=now),
            digests=evidence.PublishedDigests(fetch=digests, clock=now))
        self.discovery, self.names = e2ee.Discovery(fetch=discover, clock=now), e2ee.ChuteIds(fetch=names, clock=now)
        self.link = e2ee.E2EETransport(api_key=API_KEY, mode=mode, admissions=self.admissions, discovery=self.discovery,
                                       chute_ids=self.names)
        self.rows = lambda: {(name, API_KEY) for name in chutes.models}
        self.ahead = e2ee.Ahead(rows=lambda: self.rows(), chute_ids=self.names, discovery=self.discovery, admissions=self.admissions)

    async def start(self) -> float:
        """Start as the proxy app does; the seconds the start was held."""
        now = asyncio.get_running_loop().time
        began = now()
        await self.ahead.start(hold=self.mode == e2ee.ENFORCE)
        return now() - began

    async def ask(self, model: Model, *, other: bool = False) -> tuple[float, str]:
        """One request. The seconds before its answer beyond the instance's own, and ``ok`` or the refusal.

        ``other``: a row of another provider comes after this one.
        """
        e2ee.OTHER_PROVIDER.set(other)
        now = asyncio.get_running_loop().time
        began = now()
        response = await self.link.handle_async_request(httpx.Request(
            "POST", "https://llm.chutes.ai/v1/chat/completions", headers={"authorization": f"Bearer {API_KEY}"},
            content=json.dumps({"model": model.name, "messages": [{"role": "user", "content": "x"}]}).encode()))
        body = await response.aread()
        return now() - began - 0.1, "ok" if response.status_code == 200 else json.loads(body)["error"]["code"]

    async def steady(self, model: Model, seconds: float, every: float, *, other: bool = False) -> list[tuple[float, float, str]]:
        """A request ``every`` so many seconds, whether or not the last one is answered: when, how long, what."""
        now = asyncio.get_running_loop().time
        began = now()

        async def one(after: float) -> tuple[float, float, str]:
            await asyncio.sleep(after)
            return now() - began, *(await self.ask(model, other=other))
        return await asyncio.gather(*(one(index * every) for index in range(int(seconds / every))))


@pytest.fixture(autouse=True)
def _setting(monkeypatch):
    for name in (e2ee.MODE_ENV, evidence.MIN_VM_VERSION_ENV, evidence.PLATFORM_ONLY_ENV, evidence.LIST_MAX_AGE_ENV):
        monkeypatch.delenv(name, raising=False)
    for counter in (e2ee._counts, e2ee._labels, e2ee._waited, evidence._counts):
        counter.clear()


@pytest.fixture
def serve(monkeypatch):
    def with_models(*models: Model) -> Chutes:
        chutes = Chutes(*models)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda link, request: chutes.invoke(link, request))
        return chutes
    return with_models


def assert_at_once(results: list[tuple[float, float, str]]) -> None:
    assert results and [result for result in results if result[2] != "ok" or result[1] > AT_ONCE] == []


# --- the start -------------------------------------------------------------------------------------------------

@virtual
async def test_a_process_is_ready_once_its_models_are_checked_and_its_first_request_waits_for_nothing(serve):
    model = Model(1, 3)
    chutes = serve(model)
    copy = Copy(chutes)
    assert 20 <= await copy.start() < 25  # the evidence call and little more
    assert_at_once(await copy.steady(model, 120, 1))
    assert chutes.count("evidence") == 1 and e2ee.wait_counts() == {}


@virtual
async def test_a_process_turned_away_at_its_start_asks_again_when_the_stated_delay_is_over(serve):
    """Two processes behind one address: the second is answered 429 and told how long to wait."""
    model = Model(1, 3)
    chutes = serve(model)
    first, second = Copy(chutes), Copy(chutes)
    held = await asyncio.gather(first.start(), second.start())
    asked = [call[3] for call in chutes.calls if call[0] == "evidence"]
    assert len(asked) == 3 and chutes.count("limited") == 1 and 60 <= asked[2] - asked[0] < 75
    assert max(held) < e2ee.START_LIMIT - 10
    for copy in (first, second):
        assert_at_once(await copy.steady(model, 60, 1))


@virtual
async def test_eight_models_are_checked_together_at_the_start(serve):
    models = [Model(index, 3) for index in range(8)]
    copy = Copy(serve(*models))
    assert await copy.start() < 25
    for results in await asyncio.gather(*(copy.steady(model, 60, 5) for model in models)):
        assert_at_once(results)


@virtual
async def test_chutes_being_away_does_not_stop_the_start_and_it_is_used_once_it_is_back(serve):
    model, back = Model(1, 3), 3600.0
    chutes = serve(model)
    chutes.away = lambda at: at < back
    copy = Copy(chutes)
    now = asyncio.get_running_loop().time
    assert await copy.start() == pytest.approx(e2ee.START_LIMIT, abs=1)
    # Until then a request goes to the next provider within the short limit, and the route is asked in moderation.
    results = await copy.steady(model, back - now(), 10, other=True)
    assert {result[2] for result in results} == {"chutes_e2ee_no_admitted_instance"}
    assert max(result[1] for result in results) <= e2ee.ROUTE_AWAY_WAIT + AT_ONCE
    assert chutes.count("evidence") <= back / evidence.EVIDENCE_FLOOR + 1
    # An outage does not add up to a delay of its own: the next call is due within the floor.
    await asyncio.sleep(evidence.EVIDENCE_FLOOR + 30)
    assert_at_once(await copy.steady(model, 60, 1))


@virtual
async def test_a_model_none_of_whose_instances_passes_does_not_hold_the_start(serve):
    good, old, empty = Model(1, 3), Model(2, 2, old=2), Model(3, 0)
    copy = Copy(serve(good, old, empty))
    assert await copy.start() < 25
    assert_at_once(await copy.steady(good, 30, 1))
    waited, outcome = await copy.ask(old)  # an answer has said no: there is nothing to wait for
    assert outcome == "chutes_e2ee_no_admitted_instance" and waited < 2


# --- requests ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("per_second", [0.2, 1, 5, 10, 20])
@virtual
async def test_an_instance_on_an_old_vm_image_costs_no_request_anything(serve, per_second):
    model = Model(1, 3, old=1)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    results = await copy.steady(model, 180, 1 / per_second)
    assert_at_once(results)
    assert len(chutes.served) == len(results) and not model.old & set(chutes.served) and chutes.count("evidence") == 1


@virtual
async def test_twenty_instances_six_of_which_give_no_evidence(serve):
    model = Model(1, 20, failed=6)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    began = asyncio.get_running_loop().time()

    async def turnover() -> None:
        """Every five minutes other instances give no evidence, and one is replaced."""
        for _ in range(11):
            await asyncio.sleep(300)
            model.instances.pop(chutes.chance.randrange(len(model.instances)))
            model.add()
            model.failed = {instance.instance_id for instance in chutes.chance.sample(model.instances, 6)}
    results, _ = await asyncio.gather(copy.steady(model, 3600, 3), turnover())
    assert_at_once(results)
    assert chutes.count("limited") == 0 and chutes.count("evidence", began) <= 20


@virtual
async def test_a_request_asks_discovery_again_where_the_nonces_left_are_of_refused_instances(serve):
    model = Model(1, 2, failed=1, takes=30)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    assert_at_once(await copy.steady(model, 300, 1 / 3))
    assert not model.failed & set(chutes.served)


@virtual
async def test_the_few_admitted_instances_among_many_are_found(serve):
    """Eight of ten run an old image: about one discovery answer in five names neither of the other two."""
    model = Model(1, 10, old=8)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    began = asyncio.get_running_loop().time()
    results = await copy.steady(model, 600, 0.5)
    assert {result[2] for result in results} == {"ok"} and max(result[1] for result in results) < 2
    assert not model.old & set(chutes.served) and chutes.count("discovery", began) < 600 / 2


@virtual
async def test_a_request_every_admitted_instance_turned_away_does_not_wait_for_the_check_of_another(serve):
    model = Model(1, 3, failed=1)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    await asyncio.sleep(evidence.EVIDENCE_FLOOR)
    model.takes = 40
    model.add()  # its check starts with the next request and takes its time
    chutes.busy = {instance.instance_id: 9 for instance in model.instances}
    waited, outcome = await copy.ask(model)
    assert outcome != "ok" and waited < 2


@virtual
async def test_without_any_admitted_instance_a_request_waits_a_short_time_only_where_another_provider_can_serve_it(serve):
    model = Model(1, 3)
    copy = Copy(serve(model))  # not started: nothing was checked ahead
    waited, outcome = await copy.ask(model, other=True)
    assert outcome == "chutes_e2ee_no_admitted_instance" and waited == pytest.approx(e2ee.ROUTE_AWAY_WAIT, abs=AT_ONCE)
    waited, outcome = await copy.ask(model)
    assert outcome == "ok" and 10 < waited < evidence.EVIDENCE_WAIT  # Chutes alone: until the evidence is there
    assert e2ee.wait_counts() == {model.name: 2}
    assert (await copy.ask(model))[0] < AT_ONCE and e2ee.wait_counts() == {model.name: 2}


# --- in the background -----------------------------------------------------------------------------------------

@virtual
async def test_the_evidence_route_away_for_an_hour_stops_no_request_of_a_process_that_knows_its_instances(serve):
    model = Model(1, 3)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    began = asyncio.get_running_loop().time()
    chutes.away = lambda at: at < began + 3600
    assert_at_once(await copy.steady(model, 4000, 5))


@virtual
async def test_one_failed_evidence_call_is_not_held_against_the_instances(serve):
    model = Model(1, 3)
    chutes = serve(model)
    chutes.away = lambda at: at < 5
    copy = Copy(chutes)
    assert await copy.start() <= e2ee.START_LIMIT
    await asyncio.sleep(evidence.EVIDENCE_FLOOR + 50 - asyncio.get_running_loop().time())
    assert chutes.count("evidence") == 2
    assert_at_once(await copy.steady(model, 60, 1))


@virtual
async def test_new_instances_are_known_before_a_request_meets_them(serve):
    model = Model(1, 3)
    chutes = serve(model)
    copy = Copy(chutes)
    await copy.start()
    await asyncio.sleep(3600)  # no request for an hour: the lists and the names stay fresh
    assert_at_once([(0, *(await copy.ask(model)))])
    before = [model.instances.pop(0), model.instances.pop(0)]
    after = [model.add(), model.add()]
    await asyncio.sleep(e2ee.LOOK_EVERY * 2 + model.takes)  # no request meanwhile
    model.instances.pop(0)  # only the two new ones are left
    chutes.served.clear()
    assert_at_once(await copy.steady(model, 60, 2))
    assert set(chutes.served) == {instance.instance_id for instance in after} and not set(before) & set(after)


@virtual
async def test_a_row_added_later_is_followed_without_a_restart_and_a_removed_one_is_left(serve):
    first, second = Model(1, 3), Model(2, 3)
    chutes = serve(first, second)
    copy = Copy(chutes)
    rows = {(first.name, API_KEY)}
    copy.rows = lambda: set(rows)
    await copy.start()
    assert {call[2] for call in chutes.calls} == {first.chute_id}
    rows.add((second.name, API_KEY))
    await asyncio.sleep(checks_ahead.ROWS_EVERY + second.takes + 3)
    assert_at_once(await copy.steady(second, 30, 1))
    rows.discard((first.name, API_KEY))
    await asyncio.sleep(checks_ahead.ROWS_EVERY + 1)
    left = asyncio.get_running_loop().time()
    await asyncio.sleep(600)
    assert {call[2] for call in chutes.calls if call[3] > left} == {second.chute_id}

    def unreadable() -> set[tuple[str, str]]:
        raise RuntimeError("being replaced")
    copy.rows = unreadable  # the rows already known are followed on
    left = asyncio.get_running_loop().time()
    await asyncio.sleep(120)
    assert {call[2] for call in chutes.calls if call[3] > left} == {second.chute_id}


@virtual
async def test_what_the_background_asks_of_chutes_in_an_hour(serve):
    """Eight models and three processes on three addresses, without a request."""
    models = [Model(1, 20, failed=6), Model(2, 9, failed=2), Model(3, 3, old=1), *(Model(index, 3) for index in range(4, 9))]
    chutes = serve(*models)
    copies = [Copy(chutes, address) for address in "abc"]
    await asyncio.gather(*(copy.start() for copy in copies))
    await asyncio.sleep(1800)
    began = asyncio.get_running_loop().time()
    await asyncio.sleep(3600)
    assert chutes.count("limited") == 0
    assert chutes.count("discovery", began) <= 8 * 3 * 3600 / e2ee.LOOK_EVERY * 1.1
    # The models whose instances all pass ask for no evidence again.
    asked = collections.Counter(call[2] for call in chutes.calls if call[0] == "evidence" and call[3] >= began)
    assert set(asked) <= {model.chute_id for model in models[:3]} and max(asked.values()) <= 3 * 8
    # The looks are spread: no second holds many of them.
    seconds = collections.Counter(int(call[3]) for call in chutes.calls if call[0] == "discovery" and call[3] >= began)
    assert max(seconds.values()) <= 6


@virtual
async def test_a_process_that_stops_while_a_check_runs_leaves_nothing_behind(serve):
    model = Model(1, 3)
    copy = Copy(serve(model))
    starting = asyncio.create_task(copy.start())
    await asyncio.sleep(5)  # the evidence call is on its way
    assert copy.admissions._calls and not starting.done()
    starting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await starting
    began = asyncio.get_running_loop().time()
    await copy.ahead.stop()
    assert asyncio.get_running_loop().time() - began < 1
    assert asyncio.all_tasks() == {asyncio.current_task()}


@virtual
async def test_the_quotes_of_one_answer_are_checked_one_loop_turn_after_the_other(serve):
    loop, turns = asyncio.get_running_loop(), []

    async def verify(raw: bytes) -> Any:
        turns.append(loop.turns)
        return await support.shell_quote_verifier(raw)
    model = Model(1, 20)
    copy = Copy(serve(model), verify=verify)
    await copy.start()
    await asyncio.sleep(evidence.LEARN_FOR + 60)
    assert len(turns) == len(set(turns)) and len(turns) >= 18


@virtual
async def test_in_record_no_request_waits_and_the_background_fills_the_same_memory(serve):
    model = Model(1, 3)
    copy = Copy(serve(model), mode=e2ee.RECORD)
    assert await copy.start() == 0
    assert_at_once([(0, *(await copy.ask(model)))])
    assert e2ee.outcome_counts() == {"served_unadmitted": 1}
    await asyncio.sleep(30)
    assert_at_once(await copy.steady(model, 20, 1))
    assert e2ee.outcome_counts() == {"served_unadmitted": 1, "served": 20} and e2ee.wait_counts() == {}


# --- the rows and the proxy app --------------------------------------------------------------------------------

def chutes_row(row_id: str = "row", **changes: Any) -> dict[str, Any]:
    params = {"model": "openai/unit/model-1-TEE", "api_base": "https://llm.chutes.ai/v1", "api_key": "os.environ/UNIT_CHUTES_KEY",
              **changes.pop("params", {})}
    return {"model_name": "unit-tee", "litellm_params": params,
            "model_info": {"id": row_id, "tags": ["origin=chutes", "tee"], "mode": "chat", **changes}}


def holding(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]) -> Any:
    from litellm.router import Router

    router = Router(model_list=rows)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(llm_router=router))
    return router


def test_the_rows_followed_are_the_chat_rows_the_router_holds_now(monkeypatch):
    from litellm.types.router import Deployment

    monkeypatch.setenv("UNIT_CHUTES_KEY", "row-key")
    row, model = chutes_row, "unit/model-1-TEE"
    others = [row("blocked", blocked=True, params={"model": "openai/unit/blocked"}),
              row("embedding", mode="embedding", params={"model": "openai/unit/embedding"}),
              row("no-tee", tags=["origin=chutes"], params={"model": "openai/unit/plain"}),
              row("any", params={"model": "openai/*"}),
              row("elsewhere", params={"model": "openai/unit/other", "api_base": "https://inference.phala.com/v1"}),
              row("no-key", params={"model": "openai/unit/no-key", "api_key": "os.environ/UNIT_CHUTES_NO_KEY"})]
    router = holding(monkeypatch, [row(), row("again"), *others])
    assert e2ee.chat_rows() == {(model, "row-key")}
    router.add_deployment(Deployment(**chutes_row("later", mode=None, params={"model": "openai/unit/later", "api_key": "own-key"})))
    assert e2ee.chat_rows() == {(model, "row-key"), ("unit/later", "own-key")}
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(llm_router=None))
    assert e2ee.chat_rows() == set()


@pytest.mark.parametrize(("other", "expected"), [
    ({}, True),
    ({"params": {"order": 1}}, False),  # tried together with this row, not after it
    ({"blocked": True}, False),
    ({"params": {"api_base": "https://llm.chutes.ai/v1"}}, False),
])
def test_another_provider_is_a_row_the_router_goes_on_to(monkeypatch, other, expected):
    params = {"order": 2, "api_base": "https://inference.phala.com/v1", "api_key": "x", **other.pop("params", {})}
    holding(monkeypatch, [chutes_row("first", params={"order": 1, "api_key": "k"}), chutes_row("next", params=params, **other)])
    call = {"api_base": "https://llm.chutes.ai/v1", "model_info": {"id": "first"}, "metadata": {"model_group": "unit-tee"}}
    monkeypatch.setattr(e2ee, "MODE", e2ee.ENFORCE)
    assert e2ee.other_provider(call) is expected
    assert e2ee.other_provider({**call, "metadata": {}}) is False
    monkeypatch.setattr(e2ee, "MODE", e2ee.RECORD)
    assert e2ee.other_provider(call) is False


@pytest.mark.parametrize("mode", [e2ee.OFF, e2ee.RECORD, e2ee.ENFORCE])
def test_the_proxy_app_checks_ahead_from_its_start_to_its_end(monkeypatch, mode):
    from fastapi import FastAPI

    events: list[Any] = []

    class Watched:
        async def start(self, *, hold: bool) -> None:
            events.append(("checks", hold))

        async def stop(self) -> None:
            events.append("checks end")

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> Any:
        events.append("rows")
        yield {"kept": 1}
        events.append("end")
    proxy = types.SimpleNamespace(app=FastAPI(lifespan=lifespan))
    monkeypatch.setattr(e2ee, "MODE", mode)
    monkeypatch.setattr(e2ee, "Ahead", Watched)
    if mode != e2ee.OFF:
        with pytest.raises(RuntimeError, match="ahead of requests"):
            e2ee.assert_checks_ahead(proxy.app)
    e2ee.install_checks_ahead(proxy)
    e2ee.install_checks_ahead(proxy)  # once is enough
    e2ee.assert_checks_ahead(proxy.app)

    async def life() -> None:
        async with proxy.app.router.lifespan_context(proxy.app) as state:
            assert state == {"kept": 1}
            events.append("serving")
    asyncio.run(life())
    checks = [] if mode == e2ee.OFF else [("checks", mode == e2ee.ENFORCE)]
    assert events == ["rows", *checks, "serving", *(["checks end"] if checks else []), "end"]
