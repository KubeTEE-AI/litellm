# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""NEAR AI's machines are checked ahead of requests: a request finds a fresh result also after an hour without one, a
model that cannot pass is asked for ever more rarely, and nothing is asked without a row (kubetee_checks_ahead,
kubetee_near_evidence.Ahead).

The clock is the event loop's and it is virtual (``virtual_time``). NEAR AI is the stand-in of ``near_support``; nothing
opens a connection. The checks themselves are tested in ``test_kubetee_near_evidence.py``.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_support as support  # noqa: E402
from virtual_time import virtual  # noqa: E402

import kubetee_checks_ahead as checks_ahead  # noqa: E402
import kubetee_chutes_e2ee as e2ee  # noqa: E402
import kubetee_near_evidence as near  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402

EPOCH = 1_798_700_000.0
GLM, AMD, OTHER_AMD = support.GLM, "deepseek-ai/DeepSeek-V4.1-Flash-1214", "moonshotai/kimi-k3.1-pro"
AT_ONCE = 0.01
TAKES = 6.0  # seconds of one check


class Copy:
    """One gateway process: its checks and what they asked."""

    def __init__(self, fake: support.FakeNear, *models: str, mode: str = near.ENFORCE) -> None:
        self.fake, self.mode, self.takes = fake, mode, TAKES
        now = asyncio.get_running_loop().time
        self.asked: list[tuple[str, float]] = []  # the reports: model, when
        self.lists: list[float] = []
        self.away: Callable[[float], bool] = lambda _: False  # NEAR AI's report route answers 503

        async def report(model: str, nonce: str) -> tuple[bytes, str]:
            self.asked.append((model, now()))
            await asyncio.sleep(self.takes)
            if self.away(now()):
                raise near.Refused("report_unavailable", "the report route answered status 503")
            document = fake.report(model, nonce)
            for entry in document["model_attestations"] if model != GLM else ():
                entry["intel_quote"] = None  # another kind of machine
            return json.dumps(document).encode(), document["gateway_attestation"]["tls_cert_fingerprint"]

        async def signed_list() -> tuple[bytes, bytes]:
            self.lists.append(now())
            await asyncio.sleep(0.3)
            return b"", b""

        def clock() -> float:
            return EPOCH + now()
        self.checks = near.Checks(fetch=report, holder=near.ListHolder(signed_list, lambda *_: fake.signed(), clock),
                                  texts=near.FileHolder(fake.text), verify=fake.verify, clock=clock, ticks=clock)
        self.rows: Callable[[], set[tuple[str, str]]] = lambda: {(model, "row") for model in models}
        self.ahead = near.Ahead(rows=lambda: self.rows(), checks=self.checks)
        self.sent: list[str] = []

    async def start(self) -> float:
        """Start as the proxy app does; the seconds the start was held."""
        near.CHECKS = self.checks
        now = asyncio.get_running_loop().time
        began = now()
        await self.ahead.start(hold=self.mode == near.ENFORCE)
        return now() - began

    def reports(self, model: str, since: float = 0.0) -> list[float]:
        return [at for asked, at in self.asked if asked == model and at >= since]

    async def ask(self, model: str = GLM, *, other: bool = False) -> tuple[float, int]:
        """One request through the transport of a row: the seconds it was held, and the status of its answer."""
        checks_ahead.OTHER_PROVIDER.set(other)
        now = asyncio.get_running_loop().time
        began = now()
        left: list[float] = []

        async def forward(request: httpx.Request) -> httpx.Response:
            left.append(now())
            self.sent.append(model)
            return httpx.Response(200, json={}, request=request)
        response = await near.Exchanges(api_key="k", note=lambda *_: None).send(
            httpx.Request("POST", f"{near.ORIGIN}{near.CHAT_PATH}", content=json.dumps({"model": model}).encode()),
            forward, lambda _: None)
        return (left[0] if left else now()) - began, response.status_code

    async def steady(self, seconds: float, every: float, model: str = GLM, *, other: bool = False) -> list[tuple[float, float, int]]:
        """A request ``every`` so many seconds: when, how long it was held, what came back."""
        now = asyncio.get_running_loop().time
        began = now()

        async def one(after: float) -> tuple[float, float, int]:
            await asyncio.sleep(after)
            return now() - began, *(await self.ask(model, other=other))
        return await asyncio.gather(*(one(index * every) for index in range(int(seconds / every))))


@pytest.fixture(autouse=True)
def _setting(monkeypatch):
    """Threads run on a clock of their own: here their work is done in place."""
    async def in_place(work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return work(*args, **kwargs)
    monkeypatch.setattr(asyncio, "to_thread", in_place)
    monkeypatch.setattr(near, "MODE", near.ENFORCE)
    monkeypatch.setattr(near, "KNOWN", support.KNOWN)
    monkeypatch.setattr(near, "CHECKS", near.CHECKS)
    near._counts.clear()


@pytest.fixture
def fake() -> support.FakeNear:
    return support.FakeNear()


def assert_at_once(results: list[tuple[float, float, int]], status: int = 200) -> None:
    assert results and [result for result in results if result[2] != status or result[1] > AT_ONCE] == []


# --- a fresh result is there ------------------------------------------------------------------------------------------

@virtual
async def test_a_request_after_an_hour_without_one_finds_a_fresh_result(fake):
    copy = Copy(fake, GLM)
    assert TAKES <= await copy.start() < TAKES + 2  # one check and little more
    assert_at_once([(0, *(await copy.ask()))])
    for quiet in (3600, 3601, 7 * 3600 + 200):
        await asyncio.sleep(quiet)
        passed = copy.checks.beside(GLM)
        assert passed is not None and copy.checks._clock() - passed.checked_at < near.GOOD_FOR
        assert_at_once([(0, *(await copy.ask()))])
    assert near.counts("waits") == {} and set(near.counts("checks")) == {"verified"}


@virtual
async def test_no_request_of_an_hour_waits_for_a_check(fake):
    copy = Copy(fake, GLM)
    await copy.start()
    results = await copy.steady(3600, 1)
    assert_at_once(results)
    assert len(copy.sent) == len(results) and near.counts("waits") == {}


@virtual
async def test_a_check_that_takes_its_time_holds_no_request(fake, monkeypatch):
    """The report comes late, and the list and the running file too: the pass before it lasts until the check has ended."""
    copy = Copy(fake, GLM)
    await copy.start()
    copy.takes = 9.5
    check = near.check_report

    async def slow(*args: Any, **kwargs: Any) -> near.Pass:
        await asyncio.sleep(45)
        return await check(*args, **kwargs)
    monkeypatch.setattr(near, "check_report", slow)
    assert_at_once(await copy.steady(1800, 1))


@virtual
async def test_a_check_that_does_not_end_is_ended_and_counts_as_not_read(fake, monkeypatch):
    copy = Copy(fake, GLM)
    await copy.start()

    async def never(*_: Any, **__: Any) -> near.Pass:
        await asyncio.sleep(10 ** 6)
        raise AssertionError
    with monkeypatch.context() as patched:
        patched.setattr(near, "check_report", never)
        await asyncio.sleep(near.GOOD_FOR + near.CHECK_SECONDS + 30)
        assert near.counts("checks") == {"verified": 1, "report_unavailable": 1}
        assert_at_once(await copy.steady(60, 1))
    await asyncio.sleep(near.RETRY_DOWN_MAX * 2 + near.CHECK_SECONDS)
    assert near.counts("checks")["verified"] >= 2 and copy.checks.beside(GLM) is not None


# --- the start --------------------------------------------------------------------------------------------------------

@virtual
async def test_near_ai_being_away_does_not_stop_the_start_and_it_is_used_once_it_is_back(fake):
    copy, back = Copy(fake, GLM), 7200.0
    copy.away = lambda at: at < back
    now = asyncio.get_running_loop().time
    assert await copy.start() == pytest.approx(near.START_LIMIT, abs=1)
    assert_at_once(await copy.steady(back - now(), 10), 502)  # refused at once: a check just did not pass
    assert len(copy.reports(GLM)) <= back / near.RETRY_DOWN_MAX + 5
    await asyncio.sleep(near.RETRY_DOWN_MAX * 1.2 + 15 + TAKES)
    assert_at_once(await copy.steady(60, 1))


@virtual
async def test_a_model_that_does_not_pass_does_not_hold_the_start(fake):
    copy = Copy(fake, GLM, AMD, OTHER_AMD)
    held = await copy.start()
    assert held < 3 * TAKES + 2  # one report at a time
    starts = sorted(at for _, at in copy.asked)
    assert len(starts) == 3 and min(later - before for before, later in zip(starts, starts[1:])) > TAKES - 0.01
    assert_at_once(await copy.steady(60, 1))
    assert_at_once(await copy.steady(60, 1, AMD), 502)


@virtual
async def test_without_a_row_nothing_is_asked(fake):
    copy = Copy(fake)
    assert await copy.start() < 1
    await asyncio.sleep(24 * 3600)
    assert copy.asked == [] and copy.lists == []


# --- a model that cannot pass, and rows that change -------------------------------------------------------------------

@virtual
async def test_a_model_that_never_passes_is_asked_ever_more_rarely(fake):
    copy = Copy(fake, AMD)
    await copy.start()
    results = await copy.steady(6 * 3600, 5, AMD)  # requests do not make it asked sooner
    assert_at_once(results, 502)
    assert set(near.counts("checks")) == {"hardware_not_checked"} and copy.sent == []
    pauses = [later - before - TAKES for before, later in zip(copy.reports(AMD), copy.reports(AMD)[1:])]
    slack = near.LOOK_EVERY * (1 + checks_ahead.SPREAD)
    for pause, stated in zip(pauses, (30, 60, 120, 240, 480, *[near.RETRY_MAX] * 99)):
        assert stated <= pause <= stated * (1 + checks_ahead.SPREAD) + slack
    assert near.RETRY_MAX == 900 and len(pauses) >= 20
    assert len(copy.reports(AMD, 3600)) <= 5 * 3600 / near.RETRY_MAX


@virtual
async def test_a_new_row_a_changed_one_and_one_that_is_back_are_checked_at_once(fake):
    copy, rows = Copy(fake), set()
    copy.rows = lambda: set(rows)
    await copy.start()
    now = asyncio.get_running_loop().time
    soon = checks_ahead.ROWS_EVERY * (1 + checks_ahead.SPREAD) + 0.1

    async def asked_soon(model: str) -> None:
        began = now()
        await asyncio.sleep(soon)
        assert len(copy.reports(model, began)) == 1
        await asyncio.sleep(TAKES)
    rows.add((GLM, "first"))
    await asked_soon(GLM)
    assert_at_once([(0, *(await copy.ask()))])
    rows.add((AMD, "first"))
    await asked_soon(AMD)
    await asyncio.sleep(3 * 3600)  # by now its pause is a quarter of an hour
    rows.discard((AMD, "first"))
    rows.add((AMD, "with another key"))
    await asked_soon(AMD)
    await asyncio.sleep(3 * 3600)
    rows.discard((AMD, "with another key"))  # blocked
    await asyncio.sleep(soon)
    left = now()
    await asyncio.sleep(3600)
    assert copy.reports(AMD, left) == [] and len(copy.reports(GLM, left)) > 10
    rows.add((AMD, "with another key"))
    await asked_soon(AMD)


@virtual
async def test_a_changed_row_of_a_model_that_passed_costs_no_further_check(fake):
    copy, rows = Copy(fake), {(GLM, "first")}
    copy.rows = lambda: set(rows)
    await copy.start()
    rows.clear()
    rows.add((GLM, "second"))
    await asyncio.sleep(60)
    assert len(copy.reports(GLM)) == 1
    assert_at_once([(0, *(await copy.ask()))])


# --- requests without a fresh result ----------------------------------------------------------------------------------

@virtual
async def test_without_a_result_a_request_goes_to_the_next_provider_at_once_and_else_waits_a_few_seconds(fake):
    copy = Copy(fake, GLM)  # not started: nothing was checked ahead
    near.CHECKS, copy.takes = copy.checks, 8.0
    assert await copy.ask(other=True) == (0, 502)
    held, status = await copy.ask()  # joins the check the first one started
    assert status == 502 and held == pytest.approx(near.REQUEST_WAIT) and near.REQUEST_WAIT <= 5
    await asyncio.sleep(copy.takes)
    assert_at_once([(0, *(await copy.ask()))])
    assert near.counts("waits") == {"no result": 1}


@virtual
async def test_a_request_that_waits_uses_the_check_that_ends_meanwhile(fake):
    copy = Copy(fake, GLM)
    near.CHECKS, copy.takes = copy.checks, 3.0
    held, status = await copy.ask()
    assert status == 200 and 3 < held < near.REQUEST_WAIT and near.counts("waits") == {"admitted": 1}


@virtual
async def test_with_an_old_pass_the_next_provider_gets_the_request_and_without_one_the_wait_is_short(fake):
    """The checks ahead stand still: the process was stopped for a while."""
    copy = Copy(fake, GLM)
    await copy.start()
    await copy.ahead.stop()
    await asyncio.sleep(near.GOOD_FOR + 60)
    assert await copy.ask(other=True) == (0, 502)
    held, status = await copy.ask()
    assert status == 200 and held <= near.REQUEST_WAIT


@virtual
async def test_a_refusal_in_front_of_another_provider_is_as_fast_while_checks_fail(fake):
    copy = Copy(fake, GLM)
    await copy.start()
    fake.machines[1].kms = "9" * 64
    await asyncio.sleep(near.GOOD_FOR + 60)
    assert_at_once(await copy.steady(3600, 5, other=True), 502)
    fake.machines[1].kms = support.KMS
    await asyncio.sleep(near.RETRY_MAX * 1.2 + 15 + TAKES)
    assert_at_once(await copy.steady(60, 1, other=True))


@virtual
async def test_the_report_route_away_for_twenty_minutes_stops_no_request(fake):
    copy = Copy(fake, GLM)
    await copy.start()
    began = asyncio.get_running_loop().time()
    copy.away = lambda at: began + 100 < at < began + 1300
    assert_at_once(await copy.steady(3600, 5))


@virtual
async def test_an_answer_that_no_machine_has_the_key_is_followed_by_a_check_without_another_request(fake):
    copy = Copy(fake, GLM)
    await copy.start()
    copy.checks.drop(copy.checks.beside(GLM), "unit")
    began = asyncio.get_running_loop().time()
    await asyncio.sleep(near.RETRY_AFTER * 1.2 + near.LOOK_EVERY * 1.2 + TAKES)
    assert len(copy.reports(GLM, began)) == 1 and copy.checks.beside(GLM) is not None


# --- what it costs ----------------------------------------------------------------------------------------------------

@virtual
async def test_how_often_processes_beside_each_other_ask(fake):
    """One model that passes and two that cannot, without a request. Each process keeps to its pauses."""
    copies = [Copy(fake, GLM, AMD, OTHER_AMD) for _ in range(3)]
    await asyncio.gather(*(copy.start() for copy in copies))
    await asyncio.sleep(2 * 3600)
    began = asyncio.get_running_loop().time()
    await asyncio.sleep(10 * 3600)
    for copy in copies:
        for model, pause in ((GLM, near.RENEW_AFTER), (AMD, near.RETRY_MAX), (OTHER_AMD, near.RETRY_MAX)):
            shortest = min(later - before for before, later in itertools.pairwise(copy.reports(model, began)))
            longest = max(later - before for before, later in itertools.pairwise(copy.reports(model, began)))
            assert pause <= shortest and longest <= pause * (1 + checks_ahead.SPREAD) + 2 * near.LOOK_EVERY + 3 * TAKES
        assert min(later - before for before, later in itertools.pairwise(copy.lists)) >= near.LIST_AGAIN
    # A process asks for one report at a time, and the copies do not ask in step.
    for copy in copies:
        starts = sorted(at for _, at in copy.asked)
        assert min(later - before for before, later in zip(starts, starts[1:])) > TAKES - 0.01
    seconds = sorted(at for copy in copies for at in copy.reports(GLM, began))
    assert len({int(at) for at in seconds}) > len(seconds) * 0.9


# --- record, and the end ----------------------------------------------------------------------------------------------

@virtual
async def test_in_record_no_start_is_held_and_no_request_waits(fake, monkeypatch):
    monkeypatch.setattr(near, "MODE", near.RECORD)
    monkeypatch.setattr(receipts, "peer_spki_sha256", lambda _: fake.spki)
    copy = Copy(fake, GLM, mode=near.RECORD)
    assert await copy.start() == 0
    assert_at_once(await copy.steady(3600, 5))
    sent = near.counts("requests")
    assert sent == {"sent_unchecked": 2, "sent_checked": 718}  # those of the first check's seconds
    assert set(near.counts("checks")) == {"verified"} and near.counts("waits") == {}


@virtual
async def test_a_process_that_stops_while_a_check_runs_leaves_nothing_behind(fake):
    copy = Copy(fake, GLM)
    copy.takes = 1000.0
    starting = asyncio.create_task(copy.start())
    await asyncio.sleep(2)  # the report is on its way
    assert copy.asked and not starting.done()
    starting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await starting
    began = asyncio.get_running_loop().time()
    try:
        await copy.ahead.stop()
        await receipts.shutdown()  # what the proxy app does at its end (kubetee_privacy)
        assert asyncio.get_running_loop().time() - began == pytest.approx(receipts.SHUTDOWN_SECONDS)
        assert asyncio.all_tasks() == {asyncio.current_task()}
        await asyncio.sleep(3600)
        assert len(copy.asked) == 1
    finally:
        receipts._reopen()


# --- the rows and the proxy app ---------------------------------------------------------------------------------------

def near_row(row_id: str = "row", **changes: Any) -> dict[str, Any]:
    params = {"model": f"openai/{GLM}", "api_base": f"{near.ORIGIN}/v1", "api_key": "k", **changes.pop("params", {})}
    return {"model_name": "unit-tee", "litellm_params": params,
            "model_info": {"id": row_id, "tags": ["origin=near", "tee"], "mode": "chat", **changes}}


def holding(monkeypatch: pytest.MonkeyPatch, *rows: dict[str, Any]) -> None:
    from litellm.router import Router
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(llm_router=Router(model_list=list(rows))))


def test_the_rows_followed_are_the_chat_rows_the_router_holds_now(monkeypatch):
    def row(row_id: str, model: str = AMD, **changes: Any) -> dict[str, Any]:
        return near_row(row_id, params={"model": f"openai/{model}", **changes.pop("params", {})}, **changes)
    others = [row("blocked", blocked=True), row("embedding", mode="embedding"), row("no-tee", tags=["origin=near"]),
              row("elsewhere", params={"api_base": "https://inference.phala.com/v1"}), row("any", "*")]
    holding(monkeypatch, near_row(), *others)
    ((model, first),) = near.chat_rows()
    assert model == GLM and "k" not in first.split("-")
    holding(monkeypatch, near_row(), near_row("again"), *others)
    ((model, two),) = near.chat_rows()  # one task for a model, however many rows it has
    assert model == GLM and two != first
    for change in ({"params": {"api_key": "other"}}, {"params": {"order": 2}}, {"mode": None}):
        holding(monkeypatch, near_row(**change))
        ((_, changed),) = near.chat_rows()
        assert changed != first, change
    holding(monkeypatch, near_row(description="unit"))  # what has no part in where a request goes
    assert near.chat_rows() == {(GLM, first)}
    holding(monkeypatch, near_row(), row("other"))
    assert {model for model, _ in near.chat_rows()} == {GLM, AMD}
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(llm_router=None))
    assert near.chat_rows() == set()


@pytest.mark.parametrize(("mode", "next_row", "expected"), [
    (near.ENFORCE, {}, True), (near.RECORD, {}, False), (near.OFF, {}, False),
    (near.ENFORCE, {"blocked": True}, False),
    (near.ENFORCE, {"params": {"api_base": f"{near.ORIGIN}/v1"}}, False),
])
def test_a_call_notes_whether_the_router_goes_on_to_another_provider(monkeypatch, mode, next_row, expected):
    params = {"order": 2, "api_base": "https://inference.phala.com/v1", **next_row.pop("params", {})}
    holding(monkeypatch, near_row("first", params={"order": 1}), near_row("next", params=params, **next_row))
    monkeypatch.setattr(near, "MODE", mode)
    checks_ahead.OTHER_PROVIDER.set(False)
    call = {"api_base": f"{near.ORIGIN}/v1", "model_info": {"id": "first"}, "metadata": {"model_group": "unit-tee"}}
    near.note_call({**call, "api_base": "https://inference.phala.com/v1"})  # of another provider: not this module's to say
    assert checks_ahead.OTHER_PROVIDER.get() is False
    near.note_call(call)
    assert checks_ahead.OTHER_PROVIDER.get() is expected


@pytest.mark.parametrize("mode", [near.OFF, near.RECORD, near.ENFORCE])
def test_the_proxy_app_checks_both_providers_together_from_its_start_to_its_end(monkeypatch, mode):
    from fastapi import FastAPI

    events: list[Any] = []

    def watched(name: str, seconds: float) -> type:
        class Watched:
            async def start(self, *, hold: bool) -> None:
                await asyncio.sleep(seconds if hold else 0)
                events.append((name, hold))

            async def stop(self) -> None:
                events.append(f"{name} ends")
        return Watched

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> Any:
        events.append("rows")
        yield {"kept": 1}
        events.append("end")
    proxy = types.SimpleNamespace(app=FastAPI(lifespan=lifespan))
    for module, name, seconds in ((e2ee, "chutes", 120), (near, "near", 60)):
        monkeypatch.setattr(module, "MODE", mode)
        monkeypatch.setattr(module, "Ahead", watched(name, seconds))
    if mode != near.OFF:
        with pytest.raises(RuntimeError, match="ahead of requests"):
            near.assert_checks_ahead(proxy.app)
    for module in (e2ee, near, near):  # once is enough
        module.install_checks_ahead(proxy)
    near.assert_checks_ahead(proxy.app)

    @virtual
    async def life() -> None:
        async with proxy.app.router.lifespan_context(proxy.app) as state:
            assert state == {"kept": 1} and asyncio.get_running_loop().time() == (120 if mode == near.ENFORCE else 0)
            events.append("serving")
    life()
    hold = mode == near.ENFORCE
    started = [] if mode == near.OFF else [("near", hold), ("chutes", hold)] if hold else [("chutes", hold), ("near", hold)]
    assert events == ["rows", *started, "serving", *(["chutes ends", "near ends"] if started else []), "end"]
