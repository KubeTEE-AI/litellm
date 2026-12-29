# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A tool call that was sent runs to its end and is logged once, whatever its caller does.

Every case is a real request to the real proxy app under uvicorn on loopback, with a loopback MCP server that
keeps its answer back until the test lets it go, and callers that drop, cancel or end their session meanwhile.
What is checked is what the tool server saw and what LiteLLM's own spend writer was asked to add to the key.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path[:0] = [str(OVERLAY), str(Path(__file__).resolve().parent)]

import kubetee_mcp_started_calls as started  # noqa: E402
import kubetee_request_size as request_size  # noqa: E402
from mcp_started_calls_support import (  # noqa: E402
    COST,
    STATIC_COST,
    Caller,
    Client,
    Gateway,
    Supplier,
    ToolModel,
    message_of,
    wait_until,
)  # fmt: skip

started.install_on_import()

from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy.mcp_server import operations  # noqa: E402
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler  # noqa: E402

QUIET = 0.4  # how long nothing more may happen after a case


@pytest.fixture(scope="module")
def supplier():
    return Supplier()


@pytest.fixture(scope="module")
def running(supplier):
    gateway = Gateway(supplier)
    gateway.serve_model(ToolModel())
    return gateway


@pytest.fixture(autouse=True)
def the_process_is_not_stopping():
    started._sending_ended.clear()


@pytest.fixture
def gateway(running, supplier):
    supplier.reset()
    running.booked.clear()
    started._counts.clear()
    yield running
    supplier.answer()
    running.end_sessions()
    assert wait_until(lambda: not started._tasks and not started._running), "a call was kept"


def drop(gateway: Gateway, caller: Caller, session: str | None) -> None:
    caller.leave()


def cancel(gateway: Gateway, caller: Caller, session: str | None) -> None:
    assert gateway.cancel(session) == 202


def drop_and_cancel(gateway: Gateway, caller: Caller, session: str | None) -> None:
    caller.leave()
    assert gateway.cancel(session) == 202


def drop_and_end_the_session(gateway: Gateway, caller: Caller, session: str | None) -> None:
    caller.leave()
    assert gateway.end_session(session) == 200


def begin(gateway: Gateway, way: str, server: str = "priced") -> tuple[Caller, str | None]:
    if way == "session":
        session = gateway.open_session()
        return gateway.in_session(session, server), session
    return getattr(gateway, way)(server), None


# Every way a caller can leave while the tool server works, and whether LiteLLM alone logs the call.
WAYS = {
    "no session, drops": ("without_session", drop, False),
    "2026-07-28 protocol, drops": ("modern", drop, False),
    "session, drops": ("session", drop, True),
    "session, cancels": ("session", cancel, False),
    "session, drops and cancels": ("session", drop_and_cancel, False),
    "session, drops and ends the session": ("session", drop_and_end_the_session, False),
    "REST, drops": ("rest", drop, True),
    "chat completion with the tool, drops": ("chat", drop, False),
    "responses request with the tool, drops": ("responses", drop, False),
    "messages request with the tool, drops": ("messages", drop, True),
}


def leave_while_it_runs(gateway: Gateway, supplier: Supplier, way: str, server: str = "priced") -> None:
    how, leave, _ = WAYS[way]
    caller, session = begin(gateway, how, server)
    assert wait_until(lambda: supplier.asked == 1), "the call did not reach the tool server"
    leave(gateway, caller, session)
    time.sleep(QUIET)


@pytest.mark.parametrize("way", WAYS)
def test_a_sent_call_is_finished_and_logged_once(gateway, supplier, way):
    leave_while_it_runs(gateway, supplier, way)
    assert gateway.booked == []
    supplier.answer()
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)]
    assert (supplier.asked, supplier.answered, supplier.cancelled) == (1, 1, [])


@pytest.mark.parametrize("way", WAYS)
def test_without_the_module(gateway, supplier, way, monkeypatch):
    """LiteLLM alone. When a case here fails, upstream has changed and the module needs a new look."""
    monkeypatch.setattr(
        operations, "_execute_mcp_server_tool_call", operations._execute_mcp_server_tool_call.__wrapped__
    )
    tools = LiteLLM_Proxy_MCP_Handler.execute_tool_calls.__wrapped__
    monkeypatch.setattr(LiteLLM_Proxy_MCP_Handler, "execute_tool_calls", staticmethod(tools))
    leave_while_it_runs(gateway, supplier, way)
    supplier.answer()
    wait_until(lambda: gateway.booked, 2.0)
    assert supplier.asked == 1
    assert gateway.booked == ([(gateway.key, COST)] if WAYS[way][2] else [])


@pytest.mark.parametrize("way", ["without_session", "modern", "session", "rest"])
def test_a_caller_that_waits_gets_the_answer_and_one_entry(gateway, supplier, way):
    supplier.hold = False
    caller, _ = begin(gateway, way)
    status, _, body = caller.read()
    answer = message_of(body)
    assert status == 200
    assert json.loads((answer.get("result") or answer)["content"][0]["text"])["cost_usd"] == COST
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)]
    assert started.counts() == {}


@pytest.mark.parametrize("way", ["chat", "responses", "messages"])
def test_a_model_request_gets_the_tool_result(gateway, supplier, way):
    supplier.hold = False
    status, _, body = getattr(gateway, way)().read()
    assert status == 200 and b"done" in body
    assert wait_until(lambda: gateway.booked)
    assert gateway.booked == [(gateway.key, COST)]


def test_the_next_tool_of_a_model_request_is_not_called_for_a_caller_that_left(gateway, supplier):
    caller = gateway.chat("priced", "priced")
    assert wait_until(lambda: supplier.asked == 1)
    caller.leave()
    time.sleep(QUIET)
    supplier.answer()
    assert wait_until(lambda: gateway.booked and not started._tasks)
    time.sleep(QUIET)
    assert supplier.asked == 1 and gateway.booked == [(gateway.key, COST)]
    assert started.counts() == {"finished": 1}


def test_a_later_tool_without_a_price_ends_with_its_caller(gateway, supplier):
    """The first tool has a price and is logged; the caller leaves while the second one, without a price, runs."""
    supplier.hold_after = 1
    caller = gateway.chat("priced", "free")
    assert wait_until(lambda: supplier.asked == 2)
    caller.leave()
    assert wait_until(lambda: not started._tasks)
    supplier.answer()
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)] and started.counts() == {}


@pytest.mark.parametrize("way", ["no session, drops", "session, cancels"])
def test_a_fixed_price_is_logged_once(gateway, supplier, way):
    leave_while_it_runs(gateway, supplier, way, "fixed")
    supplier.answer()
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, STATIC_COST)]


@pytest.mark.parametrize("way", ["no session, drops", "session, cancels"])
def test_a_server_without_a_price_keeps_litellms_behaviour(gateway, supplier, way):
    leave_while_it_runs(gateway, supplier, way, "free")
    assert not started._tasks
    supplier.answer()
    time.sleep(QUIET)
    assert gateway.booked == [] and started.counts() == {}


@pytest.mark.parametrize("way", ["no session, drops", "2026-07-28 protocol, drops", "session, cancels"])
def test_a_call_that_was_not_sent_is_cancelled(gateway, supplier, way):
    """The caller leaves while the gateway is still connecting to the tool server."""
    how, leave, _ = WAYS[way]
    session = gateway.open_session() if how == "session" else None
    supplier.hold_initialize = threading.Event()
    before = supplier.initialized
    caller = gateway.in_session(session) if session else getattr(gateway, how)()
    assert wait_until(lambda: supplier.initialized > before)
    leave(gateway, caller, session)
    assert wait_until(lambda: not started._tasks)
    supplier.hold_initialize.set()
    time.sleep(QUIET)
    assert (supplier.asked, gateway.booked, started.counts()) == (0, [], {})


@pytest.mark.parametrize("mode", ["tool-error", "http-500"])
@pytest.mark.parametrize("way", ["no session, drops", "session, cancels"])
def test_a_failed_call_costs_nothing(gateway, supplier, way, mode):
    supplier.mode = mode
    leave_while_it_runs(gateway, supplier, way)
    supplier.answer()
    assert wait_until(lambda: not started._tasks)
    time.sleep(QUIET)
    assert supplier.asked == 1
    assert [cost for _, cost in gateway.booked if cost] == []


@pytest.mark.parametrize("leaves", [True, False])
@pytest.mark.parametrize("mode", ["tool-error", "http-500"])
def test_a_failed_tool_in_a_model_request_is_logged_as_for_a_caller_that_waits(gateway, supplier, mode, leaves):
    """LiteLLM's own rule for a fixed price there; whether the caller waits makes no difference."""
    supplier.mode = mode
    caller = gateway.chat("fixed")
    assert wait_until(lambda: supplier.asked == 1)
    if leaves:
        caller.leave()
        time.sleep(QUIET)
    supplier.answer()
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, STATIC_COST)]


@pytest.mark.parametrize("leaves", [True, False])
def test_a_call_with_a_second_round_goes_on_to_its_result(gateway, supplier, leaves):
    """A 2026-07-28 server may answer "continue with this state" first; LiteLLM then sends the call again."""
    supplier.rounds = 1
    caller = gateway.without_session("newer")
    assert wait_until(lambda: supplier.asked == 1)
    if leaves:
        caller.leave()
        time.sleep(QUIET)
    supplier.answer()
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert (supplier.asked, gateway.booked) == (2, [(gateway.key, COST)])


def test_a_call_is_not_sent_once_its_caller_has_left():
    """The step before sending, on its own: it can run after the caller left and before the cancellation arrives."""
    call = started._Call()
    call.left = True
    with pytest.raises(asyncio.CancelledError):
        call.before_sending()
    assert call.sent is False


async def test_the_memory_of_a_large_request_stays_reserved_until_its_calls_have_ended():
    """The call still holds the body of the model request it belongs to, so that memory is not free yet."""
    sent, answer = asyncio.Event(), asyncio.Event()

    async def call() -> None:
        started._current.get().sent = True
        sent.set()
        await answer.wait()

    async def model_request(scope, receive, send) -> None:
        await receive()
        await started._wait_for(call)

    async def key(scope) -> str:
        return "a key"

    async def receive() -> dict:
        return {"type": "http.request", "body": bytes(2_000_000), "more_body": False}

    async def send(message: dict) -> None:
        pytest.fail("nobody is there any more")

    guard = request_size.RequestSizeMiddleware(
        model_request,
        keys=key,
        budget=request_size.MemoryBudget(1024**3, wait_s=0),
        signed_memory=request_size.SignedMemory(1024**2),
        limits=request_size.Limits(free=1024**2, request=1024**3, signed=1024**2, step=1024**2),
    )
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"",
             "headers": [(b"content-length", b"2000000")]}  # fmt: skip
    request = asyncio.create_task(guard(scope, receive, send))
    await sent.wait()
    held = guard.budget.held
    request.cancel()
    await asyncio.wait([request])
    assert request.cancelled() and guard.budget.held == held > 0
    (left,) = started._tasks
    answer.set()
    await asyncio.wait([left])
    await asyncio.sleep(0)
    assert guard.budget.held == 0


def test_the_call_starts_before_the_event_loop_turns():
    """LiteLLM lets the response headers go out during the call's first steps. If the loop turned before them, a client
    that left at once could be noticed first, and LiteLLM would keep its request open for 30 seconds."""
    order: list[str] = []

    async def work() -> str:
        order.append("call")
        await asyncio.sleep(0)
        return "answer"

    async def main() -> str:
        asyncio.get_running_loop().call_soon(order.append, "loop")
        return await started._wait_for(work)

    assert asyncio.run(main()) == "answer"
    assert order == ["call", "loop"]


def test_the_answer_may_arrive_while_the_caller_leaves(gateway, supplier):
    """The two at the same moment, in both orders and in between."""
    rounds = 25
    for number in range(1, rounds + 1):
        supplier.gate = threading.Event()
        caller = gateway.without_session()
        assert wait_until(lambda number=number: supplier.asked == number)
        steps: list[Callable[[], None]] = [caller.leave, supplier.answer]
        random.shuffle(steps)
        steps[0]()
        time.sleep(random.choice([0, 0.0005, 0.002, 0.005]))
        steps[1]()
        assert wait_until(lambda number=number: len(gateway.booked) == number), f"round {number}: {gateway.booked}"
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)] * rounds


class SlowStep(CustomLogger):
    """A callback that holds the step between the answer and the log entry."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.go_on = threading.Event()

    async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
        self.entered.set()
        while not self.go_on.is_set():
            await asyncio.sleep(0.01)


def test_the_caller_may_leave_between_the_answer_and_the_log_entry(gateway, supplier, monkeypatch):
    import litellm

    step = SlowStep()
    monkeypatch.setattr(litellm, "callbacks", [step, *litellm.callbacks])
    supplier.hold = False
    caller = gateway.without_session()
    assert step.entered.wait(10)
    caller.leave()
    time.sleep(QUIET)
    assert gateway.booked == []
    step.go_on.set()
    assert wait_until(lambda: gateway.booked)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)]


def test_a_retry_is_a_second_call(gateway, supplier):
    """Two requests, two calls to the tool server, two entries: also with the same JSON-RPC id."""
    leave_while_it_runs(gateway, supplier, "no session, drops")
    again = gateway.without_session()
    assert wait_until(lambda: supplier.asked == 2)
    supplier.answer()
    assert again.read()[0] == 200
    assert wait_until(lambda: len(gateway.booked) == 2)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)] * 2


def test_the_next_call_of_a_session_does_not_wait_for_the_cancelled_one(gateway, supplier):
    session = gateway.open_session()
    waiting = gateway.in_session(session, id=7)
    assert wait_until(lambda: supplier.asked == 1)
    first = supplier.gate
    assert gateway.cancel(session, 7) == 202
    supplier.gate = threading.Event()
    supplier.gate.set()
    status, _, body = gateway.in_session(session, id=8).read()
    assert (status, message_of(body)["id"]) == (200, 8)
    assert wait_until(lambda: gateway.booked == [(gateway.key, COST)])
    first.set()
    assert wait_until(lambda: gateway.booked == [(gateway.key, COST)] * 2)
    assert supplier.cancelled == []
    waiting.leave()


def test_a_call_after_a_dropped_one_does_not_wait_for_it(gateway, supplier):
    """The first call's connection drops, the second call is sent, and only then the first one is cancelled."""
    session = gateway.open_session()
    dropped = gateway.in_session(session, "quick", id=7)
    assert wait_until(lambda: supplier.asked == 1)
    dropped.leave()
    first = supplier.gate
    supplier.gate = threading.Event()
    second = gateway.in_session(session, "quick", id=8)
    assert wait_until(lambda: supplier.asked == 2)
    assert gateway.cancel(session, 7) == 202
    supplier.gate.set()
    status, _, body = second.read()
    assert (status, message_of(body)["result"]["isError"]) == (200, False)
    first.set()
    assert wait_until(lambda: len(gateway.booked) == 2)
    time.sleep(QUIET)
    assert gateway.booked == [(gateway.key, COST)] * 2


def test_the_time_limit_of_the_server_holds(gateway, supplier):
    """The tool server never answers: the call ends at the server's own limit of one second."""
    leave_while_it_runs(gateway, supplier, "no session, drops", "quick")
    assert started._tasks
    assert wait_until(lambda: not started._tasks, 3.0)
    supplier.answer()
    time.sleep(QUIET)
    assert [cost for _, cost in gateway.booked if cost] == []


@pytest.mark.parametrize("leaves", [True, False])
def test_progress_is_reported_until_the_caller_leaves(gateway, supplier, monkeypatch, leaves):
    reported: list[float] = []
    until_left = started._until_left

    def recorded(call, progress):
        async def report(*args):
            reported.append(args[0])
            await progress(*args)

        return until_left(call, report)

    monkeypatch.setattr(started, "_until_left", recorded)
    supplier.mode = "progress"
    caller = gateway.without_session(_meta={"progressToken": "p"})
    assert wait_until(lambda: supplier.asked == 1)
    if leaves:
        caller.leave()
        time.sleep(QUIET)
    supplier.answer()
    assert wait_until(lambda: gateway.booked, 5.0)
    assert gateway.booked == [(gateway.key, COST)]
    assert reported == ([] if leaves else [1])
    if not leaves:
        caller.leave()


def hold_calls(gateway: Gateway, supplier: Supplier, number: int, *, leave: bool) -> list[Caller]:
    callers = []
    for _ in range(number):
        asked = supplier.asked
        callers.append(gateway.without_session())
        assert wait_until(lambda asked=asked: supplier.asked == asked + 1)
        if leave:
            callers[-1].leave()
    time.sleep(QUIET)
    return callers


def refused(caller: Caller) -> bool:
    result = message_of(caller.read()[2])["result"]
    if result["isError"]:
        assert "Too many tool calls of this key" in result["content"][0]["text"]
    return result["isError"]


def test_a_key_that_left_many_calls_running_has_to_wait(gateway, supplier, monkeypatch):
    monkeypatch.setattr(started, "MAX_RUNNING_PER_CALLER", 2)
    hold_calls(gateway, supplier, 2, leave=True)
    assert refused(gateway.without_session())
    assert supplier.asked == 2
    # Not another key, and not a server without a price.
    others = [gateway.without_session(key=gateway.other_key), gateway.without_session("free")]
    assert wait_until(lambda: supplier.asked == 4)
    supplier.answer()
    assert [refused(caller) for caller in others] == [False, False]
    assert wait_until(lambda: not started._tasks)
    assert not refused(gateway.without_session())
    assert wait_until(lambda: len([cost for _, cost in gateway.booked if cost]) == 4)
    assert started.counts() == {"finished": 2, "refused": 1}


def test_a_key_that_waits_for_its_answers_is_not_limited(gateway, supplier, monkeypatch):
    monkeypatch.setattr(started, "MAX_RUNNING_PER_CALLER", 2)
    callers = hold_calls(gateway, supplier, 4, leave=False)
    supplier.answer()
    assert [refused(caller) for caller in callers] == [False] * 4
    assert started.counts() == {}


def test_one_call_that_was_left_does_not_limit_a_busy_key(gateway, supplier, monkeypatch):
    monkeypatch.setattr(started, "MAX_RUNNING_PER_CALLER", 2)
    callers = hold_calls(gateway, supplier, 3, leave=False)
    callers.pop().leave()
    assert wait_until(lambda: sum(call.left for call in started._running) == 1)
    callers.append(gateway.without_session())
    assert wait_until(lambda: supplier.asked == 4)
    supplier.answer()
    assert [refused(caller) for caller in callers] == [False] * 3


@pytest.mark.parametrize("leave", [True, False])
def test_a_full_process_refuses_the_key_that_fills_it_and_no_other(gateway, supplier, monkeypatch, leave):
    monkeypatch.setattr(started, "MAX_RUNNING", 3)
    monkeypatch.setattr(started, "MAX_RUNNING_PER_CALLER", 2)
    callers = hold_calls(gateway, supplier, 2 if leave else 3, leave=leave)
    assert refused(gateway.without_session())
    asked = supplier.asked
    other = [gateway.without_session(key=gateway.other_key) for _ in range(2)]
    assert wait_until(lambda: supplier.asked == asked + 2)
    supplier.answer()
    assert [refused(caller) for caller in other] == [False, False]
    for caller in [] if leave else callers:
        assert not refused(caller)


def shut_down(gateway: Gateway) -> None:
    gateway.on_loop(lambda: gateway.proxy_server.bill_detached_stream_drains_on_shutdown(1.0))


@pytest.mark.parametrize("way", ["no session, drops", "session, drops", "session, cancels"])
def test_shutdown_waits_for_the_calls_that_were_sent(gateway, supplier, way):
    leave_while_it_runs(gateway, supplier, way)
    threading.Timer(0.5, supplier.answer).start()
    shut_down(gateway)
    assert not started._tasks
    assert wait_until(lambda: gateway.booked == [(gateway.key, COST)])


def test_shutdown_does_not_wait_longer_than_its_limit(gateway, supplier, monkeypatch):
    monkeypatch.setattr(started, "SHUTDOWN_SECONDS", 0.5)
    leave_while_it_runs(gateway, supplier, "no session, drops")
    begun = time.monotonic()
    shut_down(gateway)
    assert time.monotonic() - begun < 2.5
    assert not started._tasks and started.counts() == {"stopped": 1}
    assert gateway.booked == []


@pytest.mark.parametrize("another_call_runs", [False, True])
def test_no_call_is_sent_after_the_wait_at_shutdown(gateway, supplier, monkeypatch, another_call_runs):
    """A session drops while the gateway still connects to the tool server. LiteLLM does not cancel that call."""
    monkeypatch.setattr(started, "SHUTDOWN_SECONDS", 0.5)
    if another_call_runs:
        leave_while_it_runs(gateway, supplier, "no session, drops")
    sent = supplier.asked
    session = gateway.open_session()
    supplier.hold_initialize = threading.Event()
    before = supplier.initialized
    caller = gateway.in_session(session)
    assert wait_until(lambda: supplier.initialized > before)
    caller.leave()
    time.sleep(QUIET)
    shut_down(gateway)
    assert len(started._tasks) == 1
    supplier.hold_initialize.set()
    assert wait_until(lambda: not started._tasks)
    time.sleep(QUIET)
    assert (supplier.asked, gateway.booked) == (sent, [])


def test_a_call_that_is_sent_during_the_wait_is_waited_for(gateway, supplier):
    leave_while_it_runs(gateway, supplier, "no session, drops")
    session = gateway.open_session()
    supplier.hold_initialize = threading.Event()
    before = supplier.initialized
    caller = gateway.in_session(session)
    assert wait_until(lambda: supplier.initialized > before)
    caller.leave()
    threading.Timer(0.3, supplier.hold_initialize.set).start()
    threading.Timer(1.0, supplier.answer).start()
    shut_down(gateway)
    assert supplier.asked == 2 and not started._tasks
    assert wait_until(lambda: gateway.booked == [(gateway.key, COST)] * 2)


def test_the_real_shutdown_logs_the_call_before_the_last_flush(tmp_path):
    """Granian and the app's own lifespan, as in the image: SIGTERM while a call runs whose session has dropped."""
    supplier = Supplier()
    booked = tmp_path / "booked"
    booked.touch()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    (tmp_path / "unit_app.py").write_text("from mcp_started_calls_support import app")
    script = f"""
        import kubetee_mcp_started_calls as started
        started.install_on_import()
        from granian import Granian
        from granian.constants import Interfaces
        Granian("unit_app:app", address="127.0.0.1", port={port}, interface=Interfaces.ASGI).serve()
        """
    env = {name: value for name, value in os.environ.items() if name != "DATABASE_URL"}
    env |= {"UNIT_SUPPLIER": supplier.url, "UNIT_BOOKED": str(booked)}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(OVERLAY), str(Path(__file__).parent), env.get("PYTHONPATH", "")]
    )

    def listens() -> bool:
        with socket.socket() as probe:
            return probe.connect_ex(("127.0.0.1", port)) == 0

    with open(tmp_path / "log", "w") as log:
        command = [sys.executable, "-c", textwrap.dedent(script)]
        process = subprocess.Popen(command, env=env, stdout=log, stderr=log, cwd=tmp_path)
    try:
        assert wait_until(listens, 60), (tmp_path / "log").read_text()[-3000:]
        client = Client(port)
        caller = client.in_session(client.open_session())
        assert wait_until(lambda: supplier.asked == 1, 20), (tmp_path / "log").read_text()[-3000:]
        caller.leave()
        time.sleep(QUIET)
        process.send_signal(signal.SIGTERM)
        time.sleep(3)
        assert process.poll() is None and booked.read_text() == ""
        supplier.answer()
        process.wait(30)
    finally:
        process.kill()
    entry, flush = [json.loads(line) for line in booked.read_text().splitlines()]
    assert entry == [Client.key, COST]
    assert flush[0] == "flush" and flush[1] > 28, "the wait came out of LiteLLM's own time"


def test_the_wait_comes_before_litellms_own_step():
    order: list[str] = []

    async def drain(timeout: float) -> None:
        order.append("drain")

    class Clock:
        _shutdown_started_at = None

    module = type("proxy", (), {"GracefulShutdownManager": Clock})()
    module.bill_detached_stream_drains_on_shutdown = drain
    started._install_shutdown(module)

    async def main() -> None:
        async def work() -> None:
            started._current.get().before_sending()
            await asyncio.sleep(0.2)
            order.append("call")

        caller = asyncio.create_task(started._wait_for(work))
        await asyncio.sleep(0.05)
        caller.cancel()
        await module.bill_detached_stream_drains_on_shutdown(1.0)

    asyncio.run(main())
    assert order == ["call", "drain"]


def test_the_metric_counts_how_the_calls_ended(gateway, supplier):
    from prometheus_client import generate_latest

    leave_while_it_runs(gateway, supplier, "no session, drops")
    supplier.answer()
    assert wait_until(lambda: started.counts() == {"finished": 1})
    assert 'kubetee_mcp_left_calls_total{outcome="finished"}' in generate_latest().decode()


# --- installation ----------------------------------------------------------------------------------------------------


def _process(script: str) -> subprocess.CompletedProcess[str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("KUBETEE_")}
    env["PYTHONPATH"] = os.pathsep.join([str(OVERLAY), env.get("PYTHONPATH", "")])
    command = [sys.executable, "-c", textwrap.dedent(script)]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=240, check=False)


def test_the_image_installs_it_and_the_entrypoint_checks_it():
    result = _process(
        """
        import sitecustomize, kubetee_mcp_started_calls as started
        started.assert_installed()
        from litellm.mcp_client.client import PersistentMCPSession
        PersistentMCPSession.close = PersistentMCPSession.close.__wrapped__
        try:
            started.assert_installed()
        except RuntimeError as error:
            print("REFUSED", error)
        """
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "REFUSED" in result.stdout and "the end of a shared MCP connection" in result.stdout
    assert "kubetee_mcp_started_calls.assert_installed()" in (OVERLAY / "kubetee-entrypoint.sh").read_text()


def test_a_changed_upstream_function_stops_the_import():
    async def call_tool(self, params):
        return None

    client = type("MCPClient", (), {"call_tool": call_tool, "_request_with_interaction": call_tool})
    shared = type("PersistentMCPSession", (), {"close": lambda self: None})
    with pytest.raises(RuntimeError, match="no longer takes persistent_session"):
        started._install_client(type("module", (), {"MCPClient": client, "PersistentMCPSession": shared}))
