# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A tool call that has reached a priced MCP server runs to its end, also when its caller stops waiting.

LiteLLM runs an MCP tool call inside the caller's request. When that request ends early (the connection
drops, the client sends ``notifications/cancelled``, the session is deleted), the call ends with it, whether
or not the server is already working on it. With this module:

1. The call, from LiteLLM's first check to its log entry, runs in a task of its own that the request waits
   for. When the caller leaves, the task goes on if the call has been sent to a server that charges for it
   (``litellm.cost.tools.mcp.mcp_server_charges_for_tool_calls``), and is cancelled as before if not. There
   is no second log entry and no second way to write one: the task is the only place where the call is logged.
2. "Sent" is the moment before ``tools/call`` is handed to the MCP session. Connecting, ``initialize`` and
   ``tools/list`` come before it. A call whose caller has left is never sent after that. A call that was sent
   and that the server answers with "continue with this state" goes on to its result.
3. The call keeps its own time limit: the server's ``timeout``, or LiteLLM's default for MCP calls. Until it ends,
   the memory that a large model request has reserved for its body stays reserved (``kubetee_request_size``).
4. Limits, checked before a call is sent, so that a call that was sent always has a place to finish. A key
   that has left ``MAX_RUNNING_PER_CALLER`` priced calls running in this process gets a 429 for the next one.
   In a process that runs ``MAX_RUNNING`` in total, so does a key with ``MAX_RUNNING_PER_CALLER`` running,
   left or not. A key with fewer calls is never refused because of other keys.
5. In an MCP session, a connection to the server that still works on an earlier call is not used for the next
   one: LiteLLM opens a new connection instead of waiting. A connection closes when its call has ended, also
   when the session is deleted before that.
6. At shutdown the process waits up to ``SHUTDOWN_SECONDS`` for the calls that were sent, before LiteLLM
   writes its last log entries, and then cancels the rest. That wait is not taken from the time LiteLLM has
   for its own shutdown steps. After the wait no call is sent any more: its log entry could come too late.

This covers ``/mcp`` (every protocol version, with and without a session, and SSE) and the MCP tools that
LiteLLM runs inside a model request. ``/mcp-rest/tools/call`` needs nothing: LiteLLM finishes that request
after the caller has left. A server without a price, and a server described by an OpenAPI file, keep
LiteLLM's behaviour.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import inspect
import logging
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any, Final

import kubetee_request_size

MAX_RUNNING: Final = 1000
MAX_RUNNING_PER_CALLER: Final = 100
SHUTDOWN_SECONDS: Final = 30.0
_STOP_SECONDS: Final = 2.0

OPERATIONS_MODULE: Final = "litellm.proxy.mcp_server.operations"
MODEL_TOOLS_MODULE: Final = "litellm.responses.mcp.litellm_proxy_mcp_handler"
MANAGER_MODULE: Final = "litellm.proxy.mcp_server.mcp_server_manager"
CLIENT_MODULE: Final = "litellm.mcp_client.client"
PROXY_MODULE: Final = "litellm.proxy.proxy_server"

_MARKER: Final = "_kubetee_mcp_started_calls"
_CALL: Final = "_kubetee_started_call"
_CALLS: Final = "_kubetee_started_calls"
_METRIC: Final = "kubetee_mcp_left_calls"
_LOGGER: Final = logging.getLogger("litellm.kubetee_mcp_started_calls")

_AnyAsync = Callable[..., Coroutine[Any, Any, Any]]


class _Call:
    """What one request does with MCP servers: one tool call, or the tool calls of a model request in turn."""

    __slots__ = ("caller", "left", "priced", "sent", "stopped")

    def __init__(self) -> None:
        self.caller = ""
        self.priced = False  # a priced server is being called now
        self.sent = False  # from the moment a priced call is sent until it is logged
        self.left = False
        self.stopped = False

    def before_next_tool(self) -> None:
        if self.left:
            raise asyncio.CancelledError("the caller left before the tool call was made")
        self.sent = False  # LiteLLM has logged the call before this one

    def before_sending(self) -> None:
        if not self.sent and (self.left or _sending_ended.is_set()):
            raise asyncio.CancelledError("the caller left, or the process stops, before the tool call was sent")
        self.sent = True


# The call of this task. The task of a shared connection keeps the context of the call that opened it, so
# code that can run there reads the call from the client object instead (``_CALL``).
_current: Final[ContextVar[_Call | None]] = ContextVar("kubetee_mcp_started_call", default=None)
_tasks: Final[dict[asyncio.Task[Any], _Call]] = {}  # asyncio itself holds tasks weakly
_running: Final[set[_Call]] = set()  # priced calls, until the server's answer
_counts: Final[Counter[str]] = Counter()
_sending_ended: Final = threading.Event()  # set once, when the wait at shutdown is over


def counts() -> Mapping[str, int]:
    """Calls that ended after their caller had left, calls stopped at shutdown, and calls over a limit."""
    return MappingProxyType(dict(_counts))


def _count(outcome: str) -> None:
    _counts[outcome] += 1
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PrometheusCounter

        found: Final = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{_METRIC}_total")
        counter: Final = found or PrometheusCounter(
            _METRIC, "MCP tool calls that went on after their caller left, by outcome, and refused calls.", ["outcome"]
        )
        counter.labels(outcome=outcome).inc()
    except Exception as error:  # noqa: BLE001 -- a metrics failure never reaches a call
        _LOGGER.debug("%s was not counted: %s", _METRIC, type(error).__name__)


# --- the task of a call ------------------------------------------------------------------------------


def _ended(task: asyncio.Task[Any]) -> None:
    call: Final = _tasks.pop(task)
    error: Final = None if task.cancelled() else task.exception()
    if call.stopped:
        _count("stopped")
    elif call.left and call.sent:
        _count("finished")
        if error is not None:
            _LOGGER.warning("an MCP tool call ended with %s after its caller had left", type(error).__name__)


def _leave(call: _Call, task: asyncio.Task[Any]) -> None:
    """The caller is gone. Nothing here waits: the request's own cancellation is being delivered."""
    call.left = True
    if not call.sent:
        task.cancel()


async def _wait_for(run: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    call: Final = _Call()
    token: Final = _current.set(call)
    try:
        # Started at once and not in the next turn of the event loop: LiteLLM's steps keep their order, among them
        # the one that lets the response headers go out before it looks at whether the client is still there.
        task: Final = asyncio.Task(run(), loop=asyncio.get_running_loop(), eager_start=True)
    finally:
        _current.reset(token)
    _tasks[task] = call
    task.add_done_callback(_ended)
    kubetee_request_size.hold_until(task)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.done():
            _leave(call, task)
        raise


def _in_its_own_task(original: _AnyAsync) -> _AnyAsync:
    @functools.wraps(original)
    async def in_its_own_task(*args: Any, **kwargs: Any) -> Any:
        return await _wait_for(lambda: original(*args, **kwargs))

    setattr(in_its_own_task, _MARKER, True)
    return in_its_own_task


def _sent() -> tuple[asyncio.Task[Any], ...]:
    """Also the calls whose caller LiteLLM has not seen leave, as in a session whose connection dropped."""
    return tuple(task for task, call in _tasks.items() if call.sent)


async def finish_sent_calls(seconds: float) -> None:
    """Wait for the calls that were sent and are still running, then cancel the rest and let no other be sent."""
    end: Final = time.monotonic() + seconds
    while (running := _sent()) and (remaining := end - time.monotonic()) > 0:
        await asyncio.wait(running, timeout=remaining)
    _sending_ended.set()
    unfinished: Final = _sent()
    if not unfinished:
        return
    for task in unfinished:
        _tasks[task].stopped = True
        task.cancel()
    await asyncio.wait(unfinished, timeout=_STOP_SECONDS)
    _LOGGER.warning("shutdown: stopped %d MCP tool calls that were still running", len(unfinished))


# --- what the call does ------------------------------------------------------------------------------


def _charges(mcp_server: Any) -> bool:
    from litellm.cost.tools import mcp as cost

    return cost.mcp_server_charges_for_tool_calls((mcp_server.mcp_info or {}).get("mcp_server_cost_info"))


def _caller_of(user_api_key_auth: Any) -> str:
    for name in ("token", "user_id", "team_id"):
        value = getattr(user_api_key_auth, name, None)
        if value:
            return f"{name}:{value}"
    return ""


def _check_limits(caller: str) -> None:
    from fastapi import HTTPException

    own: Final = tuple(call for call in _running if call.caller == caller)
    counted: Final = own if len(_running) >= MAX_RUNNING else tuple(call for call in own if call.left)
    if len(counted) < MAX_RUNNING_PER_CALLER:
        return
    _count("refused")
    reason: Final = "Too many tool calls of this key are still running. Try again when some of them have finished."
    raise HTTPException(status_code=429, detail={"error": reason})


def _until_left(call: _Call, progress: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    @functools.wraps(progress)
    async def report(*args: Any, **kwargs: Any) -> None:
        if not call.left:
            await progress(*args, **kwargs)

    return report


# --- installation ------------------------------------------------------------------------------------


def _parameters(function: Callable[..., Any], *needed: str) -> inspect.Signature:
    signature: Final = inspect.signature(function)
    missing: Final = [name for name in needed if name not in signature.parameters]
    if missing:
        raise RuntimeError(f"{function.__qualname__} no longer takes {', '.join(missing)}")
    return signature


def _install_operations(operations: Any) -> None:
    if not getattr(operations._execute_mcp_server_tool_call, _MARKER, False):
        operations._execute_mcp_server_tool_call = _in_its_own_task(operations._execute_mcp_server_tool_call)


def _install_model_tools(module: Any) -> None:
    handler: Final = module.LiteLLM_Proxy_MCP_Handler
    if not getattr(handler.execute_tool_calls, _MARKER, False):
        handler.execute_tool_calls = handler._execute_tool_calls = staticmethod(
            _in_its_own_task(handler.execute_tool_calls)
        )


def _install_manager(module: Any) -> None:
    manager: Final = module.MCPServerManager
    if getattr(manager.call_tool, _MARKER, False):
        return
    call_tool: Final = manager.call_tool
    call_server: Final = manager._call_regular_mcp_tool
    signature: Final = _parameters(call_server, "mcp_server", "user_api_key_auth")

    @functools.wraps(call_tool)
    async def call_tool_for_a_caller(*args: Any, **kwargs: Any) -> Any:
        call: Final = _current.get()
        if call is not None:
            call.before_next_tool()
        return await call_tool(*args, **kwargs)

    @functools.wraps(call_server)
    async def call_server_within_limits(*args: Any, **kwargs: Any) -> Any:
        call: Final = _current.get()
        if call is None:
            return await call_server(*args, **kwargs)
        given: Final = signature.bind(*args, **kwargs).arguments
        if not _charges(given["mcp_server"]):
            return await call_server(*args, **kwargs)
        call.caller = _caller_of(given.get("user_api_key_auth"))
        _check_limits(call.caller)
        call.priced = True
        _running.add(call)
        try:
            return await call_server(*args, **kwargs)
        finally:
            _running.discard(call)
            call.priced = False

    setattr(call_tool_for_a_caller, _MARKER, True)
    setattr(call_server_within_limits, _MARKER, True)
    manager.call_tool = call_tool_for_a_caller
    manager._call_regular_mcp_tool = call_server_within_limits


def _install_client(module: Any) -> None:
    client: Final = module.MCPClient
    shared: Final = module.PersistentMCPSession
    if getattr(client.call_tool, _MARKER, False):
        return
    call_tool: Final = client.call_tool
    send: Final = client._request_with_interaction
    signature: Final = _parameters(call_tool, "persistent_session", "host_progress_callback")
    send_signature: Final = _parameters(send, "request")
    close: Final = shared.close
    reusable: Final = shared.reusable.fget

    @functools.wraps(call_tool)
    async def call_tool_of_a_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        call: Final = _current.get()
        if call is None or not call.priced:
            return await call_tool(self, *args, **kwargs)
        # The client is made for this call; a shared connection is not, and runs in another task.
        setattr(self, _CALL, call)
        given: Final = signature.bind(self, *args, **kwargs)
        progress: Final = given.arguments.get("host_progress_callback")
        if progress is not None:
            given.arguments["host_progress_callback"] = _until_left(call, progress)
        session: Final = given.arguments.get("persistent_session")
        if session is None:
            return await call_tool(*given.args, **given.kwargs)
        calls: Final[set[_Call]] = vars(session).setdefault(_CALLS, set())
        calls.add(call)
        try:
            return await call_tool(*given.args, **given.kwargs)
        finally:
            calls.discard(call)

    @functools.wraps(send)
    async def send_and_mark(self: Any, *args: Any, **kwargs: Any) -> Any:
        call: Final[_Call | None] = getattr(self, _CALL, None)
        if call is None:
            return await send(self, *args, **kwargs)
        given: Final = send_signature.bind(self, *args, **kwargs)
        request: Final = given.arguments["request"]

        async def marked(*request_args: Any, **request_kwargs: Any) -> Any:
            call.before_sending()
            return await request(*request_args, **request_kwargs)

        given.arguments["request"] = marked
        return await send(*given.args, **given.kwargs)

    @functools.wraps(close)
    def close_after_sent_calls(self: Any) -> None:
        if any(call.sent for call in vars(self).get(_CALLS, ())):
            self.retire()
        else:
            close(self)

    @functools.wraps(reusable)
    def reusable_when_free(self: Any) -> bool:
        # LiteLLM lets one request of a session run at a time, so a call that is still here has lost its caller.
        return not vars(self).get(_CALLS) and reusable(self)

    for function in (call_tool_of_a_call, send_and_mark, close_after_sent_calls, reusable_when_free):
        setattr(function, _MARKER, True)
    client.call_tool = call_tool_of_a_call
    client._request_with_interaction = send_and_mark
    shared.close = close_after_sent_calls
    shared.reusable = property(reusable_when_free)


def _install_shutdown(proxy_server: Any) -> None:
    drain: Final = proxy_server.bill_detached_stream_drains_on_shutdown
    if getattr(drain, _MARKER, False):
        return
    clock: Final = proxy_server.GracefulShutdownManager
    if not hasattr(clock, "_shutdown_started_at"):
        raise RuntimeError("LiteLLM's shutdown clock has changed")

    @functools.wraps(drain)
    async def after_sent_calls(*args: Any, **kwargs: Any) -> Any:
        begun: Final = time.monotonic()
        await finish_sent_calls(SHUTDOWN_SECONDS)
        if clock._shutdown_started_at is not None:
            clock._shutdown_started_at += time.monotonic() - begun
        return await drain(*args, **kwargs)

    setattr(after_sent_calls, _MARKER, True)
    proxy_server.bill_detached_stream_drains_on_shutdown = after_sent_calls


INSTALLERS: Final[Mapping[str, Callable[[Any], None]]] = MappingProxyType(
    {
        OPERATIONS_MODULE: _install_operations,
        MODEL_TOOLS_MODULE: _install_model_tools,
        MANAGER_MODULE: _install_manager,
        CLIENT_MODULE: _install_client,
        PROXY_MODULE: _install_shutdown,
    }
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    for name, install in INSTALLERS.items():
        after_import(name, install)


def assert_installed() -> None:
    """Fail unless every change is in place on the modules this process uses."""
    manager: Final = importlib.import_module(MANAGER_MODULE).MCPServerManager
    client: Final = importlib.import_module(CLIENT_MODULE)
    changed: Final = {
        "the /mcp tool call": importlib.import_module(OPERATIONS_MODULE)._execute_mcp_server_tool_call,
        "the tool calls of a model request": importlib.import_module(
            MODEL_TOOLS_MODULE
        ).LiteLLM_Proxy_MCP_Handler.execute_tool_calls,
        "the MCP server manager": manager.call_tool,
        "the call to an MCP server": manager._call_regular_mcp_tool,
        "the MCP client": client.MCPClient.call_tool,
        "the MCP client's request": client.MCPClient._request_with_interaction,
        "the end of a shared MCP connection": client.PersistentMCPSession.close,
        "the choice of a shared MCP connection": client.PersistentMCPSession.reusable.fget,
        "the shutdown": importlib.import_module(PROXY_MODULE).bill_detached_stream_drains_on_shutdown,
    }
    missing: Final = [what for what, function in changed.items() if not getattr(function, _MARKER, False)]
    if missing:
        raise RuntimeError(f"a sent MCP tool call would end with its caller: {', '.join(missing)} is not changed")
