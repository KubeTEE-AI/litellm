# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The checks of a provider's machines run beside the requests, from the start of the proxy app on.

One task follows each row that needs them. A provider's module says which rows those are, what one look at a row does
and when the next one is due (``Ahead``; ``kubetee_chutes_e2ee`` and ``kubetee_near_evidence`` have one each):

- the rows are read from the router every ``ROWS_EVERY`` seconds: a row that is added, changed or unblocked through the
  admin API is followed without a restart, and one that is removed or blocked is left. Without a row nothing is asked;
- each pause is up to ``SPREAD`` longer by chance, so neither the models nor the processes ask in step;
- the app can be held until the first checks have ended, for a limited time: a provider that is away never stops a
  start. The providers begin together, so the longest of these times is what a start can take, not their sum.

``OTHER_PROVIDER`` is for the request that finds no result all the same: whether the router has a row of another
provider after the one it was sent to.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import secrets
import sys
from collections.abc import AsyncIterator, Callable, Collection, Hashable, Iterator, Mapping
from typing import Any, Final, Generic, TypeVar

import httpx

ROWS_EVERY: Final = 5.0  # seconds between two reads of the router's rows
SPREAD: Final = 0.15
CHAT_MODES: Final = (None, "chat", "completion", "responses")  # model_info.mode of the rows whose requests are chats
MARK: Final = "_kubetee_checks_ahead"

# Set for each provider call at a host whose machines are checked.
OTHER_PROVIDER: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar("kubetee_other_provider", default=False)

_log: Final = logging.getLogger("kubetee.checks_ahead")


def spread(seconds: float) -> float:
    """``seconds``, or up to ``SPREAD`` more."""
    return seconds * (1 + SPREAD * secrets.randbelow(1000) / 1000)


# --- one lock per running loop --------------------------------------------------------------------------------

class LoopLock:
    """An asyncio lock per running loop (a lock belongs to the loop that first waits on it)."""

    def __init__(self) -> None:
        self._locks: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}

    def get(self) -> asyncio.Lock:
        loop: Final = asyncio.get_running_loop()
        held: Final = self._locks.get(id(loop))
        if held is None or held[0] is not loop:
            self._locks = {key: value for key, value in self._locks.items() if not value[0].is_closed()}
            self._locks[id(loop)] = (loop, asyncio.Lock())
        return self._locks[id(loop)][1]


# --- the router's rows ------------------------------------------------------------------------------------------------

def mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def host_of(api_base: object) -> str | None:
    try:
        return httpx.URL(api_base).host if isinstance(api_base, str) else None
    except (httpx.InvalidURL, ValueError):
        return None


def _router() -> Any:
    return getattr(sys.modules.get("litellm.proxy.proxy_server"), "llm_router", None)


def chat_rows(host: str) -> Iterator[tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    """The upstream model, ``litellm_params`` and ``model_info`` of every ``tee`` chat row at ``host`` that the router
    holds now and has not blocked."""
    router: Final = _router()
    for row in router.registry().all() if router is not None else ():
        params, info = mapping(row.get("litellm_params")), mapping(row.get("model_info"))
        model, tags = params.get("model"), info.get("tags")
        if (host_of(params.get("api_base")) == host and isinstance(tags, (list, tuple, set, frozenset)) and "tee" in tags
                and info.get("blocked") is not True and info.get("mode") in CHAT_MODES
                and isinstance(model, str) and "*" not in model):
            yield model.removeprefix("openai/"), params, info


def other_provider(kwargs: Mapping[str, Any]) -> bool:
    """Whether a refusal of this provider call goes on to another provider: a row of the call's model group at a higher
    ``order``, not blocked and at another host. Where the router cannot say so, it does not."""
    from litellm.utils import get_deployment_order

    host: Final = host_of(kwargs.get("api_base"))
    metadata: Final = mapping(kwargs.get("litellm_metadata")) or mapping(kwargs.get("metadata"))
    group, row_id = metadata.get("model_group"), mapping(kwargs.get("model_info")).get("id")
    try:
        rows: Final = {mapping(row.get("model_info")).get("id"): row
                       for row in _router().registry().deployments(group, source="all") or ()}
        order: Final = get_deployment_order(rows[row_id])
        return order is not None and any(
            (get_deployment_order(row) or order) > order and mapping(row.get("model_info")).get("blocked") is not True
            and host_of(mapping(row.get("litellm_params")).get("api_base")) != host for row in rows.values())
    except Exception:  # noqa: BLE001 -- no readable list of rows: the request waits as with no other provider
        return False


def has_row_elsewhere(group: str, host: str) -> bool:
    """Whether the router has a row of ``group`` that is not blocked and not at ``host``. Where it cannot say so, not."""
    try:
        return any(mapping(row.get("model_info")).get("blocked") is not True
                   and host_of(mapping(row.get("litellm_params")).get("api_base")) != host
                   for row in _router().registry().deployments(group, source="all") or ())
    except Exception:  # noqa: BLE001 -- no readable list of rows
        return False


# --- one task for each row --------------------------------------------------------------------------------------------

Row = TypeVar("Row", bound=Hashable)  # whatever names a row: one that changed is another


class Ahead(Generic[Row]):
    """Follows the rows of one provider. A subclass names itself and says what a look is."""

    name: str  # in log lines
    start_limit: float  # the longest a start is held, in seconds

    async def look(self, row: Row) -> float:
        """Look at one row once; the seconds until the next look."""
        raise NotImplementedError

    def label(self, row: Row) -> str:
        """The model of a row, for a log line. A row can hold a key: it is never logged itself."""
        raise NotImplementedError

    def settled(self, row: Row) -> bool:
        """Whether a start need not be held for this row any longer."""
        raise NotImplementedError

    def failed(self, row: Row, error: Exception) -> tuple[str, float]:  # noqa: ARG002 -- the row is for a subclass
        """The word for a look that raised, and the seconds until the next one."""
        return type(error).__name__, 30.0

    def left(self, row: Row) -> None:
        """The router does not have this row any more."""

    def __init__(self, rows: Callable[[], Collection[Row]]) -> None:
        self._rows: Final = rows
        self._watching: asyncio.Task[None] | None = None
        self._watched = False  # the rows have been read once
        self._tasks: Final[dict[Row, asyncio.Task[None]]] = {}

    async def start(self, *, hold: bool) -> None:
        """Begin. ``hold``: return once every row is settled, or after ``start_limit`` seconds."""
        self._watching = asyncio.get_running_loop().create_task(self._watch())
        if not hold:
            return
        try:
            async with asyncio.timeout(self.start_limit):
                while not self.ready:
                    await asyncio.sleep(0.25)
        except TimeoutError:
            _log.warning("%s: started with %d of %d models checked", self.name, sum(map(self.settled, self._tasks)), len(self._tasks))

    async def stop(self) -> None:
        tasks: Final = [task for task in (self._watching, *self._tasks.values()) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    @property
    def ready(self) -> bool:
        return self._watched and all(map(self.settled, self._tasks))

    async def _watch(self) -> None:
        failing = ""  # a failure that lasts is logged once
        while True:
            try:
                rows = set(self._rows())
            except Exception as error:  # noqa: BLE001 -- no readable list of rows: those known are followed
                if type(error).__name__ != failing:
                    failing = type(error).__name__
                    _log.warning("%s: checks ahead: rows not readable: %s", self.name, failing)
            else:
                failing = ""
                for row in set(self._tasks) - rows:
                    self._tasks.pop(row).cancel()
                    self.left(row)
                for row in rows - set(self._tasks):
                    self._tasks[row] = asyncio.get_running_loop().create_task(self._follow(row))
                self._watched = True
            await asyncio.sleep(ROWS_EVERY)

    async def _follow(self, row: Row) -> None:
        failing = ""
        while True:
            failed = ""
            try:
                pause = await self.look(row)
            except Exception as error:  # noqa: BLE001 -- the next look tries again
                failed, pause = self.failed(row, error)
            if failed and failed != failing:
                _log.warning("%s: checks ahead: model=%s outcome=%s", self.name, self.label(row), failed)
            failing = failed
            await asyncio.sleep(spread(pause))


# --- the proxy app ----------------------------------------------------------------------------------------------------

def install(proxy: Any, provider: str, make: Callable[[], Ahead[Any]], *, hold: bool) -> None:
    """The proxy app runs the checks of ``provider`` from its start to its end. ``hold``: it is ready after the first."""
    router: Final = proxy.app.router
    makers: Final[dict[str, tuple[Callable[[], Ahead[Any]], bool]]] = getattr(router, MARK, {})
    makers.setdefault(provider, (make, hold))
    if hasattr(router, MARK):
        return
    original: Final = router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan_context(app: Any) -> AsyncIterator[Any]:
        async with original(app) as state:  # from here on the router holds the rows
            running: Final = [(make(), hold) for make, hold in makers.values()]
            try:
                await asyncio.gather(*(ahead.start(hold=hold) for ahead, hold in running))
                yield state
            finally:
                await asyncio.gather(*(ahead.stop() for ahead, _ in running))

    router.lifespan_context = lifespan_context
    setattr(router, MARK, makers)


def installed(app: Any, provider: str) -> bool:
    return provider in getattr(app.router, MARK, {})
