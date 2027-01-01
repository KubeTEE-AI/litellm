# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""An event loop with a virtual clock, for tests of what happens over minutes and hours. Not a test file.

The clock jumps to the next timer when nothing else is left to do, so an hour of requests takes seconds.
"""
from __future__ import annotations

import asyncio
import functools
import heapq
from collections.abc import Awaitable, Callable
from typing import Any


class VirtualLoop(asyncio.SelectorEventLoop):
    now = 0.0
    turns = 0

    def time(self) -> float:
        return self.now

    def _run_once(self) -> None:
        self.turns += 1
        while self._scheduled and self._scheduled[0]._cancelled:  # else the loop would wait, in real time, for the next one
            heapq.heappop(self._scheduled)._scheduled = False
            self._timer_cancelled_count -= 1
        if not self._ready and self._scheduled:
            self.now = max(self.now, self._scheduled[0]._when)
        super()._run_once()


def virtual(test: Callable[..., Awaitable[None]]) -> Callable[..., None]:
    """Run the test on a loop of its own with the virtual clock."""
    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        with asyncio.Runner(loop_factory=VirtualLoop) as runner:
            runner.run(test(*args, **kwargs))
    return run
