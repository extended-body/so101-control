"""Passing data between threads that run at different rates."""

from __future__ import annotations

import queue
import threading
from typing import Generic, Iterator, TypeVar

Value = TypeVar("Value")


class LatestValue(Generic[Value]):
    """Keeps only the newest value one thread publishes, for any thread to read at its own pace."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.value: Value | None = None

    def publish(self, value: Value) -> None:
        with self.lock:
            self.value = value

    def read(self) -> Value | None:
        with self.lock:
            return self.value


def drainQueue(pending: queue.SimpleQueue[Value]) -> Iterator[Value]:
    """Yield what is already queued without waiting for more."""
    while not pending.empty():
        yield pending.get_nowait()


def discardQueue(pending: queue.SimpleQueue[Value]) -> None:
    for _ in drainQueue(pending):
        pass
