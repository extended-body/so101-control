"""Fixed-rate loop pacing."""

from __future__ import annotations

import time
from typing import Iterator


def fixedRateTicks(period_s: float) -> Iterator[None]:
    """Yield once per period; after an overrun, restart the schedule instead of bursting to catch up."""
    deadline = time.perf_counter()
    while True:
        yield
        deadline = max(deadline + period_s, time.perf_counter())
        time.sleep(max(0.0, deadline - time.perf_counter()))
