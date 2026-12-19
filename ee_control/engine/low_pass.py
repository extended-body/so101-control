"""First-order low-pass filtering: easing a value toward a target that arrives in steps."""

from __future__ import annotations

import math

import numpy as np


def smoothingFactor(period_s: float, time_constant_s: float) -> float:
    """Share of the gap to the target that the filter closes in one period."""
    return 1.0 - math.exp(-period_s / time_constant_s)


def easeToward(value: np.ndarray, target: np.ndarray, smoothing: float) -> np.ndarray:
    return value + (target - value) * smoothing
