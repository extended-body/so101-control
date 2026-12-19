"""Shortening a step of all joints alike, so that they slow down together and stay on their common path."""

from __future__ import annotations

import numpy as np


def shareWithinSpeed(steps: np.ndarray, max_step: float) -> float:
    """Share of the steps that keeps the largest one within `max_step`."""
    largest_step = float(np.max(np.abs(steps)))
    return max_step / max(largest_step, max_step)


def shareWithinLead(steps: np.ndarray, leads: np.ndarray, max_lead: float) -> float:
    """Share of the steps that keeps every command within `max_lead` of its joint, `leads` being how far ahead
    the commands are already. Steps back toward the joints always fit."""
    is_moving = steps != 0.0
    room = np.maximum(0.0, max_lead - leads[is_moving] * np.sign(steps[is_moving]))
    return float(np.min(room / np.abs(steps[is_moving]), initial=1.0))
