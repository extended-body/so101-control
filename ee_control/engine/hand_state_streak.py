"""Confirming a hand state over consecutive detections, so one misread frame cannot move the gripper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateStreak:
    """The state the latest detections agree on, and how many detections in a row reported it."""

    state: str | None = None
    length: int = 0


def extendedStreak(streak: StateStreak, state: str | None) -> StateStreak:
    if state == streak.state:
        return StateStreak(state, streak.length + 1)
    return StateStreak(state, 1)


def confirmedState(streak: StateStreak, confirmations: int) -> str | None:
    """None until `confirmations` detections in a row agree on a state."""
    if streak.length < confirmations:
        return None
    return streak.state
