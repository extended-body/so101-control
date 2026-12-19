"""One move of the joints, split into smaller commands so that it starts and ends less abruptly."""

from __future__ import annotations

import time

from lerobot.robots.so_follower import SO101Follower


def sendRampedAction(
    robot: SO101Follower,
    start_action: dict[str, float],
    target_action: dict[str, float],
    steps: int,
    duration_s: float,
) -> dict[str, float]:
    """Return the last action as the robot sent it, possibly clipped."""
    steps = max(1, steps)
    delay_s = max(0.0, duration_s) / steps
    sent_action: dict[str, float] = {}

    for step in range(1, steps + 1):
        sent_action = robot.send_action(blendActions(start_action, target_action, step / steps))
        if delay_s > 0 and step < steps:
            time.sleep(delay_s)
    return sent_action


def blendActions(start_action: dict[str, float], target_action: dict[str, float], ratio: float) -> dict[str, float]:
    return {
        name: start_action[name] + (target_action[name] - start_action[name]) * ratio
        for name in target_action
    }
