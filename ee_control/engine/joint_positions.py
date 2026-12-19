"""Joint positions as LeRobot exchanges them: one "<joint>.pos" key per motor, in degrees, or from 0 (closed)
to 100 (open) for the gripper."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from lerobot.robots.so_follower import SO101Follower

GRIPPER_JOINT = "gripper"
GRIPPER_KEY = f"{GRIPPER_JOINT}.pos"
GRIPPER_CLOSED = 0.0
GRIPPER_OPEN = 100.0


def readJointPositions(robot: SO101Follower) -> dict[str, float]:
    observation = robot.get_observation()
    return {f"{name}.pos": float(observation[f"{name}.pos"]) for name in robot.bus.motors}


def stackPositions(positions: dict[str, float], joint_names: Iterable[str]) -> np.ndarray:
    return np.array([positions[f"{name}.pos"] for name in joint_names], dtype=float)
