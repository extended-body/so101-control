"""Joint limits: those of the URDF, which the IK solver enforces as hard bounds, and those of the calibration.

The real arm can rest slightly past the URDF limits (the folded SO101 elbow sits near 98 deg, its URDF limit
is 96.8 deg). Seeded from such a pose, every IK solve snaps the joint back inside the limits and
swings the other joints to compensate: a jump the jogger refuses as unsmooth, tick after tick.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

DEGREES_PER_TURN = 360


def clampToJointLimits(
    joints: dict[str, float], kinematics: RobotKinematics, joint_names: Iterable[str]
) -> dict[str, float]:
    clamped = {f"{name}.pos": float(np.clip(joints[f"{name}.pos"], *jointLimitsDeg(kinematics, name))) for name in joint_names}
    return {**joints, **clamped}


def jointLimitsDeg(kinematics: RobotKinematics, joint_name: str) -> tuple[float, float]:
    lower, upper = np.rad2deg(kinematics.robot.get_joint_limits(joint_name))
    return float(lower), float(upper)


def describeClampedJoints(measured: dict[str, float], clamped: dict[str, float]) -> list[str]:
    return [
        f"{key} {measured[key]:+.1f} -> {clamped[key]:+.1f} deg"
        for key in clamped
        if clamped[key] != measured[key]
    ]


def computeCalibratedLimitsDeg(robot: SO101Follower, motor_name: str) -> tuple[float, float]:
    """The range the joint was moved through during calibration, around its middle."""
    calibration = robot.calibration[motor_name]
    max_encoder_value = robot.bus.model_resolution_table[robot.bus.motors[motor_name].model] - 1
    middle = (calibration.range_min + calibration.range_max) / 2
    return (
        (calibration.range_min - middle) * DEGREES_PER_TURN / max_encoder_value,
        (calibration.range_max - middle) * DEGREES_PER_TURN / max_encoder_value,
    )
