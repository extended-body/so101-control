"""The one posture the arm takes for each place of the gripper, computed from the arm's geometry.

A solver that starts from the current joints lets the arm wind up in awkward postures after enough
motion. Here the same place always gives the same joints: the arm turns to face it, and of all the ways
to bend there it takes the one with the gripper closest to pointing straight down, as far as the joints
stay off their limits. The wrist roll is not one of those joints: the gripper keeps the turn it has. Its tip
sits 8 mm off the roll axis, so a gripper turned away from 0 lands up to 16 mm off the place asked for.

Seen from the side the arm is three links: upper arm, forearm and hand. Every joint angle turns the
links after it downward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lerobot.model.kinematics import RobotKinematics

LINK_FRAMES = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_frame_link")
TILTS_DEG = np.arange(0.0, 100.0, 1.0)
"""Candidate tilts of the gripper, from straight down to slightly above level."""
FINE_OFFSETS_DEG = np.arange(-1.0, 1.0, 0.02)
"""Second look around the best candidate: coarser steps would show as jerks of the arm."""
TILT_SCALE_DEG = 40.0
COMFORT_LIMITS_DEG = {"shoulder_lift": 90.0, "elbow_flex": 86.0, "wrist_flex": 90.0}
DISCOMFORT_SCALE_DEG = 4.0
STRETCH_COMFORT = 0.96
STRETCH_SCALE = 0.015
"""Reaching farther than this share of the full length of upper arm and forearm nears a dead center."""


@dataclass(frozen=True)
class ArmGeometry:
    """The arm at zero angles seen from the side: forward and up, in meters."""

    turning_axis_x: float
    shoulder: np.ndarray
    upper_arm: np.ndarray
    forearm: np.ndarray
    hand: np.ndarray


def measureGeometry(kinematics: RobotKinematics) -> ArmGeometry:
    kinematics.forward_kinematics(np.zeros(len(kinematics.joint_names)))
    origins = [kinematics.robot.get_T_world_frame(frame)[[0, 2], 3] for frame in LINK_FRAMES]
    axis, shoulder, elbow, wrist, tip = origins
    return ArmGeometry(
        turning_axis_x=float(axis[0]),
        shoulder=np.array([shoulder[0] - axis[0], shoulder[1]]),
        upper_arm=elbow - shoulder,
        forearm=wrist - elbow,
        hand=tip - wrist,
    )


def solvePosture(position: np.ndarray, geometry: ArmGeometry) -> dict[str, float]:
    forward, sideways = position[0] - geometry.turning_axis_x, position[1]
    target = np.array([np.hypot(forward, sideways), position[2]])
    tilt = bestTilt(target, geometry)
    lift, elbow, wrist, _ = bendJoints(target, np.array([tilt]), geometry)
    return {
        "shoulder_pan": -float(np.degrees(np.arctan2(sideways, forward))),
        "shoulder_lift": float(lift[0]),
        "elbow_flex": float(elbow[0]),
        "wrist_flex": float(wrist[0]),
    }


def bestTilt(target: np.ndarray, geometry: ArmGeometry) -> float:
    coarse_tilt = cheapestTilt(target, TILTS_DEG, geometry)
    fine_tilts = np.clip(coarse_tilt + FINE_OFFSETS_DEG, TILTS_DEG[0], TILTS_DEG[-1])
    return cheapestTilt(target, fine_tilts, geometry)


def cheapestTilt(target: np.ndarray, tilts_deg: np.ndarray, geometry: ArmGeometry) -> float:
    return float(tilts_deg[np.argmin(postureCosts(target, tilts_deg, geometry))])


def postureCosts(target: np.ndarray, tilts_deg: np.ndarray, geometry: ArmGeometry) -> np.ndarray:
    lift, elbow, wrist, stretch = bendJoints(target, tilts_deg, geometry)
    angles = {"shoulder_lift": lift, "elbow_flex": elbow, "wrist_flex": wrist}
    tilt_cost = np.square(tilts_deg / TILT_SCALE_DEG)
    joint_costs = [
        np.square(np.maximum(0.0, np.abs(angles[name]) - limit) / DISCOMFORT_SCALE_DEG)
        for name, limit in COMFORT_LIMITS_DEG.items()
    ]
    stretch_cost = np.square(np.maximum(0.0, stretch - STRETCH_COMFORT) / STRETCH_SCALE)
    return tilt_cost + sum(joint_costs) + stretch_cost


def bendJoints(
    target: np.ndarray, tilts_deg: np.ndarray, geometry: ArmGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lift, elbow and wrist angles, elbow up, for each tilt, and how stretched the arm is (1 = straight)."""
    upper_length, forearm_length = np.linalg.norm(geometry.upper_arm), np.linalg.norm(geometry.forearm)
    total_turn = 90.0 - tilts_deg
    to_wrist = target[:, None] - turnDown(geometry.hand, total_turn) - geometry.shoulder[:, None]
    distance = np.hypot(*to_wrist)
    stretch = distance / (upper_length + forearm_length)
    distance = np.minimum(distance, upper_length + forearm_length)
    elevation = np.degrees(np.arctan2(to_wrist[1], to_wrist[0]))
    upper_elevation = elevation + cornerAngle(upper_length, distance, forearm_length)
    forearm_elevation = elevation - cornerAngle(forearm_length, distance, upper_length)
    lift = elevationOf(geometry.upper_arm) - upper_elevation
    elbow = elevationOf(geometry.forearm) - forearm_elevation - lift
    return lift, elbow, total_turn - lift - elbow, stretch


def turnDown(link: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    angles = np.radians(angles_deg)
    return np.array([
        link[0] * np.cos(angles) + link[1] * np.sin(angles),
        link[1] * np.cos(angles) - link[0] * np.sin(angles),
    ])


def elevationOf(link: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(link[1], link[0])))


def cornerAngle(side: float, other_side: np.ndarray, opposite: float) -> np.ndarray:
    """The triangle's angle between two sides, from the law of cosines."""
    cosine = (side**2 + other_side**2 - opposite**2) / (2.0 * side * other_side)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
