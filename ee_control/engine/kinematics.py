"""From joint positions to the pose of the gripper, and back."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lerobot.model.kinematics import RobotKinematics

from ee_control.engine.joint_positions import GRIPPER_JOINT, stackPositions

GRIPPER_FRAME = "gripper_frame_link"


def initializeKinematics(urdf_path: Path, motor_names: list[str]) -> RobotKinematics:
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")
    return RobotKinematics(urdf_path=str(urdf_path), target_frame_name=GRIPPER_FRAME, joint_names=motor_names)


def computePose(kinematics: RobotKinematics, positions: dict[str, float]) -> np.ndarray:
    """The gripper's pose in the URDF base frame, as a 4x4 matrix."""
    return kinematics.forward_kinematics(stackPositions(positions, kinematics.joint_names)).copy()


def solveArmPositions(
    kinematics: RobotKinematics, positions: dict[str, float], target_position: np.ndarray, orientation_weight: float
) -> dict[str, float]:
    """Positions of all joints but the gripper that take it to the target, turning it as little as possible."""
    # computePose() also refreshes the placo state that inverse_kinematics() solves from.
    target_pose = computePose(kinematics, positions)
    target_pose[:3, 3] = target_position
    solution = kinematics.inverse_kinematics(
        stackPositions(positions, kinematics.joint_names),
        target_pose,
        position_weight=1.0,
        orientation_weight=orientation_weight,
    )
    return {
        f"{name}.pos": float(angle) for name, angle in zip(kinematics.joint_names, solution) if name != GRIPPER_JOINT
    }
