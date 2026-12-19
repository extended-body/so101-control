"""Cartesian steps: the frame they are given in, and how far from the start they may lead."""

from __future__ import annotations

import numpy as np

CONTROL_FRAME_DESCRIPTIONS = {
    "base": "URDF base/world axes",
    "tool": "current gripper-frame axes",
    "start-tool": "gripper-frame axes from startup or last h reset",
}


def rotateToBaseFrame(
    delta: np.ndarray, control_frame: str, current_pose: np.ndarray, start_pose: np.ndarray
) -> np.ndarray:
    if control_frame == "base":
        return delta
    if control_frame == "tool":
        return current_pose[:3, :3] @ delta
    if control_frame == "start-tool":
        return start_pose[:3, :3] @ delta
    raise ValueError(f"Unsupported control frame: {control_frame}")


def clampToWorkspace(target_position: np.ndarray, start_pose: np.ndarray, max_distance: float) -> np.ndarray:
    """Pull the target back to within `max_distance` of where the gripper started; 0 for no limit."""
    start_position = start_pose[:3, 3]
    offset = target_position - start_position
    distance = float(np.linalg.norm(offset))

    if max_distance <= 0 or distance <= max_distance:
        return target_position
    return start_position + offset * (max_distance / distance)
