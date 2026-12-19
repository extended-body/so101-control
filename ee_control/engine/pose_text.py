"""Poses of the gripper as text for the terminal."""

from __future__ import annotations

import numpy as np


def formatVector(vector: np.ndarray) -> str:
    return f"({vector[0]:+.3f}, {vector[1]:+.3f}, {vector[2]:+.3f})"


def formatPosition(position: np.ndarray) -> str:
    return f"x={position[0]:+.3f} y={position[1]:+.3f} z={position[2]:+.3f}"


def printPose(label: str, pose: np.ndarray) -> None:
    rotation = pose[:3, :3]
    print(f"{label}: position in URDF base frame {formatPosition(pose[:3, 3])}")
    print(
        "  gripper axes in base frame: "
        f"+X={formatVector(rotation[:, 0])} "
        f"+Y={formatVector(rotation[:, 1])} "
        f"+Z={formatVector(rotation[:, 2])}"
    )
