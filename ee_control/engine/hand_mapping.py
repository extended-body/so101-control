"""The hand's place in the webcam image as a place for the gripper: move the hand, the gripper moves alike.

The image is a window onto a vertical or horizontal plane in front of the arm. Every point of it stands
for one fixed point of that plane, at the same scale in both directions, so the gripper draws the same
shapes as the hand. Places the arm cannot follow to smoothly are replaced by the nearest one it can.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTLINE_POINTS_PER_SIDE = 200
SCREEN_CENTER = np.array([0.5, 0.5])
SCREEN_RIGHT_UP = np.array([1.0, -1.0])
REACH_CENTER = np.array([0.039, 0.0, 0.116])
"""Where the shoulder turns, in the URDF base frame."""
REACH_M = 0.285
"""How far from there the gripper moves smoothly whatever its direction, found in simulation."""
INNER_REACH_M = 0.11
"""Closer to the vertical axis through the shoulder than this, the gripper would run into the arm."""


@dataclass(frozen=True)
class SteeringPlane:
    right: np.ndarray
    up: np.ndarray
    center: np.ndarray
    """The point the image center stands for, in the URDF base frame."""
    description: str


PLANES = {
    "yz": SteeringPlane(
        right=np.array([0.0, -1.0, 0.0]),
        up=np.array([0.0, 0.0, 1.0]),
        center=np.array([0.204, 0.0, 0.14]),
        description="screen right = -Y, screen up = +Z",
    ),
    "xy": SteeringPlane(
        right=np.array([0.0, -1.0, 0.0]),
        up=np.array([1.0, 0.0, 0.0]),
        center=np.array([0.22, 0.0, 0.078]),
        description="screen right = -Y, screen up = +X, like the arrow keys",
    ),
}


@dataclass(frozen=True)
class HandMapping:
    plane: SteeringPlane
    image_size_m: np.ndarray
    """Width and height of the part of the plane that the image shows."""
    min_height_m: float


def createMapping(plane: SteeringPlane, width_m: float, aspect_ratio: float, min_height_m: float) -> HandMapping:
    """`aspect_ratio` is the image's width over its height."""
    return HandMapping(plane, np.array([width_m, width_m / aspect_ratio]), min_height_m)


def gripperGoal(palm: np.ndarray, mapping: HandMapping) -> np.ndarray:
    """The point the palm asks for, or the nearest one within reach."""
    right, up = (palm - SCREEN_CENTER) * SCREEN_RIGHT_UP * mapping.image_size_m
    return limitToReach(mapping.plane.center + right * mapping.plane.right + up * mapping.plane.up, mapping)


def screenPoint(position: np.ndarray, mapping: HandMapping) -> np.ndarray:
    """Where a gripper position appears in the image: the inverse of gripperGoal within reach."""
    offset = position - mapping.plane.center
    right_up = np.array([offset @ mapping.plane.right, offset @ mapping.plane.up])
    return SCREEN_CENTER + right_up / mapping.image_size_m * SCREEN_RIGHT_UP


def limitToReach(position: np.ndarray, mapping: HandMapping) -> np.ndarray:
    raised = np.array([position[0], position[1], max(position[2], mapping.min_height_m)])
    return keepOffShoulder(limitDistance(raised, mapping.plane), mapping.plane)


def limitDistance(position: np.ndarray, plane: SteeringPlane) -> np.ndarray:
    """Pull the point inside the reach sphere without leaving the plane, which cuts the sphere in a disc."""
    normal = np.cross(plane.right, plane.up)
    to_plane = ((plane.center - REACH_CENTER) @ normal) * normal
    disc_center = REACH_CENTER + to_plane
    disc_radius = np.sqrt(REACH_M**2 - to_plane @ to_plane)
    offset = position - disc_center
    distance = float(np.linalg.norm(offset))
    return disc_center + offset * min(1.0, disc_radius / max(distance, disc_radius))


def keepOffShoulder(position: np.ndarray, plane: SteeringPlane) -> np.ndarray:
    """Push the point forward, or sideways along the plane, out of the column around the shoulder."""
    sideways = float(position[1] - REACH_CENTER[1])
    forward = float(position[0] - REACH_CENTER[0])
    if np.hypot(forward, sideways) >= INNER_REACH_M:
        return position
    min_forward = np.sqrt(INNER_REACH_M**2 - sideways**2)
    return np.array([REACH_CENTER[0] + min_forward, position[1], position[2]])


def outlineReach(mapping: HandMapping) -> tuple[np.ndarray, ...]:
    """The borders of the area the gripper can follow in, as image points."""
    is_upright = bool(mapping.plane.up[2])
    if is_upright:
        return (outlineLimits(mapping),)
    return outlineLimits(mapping), outlineShoulder(mapping)


def outlineLimits(mapping: HandMapping) -> np.ndarray:
    """What the image's own border maps to."""
    steps = np.linspace(0.0, 1.0, OUTLINE_POINTS_PER_SIDE, endpoint=False)
    sides = (
        [(step, 0.0) for step in steps],
        [(1.0, step) for step in steps],
        [(1.0 - step, 1.0) for step in steps],
        [(0.0, 1.0 - step) for step in steps],
    )
    return np.array([screenPoint(gripperGoal(np.array(point), mapping), mapping) for side in sides for point in side])


def outlineShoulder(mapping: HandMapping) -> np.ndarray:
    """The column the gripper keeps out of, which only a level plane cuts through."""
    angles = np.linspace(0.0, 2.0 * np.pi, OUTLINE_POINTS_PER_SIDE, endpoint=False)
    ring = REACH_CENTER + INNER_REACH_M * np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    return np.array([screenPoint(point, mapping) for point in ring])
