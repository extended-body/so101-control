"""How far the palm moved between two webcam frames, from the optical flow of the skin texture on it."""

from __future__ import annotations

import cv2
import numpy as np

from ee_control.engine.hand_detector import HandBox

FLOW_WIDTH = 640
PALM_SHARE = 0.6
"""Share of the hand box, around the palm, whose texture is followed: its corners show the background."""
MAX_CORNERS = 60
MIN_CORNERS = 6
CORNER_QUALITY = 0.01
CORNER_SPACING_PX = 4
MAX_ROUND_TRIP_PX = 1.0
FLOW_OPTIONS = {"winSize": (21, 21), "maxLevel": 4}


def prepareFlowImage(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    small = cv2.resize(image, (FLOW_WIDTH, round(height * FLOW_WIDTH / width)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def measurePalmShift(previous: np.ndarray, current: np.ndarray, box: HandBox, palm: np.ndarray) -> np.ndarray | None:
    """The shift in image fractions, or None when too little of the palm can be recognized in both images."""
    height, width = previous.shape
    corners = cv2.goodFeaturesToTrack(
        previous, MAX_CORNERS, CORNER_QUALITY, CORNER_SPACING_PX, mask=maskPalm(previous, box, palm)
    )
    if corners is None:
        return None
    moved, is_found, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None, **FLOW_OPTIONS)
    returned, is_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None, **FLOW_OPTIONS)
    round_trip_px = np.linalg.norm(returned - corners, axis=2).ravel()
    is_reliable = (is_found.ravel() == 1) & (is_back.ravel() == 1) & (round_trip_px < MAX_ROUND_TRIP_PX)
    if np.count_nonzero(is_reliable) < MIN_CORNERS:
        return None
    return np.median((moved - corners)[is_reliable, 0], axis=0) / (width, height)


def maskPalm(image: np.ndarray, box: HandBox, palm: np.ndarray) -> np.ndarray:
    height, width = image.shape
    mask = np.zeros_like(image)
    center = (round(palm[0] * width), round(palm[1] * height))
    radii = (
        max(1, round((box.right - box.left) * width * PALM_SHARE / 2.0)),
        max(1, round((box.bottom - box.top) * height * PALM_SHARE / 2.0)),
    )
    cv2.ellipse(mask, center, radii, 0.0, 0.0, 360.0, 255, -1)
    return mask
