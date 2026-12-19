"""Webcam capture as a selfie view: frames are mirrored so the screen moves the way you do."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

HORIZONTAL_FLIP = 1


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    captured_at: float


@contextmanager
def openedWebcam(camera_index: int) -> Iterator[cv2.VideoCapture]:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(
            f"Cannot open webcam {camera_index}. On macOS, allow camera access for this terminal app "
            "in System Settings > Privacy & Security > Camera."
        )
    try:
        yield camera
    finally:
        camera.release()


def measureAspectRatio(camera: cv2.VideoCapture) -> float:
    """Width over height of the frames, taken from one: the reported camera settings are not always true."""
    height, width = readMirroredFrame(camera).image.shape[:2]
    return width / height


def readMirroredFrame(camera: cv2.VideoCapture) -> CameraFrame:
    is_read, image = camera.read()
    if not is_read:
        raise RuntimeError("The webcam stopped delivering frames.")
    return CameraFrame(image=cv2.flip(image, HORIZONTAL_FLIP), captured_at=time.perf_counter())
