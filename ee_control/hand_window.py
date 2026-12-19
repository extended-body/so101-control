"""Webcam window: shows you, the hand that is followed and where the gripper is; forwards keys."""

from __future__ import annotations

import cv2
import numpy as np

from ee_control.engine.hand_mapping import HandMapping, outlineReach, screenPoint
from ee_control.engine.neon_overlay import NeonView, drawNeonScreen
from ee_control.engine.webcam import readMirroredFrame
from ee_control.hand_channels import HandChannels
from ee_control.voice_switch import ENGAGE_WORD, STOP_WORD

WINDOW_NAME = "SO101"
MAX_WINDOW_WIDTH = 1280
MAX_WINDOW_HEIGHT = 800
ESCAPE_KEY = 27
NO_KEY = -1
QUIT_KEYS = (ord("q"), ord("Q"), ESCAPE_KEY)
KEY_HINTS = (("H", "freeze"), ("Q", "quit"))
KEY_POLL_MS = 1
LINKED, RAISING, FOLDING, STANDBY = "LINKED", "RAISING", "FOLDING", "STANDBY"


def showFeedback(camera: cv2.VideoCapture, channels: HandChannels, mapping: HandMapping) -> None:
    """Run on the main thread (macOS requires it for windows) until you quit or another part stops."""
    reach_outlines = outlineReach(mapping)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        resizeWindow(showNextFrame(camera, channels, mapping, reach_outlines))
        while not channels.stop.is_set():
            showNextFrame(camera, channels, mapping, reach_outlines)
            pressed_key = cv2.waitKey(KEY_POLL_MS)
            if pressed_key in QUIT_KEYS or not isWindowOpen():
                return
            forwardKey(pressed_key, channels)
    finally:
        cv2.destroyWindow(WINDOW_NAME)
        cv2.waitKey(KEY_POLL_MS)


def showNextFrame(
    camera: cv2.VideoCapture, channels: HandChannels, mapping: HandMapping, reach_outlines: tuple[np.ndarray, ...]
) -> np.ndarray:
    frame = readMirroredFrame(camera)
    channels.frames.publish(frame)
    screen = drawNeonScreen(frame.image, describeSession(channels, mapping, reach_outlines))
    cv2.imshow(WINDOW_NAME, screen)
    return screen


def resizeWindow(screen: np.ndarray) -> None:
    """The first picture decides the size of a new window on macOS, so this only works after that."""
    height, width = screen.shape[:2]
    scale = min(MAX_WINDOW_WIDTH / width, MAX_WINDOW_HEIGHT / height)
    cv2.resizeWindow(WINDOW_NAME, round(width * scale), round(height * scale))


def describeSession(
    channels: HandChannels, mapping: HandMapping, reach_outlines: tuple[np.ndarray, ...]
) -> NeonView:
    track = channels.palm_tracks.read()
    gripper_position = channels.gripper_positions.read()
    mode = readMode(channels)
    return NeonView(
        reach_outlines=reach_outlines,
        palm=None if track is None else track.palm,
        gripper=None if gripper_position is None else screenPoint(gripper_position, mapping),
        gripper_opening=channels.gripper_openings.read() or 0.0,
        is_linked=mode == LINKED,
        mode=mode,
        hint=f'say "{STOP_WORD if channels.engaged.is_set() else ENGAGE_WORD}"',
        keys=KEY_HINTS,
    )


def readMode(channels: HandChannels) -> str:
    if channels.isHandSteering():
        return LINKED
    if channels.engaged.is_set():
        return RAISING
    if channels.travelling.is_set():
        return FOLDING
    return STANDBY


def isWindowOpen() -> bool:
    return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1


def forwardKey(pressed_key: int, channels: HandChannels) -> None:
    if pressed_key == NO_KEY:
        return
    channels.keys.put(pressed_key)
