"""The webcam image in dark gray, with the little there is to know drawn over it in neon green."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ee_control.engine.lettering import renderText

SCREEN_WIDTH_PX = 1600
STATUS_HEIGHT_PX = 60
STATUS_MARGIN_PX = 28
WORD_GAP_PX = 14
KEY_GAP_PX = 34
NEON_BGR = (20, 255, 57)
IMAGE_BRIGHTNESS = 0.33
BRIGHT = 255
DIM = 120
FAINT = 70
PALM_RADIUS_PX = 7
CLOSED_RING_PX = 16
OPEN_RING_PX = 60
GLOW_SHRINK = 4
GLOW_SIGMA_PX = 2.0


@dataclass(frozen=True)
class NeonView:
    """Places are fractions of the webcam image."""

    reach_outlines: tuple[np.ndarray, ...]
    palm: np.ndarray | None
    gripper: np.ndarray | None
    gripper_opening: float
    """0 is closed, 100 fully open."""
    is_linked: bool
    """The gripper follows the hand."""
    mode: str
    hint: str
    keys: tuple[tuple[str, str], ...]
    """Each key and what it does."""


def drawNeonScreen(image: np.ndarray, view: NeonView) -> np.ndarray:
    height = round(SCREEN_WIDTH_PX * image.shape[0] / image.shape[1])
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (SCREEN_WIDTH_PX, height))
    light = np.zeros_like(gray)
    drawReach(light, view.reach_outlines)
    drawHandAndGripper(light, view)
    return cv2.vconcat([blendNeon(gray, light), drawStatusLine(view)])


def drawReach(light: np.ndarray, outlines: tuple[np.ndarray, ...]) -> None:
    for outline in outlines:
        corners = np.array([toPixels(light, point) for point in outline], dtype=np.int32)
        cv2.polylines(light, [corners], isClosed=True, color=FAINT, thickness=1, lineType=cv2.LINE_AA)


def drawHandAndGripper(light: np.ndarray, view: NeonView) -> None:
    """A dot on the palm and a ring, as wide as the gripper is open, where the gripper is."""
    level = BRIGHT if view.is_linked else DIM
    if view.gripper is not None:
        radius = round(CLOSED_RING_PX + (OPEN_RING_PX - CLOSED_RING_PX) * view.gripper_opening / 100.0)
        cv2.circle(light, toPixels(light, view.gripper), radius, level, 2, cv2.LINE_AA)
    if view.palm is not None:
        cv2.circle(light, toPixels(light, view.palm), PALM_RADIUS_PX, level, -1, cv2.LINE_AA)


def blendNeon(gray: np.ndarray, light: np.ndarray) -> np.ndarray:
    neon = cv2.add(light, spreadGlow(light))
    return cv2.merge([cv2.addWeighted(gray, IMAGE_BRIGHTNESS, neon, shade / 255.0, 0.0) for shade in NEON_BGR])


def spreadGlow(light: np.ndarray) -> np.ndarray:
    """Blurred at a fraction of the size, which looks the same and takes a fraction of the time."""
    height, width = light.shape
    small = cv2.resize(light, (width // GLOW_SHRINK, height // GLOW_SHRINK), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), GLOW_SIGMA_PX), (width, height))


def drawStatusLine(view: NeonView) -> np.ndarray:
    """Below the image rather than over it, so that nothing ever covers the hand."""
    light = np.zeros((STATUS_HEIGHT_PX, SCREEN_WIDTH_PX), dtype=np.uint8)
    placePair(light, (view.mode, view.hint), STATUS_MARGIN_PX)
    placeKeys(light, view.keys)
    return blendNeon(np.zeros_like(light), light)


def placeKeys(light: np.ndarray, keys: tuple[tuple[str, str], ...]) -> None:
    right = SCREEN_WIDTH_PX - STATUS_MARGIN_PX
    for pair in reversed(keys):
        left = right - measurePair(pair)
        placePair(light, pair, left)
        right = left - KEY_GAP_PX


def placePair(light: np.ndarray, pair: tuple[str, str], left: int) -> None:
    """A bright word and a dim one that explains it."""
    word, explanation = (renderText(text) for text in pair)
    placeText(light, word, left, BRIGHT)
    placeText(light, explanation, left + word.shape[1] + WORD_GAP_PX, DIM)


def measurePair(pair: tuple[str, str]) -> int:
    return sum(renderText(text).shape[1] for text in pair) + WORD_GAP_PX


def placeText(light: np.ndarray, letters: np.ndarray, left: int, level: int) -> None:
    height, width = letters.shape
    top = (light.shape[0] - height) // 2
    light[top:top + height, left:left + width] = cv2.convertScaleAbs(letters, alpha=level / 255.0)


def toPixels(layer: np.ndarray, point: np.ndarray) -> tuple[int, int]:
    height, width = layer.shape
    return round(float(point[0]) * width), round(float(point[1]) * height)
