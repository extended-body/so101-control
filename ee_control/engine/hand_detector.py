"""Hand detection with the LFM2.5-VL hand-tracking model served by llama-server.

The fine-tuned model answers "Detect all hands in the image." with JSON such as
[{"label": "hand", "bbox": [x1, y1, x2, y2], "state": "open"}], corners normalized to 0-1, the state
"open" or "closed", or [] when no hand is visible.

The corners are only accurate to a few percent of the image it sees. Once the hand is roughly known, the model
gets a crop around it instead of the whole frame, which makes the same error several times smaller.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

DETECTION_PROMPT = "Detect all hands in the image."
MAX_ANSWER_TOKENS = 128
REQUEST_TIMEOUT_S = 10.0
JPEG_QUALITY = 85
CROP_HAND_SIZES = 3.0
MIN_CROP_PX = 160
CROP_INFERENCE_SIZE = (384, 384)
BOX_CORNER_COUNT = 4
OPEN_HAND = "open"
CLOSED_HAND = "closed"
HAND_STATES = (OPEN_HAND, CLOSED_HAND)


@dataclass(frozen=True)
class HandBox:
    """Hand bounding box in image fractions (0 is the left/top edge, 1 the right/bottom edge) and the
    hand's state: open, closed, or None when the model does not say."""

    left: float
    top: float
    right: float
    bottom: float
    state: str | None = None


@dataclass(frozen=True)
class PixelRegion:
    left: int
    top: int
    right: int
    bottom: int


def detectHands(
    server_url: str, image: np.ndarray, inference_width: int, expected_hand: HandBox | None
) -> tuple[HandBox, ...]:
    """Look at the whole image or, when the hand is expected somewhere, closely at that spot."""
    if expected_hand is None:
        return askForHands(server_url, resizeToWidth(image, inference_width))
    return detectHandsNear(server_url, image, expected_hand)


def detectHandsNear(server_url: str, image: np.ndarray, expected_hand: HandBox) -> tuple[HandBox, ...]:
    region = cropRegion(image, expected_hand)
    crop = image[region.top:region.bottom, region.left:region.right]
    boxes = askForHands(server_url, cv2.resize(crop, CROP_INFERENCE_SIZE, interpolation=cv2.INTER_AREA))
    return tuple(boxInFrame(box, region, image) for box in boxes)


def askForHands(server_url: str, image: np.ndarray) -> tuple[HandBox, ...]:
    return parseHandBoxes(requestAnswer(server_url, encodeImage(image)))


def cropRegion(image: np.ndarray, hand: HandBox) -> PixelRegion:
    """A square around the hand, a few times its size, shifted to stay inside the image."""
    height, width = image.shape[:2]
    hand_px = max((hand.right - hand.left) * width, (hand.bottom - hand.top) * height)
    side = round(min(height, width, max(MIN_CROP_PX, hand_px * CROP_HAND_SIZES)))
    left = round(np.clip((hand.left + hand.right) / 2.0 * width - side / 2.0, 0, width - side))
    top = round(np.clip((hand.top + hand.bottom) / 2.0 * height - side / 2.0, 0, height - side))
    return PixelRegion(left=left, top=top, right=left + side, bottom=top + side)


def boxInFrame(box: HandBox, region: PixelRegion, image: np.ndarray) -> HandBox:
    """Convert a box from fractions of the region to fractions of the whole image."""
    height, width = image.shape[:2]
    region_width, region_height = region.right - region.left, region.bottom - region.top
    return HandBox(
        left=(region.left + box.left * region_width) / width,
        top=(region.top + box.top * region_height) / height,
        right=(region.left + box.right * region_width) / width,
        bottom=(region.top + box.bottom * region_height) / height,
        state=box.state,
    )


def resizeToWidth(image: np.ndarray, width: int) -> np.ndarray:
    height, current_width = image.shape[:2]
    if current_width <= width:
        return image
    return cv2.resize(image, (width, round(height * width / current_width)), interpolation=cv2.INTER_AREA)


def encodeImage(image: np.ndarray) -> str:
    _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii")


def requestAnswer(server_url: str, image_url: str) -> str:
    """The model card advises sending the image before the text: it reduces false positives."""
    body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": DETECTION_PROMPT},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": MAX_ANSWER_TOKENS,
    }
    request = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def parseHandBoxes(answer: str) -> tuple[HandBox, ...]:
    """Malformed answers count as no hand, so the arm stops rather than guess."""
    try:
        entries = json.loads(answer)
    except json.JSONDecodeError:
        return ()
    if not isinstance(entries, list):
        return ()
    return tuple(handBox(entry) for entry in entries if isValidBoxEntry(entry))


def handBox(entry: dict) -> HandBox:
    state = entry.get("state")
    return HandBox(*entry["bbox"], state=state if state in HAND_STATES else None)


def isValidBoxEntry(entry: object) -> bool:
    corners = entry.get("bbox") if isinstance(entry, dict) else None
    if not isinstance(corners, list) or len(corners) != BOX_CORNER_COUNT:
        return False
    if not all(isinstance(corner, Real) for corner in corners):
        return False
    return 0.0 <= corners[0] < corners[2] <= 1.0 and 0.0 <= corners[1] < corners[3] <= 1.0
