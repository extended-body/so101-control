"""Where the palm is now: optical flow carries it from frame to frame, detections keep it from drifting.

A detection is slow and a little off, but never drifts; flow is quick and smooth, but adds up its
errors. So the palm moves with the flow, and each detection pulls it part of the way toward where
it saw the palm, compared with where the track had it in that same, by now old, frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ee_control.engine.hand_detector import OPEN_HAND, HandBox

OPEN_PALM_HEIGHT = 0.28
"""Height of the palm center in the box of an open, upright hand. A fist box spans 0.56 of that height, so its
center lies at the same spot: the palm stays put while the fingers close."""
CORRECTION_SHARE = 0.35
LOST_DISTANCE = 0.12
"""A detection this far from the track, in image widths or heights, replaces it: the flow lost the hand."""
HISTORY_S = 1.0


@dataclass(frozen=True)
class PalmTrack:
    box: HandBox
    """The latest detected box, as it was detected."""
    palm: np.ndarray
    """Palm center in image fractions."""
    history: tuple[tuple[float, np.ndarray], ...]
    """Capture times and palm centers of the last frames, oldest first."""
    seen_at: float
    """Capture time of the latest frame the hand was detected in."""


def startTrack(hand: HandBox, captured_at: float) -> PalmTrack:
    palm = palmCenter(hand)
    return PalmTrack(box=hand, palm=palm, history=((captured_at, palm),), seen_at=captured_at)


def moveTrack(track: PalmTrack, shift: np.ndarray, captured_at: float) -> PalmTrack:
    palm = track.palm + shift
    recent = tuple(entry for entry in track.history if captured_at - entry[0] <= HISTORY_S)
    return replace(track, palm=palm, history=(*recent, (captured_at, palm)))


def correctTrack(track: PalmTrack, hand: HandBox, captured_at: float) -> PalmTrack:
    error = palmCenter(hand) - palmAt(track, captured_at)
    share = 1.0 if np.max(np.abs(error)) > LOST_DISTANCE else CORRECTION_SHARE
    correction = error * share
    return PalmTrack(
        box=hand,
        palm=track.palm + correction,
        history=tuple((time, palm + correction) for time, palm in track.history),
        seen_at=captured_at,
    )


def palmAt(track: PalmTrack, captured_at: float) -> np.ndarray:
    return min(track.history, key=lambda entry: abs(entry[0] - captured_at))[1]


def palmCenter(hand: HandBox) -> np.ndarray:
    height_share = OPEN_PALM_HEIGHT if hand.state == OPEN_HAND else 0.5
    return np.array([(hand.left + hand.right) / 2.0, hand.bottom - (hand.bottom - hand.top) * height_share])


def boxAroundPalm(track: PalmTrack) -> HandBox:
    """The detected box, moved along with the palm since."""
    shift_x, shift_y = track.palm - palmCenter(track.box)
    box = track.box
    return HandBox(box.left + shift_x, box.top + shift_y, box.right + shift_x, box.bottom + shift_y, box.state)


def pickHand(hands: tuple[HandBox, ...], expected_hand: HandBox | None) -> HandBox | None:
    """The hand nearest to the one followed so far or, to begin with, the largest: most likely the nearest to you."""
    if expected_hand is None:
        return max(hands, key=boxArea, default=None)
    expected_palm = palmCenter(expected_hand)
    return min(hands, key=lambda hand: float(np.linalg.norm(palmCenter(hand) - expected_palm)), default=None)


def boxArea(box: HandBox) -> float:
    return (box.right - box.left) * (box.bottom - box.top)
