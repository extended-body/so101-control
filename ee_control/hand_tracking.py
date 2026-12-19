"""Hand tracking in two loops: the detector finds the hand a few times a second, the palm follower keeps
up with it on every webcam frame in between.

The detector looks closely at where the follower expects the hand, or at the whole frame when it has
none. It also publishes the hand's open/closed state once `confirmations` looks in a row agree on it.
"""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from ee_control.engine.hand_detector import HandBox, detectHands
from ee_control.engine.hand_state_streak import StateStreak, confirmedState, extendedStreak
from ee_control.engine.palm_flow import measurePalmShift, prepareFlowImage
from ee_control.engine.palm_track import (
    PalmTrack,
    boxAroundPalm,
    correctTrack,
    moveTrack,
    pickHand,
    startTrack,
)
from ee_control.engine.webcam import CameraFrame
from ee_control.hand_channels import HandChannels, HandSighting

NEW_FRAME_POLL_S = 0.005
NO_SHIFT = np.zeros(2)


def trackHands(channels: HandChannels, server_url: str, inference_width: int, confirmations: int) -> None:
    streak = StateStreak()
    for frame in freshFrames(channels):
        expected_hand = expectHand(channels.palm_tracks.read())
        hand = pickHand(detectHands(server_url, frame.image, inference_width, expected_hand), expected_hand)
        streak = extendedStreak(streak, None if hand is None else hand.state)
        channels.hand_states.publish(confirmedState(streak, confirmations))
        if hand is not None:
            channels.sightings.publish(HandSighting(hand, frame.captured_at))


def expectHand(track: PalmTrack | None) -> HandBox | None:
    if track is None:
        return None
    return boxAroundPalm(track)


def followPalm(channels: HandChannels, timeout_s: float) -> None:
    """Publish where the palm is in each new frame, or None once the detector has lost the hand."""
    track = None
    previous_image = None
    used_sighting = None
    for frame in freshFrames(channels):
        flow_image = prepareFlowImage(frame.image)
        sighting = channels.sightings.read()
        track = carryTrack(track, previous_image, flow_image, frame.captured_at)
        if sighting is not used_sighting:
            track = applySighting(track, sighting)
        track = dropStaleTrack(track, timeout_s)
        channels.palm_tracks.publish(track)
        previous_image, used_sighting = flow_image, sighting


def carryTrack(
    track: PalmTrack | None, previous_image: np.ndarray | None, flow_image: np.ndarray, captured_at: float
) -> PalmTrack | None:
    """Without enough texture to follow, the palm is taken to rest until the next sighting."""
    if track is None or previous_image is None:
        return track
    shift = measurePalmShift(previous_image, flow_image, boxAroundPalm(track), track.palm)
    return moveTrack(track, NO_SHIFT if shift is None else shift, captured_at)


def applySighting(track: PalmTrack | None, sighting: HandSighting) -> PalmTrack:
    if track is None:
        return startTrack(sighting.hand, sighting.captured_at)
    return correctTrack(track, sighting.hand, sighting.captured_at)


def dropStaleTrack(track: PalmTrack | None, timeout_s: float) -> PalmTrack | None:
    if track is None or time.perf_counter() - track.seen_at > timeout_s:
        return None
    return track


def freshFrames(channels: HandChannels) -> Iterator[CameraFrame]:
    """Yield each newest frame once; frames captured while the last one was processed are skipped, never queued."""
    last_captured_at = None
    while not channels.stop.is_set():
        frame = channels.frames.read()
        if frame is None or frame.captured_at == last_captured_at:
            channels.stop.wait(NEW_FRAME_POLL_S)
            continue
        last_captured_at = frame.captured_at
        yield frame
