"""Hand front end: the gripper follows your hand, every place in the webcam image standing for a place in
front of the arm, and opens or closes with it. Your voice raises the arm and hands it over to the hand,
or takes it back and folds it.

Five loops run side by side: the webcam window on the main thread, the hand detector, the palm follower,
the voice switch and the fixed-rate arm control loop on worker threads. When any of them ends, all of
them stop.
"""

from __future__ import annotations

import argparse
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import cv2
import numpy as np

from ee_control.arm_motion import resetHoldPose
from ee_control.engine.hand_mapping import PLANES, HandMapping, createMapping, gripperGoal
from ee_control.engine.low_pass import easeToward, smoothingFactor
from ee_control.engine.pacing import fixedRateTicks
from ee_control.engine.speech_recognizer import SpeechRecognizer
from ee_control.engine.thread_handoff import drainQueue
from ee_control.engine.webcam import measureAspectRatio
from ee_control.hand_channels import HandChannels
from ee_control.hand_gripper import followHandState
from ee_control.hand_tracking import followPalm, trackHands
from ee_control.hand_window import showFeedback
from ee_control.position_follower import PositionFollower
from ee_control.voice_commands import obeyCommand
from ee_control.voice_switch import ENGAGE_WORD, STOP_WORD, followVoice

HOLD_KEYS = (ord("h"), ord("H"))
WORKER_COUNT = 4


def runHandJogging(
    jogger: PositionFollower,
    camera: cv2.VideoCapture,
    microphone_blocks: queue.SimpleQueue[np.ndarray],
    recognizer: SpeechRecognizer,
    server_url: str,
    args: argparse.Namespace,
) -> None:
    channels = HandChannels()
    mapping = createMapping(PLANES[args.plane], args.image_width_m, measureAspectRatio(camera), args.min_height_m)
    with ThreadPoolExecutor(max_workers=WORKER_COUNT) as pool:
        workers = [
            pool.submit(
                stopAllWhenDone, channels.stop, trackHands,
                channels, server_url, args.inference_width, args.gripper_confirmations,
            ),
            pool.submit(stopAllWhenDone, channels.stop, followPalm, channels, args.hand_timeout_s),
            pool.submit(
                stopAllWhenDone, channels.stop, followVoice,
                channels, microphone_blocks, recognizer, args.speech_level,
            ),
            pool.submit(stopAllWhenDone, channels.stop, steerArm, jogger, channels, mapping, args),
        ]
        try:
            showFeedback(camera, channels, mapping)
        finally:
            channels.stop.set()
    for worker in workers:
        worker.result()


def stopAllWhenDone(stop: threading.Event, loop: Callable[..., None], *loop_args: Any) -> None:
    try:
        loop(*loop_args)
    finally:
        stop.set()


def steerArm(
    jogger: PositionFollower, channels: HandChannels, mapping: HandMapping, args: argparse.Namespace
) -> None:
    period_s = 1.0 / args.control_hz
    smoothing = smoothingFactor(period_s, args.smoothing_s)
    goal = None
    followed_hand_state = None
    for _ in fixedRateTicks(period_s):
        if channels.stop.is_set():
            return
        for pressed_key in drainQueue(channels.keys):
            handleKey(jogger, pressed_key, channels.engaged)
        for command in drainQueue(channels.commands):
            obeyCommand(jogger, command, channels)
        publishTravel(jogger, channels.travelling)
        goal = nextGoal(goal, jogger, channels, mapping, smoothing)
        if goal is not None:
            jogger.moveArmTo(goal)
        followed_hand_state = followHandState(jogger, channels, followed_hand_state, args)
        jogger.tick(period_s)
        channels.gripper_positions.publish(jogger.commandedPosition())
        channels.gripper_openings.publish(jogger.gripperOpening())


def publishTravel(jogger: PositionFollower, travelling: threading.Event) -> None:
    if jogger.isTravelling():
        travelling.set()
        return
    travelling.clear()


def nextGoal(
    goal: np.ndarray | None, jogger: PositionFollower, channels: HandChannels, mapping: HandMapping, smoothing: float
) -> np.ndarray | None:
    """Ease from the last goal, or from where the gripper is, to where the palm is now. None while no hand
    steers: the arm then comes to rest at the last goal it was given."""
    track = channels.palm_tracks.read()
    if track is None or not channels.isHandSteering():
        return None
    start = jogger.commandedPosition() if goal is None else goal
    return easeToward(start, gripperGoal(track.palm, mapping), smoothing)


def handleKey(jogger: PositionFollower, pressed_key: int, engaged: threading.Event) -> None:
    if pressed_key in HOLD_KEYS:
        holdPose(jogger, engaged)


def holdPose(jogger: PositionFollower, engaged: threading.Event) -> None:
    """The hand has to let go too, or the gripper would go on following it."""
    engaged.clear()
    resetHoldPose(jogger)


def printControls(args: argparse.Namespace) -> None:
    print()
    print("Controls (keys act when the webcam window has focus)")
    print(f"  Hand              : the gripper follows it in the {args.plane.upper()} plane")
    print(f"                      ({PLANES[args.plane].description});")
    print(f"                      the image is {args.image_width_m:.2f} m wide there, the outline is the arm's reach")
    print(f"  Open hand / fist  : gripper to {args.open_hand_gripper:.0f} / {args.closed_hand_gripper:.0f}")
    print(f"  Say \"{ENGAGE_WORD}\"        : raise the arm, then follow your hand; say it on its own")
    print(f"  Say \"{STOP_WORD}\"        : stop following and fold the arm; works within a sentence too")
    print(f"  Motion limits     : {args.max_speed_m_s * 1000:.0f} mm/s, {args.max_accel_m_s2:.2f} m/s^2")
    print(f"  h                 : freeze the arm, whatever it is doing; say \"{ENGAGE_WORD}\" to go on")
    print("  q, Esc or close   : quit")
    print()
