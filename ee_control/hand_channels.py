"""What the webcam window, the hand tracker, the voice switch and the arm control loop share while they
run side by side."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field

import numpy as np

from ee_control.engine.hand_detector import HandBox
from ee_control.engine.palm_track import PalmTrack
from ee_control.engine.thread_handoff import LatestValue
from ee_control.engine.webcam import CameraFrame


@dataclass(frozen=True)
class HandSighting:
    """The hand that steers, as the detector saw it in the frame captured then."""

    hand: HandBox
    captured_at: float


@dataclass(frozen=True)
class HandChannels:
    frames: LatestValue[CameraFrame] = field(default_factory=LatestValue)
    sightings: LatestValue[HandSighting] = field(default_factory=LatestValue)
    palm_tracks: LatestValue[PalmTrack] = field(default_factory=LatestValue)
    """Where the palm is in the newest frame, None while no hand is in sight."""
    gripper_positions: LatestValue[np.ndarray] = field(default_factory=LatestValue)
    """Where the gripper is commanded to be, in the URDF base frame."""
    gripper_openings: LatestValue[float] = field(default_factory=LatestValue)
    """How far the gripper is commanded to be open: 0 is closed, 100 fully open."""
    hand_states: LatestValue[str] = field(default_factory=LatestValue)
    """Open/closed state of the steering hand once consecutive detections confirm it, else None."""
    keys: queue.SimpleQueue[int] = field(default_factory=queue.SimpleQueue)
    """Keys pressed in the window, for the control loop: only it may talk to the robot."""
    commands: queue.SimpleQueue[str] = field(default_factory=queue.SimpleQueue)
    """Command words the voice switch heard, for the control loop too."""
    engaged: threading.Event = field(default_factory=threading.Event)
    """Set from "link" until "stop"."""
    travelling: threading.Event = field(default_factory=threading.Event)
    """Set while the arm moves by itself, to middle height or to the fold."""
    stop: threading.Event = field(default_factory=threading.Event)

    def isHandSteering(self) -> bool:
        return self.engaged.is_set() and not self.travelling.is_set()
