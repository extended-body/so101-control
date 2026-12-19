"""Command-line options of the hand-tracking control script."""

from __future__ import annotations

import argparse

from ee_control.cli_arguments import positiveFloat, positiveInt
from ee_control.engine.hand_mapping import PLANES
from ee_control.engine.joint_positions import GRIPPER_CLOSED, GRIPPER_OPEN


def addHandArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--plane", choices=tuple(PLANES), default="yz")
    parser.add_argument("--hand-timeout-s", type=positiveFloat, default=0.8)
    parser.add_argument("--smoothing-s", type=positiveFloat, default=0.06)


def addMappingArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image-width-m", type=positiveFloat, default=0.55)
    parser.add_argument("--min-height-m", type=positiveFloat, default=0.03)


def raiseMotionDefaults(parser: argparse.ArgumentParser) -> None:
    """Following a hand takes more speed than answering key taps, and commands further ahead of the arm to reach it."""
    parser.set_defaults(max_speed_m_s=0.25, max_accel_m_s2=1.5, max_relative_joint_deg=10.0)


def addDetectorArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inference-width", type=positiveInt, default=640)
    parser.add_argument("--server-port", type=int, default=8001)
    parser.add_argument("--server-url")


def addVoiceArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--microphone-index", type=int)
    parser.add_argument("--speech-level", type=positiveFloat, default=0.01)


def addHandGripperArguments(parser: argparse.ArgumentParser) -> None:
    """While engaged, the steering hand's open/closed state sets the gripper (0=closed, 100=open)."""
    parser.add_argument("--open-hand-gripper", type=gripperOpening, default=50.0)
    parser.add_argument("--closed-hand-gripper", type=gripperOpening, default=0.0)
    parser.add_argument("--gripper-confirmations", type=positiveInt, default=2)


def gripperOpening(text: str) -> float:
    value = float(text)
    if not GRIPPER_CLOSED <= value <= GRIPPER_OPEN:
        raise argparse.ArgumentTypeError(f"expected a value in [{GRIPPER_CLOSED:.0f}, {GRIPPER_OPEN:.0f}], got {text}")
    return value
