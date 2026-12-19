"""Command-line options shared by the control scripts.

The scripts list their options at their top and have no --help. The exception is external-controller.py, so
only the options it uses have a help text here.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import dotenv

from ee_control.engine.workspace import CONTROL_FRAME_DESCRIPTIONS

ENV_FILE = "./.env"
DEFAULT_URDF = Path("SO101/so101_new_calib.urdf")


def createParser(description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)


def positiveFloat(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text}")
    return value


def positiveInt(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
    return value


def addArmArguments(parser: argparse.ArgumentParser) -> None:
    """For scripts that move the end effector, which takes the arm's geometry."""
    addRobotArguments(parser)
    parser.add_argument("--urdf-path", type=Path, default=DEFAULT_URDF, help="Path to SO101 URDF.")


def addRobotArguments(parser: argparse.ArgumentParser) -> None:
    dotenv.load_dotenv(ENV_FILE)
    parser.add_argument("--port", default=os.getenv("PORT"), help="SO101 follower serial port.")
    parser.add_argument("--id", default=os.getenv("ROBOT_ID"), help="LeRobot robot id used for calibration files.")
    parser.add_argument(
        "--max-relative-joint-deg",
        type=float,
        default=5.0,
        help="LeRobot safety clip for each joint command relative to the current position.",
    )
    parser.add_argument(
        "--connect-without-calibration",
        action="store_true",
        help="Call robot.connect(calibrate=False). Use only if the robot is already calibrated.",
    )


def addMotionArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-speed-m-s", type=positiveFloat, default=0.05)
    parser.add_argument("--max-accel-m-s2", type=positiveFloat, default=0.25)
    parser.add_argument("--max-joint-speed-deg-s", type=positiveFloat, default=150.0)
    parser.add_argument("--control-hz", type=positiveFloat, default=50.0)
    addWorkspaceArguments(parser)


def addJoggingArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--control-frame",
        choices=tuple(CONTROL_FRAME_DESCRIPTIONS),
        default="base",
        help="Coordinate frame used for end-effector XYZ steps.",
    )
    parser.add_argument(
        "--orientation-weight",
        type=float,
        default=0.01,
        help="IK orientation weight. Lower values prioritize position.",
    )


def addRampArguments(parser: argparse.ArgumentParser, ramp_steps: int, ramp_s: float) -> None:
    """For scripts that send one ramped command per step instead of streaming a motion profile."""
    parser.add_argument(
        "--settle-s",
        type=float,
        default=0.05,
        help="Short delay after each step so the arm can start moving.",
    )
    parser.add_argument(
        "--ramp-steps",
        type=int,
        default=ramp_steps,
        help="Number of smaller commands used to smooth each step. Use 1 to disable ramping.",
    )
    parser.add_argument("--ramp-s", type=float, default=ramp_s, help="Total time spent ramping each step.")


def addWorkspaceArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-distance-m",
        type=float,
        default=0.0,
        help="Maximum distance from the startup end-effector position. Use 0 to disable.",
    )


def addGripperArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--step-gripper", type=positiveFloat, default=5.0)
    addGripperMotionArguments(parser)


def addGripperMotionArguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gripper-speed", type=positiveFloat, default=100.0)
    parser.add_argument("--gripper-accel", type=positiveFloat, default=500.0)
