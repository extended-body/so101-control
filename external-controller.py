#!/usr/bin/env python3
"""Move an SO101 end effector with commands from a local process.

Commands are UTF-8 lines sent to 127.0.0.1:8765. "left" and "right" start
continuous steps, while "rest" stops further steps. Commands receive an "ok"
response when accepted, or an "error" response when unsupported.
"""

from __future__ import annotations

import argparse

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.cli_arguments import (
    addArmArguments,
    addJoggingArguments,
    addRampArguments,
    addWorkspaceArguments,
    createParser,
)
from ee_control.command_server import printControls, serveCommands
from ee_control.robot_connection import connectedArm
from ee_control.script_session import awaitClearWorkspace, runScript
from ee_control.stepper import EndEffectorStepper


def parseArgs() -> argparse.Namespace:
    parser = createParser("Move an SO101 end effector with commands from a local process.")
    addArmArguments(parser)
    parser.add_argument("--command-port", type=int, default=8765, help="Local TCP command port.")
    parser.add_argument(
        "--command-timeout-s",
        type=float,
        default=0.0,
        help="Stop moving this many seconds after the last command. Use 0 to disable.",
    )
    parser.add_argument("--step-m", type=float, default=0.005, help="Cartesian step per repeated movement.")
    addJoggingArguments(parser)
    addWorkspaceArguments(parser)
    addRampArguments(parser, ramp_steps=6, ramp_s=0.2)
    return parser.parse_args()


def runSession(robot: SO101Follower, kinematics: RobotKinematics, args: argparse.Namespace) -> None:
    stepper = EndEffectorStepper(robot, kinematics, args)
    print("Connected. left/right will repeat movement steps until rest or disconnect.")
    awaitClearWorkspace()
    printControls(args)
    serveCommands(stepper, args)


def main() -> None:
    args = parseArgs()
    with connectedArm(args) as (robot, kinematics):
        runSession(robot, kinematics, args)


if __name__ == "__main__":
    runScript(main)
