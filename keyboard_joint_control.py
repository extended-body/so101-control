#!/usr/bin/env python3
"""Keyboard joint-space control for a LeRobot SO101 follower arm.

Select one of the six joints, then nudge it with the keyboard. Body joints move in
degrees; the gripper moves on a 0–100 scale (closed to open).

Options, all of them optional, each followed by its default value if it has one:

Arm connection
  --port                         Serial port of the arm. Default: PORT in .env.
  --id                           LeRobot robot id, which names the calibration file to use. Default: ROBOT_ID in .env.
  --connect-without-calibration  Skip the calibration step; only for an arm that is already calibrated.

Steps
  --step-deg 4                   How far a keypress moves a body joint, in degrees.
  --step-gripper 5               How far a keypress moves the gripper (0 is closed, 100 fully open).
  --max-relative-joint-deg       Farthest a single command may be from where the joint is, in degrees; anything
                                 beyond is cut off. Without it there is no such limit.

Smoothing each step
  --ramp-steps 4                 Smaller commands each step is split into; 1 for a single command.
  --ramp-s 0.12                  Time these commands are spread over, in seconds.
  --settle-s 0.05                Pause after each step before the joint's position is checked, in seconds.
"""

from __future__ import annotations

import argparse

from lerobot.robots.so_follower import SO101Follower

from ee_control.cli_arguments import addRampArguments, addRobotArguments
from ee_control.joint_jogging import printControls, runJointJogging
from ee_control.joint_stepper import JointStepper
from ee_control.robot_connection import connectedRobot, createRobot
from ee_control.script_session import awaitClearWorkspace, runScript


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    addRobotArguments(parser)
    parser.add_argument("--step-deg", type=float, default=4.0)
    parser.add_argument("--step-gripper", type=float, default=5.0)
    addRampArguments(parser, ramp_steps=4, ramp_s=0.12)
    parser.set_defaults(max_relative_joint_deg=None)
    return parser.parse_args()


def runSession(robot: SO101Follower, args: argparse.Namespace) -> None:
    stepper = JointStepper(robot, args)
    print("Connected. One joint moves per keypress.")
    awaitClearWorkspace()
    printControls(stepper.joint_names, args)
    stepper.printStatus()
    runJointJogging(stepper)


def main() -> None:
    args = parseArgs()
    robot = createRobot(args)
    with connectedRobot(robot, args):
        runSession(robot, args)


if __name__ == "__main__":
    runScript(main)
