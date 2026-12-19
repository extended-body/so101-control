#!/usr/bin/env python3
"""Keyboard end-effector control for a LeRobot SO101 follower arm.

Each keypress moves a Cartesian goal for the gripper frame. A fixed-rate loop walks the
end effector toward that goal along a trapezoidal velocity profile, uses IK to turn every
setpoint into joint targets, and streams them to the motors: tapping a key moves one
smooth step, holding it moves continuously, and releasing it brakes to a stop.

Options, all of them optional, each followed by its default value if it has one:

Arm connection
  --port                         Serial port of the arm. Default: PORT in .env.
  --id                           LeRobot robot id, which names the calibration file to use. Default: ROBOT_ID in .env.
  --urdf-path                    Robot description (URDF) the arm's geometry is read from.
                                 Default: SO101/so101_new_calib.urdf.
  --connect-without-calibration  Skip the calibration step; only for an arm that is already calibrated.

Steps
  --step-m 0.005                 How far a keypress moves the gripper through space, in meters.
  --control-frame base           Axes the steps follow. base: those of the arm's base; tool: those of the gripper
                                 as it is now; start-tool: those of the gripper at the start or at the last "h".
  --max-distance-m 0             Farthest the gripper may go from where it was at the start or at the last "h",
                                 in meters; 0 for no limit.
  --orientation-weight 0.01      How much keeping the gripper's orientation counts against reaching the position.
                                 Lower puts the position first.

Motion limits
  --max-speed-m-s 0.05           Top speed of the gripper through space, in m/s.
  --max-accel-m-s2 0.25          How hard it speeds up and brakes, in m/s^2.
  --max-joint-speed-deg-s 150    Top speed of any joint, in deg/s. Where a joint would have to be faster, the arm
                                 holds its position instead.
  --max-relative-joint-deg 5     How far ahead of the arm the motors may be commanded, in degrees.
  --control-hz 50                Commands sent to the motors per second.

Opening and closing the gripper (0 is closed, 100 fully open)
  --step-gripper 5               How far a keypress moves it.
  --gripper-speed 100            Top speed, in units of opening per second.
  --gripper-accel 500            How hard it speeds up and brakes, in units of opening per second squared.
"""

from __future__ import annotations

import argparse

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.cli_arguments import (
    addArmArguments,
    addGripperArguments,
    addJoggingArguments,
    addMotionArguments,
    positiveFloat,
)
from ee_control.engine.pose_text import printPose
from ee_control.jogger import EndEffectorJogger
from ee_control.keyboard_jogging import printControls, runKeyboardJogging
from ee_control.robot_connection import connectedArm
from ee_control.script_session import awaitClearWorkspace, runScript


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    addArmArguments(parser)
    parser.add_argument("--step-m", type=positiveFloat, default=0.005)
    addMotionArguments(parser)
    addJoggingArguments(parser)
    addGripperArguments(parser)
    return parser.parse_args()


def runSession(robot: SO101Follower, kinematics: RobotKinematics, args: argparse.Namespace) -> None:
    print("Connected. Tap a key to move one step, hold it to move continuously.")
    awaitClearWorkspace()
    jogger = EndEffectorJogger(robot, kinematics, args)
    printControls(args)
    printPose("Start pose", jogger.commandedPose())
    runKeyboardJogging(jogger, args)


def main() -> None:
    args = parseArgs()
    with connectedArm(args) as (robot, kinematics):
        runSession(robot, kinematics, args)


if __name__ == "__main__":
    runScript(main)
