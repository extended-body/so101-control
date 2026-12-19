"""Moving the end effector in fixed Cartesian steps, each one ramped command solved with IK."""

from __future__ import annotations

import argparse
import time

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.engine.joint_positions import readJointPositions
from ee_control.engine.kinematics import computePose, solveArmPositions
from ee_control.engine.pose_text import formatPosition, formatVector
from ee_control.engine.ramped_action import sendRampedAction
from ee_control.engine.workspace import clampToWorkspace, rotateToBaseFrame


class EndEffectorStepper:
    def __init__(self, robot: SO101Follower, kinematics: RobotKinematics, args: argparse.Namespace):
        self.robot = robot
        self.kinematics = kinematics
        self.args = args
        self.joints = readJointPositions(robot)
        self.start_pose = computePose(kinematics, self.joints)

    def step(self, direction: np.ndarray) -> None:
        target_position = self.nextPosition(direction * self.args.step_m)
        arm_targets = solveArmPositions(self.kinematics, self.joints, target_position, self.args.orientation_weight)
        sent_action = sendRampedAction(
            self.robot, self.joints, {**self.joints, **arm_targets}, self.args.ramp_steps, self.args.ramp_s
        )
        self.joints.update({name: float(value) for name, value in sent_action.items()})
        time.sleep(self.args.settle_s)
        self.printMovement(target_position, sent_action)

    def nextPosition(self, delta: np.ndarray) -> np.ndarray:
        pose = computePose(self.kinematics, self.joints)
        delta_base = rotateToBaseFrame(delta, self.args.control_frame, pose, self.start_pose)
        return clampToWorkspace(pose[:3, 3] + delta_base, self.start_pose, self.args.max_distance_m)

    def printMovement(self, target_position: np.ndarray, sent_action: dict[str, float]) -> None:
        measured_pose = computePose(self.kinematics, readJointPositions(self.robot))
        print(
            f"sent {formatPosition(target_position)} "
            f"actual={formatVector(measured_pose[:3, 3])} joints={sent_action}",
            flush=True,
        )
