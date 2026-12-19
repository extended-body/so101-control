"""What every smooth motion of the arm has in common: setpoints that chase goals along trapezoidal profiles.

Every control tick advances the gripper opening and the end-effector position by one setpoint, turns them
into joint targets and streams the changed ones to the motors. How an end-effector setpoint becomes joint
targets, and what to do when the joints cannot follow, is up to the kind of motion.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.engine.joint_limits import clampToJointLimits, describeClampedJoints
from ee_control.engine.joint_positions import GRIPPER_JOINT, GRIPPER_KEY, readJointPositions, stackPositions
from ee_control.engine.kinematics import computePose
from ee_control.engine.pose_text import printPose
from ee_control.engine.trapezoidal_profile import ProfileLimits, advanceProfile, restingProfile

UNCHANGED_TARGET_TOLERANCE = 0.01


class ArmMotion(ABC):
    def __init__(self, robot: SO101Follower, kinematics: RobotKinematics, args: argparse.Namespace):
        self.robot = robot
        self.kinematics = kinematics
        self.args = args
        self.arm_joint_names = [name for name in kinematics.joint_names if name != GRIPPER_JOINT]
        self.arm_joint_keys = [f"{name}.pos" for name in self.arm_joint_names]
        self.arm_limits = ProfileLimits(args.max_speed_m_s, args.max_accel_m_s2)
        self.gripper_limits = ProfileLimits(args.gripper_speed, args.gripper_accel)
        self.holdMeasuredPose()

    @abstractmethod
    def solveArmTargets(self) -> dict[str, float]:
        """Positions of the arm joints that take the gripper to the current setpoint."""

    @abstractmethod
    def followTargets(self, targets: dict[str, float], dt: float) -> None:
        """Stream the targets of all joints, or whatever the arm can do of them in one tick."""

    def holdMeasuredPose(self) -> None:
        measured_joints = readJointPositions(self.robot)
        self.joints = clampToJointLimits(measured_joints, self.kinematics, self.arm_joint_names)
        self.reportJointLimitClamp(measured_joints)
        self.gripper = restingProfile([self.joints[GRIPPER_KEY]])
        self.anchorCommandedPose()

    def anchorCommandedPose(self) -> None:
        """Move from here on: the commanded pose becomes the goal and the center of the workspace."""
        self.anchor_pose = self.commandedPose()
        self.arm = restingProfile(self.anchor_pose[:3, 3])

    def reportJointLimitClamp(self, measured_joints: dict[str, float]) -> None:
        clamped_joints = describeClampedJoints(measured_joints, self.joints)
        if not clamped_joints:
            return
        print(f"Past the URDF joint limits; the first command moves {', '.join(clamped_joints)}")

    def tick(self, dt: float) -> None:
        self.gripper = advanceProfile(self.gripper, self.gripper_limits, dt)
        self.moveArm(dt)

    def moveArm(self, dt: float) -> None:
        self.arm = advanceProfile(self.arm, self.arm_limits, dt)
        self.followTargets(self.withGripper(self.solveArmTargets()), dt)

    def withGripper(self, arm_targets: dict[str, float]) -> dict[str, float]:
        return {**self.joints, **arm_targets, GRIPPER_KEY: self.gripperOpening()}

    def streamJoints(self, targets: dict[str, float]) -> None:
        if self.isAlreadyCommanded(targets):
            return
        sent_action = self.robot.send_action(targets)
        self.joints.update({name: float(value) for name, value in sent_action.items()})

    def isAlreadyCommanded(self, targets: dict[str, float]) -> bool:
        return all(abs(value - self.joints[name]) < UNCHANGED_TARGET_TOLERANCE for name, value in targets.items())

    def gripperOpening(self) -> float:
        return float(self.gripper.position[0])

    def armJoints(self) -> np.ndarray:
        return stackPositions(self.joints, self.arm_joint_names)

    def commandedPosition(self) -> np.ndarray:
        return self.commandedPose()[:3, 3]

    def commandedPose(self) -> np.ndarray:
        return computePose(self.kinematics, self.joints)

    def measuredPose(self) -> np.ndarray:
        return computePose(self.kinematics, readJointPositions(self.robot))


def resetHoldPose(motion: ArmMotion) -> None:
    motion.holdMeasuredPose()
    print("Hold pose and workspace center reset to current end-effector pose.")
    printPose("Reset pose", motion.commandedPose())
