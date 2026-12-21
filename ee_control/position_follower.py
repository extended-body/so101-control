"""Following a target that moves freely, such as a hand: the gripper heads for wherever it is now.

A trapezoidal profile walks the gripper toward the target, and each point on the way has one posture of
the arm. When a joint cannot keep up, all joints slow down together and catch up later, so the arm never
halts on the way and never winds up in an awkward posture, however long it follows.

The whole arm can also travel to a joint pose: all joints then move in step along a trapezoidal profile
of their own, and targets are ignored until it arrives.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.arm_motion import UNCHANGED_TARGET_TOLERANCE, ArmMotion
from ee_control.engine.arm_posture import measureGeometry, solvePosture
from ee_control.engine.joint_pacing import shareWithinLead, shareWithinSpeed
from ee_control.engine.joint_positions import GRIPPER_CLOSED, GRIPPER_OPEN, readJointPositions, stackPositions
from ee_control.engine.trapezoidal_profile import (
    ProfileLimits,
    ProfileState,
    advanceProfile,
    brakeProfile,
    isProfileResting,
    restingProfile,
    retargetProfile,
)
from ee_control.engine.workspace import clampToWorkspace

TRAVEL_LIMITS = ProfileLimits(max_speed=45.0, max_acceleration=90.0)
"""Degrees per second (squared) of all arm joints together, as the norm of their speeds."""


class PositionFollower(ArmMotion):
    def __init__(self, robot: SO101Follower, kinematics: RobotKinematics, args: argparse.Namespace):
        self.geometry = measureGeometry(kinematics)
        super().__init__(robot, kinematics, args)

    def moveArmTo(self, position: np.ndarray) -> None:
        if self.isTravelling():
            return
        goal = clampToWorkspace(position, self.anchor_pose, self.args.max_distance_m)
        self.arm = retargetProfile(self.arm, goal, math.inf)
        self.is_following = True

    def moveGripperTo(self, opening: float) -> None:
        goal = np.clip([opening], GRIPPER_CLOSED, GRIPPER_OPEN)
        self.gripper = retargetProfile(self.gripper, goal, math.inf)

    def anchorCommandedPose(self) -> None:
        """Until there is a target to follow, the arm keeps the joint angles it has, whatever its posture."""
        super().anchorCommandedPose()
        self.travel: ProfileState | None = None
        self.is_following = False

    def travelTo(self, arm_pose: dict[str, float]) -> None:
        """Head for a joint pose. A travel under way blends into the new one; a gripper that follows a target first
        brakes to a stop, instead of carrying its speed on in whatever direction it had."""
        travel = self.travel or restingProfile(self.armJoints())
        self.travel = retargetProfile(travel, self.orderedJoints(arm_pose), math.inf)
        self.arm = brakeProfile(self.arm, self.arm_limits)

    def isTravelling(self) -> bool:
        return self.travel is not None

    def isHeadingTo(self, arm_pose: dict[str, float]) -> bool:
        destination = self.armJoints() if self.travel is None else self.travel.goal
        return np.allclose(destination, self.orderedJoints(arm_pose), atol=UNCHANGED_TARGET_TOLERANCE)

    def orderedJoints(self, arm_pose: dict[str, float]) -> np.ndarray:
        """Joints the pose leaves out stay at the angle they were last sent."""
        return np.array([arm_pose.get(name, self.joints[f"{name}.pos"]) for name in self.arm_joint_names])

    def moveArm(self, dt: float) -> None:
        if self.isTravelling() and isProfileResting(self.arm):
            self.followTravel(dt)
            return
        super().moveArm(dt)
        if self.isTravelling():
            self.travel = replace(self.travel, position=self.armJoints())

    def followTravel(self, dt: float) -> None:
        self.travel = self.waitForArm(advanceProfile(self.travel, TRAVEL_LIMITS, dt), dt)
        arm_targets = self.keyedJoints(self.travel.position)
        self.streamJoints(self.withGripper(arm_targets))
        if isProfileResting(self.travel) and self.isAlreadyCommanded(arm_targets):
            self.anchorCommandedPose()

    def waitForArm(self, travel: ProfileState, dt: float) -> ProfileState:
        steps = travel.position - self.armJoints()
        share = self.feasibleShare(steps, dt)
        if share == 1.0:
            return travel
        return replace(travel, position=self.armJoints() + steps * share, velocity=steps * share / dt)

    def keyedJoints(self, arm_joints: np.ndarray) -> dict[str, float]:
        return dict(zip(self.arm_joint_keys, arm_joints.tolist()))

    def solveArmTargets(self) -> dict[str, float]:
        if not self.is_following:
            return {}
        return {f"{name}.pos": angle for name, angle in solvePosture(self.arm.position, self.geometry).items()}

    def followTargets(self, targets: dict[str, float], dt: float) -> None:
        if self.isAlreadyCommanded(targets):
            return
        steps = stackPositions(targets, self.arm_joint_names) - self.armJoints()
        paced_joints = self.armJoints() + steps * self.feasibleShare(steps, dt)
        self.streamJoints({**targets, **self.keyedJoints(paced_joints)})

    def feasibleShare(self, steps: np.ndarray, dt: float) -> float:
        """The robot would clip commands too far ahead of the arm joint by joint, which bends the arm into postures
        nobody asked for. So the command waits for the arm instead. It never starts over from where the arm is:
        the arm sags a little under its weight, and would sink further with every such start."""
        leads = self.armJoints() - self.measuredArmJoints()
        return min(
            shareWithinSpeed(steps, self.args.max_joint_speed_deg_s * dt),
            shareWithinLead(steps, leads, self.args.max_relative_joint_deg),
        )

    def measuredArmJoints(self) -> np.ndarray:
        return stackPositions(readJointPositions(self.robot), self.arm_joint_names)
