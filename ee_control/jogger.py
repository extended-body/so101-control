"""Smooth end-effector jogging for the SO101.

Commands nudge a Cartesian goal, the end-effector setpoint walks toward it and IK turns every setpoint into
joint targets. IK steps that cannot be followed smoothly are refused and the arm holds its last commanded
pose instead.
"""

from __future__ import annotations

import numpy as np

from ee_control.arm_motion import ArmMotion
from ee_control.engine.joint_positions import GRIPPER_CLOSED, GRIPPER_OPEN
from ee_control.engine.kinematics import computePose, solveArmPositions
from ee_control.engine.pose_text import formatVector, printPose
from ee_control.engine.trapezoidal_profile import (
    brakingDistance,
    isProfileResting,
    restingProfile,
    retargetProfile,
)
from ee_control.engine.workspace import clampToWorkspace, rotateToBaseFrame

TRACKING_TOLERANCE_M = 0.003
HOLD_REPORT_DISTANCE_M = 0.002


class EndEffectorJogger(ArmMotion):
    def holdMeasuredPose(self) -> None:
        super().holdMeasuredPose()
        self.was_moving = False
        self.reported_hold_position = np.full(3, np.inf)

    def nudgeArm(self, delta: np.ndarray) -> None:
        """The goal may lead the setpoint by one step plus the braking distance, so it stops soon after."""
        delta_base = rotateToBaseFrame(delta, self.args.control_frame, self.commandedPose(), self.anchor_pose)
        goal = clampToWorkspace(self.arm.goal + delta_base, self.anchor_pose, self.args.max_distance_m)
        max_lead = self.args.step_m + brakingDistance(self.arm_limits)
        self.arm = retargetProfile(self.arm, goal, max_lead)

    def nudgeGripper(self, delta: float) -> None:
        max_lead = abs(delta) + brakingDistance(self.gripper_limits)
        goal = np.clip(self.gripper.goal + delta, GRIPPER_CLOSED, GRIPPER_OPEN)
        self.gripper = retargetProfile(self.gripper, goal, max_lead)

    def tick(self, dt: float) -> None:
        super().tick(dt)
        self.reportStop()

    def solveArmTargets(self) -> dict[str, float]:
        return solveArmPositions(self.kinematics, self.joints, self.arm.position, self.args.orientation_weight)

    def followTargets(self, targets: dict[str, float], dt: float) -> None:
        if not self.isSmoothStep(targets, dt):
            self.holdCommandedPose()
            return
        self.streamJoints(targets)

    def isSmoothStep(self, targets: dict[str, float], dt: float) -> bool:
        """Reject IK steps that miss the setpoint or whip a joint, as happens near singularities and limits."""
        max_joint_step_deg = self.args.max_joint_speed_deg_s * dt
        tracking_error_m = np.linalg.norm(computePose(self.kinematics, targets)[:3, 3] - self.arm.position)
        joint_step_deg = max(abs(targets[name] - self.joints[name]) for name in self.arm_joint_keys)
        return tracking_error_m <= TRACKING_TOLERANCE_M and joint_step_deg <= max_joint_step_deg

    def holdCommandedPose(self) -> None:
        held_position = self.commandedPosition()
        is_new_hold = np.linalg.norm(held_position - self.reported_hold_position) > HOLD_REPORT_DISTANCE_M
        self.arm = restingProfile(held_position)
        self.was_moving = False
        if not is_new_hold:
            return
        self.reported_hold_position = held_position
        print(f"Cannot follow smoothly (reach or joint limit); holding at {formatVector(held_position)}")

    def reportStop(self) -> None:
        is_moving = not (isProfileResting(self.arm) and isProfileResting(self.gripper))
        has_just_stopped = self.was_moving and not is_moving
        self.was_moving = is_moving
        if has_just_stopped:
            self.printStopPose()

    def printStopPose(self) -> None:
        print(
            f"at {formatVector(self.arm.position)} "
            f"measured={formatVector(self.measuredPose()[:3, 3])} gripper={self.gripperOpening():.1f}"
        )

    def printPoses(self) -> None:
        printPose("Current measured pose", self.measuredPose())
        printPose("Desired hold pose", self.commandedPose())
        print(f"  gripper={self.gripperOpening():.1f} (0=closed, 100=open)")
