"""Moving the arm joint by joint: each step takes the selected joint a fixed amount further.

A step starts from where the joint was last sent, not from where it is, and the other joints are sent
their last position again, so that the arm does not sag a little more with every step.
"""

from __future__ import annotations

import argparse
import time

from lerobot.robots.so_follower import SO101Follower

from ee_control.engine.joint_limits import computeCalibratedLimitsDeg
from ee_control.engine.joint_positions import GRIPPER_CLOSED, GRIPPER_JOINT, GRIPPER_OPEN, readJointPositions
from ee_control.engine.ramped_action import sendRampedAction

LIMIT_WARNING_MARGIN_DEG = 5.0
MIN_STEP = 1e-3
MIN_MOVEMENT = 0.5
"""A joint that moved less than this after a step is reported as stuck."""


class JointStepper:
    def __init__(self, robot: SO101Follower, args: argparse.Namespace):
        self.robot = robot
        self.args = args
        self.joint_names = list(robot.bus.motors)
        self.selected = 0
        self.holdMeasuredPositions()

    def holdMeasuredPositions(self) -> None:
        self.measurePositions()
        self.held_positions = self.positions.copy()

    def measurePositions(self) -> None:
        self.positions = readJointPositions(self.robot)

    def selectJoint(self, index: int) -> None:
        self.selected = index % len(self.joint_names)

    def stepSelectedJoint(self, direction: int) -> None:
        name = self.joint_names[self.selected]
        position_key = f"{name}.pos"
        goal = self.limitedGoal(name, direction)

        self.measurePositions()
        if abs(goal - self.held_positions[position_key]) < MIN_STEP:
            self.reportLimit(name)
            return
        previous_position = self.positions[position_key]
        self.holdSentPosition(position_key, goal)
        time.sleep(self.args.settle_s)
        self.measurePositions()
        self.reportMovement(name, previous_position)

    def limitedGoal(self, name: str, direction: int) -> float:
        step = self.args.step_gripper if name == GRIPPER_JOINT else self.args.step_deg
        lower, upper = self.jointLimits(name)
        return max(lower, min(upper, self.held_positions[f"{name}.pos"] + direction * step))

    def jointLimits(self, name: str) -> tuple[float, float]:
        if name == GRIPPER_JOINT:
            return GRIPPER_CLOSED, GRIPPER_OPEN
        return computeCalibratedLimitsDeg(self.robot, name)

    def holdSentPosition(self, position_key: str, goal: float) -> None:
        target_positions = {**self.held_positions, position_key: goal}
        sent_positions = sendRampedAction(
            self.robot, self.held_positions, target_positions, self.args.ramp_steps, self.args.ramp_s
        )
        self.held_positions[position_key] = float(sent_positions[position_key])

    def reportLimit(self, name: str) -> None:
        lower, upper = self.jointLimits(name)
        if name == GRIPPER_JOINT:
            return
        print(
            f"{name} already at limit ({self.held_positions[f'{name}.pos']:+.1f}°, "
            f"range [{lower:+.1f}, {upper:+.1f}]). "
            "Move the other direction or recalibrate."
        )

    def reportMovement(self, name: str, previous_position: float) -> None:
        position = self.positions[f"{name}.pos"]
        sent_position = self.held_positions[f"{name}.pos"]
        if abs(position - previous_position) < MIN_MOVEMENT:
            print(
                f"WARNING: {name} did not move "
                f"(present={previous_position:+.1f}, sent={sent_position:+.1f}, actual={position:+.1f}). "
                f"Check wiring/motor {self.robot.bus.motors[name].id} or recalibrate with: "
                "lerobot-calibrate --robot.type=so101_follower --robot.port=... --robot.id=my_so101"
            )
            return
        print(f"moved {name}: {previous_position:+.1f} -> {position:+.1f} (sent {sent_position:+.1f})")

    def printStatus(self) -> None:
        print("  ".join(self.describeJoint(index, name) for index, name in enumerate(self.joint_names)))

    def describeJoint(self, index: int, name: str) -> str:
        position = self.positions[f"{name}.pos"]
        marker = ">" if index == self.selected else " "
        if name == GRIPPER_JOINT:
            return f"{marker}{index + 1}:{name}={position:+.1f}"
        warning = " [LIMIT]" if self.isNearLimit(name) else ""
        return f"{marker}{index + 1}:{name}={position:+.1f}°{warning}"

    def isNearLimit(self, name: str) -> bool:
        lower, upper = self.jointLimits(name)
        position = self.positions[f"{name}.pos"]
        return min(position - lower, upper - position) < LIMIT_WARNING_MARGIN_DEG
