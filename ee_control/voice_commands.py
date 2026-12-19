"""What the spoken words make the arm do: "link" raises it to middle height, gripper pointing down,
where the hand takes over; "stop" takes it away from the hand and folds it."""

from __future__ import annotations

from ee_control.arm_poses import FOLDED_ARM, READY_ARM
from ee_control.engine.joint_positions import GRIPPER_CLOSED
from ee_control.hand_channels import HandChannels
from ee_control.position_follower import PositionFollower
from ee_control.voice_switch import ENGAGE_WORD, STOP_WORD


def obeyCommand(jogger: PositionFollower, command: str, channels: HandChannels) -> None:
    if command == STOP_WORD:
        foldArm(jogger, channels)
        return
    if command == ENGAGE_WORD:
        raiseArm(jogger, channels)


def foldArm(jogger: PositionFollower, channels: HandChannels) -> None:
    """One spoken "stop" is often heard twice, so a fold already under way is left alone."""
    channels.engaged.clear()
    if jogger.isHeadingTo(FOLDED_ARM):
        return
    jogger.travelTo(FOLDED_ARM)
    jogger.moveGripperTo(GRIPPER_CLOSED)
    print("Stopped: folding the arm, hand motion is ignored.")


def raiseArm(jogger: PositionFollower, channels: HandChannels) -> None:
    channels.engaged.set()
    jogger.travelTo(READY_ARM)
    print("Engaged: raising the arm to middle height, then it follows your hand.")
