"""The steering hand's state drives the gripper: an open hand opens it partway, a fist closes it.

The gripper moves only when the confirmed state changes. Once the hand no longer steers, the state is
forgotten, so steering again applies whatever the hand is doing then.
"""

from __future__ import annotations

import argparse

from ee_control.engine.hand_detector import OPEN_HAND
from ee_control.hand_channels import HandChannels
from ee_control.position_follower import PositionFollower


def followHandState(
    jogger: PositionFollower, channels: HandChannels, followed_state: str | None, args: argparse.Namespace
) -> str | None:
    """Move the gripper if the confirmed hand state changed; return the state the gripper now follows."""
    hand_state = channels.hand_states.read()
    if not channels.isHandSteering():
        return None
    if hand_state is None or hand_state == followed_state:
        return followed_state
    jogger.moveGripperTo(gripperOpening(hand_state, args))
    print(f"Hand {hand_state}: gripper to {gripperOpening(hand_state, args):.0f}")
    return hand_state


def gripperOpening(hand_state: str, args: argparse.Namespace) -> float:
    if hand_state == OPEN_HAND:
        return args.open_hand_gripper
    return args.closed_hand_gripper
