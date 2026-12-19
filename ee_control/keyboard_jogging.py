"""Keyboard front end: keypresses become end-effector jogging commands."""

from __future__ import annotations

import argparse

import numpy as np
from readchar import key

from ee_control.arm_motion import resetHoldPose
from ee_control.engine.pacing import fixedRateTicks
from ee_control.engine.terminal_keys import keypressMode, readPendingKeys
from ee_control.engine.workspace import CONTROL_FRAME_DESCRIPTIONS
from ee_control.jogger import EndEffectorJogger

QUIT_KEYS = ("q", "Q", key.ESC)
HOLD_KEYS = ("h", "H")
INFO_KEYS = ("i", "I")
ARM_DIRECTIONS = {
    key.UP: (1.0, 0.0, 0.0),
    key.DOWN: (-1.0, 0.0, 0.0),
    key.LEFT: (0.0, 1.0, 0.0),
    key.RIGHT: (0.0, -1.0, 0.0),
    "w": (0.0, 0.0, 1.0),
    "W": (0.0, 0.0, 1.0),
    "s": (0.0, 0.0, -1.0),
    "S": (0.0, 0.0, -1.0),
}
GRIPPER_DIRECTIONS = {"o": 1.0, "O": 1.0, "p": -1.0, "P": -1.0}


def runKeyboardJogging(jogger: EndEffectorJogger, args: argparse.Namespace) -> None:
    period_s = 1.0 / args.control_hz
    with keypressMode() as keyboard:
        for _ in fixedRateTicks(period_s):
            pressed_keys = readPendingKeys(keyboard)
            if any(pressed_key in QUIT_KEYS for pressed_key in pressed_keys):
                print("Stopping.")
                return
            for pressed_key in pressed_keys:
                handleKey(jogger, pressed_key, args)
            jogger.tick(period_s)


def handleKey(jogger: EndEffectorJogger, pressed_key: str, args: argparse.Namespace) -> None:
    if pressed_key in HOLD_KEYS:
        resetHoldPose(jogger)
        return
    if pressed_key in INFO_KEYS:
        jogger.printPoses()
        return
    if pressed_key in ARM_DIRECTIONS:
        jogger.nudgeArm(np.array(ARM_DIRECTIONS[pressed_key]) * args.step_m)
        return
    if pressed_key in GRIPPER_DIRECTIONS:
        jogger.nudgeGripper(GRIPPER_DIRECTIONS[pressed_key] * args.step_gripper)


def printControls(args: argparse.Namespace) -> None:
    step_mm = args.step_m * 1000
    print()
    print("Controls (tap a key for one step, hold it to move continuously)")
    print(f"  Control frame     : {args.control_frame} ({CONTROL_FRAME_DESCRIPTIONS[args.control_frame]})")
    print(f"  Arrow up/down     : move end effector +X/-X by {step_mm:.1f} mm per keypress in that frame")
    print(f"  Arrow left/right  : move end effector +Y/-Y by {step_mm:.1f} mm per keypress in that frame")
    print(f"  w / s             : move end effector +Z/-Z by {step_mm:.1f} mm per keypress in that frame")
    print(f"  o / p             : open / close gripper by {args.step_gripper:.1f} (0=closed, 100=open)")
    print(f"  Motion limits     : {args.max_speed_m_s * 1000:.0f} mm/s, {args.max_accel_m_s2:.2f} m/s^2")
    print("  i                 : print current and desired end-effector frames")
    print("  h                 : reset hold pose/workspace center to current pose")
    print("  q or Esc          : quit")
    print()
