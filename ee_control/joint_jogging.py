"""Keyboard front end: keypresses select a joint and step it."""

from __future__ import annotations

import argparse

from readchar import key, readkey

from ee_control.joint_stepper import JointStepper

QUIT_KEYS = ("q", "Q", key.ESC)
INFO_KEYS = ("p", "P")
HOLD_KEYS = ("h", "H")
SELECTION_SHIFTS = {"[": -1, "]": 1}
STEP_DIRECTIONS = {key.UP: 1, "w": 1, "W": 1, "+": 1, key.DOWN: -1, "s": -1, "S": -1, "-": -1}


def runJointJogging(stepper: JointStepper) -> None:
    while True:
        pressed_key = readkey()
        if pressed_key in QUIT_KEYS:
            print("Stopping.")
            return
        handleKey(stepper, pressed_key)


def handleKey(stepper: JointStepper, pressed_key: str) -> None:
    joint_indexes = {str(index + 1): index for index in range(len(stepper.joint_names))}

    if pressed_key in INFO_KEYS:
        showMeasuredPositions(stepper)
        return
    if pressed_key in HOLD_KEYS:
        resetHeldPositions(stepper)
        return
    if pressed_key in SELECTION_SHIFTS:
        showSelectedJoint(stepper, stepper.selected + SELECTION_SHIFTS[pressed_key])
        return
    if pressed_key in joint_indexes:
        showSelectedJoint(stepper, joint_indexes[pressed_key])
        return
    if pressed_key in STEP_DIRECTIONS:
        stepper.stepSelectedJoint(STEP_DIRECTIONS[pressed_key])


def showSelectedJoint(stepper: JointStepper, index: int) -> None:
    stepper.selectJoint(index)
    stepper.printStatus()


def showMeasuredPositions(stepper: JointStepper) -> None:
    stepper.measurePositions()
    stepper.printStatus()


def resetHeldPositions(stepper: JointStepper) -> None:
    stepper.holdMeasuredPositions()
    print("Hold pose reset to current joint positions.")
    stepper.printStatus()


def printControls(joint_names: list[str], args: argparse.Namespace) -> None:
    labels = [f"{number} {name}" for number, name in enumerate(joint_names, start=1)]
    print()
    print("Controls")
    print("  1–6               : select joint")
    print("    {:<16}{:<17}{}".format(*labels[:3]))
    print("    {:<16}{:<17}{}".format(*labels[3:]))
    print("  [ / ]             : previous / next joint")
    print(f"  Up / Down, w / s  : move selected joint (+/- {args.step_deg}° or ±{args.step_gripper} gripper)")
    print("  + / -             : same as Up / Down")
    print("  p                 : print current joint positions")
    print("  h                 : reset hold pose to current joint positions")
    print("  q or Esc          : quit")
    print()
