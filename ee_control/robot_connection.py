"""Connecting to the SO101 follower arm and its kinematic model."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from typing import Iterator

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from ee_control.engine.kinematics import initializeKinematics

CONNECT_ATTEMPTS = 3


@contextmanager
def connectedArm(args: argparse.Namespace) -> Iterator[tuple[SO101Follower, RobotKinematics]]:
    """Yield the connected robot and its kinematics, which are loaded first: no motor is energized if they fail."""
    robot = createRobot(args)
    kinematics = initializeKinematics(args.urdf_path.expanduser(), list(robot.bus.motors))
    with connectedRobot(robot, args):
        yield robot, kinematics


@contextmanager
def connectedRobot(robot: SO101Follower, args: argparse.Namespace) -> Iterator[None]:
    """Disconnect however the session ends."""
    print(f"Connecting to SO101 on {args.port}")
    connectPatiently(robot, calibrate=not args.connect_without_calibration)
    try:
        yield
    finally:
        robot.disconnect()
        print("Disconnected.")


def createRobot(args: argparse.Namespace) -> SO101Follower:
    return SO101Follower(
        SO101FollowerConfig(
            port=args.port,
            id=args.id,
            max_relative_target=args.max_relative_joint_deg,
            use_degrees=True,
        )
    )


def connectPatiently(robot: SO101Follower, calibrate: bool, attempts: int = CONNECT_ATTEMPTS) -> None:
    """Start over when a motor's reply gets garbled: lerobot sets the motors up without retrying, so a
    single glitch, likeliest as their torque comes on, would end the session."""
    try:
        robot.connect(calibrate=calibrate)
    except ConnectionError as error:
        is_port_open = robot.is_connected
        releaseMotors(robot)
        if not is_port_open or attempts <= 1:
            raise
        print(f"Connecting again, a motor did not answer properly: {error}")
        connectPatiently(robot, calibrate, attempts - 1)


def releaseMotors(robot: SO101Follower) -> None:
    """Leave no motor energized after a setup that stopped halfway."""
    if robot.is_connected:
        robot.disconnect()
