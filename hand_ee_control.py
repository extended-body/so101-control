#!/usr/bin/env python3
"""Hand-tracking end-effector control for a LeRobot SO101 follower arm.

A small vision-language model (LFM2.5-VL-450M-Hand-Analysis, downloaded from Hugging Face and run by
llama-server on this machine) finds your hand in the webcam image and tells whether it is open; optical
flow keeps up with it between the model's answers. The gripper follows your hand: the image is a window
onto a 2D plane in front of the arm, and the gripper goes where your palm is in it. With no hand in
sight it rests. An open hand opens the gripper partway, a fist closes it. Saying "link" raises the arm
to middle height, gripper pointing down without turning it, and makes it follow the hand; saying "stop"
folds it, as heard by Distil-Whisper (also run on this machine). A window shows the webcam with the
followed hand, its state and where the gripper is.

Options, all of them optional, each followed by its default value if it has one:

Arm connection
  --port                         Serial port of the arm. Default: PORT in .env.
  --id                           LeRobot robot id, which names the calibration file to use. Default: ROBOT_ID in .env.
  --urdf-path                    Robot description (URDF) the arm's geometry is read from.
                                 Default: SO101/so101_new_calib.urdf.
  --connect-without-calibration  Skip the calibration step; only for an arm that is already calibrated.

Following the hand
  --plane yz                     Plane the gripper moves in. yz: screen right/up is -Y/+Z; xy: -Y/+X.
  --image-width-m 0.55           Width in front of the arm, in meters, that the webcam image stands for.
                                 Larger moves the gripper farther for the same hand movement.
  --min-height-m 0.03            Lowest the hand can take the gripper above the table the base stands on,
                                 in meters. The jaws reach 6 mm lower.
  --max-distance-m 0             Farthest the hand can take the gripper from where it was raised to, in
                                 meters; 0 for no limit.
  --smoothing-s 0.06             Time over which the gripper eases after the hand, in seconds. Higher is
                                 calmer but trails more.
  --hand-timeout-s 0.8           How long, in seconds, the hand may go undetected before the gripper rests.

Motion limits
  --max-speed-m-s 0.25           Top speed of the gripper through space, in m/s.
  --max-accel-m-s2 1.5           How hard it speeds up and brakes, in m/s^2.
  --max-joint-speed-deg-s 150    Top speed of any joint, in deg/s; beyond it the whole arm slows down.
  --max-relative-joint-deg 10    How far ahead of the arm the motors may be commanded, in degrees. Higher
                                 trails the hand less but pushes harder against an obstacle.
  --control-hz 50                Commands sent to the motors per second.

Opening and closing the gripper (0 is closed, 100 fully open)
  --open-hand-gripper 50         Opening for an open hand.
  --closed-hand-gripper 0        Opening for a fist.
  --gripper-confirmations 2      Detections in a row that must agree before the gripper opens or closes.
  --gripper-speed 100            Top speed, in units of opening per second.
  --gripper-accel 500            How hard it speeds up and brakes, in units of opening per second squared.

Webcam and hand model
  --camera-index 0               Which webcam to use, as numbered by OpenCV.
  --inference-width 640          Width in pixels that whole webcam frames are shrunk to for the model.
  --server-port 8001             Port for the llama-server this script starts.
  --server-url                   Use a llama-server that is already running instead of starting one.

Voice
  --microphone-index             Which microphone to use; without it, the system default.
  --speech-level 0.01            Loudness that counts as speech (full scale is 1). Raise it if background
                                 noise sets it off.
"""

from __future__ import annotations

import argparse
import queue
from typing import ContextManager

import cv2
import numpy as np
from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SO101Follower

from ee_control.cli_arguments import addArmArguments, addGripperMotionArguments, addMotionArguments
from ee_control.engine.llama_server import existingLlamaServer, runningLlamaServer
from ee_control.engine.microphone import openedMicrophone
from ee_control.engine.pose_text import printPose
from ee_control.engine.speech_recognizer import SpeechRecognizer, loadSpeechRecognizer
from ee_control.engine.webcam import openedWebcam
from ee_control.hand_arguments import (
    addDetectorArguments,
    addHandArguments,
    addHandGripperArguments,
    addMappingArguments,
    addVoiceArguments,
    raiseMotionDefaults,
)
from ee_control.hand_jogging import printControls, runHandJogging
from ee_control.position_follower import PositionFollower
from ee_control.robot_connection import connectedArm
from ee_control.script_session import SAFETY_REMINDER, runScript
from ee_control.voice_switch import ENGAGE_WORD, STOP_WORD


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    addArmArguments(parser)
    addMotionArguments(parser)
    addGripperMotionArguments(parser)
    addHandArguments(parser)
    addHandGripperArguments(parser)
    addMappingArguments(parser)
    addDetectorArguments(parser)
    addVoiceArguments(parser)
    raiseMotionDefaults(parser)
    return parser.parse_args()


def detectorServer(args: argparse.Namespace) -> ContextManager[str]:
    if args.server_url:
        return existingLlamaServer(args.server_url.rstrip("/"))
    return runningLlamaServer(args.server_port)


def runSession(
    robot: SO101Follower,
    kinematics: RobotKinematics,
    camera: cv2.VideoCapture,
    microphone_blocks: queue.SimpleQueue[np.ndarray],
    recognizer: SpeechRecognizer,
    server_url: str,
    args: argparse.Namespace,
) -> None:
    print(f'Connected. Say "{ENGAGE_WORD}" to raise the arm and make it follow your hand, "{STOP_WORD}" to fold it.')
    print(SAFETY_REMINDER)
    jogger = PositionFollower(robot, kinematics, args)
    printControls(args)
    printPose("Start pose", jogger.commandedPose())
    runHandJogging(jogger, camera, microphone_blocks, recognizer, server_url, args)


def main() -> None:
    args = parseArgs()
    recognizer = loadSpeechRecognizer(watched_word=STOP_WORD)
    with (
        detectorServer(args) as server_url,
        openedWebcam(args.camera_index) as camera,
        openedMicrophone(args.microphone_index) as microphone_blocks,
        connectedArm(args) as (robot, kinematics),
    ):
        runSession(robot, kinematics, camera, microphone_blocks, recognizer, server_url, args)


if __name__ == "__main__":
    runScript(main)
