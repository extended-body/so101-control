"""Local TCP front end: an external process moves the end effector with one command per line.

A direction keeps the arm stepping that way until another command, a timeout or a disconnection stops it.
Every command gets a one-line response.
"""

from __future__ import annotations

import argparse
import select
import socket
import time

import numpy as np

from ee_control.stepper import EndEffectorStepper

COMMAND_HOST = "127.0.0.1"
DIRECTIONS = {"left": np.array([0.0, 1.0, 0.0]), "right": np.array([0.0, -1.0, 0.0])}
REST = "rest"
SUPPORTED_COMMANDS = (*DIRECTIONS, REST)
REST_POLL_S = 0.05
RECEIVE_SIZE_BYTES = 4096


class CommandLink:
    """The connection to one external process, and the command of it that is being carried out."""

    def __init__(self, connection: socket.socket):
        self.connection = connection
        self.is_open = True
        self.unfinished_line = b""
        self.active_command = REST
        self.last_command_time = time.monotonic()

    def obeyNewCommands(self) -> None:
        for command in filter(None, self.receiveCommands()):
            self.obeyCommand(command)
            if not self.is_open:
                return

    def receiveCommands(self) -> list[str]:
        """Wait a little for commands while at rest; while moving, only look for them between two steps.

        Bytes that are no text are replaced, which makes the command an unsupported one: the process gets an
        error response, and the arm does not drop because of them.
        """
        poll_s = REST_POLL_S if self.active_command == REST else 0.0
        readable, _, _ = select.select([self.connection], [], [], poll_s)
        if not readable:
            return []
        incoming_data = self.receiveData()
        self.is_open = bool(incoming_data)
        *lines, self.unfinished_line = (self.unfinished_line + incoming_data).split(b"\n")
        return [line.decode("utf-8", errors="replace").strip().lower() for line in lines]

    def receiveData(self) -> bytes:
        """Nothing means that the process hung up."""
        try:
            return self.connection.recv(RECEIVE_SIZE_BYTES)
        except (BrokenPipeError, ConnectionResetError):
            return b""

    def obeyCommand(self, command: str) -> None:
        print(f"Received {command!r}", flush=True)
        if command not in SUPPORTED_COMMANDS:
            self.respond(f"error: expected 'left', 'right', or 'rest', received {command!r}\n")
            return
        self.active_command = command
        self.last_command_time = time.monotonic()
        self.respond("ok\n")

    def respond(self, response: str) -> None:
        try:
            self.connection.sendall(response.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError):
            print("External process disconnected before the response was sent.", flush=True)
            self.is_open = False

    def restAfterTimeout(self, timeout_s: float) -> None:
        if self.active_command == REST or timeout_s <= 0:
            return
        if time.monotonic() - self.last_command_time < timeout_s:
            return
        print("Command timed out; stopping movement.", flush=True)
        self.active_command = REST


def serveCommands(stepper: EndEffectorStepper, args: argparse.Namespace) -> None:
    with socket.create_server((COMMAND_HOST, args.command_port)) as command_server:
        print(f"Waiting for commands on {COMMAND_HOST}:{args.command_port}...", flush=True)
        while True:
            connection, _ = command_server.accept()
            with connection:
                carryOutCommands(stepper, CommandLink(connection), args.command_timeout_s)


def carryOutCommands(stepper: EndEffectorStepper, link: CommandLink, timeout_s: float) -> None:
    link.obeyNewCommands()
    while link.is_open:
        link.restAfterTimeout(timeout_s)
        if link.active_command != REST:
            stepper.step(DIRECTIONS[link.active_command])
        link.obeyNewCommands()
    print("External process disconnected; arm returned to rest.", flush=True)


def printControls(args: argparse.Namespace) -> None:
    print()
    print("External controls")
    print(f"  Listening on  : {COMMAND_HOST}:{args.command_port} (local processes only)")
    print("  Protocol      : one UTF-8 command per line; one response per command")
    print(f"  Control frame : {args.control_frame}")
    print(f"  left / right  : continuously step +Y / -Y by {args.step_m * 1000:.1f} mm")
    print("  rest          : stop issuing new movement steps")
    print(f"  Command timeout: {args.command_timeout_s} s (0 disables)")
    print("  Ctrl+C        : disconnect and quit")
    print()
