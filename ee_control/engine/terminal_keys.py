"""Non-blocking keyboard input from a POSIX terminal."""

from __future__ import annotations

import os
import re
import select
import sys
import termios
import tty
from contextlib import contextmanager
from typing import Iterator, TextIO

KEY_PATTERN = re.compile(r"\x1b\[[0-9;]*[A-Za-z~]|\x1bO[A-Za-z]|.", re.DOTALL)
UNFINISHED_ESCAPE_PATTERN = re.compile(r"\x1b(\[[0-9;]*|O)?\Z")
APPLICATION_CURSOR_PREFIX = "\x1bO"
NORMAL_CURSOR_PREFIX = "\x1b["
ESCAPE_SEQUENCE_WAIT_S = 0.05
READ_SIZE_BYTES = 1024


@contextmanager
def keypressMode(stream: TextIO = sys.stdin) -> Iterator[int]:
    """Deliver keys without Enter or echo; Ctrl+C still raises KeyboardInterrupt."""
    descriptor = stream.fileno()
    saved_attributes = termios.tcgetattr(descriptor)
    tty.setcbreak(descriptor)
    try:
        yield descriptor
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved_attributes)


def readPendingKeys(descriptor: int) -> list[str]:
    text = readAvailableText(descriptor, timeout_s=0.0)
    if UNFINISHED_ESCAPE_PATTERN.search(text):
        text += readAvailableText(descriptor, timeout_s=ESCAPE_SEQUENCE_WAIT_S)
    return [normalizeCursorKey(pressed_key) for pressed_key in KEY_PATTERN.findall(text)]


def readAvailableText(descriptor: int, timeout_s: float) -> str:
    readable, _, _ = select.select([descriptor], [], [], timeout_s)
    if not readable:
        return ""
    return os.read(descriptor, READ_SIZE_BYTES).decode("utf-8", errors="ignore")


def normalizeCursorKey(pressed_key: str) -> str:
    if pressed_key.startswith(APPLICATION_CURSOR_PREFIX):
        return NORMAL_CURSOR_PREFIX + pressed_key[len(APPLICATION_CURSOR_PREFIX):]
    return pressed_key
