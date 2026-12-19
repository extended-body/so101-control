"""Microphone capture as a queue of short mono sample blocks."""

from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import sounddevice

SAMPLE_RATE_HZ = 16_000
BLOCK_S = 0.05
FIRST_SOUND_TIMEOUT_S = 3.0
BLOCK_TIMEOUT_S = 1.0


@contextmanager
def openedMicrophone(device_index: int | None) -> Iterator[queue.SimpleQueue[np.ndarray]]:
    """Yield the queue that fills with blocks while the microphone is open; None is the system default."""
    blocks: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()

    def enqueueBlock(samples: np.ndarray, *_stream_info: Any) -> None:
        blocks.put(samples[:, 0].copy())

    with sounddevice.InputStream(
        samplerate=SAMPLE_RATE_HZ,
        blocksize=round(SAMPLE_RATE_HZ * BLOCK_S),
        device=device_index,
        channels=1,
        dtype="float32",
        callback=enqueueBlock,
    ):
        requireSound(blocks)
        yield blocks


def requireSound(blocks: queue.SimpleQueue[np.ndarray]) -> None:
    """macOS feeds pure zeros to apps without microphone access: refuse them, or "stop" would go unheard."""
    deadline = time.monotonic() + FIRST_SOUND_TIMEOUT_S
    while not np.any(nextBlock(blocks)):
        if time.monotonic() > deadline:
            raise RuntimeError(
                "The microphone delivers only silence. Unmute it and, on macOS, allow microphone access for "
                "this terminal app in System Settings > Privacy & Security > Microphone."
            )


def readBlocks(blocks: queue.SimpleQueue[np.ndarray], stop: threading.Event) -> Iterator[np.ndarray]:
    while not stop.is_set():
        yield nextBlock(blocks)


def nextBlock(blocks: queue.SimpleQueue[np.ndarray]) -> np.ndarray:
    try:
        return blocks.get(timeout=BLOCK_TIMEOUT_S)
    except queue.Empty:
        raise RuntimeError("The microphone stopped delivering audio.") from None
