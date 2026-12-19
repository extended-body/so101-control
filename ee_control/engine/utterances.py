"""Cutting a microphone stream into utterances: stretches of sound that end with a short silence.

Long speech, or noise that never lets silence in, is also handed over while it lasts, so a word
said in the middle of it is not missed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from ee_control.engine.microphone import BLOCK_S

LEAD_IN_BLOCKS = round(0.2 / BLOCK_S)
"""Blocks kept from before the sound got loud: soft consonants such as the s of "stop" start there."""
END_SILENCE_BLOCKS = round(0.3 / BLOCK_S)
PREVIEW_BLOCKS = round(0.5 / BLOCK_S)
MAX_BLOCKS = round(4.0 / BLOCK_S)


@dataclass(frozen=True)
class Utterance:
    samples: np.ndarray
    is_finished: bool
    """False for a preview of speech that is still going on."""


@dataclass(frozen=True)
class SpeechBuffer:
    """The blocks of the current utterance or, before it starts, the last ones of the silence."""

    blocks: tuple[np.ndarray, ...] = ()
    spoken_blocks: int = 0
    """Blocks since the utterance started; 0 during silence."""
    quiet_blocks: int = 0
    """Quiet blocks in a row at the end of the utterance."""


def segmentSpeech(blocks: Iterable[np.ndarray], speech_level: float) -> Iterator[Utterance]:
    buffer = SpeechBuffer()
    for block in blocks:
        buffer = extendBuffer(buffer, block, measureLevel(block) >= speech_level)
        is_finished = buffer.quiet_blocks >= END_SILENCE_BLOCKS
        if is_finished or isPreviewDue(buffer):
            yield Utterance(np.concatenate(buffer.blocks), is_finished)
        if is_finished:
            buffer = SpeechBuffer()


def extendBuffer(buffer: SpeechBuffer, block: np.ndarray, is_loud: bool) -> SpeechBuffer:
    blocks = (*buffer.blocks, block)
    is_silence = buffer.spoken_blocks == 0 and not is_loud
    if is_silence:
        return SpeechBuffer(blocks[-LEAD_IN_BLOCKS:])
    return SpeechBuffer(
        blocks=blocks[-MAX_BLOCKS:],
        spoken_blocks=buffer.spoken_blocks + 1,
        quiet_blocks=0 if is_loud else buffer.quiet_blocks + 1,
    )


def isPreviewDue(buffer: SpeechBuffer) -> bool:
    return buffer.spoken_blocks > 0 and buffer.spoken_blocks % PREVIEW_BLOCKS == 0


def measureLevel(samples: np.ndarray) -> float:
    """Root mean square of the samples, whose full scale is 1."""
    return float(np.sqrt(np.mean(np.square(samples))))
