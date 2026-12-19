"""Voice switch: listens for "link" and "stop", passes them on to the arm control loop and answers with a beep.

The two words are not equally easy to trigger. "stop" counts anywhere in what you say, even before
you finish and, while the arm is engaged, even when Whisper only suspects it. "link" counts only when
it is clearly all you say, so that mentioning it in a sentence moves nothing.
"""

from __future__ import annotations

import queue
import re

import numpy as np

from ee_control.engine.beeper import playBeep
from ee_control.engine.microphone import readBlocks
from ee_control.engine.speech_recognizer import SpeechRecognizer, Transcript, transcribe
from ee_control.engine.thread_handoff import discardQueue
from ee_control.engine.utterances import segmentSpeech
from ee_control.hand_channels import HandChannels

ENGAGE_WORD = "link"
STOP_WORD = "stop"
STOP_PROBABILITY = 0.005
"""Enough suspicion of a "stop" to obey it while engaged. It is low on purpose: a "top" or "store" that folds
the arm is a nuisance, a "stop" misheard as "stock" is a danger."""
BEEP_PITCHES_HZ = {ENGAGE_WORD: 880.0, STOP_WORD: 440.0}
"""The microphone hears the beeps too: in tests Whisper never took these for a command, whatever their loudness."""
WORD_PATTERN = re.compile(r"[a-z']+")


def followVoice(
    channels: HandChannels,
    microphone_blocks: queue.SimpleQueue[np.ndarray],
    recognizer: SpeechRecognizer,
    speech_level: float,
) -> None:
    """Obey what is said from now on: words from before the session started must not engage the arm."""
    beeped_command = None
    discardQueue(microphone_blocks)
    for utterance in segmentSpeech(readBlocks(microphone_blocks, channels.stop), speech_level):
        transcript = transcribe(recognizer, utterance.samples)
        command = findCommand(transcript, utterance.is_finished, channels.engaged.is_set())
        if command is not None:
            channels.commands.put(command)
        beepOnce(command, beeped_command)
        beeped_command = None if utterance.is_finished else command


def beepOnce(command: str | None, beeped_command: str | None) -> None:
    """A word is often recognized several times while you are still speaking: only the first time beeps."""
    if command is None or command == beeped_command:
        return
    playBeep(BEEP_PITCHES_HZ[command])


def findCommand(transcript: Transcript, is_finished: bool, is_engaged: bool) -> str | None:
    words = set(WORD_PATTERN.findall(transcript.text.lower()))
    is_stop_suspected = transcript.watched_word_probability >= STOP_PROBABILITY
    if STOP_WORD in words or (is_engaged and is_stop_suspected):
        return STOP_WORD
    if is_finished and words == {ENGAGE_WORD}:
        return ENGAGE_WORD
    return None
