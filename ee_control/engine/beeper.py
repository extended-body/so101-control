"""Short beeps on the speakers, as an answer you can hear without looking at the screen."""

from __future__ import annotations

import numpy as np
import sounddevice

PLAYBACK_RATE_HZ = 48_000
BEEP_S = 0.15
FADE_S = 0.01
"""Without fading in and out, the beep would click."""
VOLUME = 0.2


def playBeep(pitch_hz: float) -> None:
    """Start a beep and return without waiting for its end. Broken speakers cost the beep, not the session."""
    try:
        sounddevice.play(synthesizeBeep(pitch_hz), PLAYBACK_RATE_HZ)
    except sounddevice.PortAudioError as error:
        print(f"Cannot beep: {error}")


def synthesizeBeep(pitch_hz: float) -> np.ndarray:
    times = np.arange(round(PLAYBACK_RATE_HZ * BEEP_S)) / PLAYBACK_RATE_HZ
    fade = np.clip(np.minimum(times, BEEP_S - times) / FADE_S, 0.0, 1.0)
    return (VOLUME * fade * np.sin(2.0 * np.pi * pitch_hz * times)).astype(np.float32)
