"""Speech to text with Distil-Whisper, downloaded from Hugging Face on first use and run on this machine.

Whisper always encodes a 30 s window, however short the speech, and that takes most of its time.
Spoken commands last a second or two, so the encoder is cut down to a much shorter window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from ee_control.engine.microphone import SAMPLE_RATE_HZ

MODEL_REPO = "distil-whisper/distil-large-v3.5"
LANGUAGE = "en"
WINDOW_S = 10
ENCODER_POSITIONS_PER_S = 50
MAX_TRANSCRIPT_TOKENS = 48


@dataclass(frozen=True)
class SpeechRecognizer:
    model: WhisperForConditionalGeneration
    processor: WhisperProcessor
    watched_tokens: tuple[int, ...]
    """The tokens that spell the watched word at the start of a transcript."""


@dataclass(frozen=True)
class Transcript:
    text: str
    watched_word_probability: float
    """How likely the speech starts with the watched word, even if the text settled on another one."""


def loadSpeechRecognizer(watched_word: str) -> SpeechRecognizer:
    device = pickDevice()
    print(f"Loading {MODEL_REPO} on {device}")
    transformers.logging.set_verbosity_error()
    processor = WhisperProcessor.from_pretrained(MODEL_REPO)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_REPO, dtype=pickPrecision(device))
    shortenWindow(model)
    recognizer = SpeechRecognizer(model.to(device).eval(), processor, findWordTokens(processor, watched_word))
    warmUp(recognizer)
    return recognizer


def pickDevice() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pickPrecision(device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return torch.float16


def shortenWindow(model: WhisperForConditionalGeneration) -> None:
    """Keep only the encoder positions of the first WINDOW_S seconds."""
    position_count = WINDOW_S * ENCODER_POSITIONS_PER_S
    encoder = model.model.encoder
    kept_positions = encoder.embed_positions.weight[:position_count].detach().clone()
    encoder.embed_positions = torch.nn.Embedding.from_pretrained(kept_positions, freeze=True)
    encoder.config.max_source_positions = position_count
    model.config.max_source_positions = position_count


def findWordTokens(processor: WhisperProcessor, word: str) -> tuple[int, ...]:
    spellings = (word, word.title(), f" {word}", f" {word.title()}")
    encodings = [processor.tokenizer.encode(spelling, add_special_tokens=False) for spelling in spellings]
    return tuple(encoding[0] for encoding in encodings if len(encoding) == 1)


def warmUp(recognizer: SpeechRecognizer) -> None:
    """The first inference compiles GPU kernels: get it over with before a spoken word has to wait for it."""
    transcribe(recognizer, np.zeros(SAMPLE_RATE_HZ, dtype=np.float32))


def transcribe(recognizer: SpeechRecognizer, samples: np.ndarray) -> Transcript:
    with torch.inference_mode():
        output = recognizer.model.generate(
            extractFeatures(recognizer, samples),
            language=LANGUAGE,
            task="transcribe",
            max_new_tokens=MAX_TRANSCRIPT_TOKENS,
            return_dict_in_generate=True,
            output_scores=True,
        )
    first_word_probabilities = output.scores[0][0].float().softmax(dim=-1)
    return Transcript(
        text=recognizer.processor.decode(output.sequences[0], skip_special_tokens=True).strip(),
        watched_word_probability=float(first_word_probabilities[list(recognizer.watched_tokens)].sum()),
    )


def extractFeatures(recognizer: SpeechRecognizer, samples: np.ndarray) -> torch.Tensor:
    """The spectrogram of the samples, padded with silence to the length of the encoder window."""
    extracted = recognizer.processor.feature_extractor(
        samples,
        sampling_rate=SAMPLE_RATE_HZ,
        padding="max_length",
        max_length=WINDOW_S * SAMPLE_RATE_HZ,
        truncation=True,
        return_tensors="pt",
    )
    return extracted.input_features.to(recognizer.model.device, recognizer.model.dtype)
