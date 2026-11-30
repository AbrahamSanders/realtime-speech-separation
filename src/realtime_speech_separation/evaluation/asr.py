"""Transcribe full evaluation channels with Whisper."""

import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .reporting import content_digest
from .types import Transcript

DEFAULT_ASR_MODEL_NAME = "large-v3-turbo"
LANGUAGE_DETECTION_OFFSET_MS = 0
MODEL_OPTIONS = {"params_sampling_strategy": 0, "context_params": {"use_gpu": False, "flash_attn": False}}
DECODE_OPTIONS = {
    "offset_ms": 0,
    "duration_ms": 0,
    "translate": False,
    "detect_language": False,
    "no_context": True,
    "initial_prompt": "",
    "prompt_tokens": None,
    "carry_initial_prompt": False,
    "greedy": {"best_of": 1},
    "temperature": 0.0,
    "temperature_inc": 0.0,
    "vad": False,
    "print_progress": False,
}


class AsrBackendError(RuntimeError):
    """A channel's language detection or transcription failed."""


def normalize_transcript(text: str) -> str:
    """Apply protocol NFC, lowercase, punctuation deletion, and whitespace folding."""
    lowered = unicodedata.normalize("NFC", text).lower()
    without_punctuation = "".join(char for char in lowered if not unicodedata.category(char).startswith("P"))
    return " ".join(without_punctuation.split())


class WhisperAsr:
    """Reuse one CPU Whisper model within a sequential evaluation run."""

    def __init__(self, model_name: str, language: str | None) -> None:
        """Load a named pywhispercpp model and fingerprint its resolved file."""
        try:
            from pywhispercpp.constants import AVAILABLE_MODELS
            from pywhispercpp.model import Model
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Install the Whisper runtime with the eval extra: {exc}") from exc

        if model_name not in AVAILABLE_MODELS:
            raise RuntimeError(
                f"Unsupported --asr_model_name {model_name!r}. Choose from {', '.join(AVAILABLE_MODELS)}."
            )

        self._languages = frozenset(Model.available_languages())
        language_override = language.strip().lower() if language is not None else None
        if language_override is not None and language_override not in self._languages:
            raise RuntimeError(f"Unsupported --asr_language code: {language!r}")

        # English-only model names keep the .en suffix before any quantization suffix.
        english_only = model_name.partition("-")[0].endswith(".en")
        if english_only and language_override not in (None, "en"):
            raise RuntimeError(f"Whisper model {model_name!r} requires --asr_language en when a language is specified.")
        self._language = "en" if english_only else language_override

        self._model = Model(model_name, **MODEL_OPTIONS)
        model_path = Path(self._model.model_path)
        self.model_filename = model_path.name
        self.model_digest = content_digest(model_path)
        self.backend_version = version("pywhispercpp")
        self.parameters = {
            "recognizer": "pywhispercpp.model.Model",
            "model": model_name,
            "model_options": MODEL_OPTIONS,
            "decode_options": DECODE_OPTIONS,
            "language_policy": "english_only" if english_only else "reference_channel",
            "language_override": language_override,
            "language_detection_offset_ms": LANGUAGE_DETECTION_OFFSET_MS,
            "normalizer": "nfc_lowercase_delete_unicode_punctuation_whitespace_v1",
            "unicode_version": unicodedata.unidata_version,
        }

    def transcribe_reference(self, samples: NDArray[np.float32]) -> Transcript:
        """Detect language from the full 16 kHz mono reference, then transcribe it."""
        waveform = np.ascontiguousarray(samples, dtype=np.float32)
        language = self._language
        if language is None:
            try:
                (language, probability), _ = self._model.auto_detect_language(
                    waveform, offset_ms=LANGUAGE_DETECTION_OFFSET_MS
                )
            except RuntimeError as exc:
                raise AsrBackendError(f"language_detection_error: {exc}") from exc
            # In 1.5.1 a negative native status can select a Python list entry with zero probability.
            if language not in self._languages or not 0 < probability <= 1:
                raise AsrBackendError("language_detection_error: Whisper returned no valid language probability")
        return self._transcribe(waveform, language)

    def _transcribe(self, waveform: NDArray[np.float32], language: str) -> Transcript:
        """Transcribe one contiguous 16 kHz mono float32 channel with fresh settings."""
        # Model.transcribe retains overrides between calls, so reapply the language and prompt settings.
        try:
            segments = self._model.transcribe(waveform, language=language, **DECODE_OPTIONS)
        except RuntimeError as exc:
            raise AsrBackendError(f"transcription_error: {exc}") from exc
        raw = " ".join(segment.text for segment in segments)
        normalized = normalize_transcript(raw)
        return Transcript(raw, normalized, language)

    def transcribe_separated(self, samples: NDArray[np.float32], language: str) -> Transcript:
        """Transcribe a full 16 kHz mono estimate in its paired reference language."""
        waveform = np.ascontiguousarray(samples, dtype=np.float32)
        return self._transcribe(waveform, language)
