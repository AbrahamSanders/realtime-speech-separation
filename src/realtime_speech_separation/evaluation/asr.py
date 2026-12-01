"""Transcribe full evaluation channels with Whisper."""

from __future__ import annotations

import logging
import re
import unicodedata
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .reporting import content_digest
from .types import Transcript

if TYPE_CHECKING:
    import torch
    from pywhispercpp.model import Model

logger = logging.getLogger(__name__)

DEFAULT_ASR_MODEL_NAME = "large-v3-turbo"
LANGUAGE_DETECTION_OFFSET_MS = 0
_CUDA_SETUP = (
    "Install a CUDA build of pywhispercpp with GGML_CUDA=1 following docs/plans/eval_gpu.md, "
    "and check the NVIDIA driver, CUDA libraries, and CUDA_VISIBLE_DEVICES."
)
_CUDA_MODEL_BUFFER = re.compile(r"^whisper_model_load: +CUDA0 +total size = +[0-9.]+ MB$", re.MULTILINE)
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


def _load_cuda_model(model_class: type[Model], model_name: str, model_options: dict) -> Model:
    """Load Whisper on device zero and verify native model and context initialization."""
    error = f"Whisper TER CUDA initialization failed on cuda:0. {_CUDA_SETUP}"
    messages: list[str] = []
    try:
        from _pywhispercpp import whisper_log_set

        # whisper.cpp uses a process-wide callback, so reset it after preflight.
        whisper_log_set(lambda level, message: messages.append(message))
        try:
            model = model_class(model_name, **model_options)
        finally:
            whisper_log_set(None)
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"{error} {exc}") from exc

    diagnostics = "".join(messages)
    logger.debug("Whisper CUDA initialization diagnostics:\n%s", diagnostics)
    # The binding may return a CPU context, or wrap a null context when loading fails.
    if not (
        _CUDA_MODEL_BUFFER.search(diagnostics)
        and "whisper_backend_init_gpu: using CUDA0 backend\n" in diagnostics
        and "whisper_backend_init_gpu: failed to initialize CUDA0 backend" not in diagnostics
        and "whisper_init_state: compute buffer (decode)" in diagnostics
    ):
        raise RuntimeError(f"{error} Native diagnostics did not confirm CUDA model buffers and backend startup.")
    return model


class WhisperAsr:
    """Reuse one Whisper model within a sequential evaluation run."""

    def __init__(self, model_name: str, language: str | None, *, device: str | torch.device = "cpu") -> None:
        """Load a named pywhispercpp model and fingerprint its resolved file."""
        gpu = str(device) == "cuda:0"
        try:
            from pywhispercpp.constants import AVAILABLE_MODELS
            from pywhispercpp.model import Model
        except (ImportError, OSError) as exc:
            setup = _CUDA_SETUP if gpu else "Install the Whisper runtime with the eval extra."
            raise RuntimeError(f"Cannot load the Whisper TER runtime. {setup} {exc}") from exc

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

        context_options = {"use_gpu": gpu, "flash_attn": gpu}
        model_options = {"params_sampling_strategy": 0, "context_params": context_options}
        if gpu:
            context_options["gpu_device"] = 0
            self._model = _load_cuda_model(Model, model_name, model_options)
        else:
            self._model = Model(model_name, **model_options)
        model_path = Path(self._model.model_path)
        self.model_filename = model_path.name
        self.model_digest = content_digest(model_path)
        self.backend_version = version("pywhispercpp")
        self.parameters = {
            "recognizer": "pywhispercpp.model.Model",
            "model": model_name,
            "model_options": model_options,
            "decode_options": DECODE_OPTIONS,
            "language_policy": "english_only" if english_only else "reference_channel",
            "language_override": language_override,
            "language_detection_offset_ms": LANGUAGE_DETECTION_OFFSET_MS,
            "normalizer": "nfc_lowercase_delete_unicode_punctuation_whitespace_v1",
            "unicode_version": unicodedata.unidata_version,
        }
        if gpu:
            self.parameters["device"] = str(device)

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
