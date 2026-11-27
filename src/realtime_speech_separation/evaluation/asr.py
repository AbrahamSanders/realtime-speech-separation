"""Transcribe full evaluation channels with Whisper and count reference ASR edits."""

import tempfile
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .reporting import content_digest
from .types import TokenCounts, TokenErrorResult, Transcript

MODEL_NAME = "large-v3-turbo"
MODEL_FILENAME = f"ggml-{MODEL_NAME}.bin"
MODEL_SHA256 = "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69"
CHARACTER_TOKEN_LANGUAGES = frozenset({"bo", "ja", "km", "lo", "my", "th", "yue", "zh"})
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


def _verify_model(path: Path) -> None:
    """Reject missing or unexpected model bytes before passing them to native code."""
    if not path.is_file():
        raise RuntimeError(f"Missing Whisper model at {path}. See README Whisper setup or --asr_model_path.")
    if content_digest(path) != MODEL_SHA256:
        raise RuntimeError(f"Unexpected Whisper model checksum at {path}. See README Whisper setup.")


def _cached_model() -> Path:
    """Use pywhispercpp's named downloader and publish verified bytes to its cache."""
    from pywhispercpp.constants import MODELS_DIR
    from pywhispercpp.utils import download_model

    path = MODELS_DIR / MODEL_FILENAME
    if path.is_file() and content_digest(path) == MODEL_SHA256:
        return path.resolve()

    # The binding writes directly to the download path. Stage downloads so the
    # shared cache only exposes complete models, including on concurrent runs.
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=MODELS_DIR, prefix=".download-") as staging:
            filename = download_model(MODEL_NAME, download_dir=staging)
            downloaded = Path(filename)
            _verify_model(downloaded)
            downloaded.replace(path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"Cannot cache Whisper model at {path}: {exc}. Use --asr_model_path for a local copy."
        ) from exc
    return path.resolve()


class WhisperAsr:
    """Reuse one CPU large-v3-turbo model within a sequential evaluation run."""

    def __init__(self, model_path: Path | None, language: str | None) -> None:
        """Resolve a verified F16 model and load the optional backends."""
        if model_path is not None:
            model_path = model_path.expanduser().resolve()
            _verify_model(model_path)

        try:
            from jiwer import process_characters, process_words
            from pywhispercpp.model import Model
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Install the Whisper and JiWER runtimes with the eval extra: {exc}") from exc

        self._languages = frozenset(Model.available_languages())
        self._language = language.strip().lower() if language is not None else None
        if self._language is not None and self._language not in self._languages:
            raise RuntimeError(f"Unsupported --asr_language code: {language!r}")
        if model_path is None:
            model_path = _cached_model()
        self._model = Model(str(model_path), **MODEL_OPTIONS)
        self.model_digest = MODEL_SHA256
        self._process_words = process_words
        self._process_characters = process_characters
        self.backend_version = version("pywhispercpp")
        self.versions = {"jiwer": version("jiwer")}
        self.parameters = {
            "recognizer": "pywhispercpp.model.Model",
            "model": MODEL_FILENAME,
            "quantization": "f16",
            "model_options": MODEL_OPTIONS,
            "decode_options": DECODE_OPTIONS,
            "language_policy": "reference_channel",
            "language_override": self._language,
            "language_detection_offset_ms": LANGUAGE_DETECTION_OFFSET_MS,
            "normalizer": "nfc_lowercase_delete_unicode_punctuation_whitespace_v1",
            "unicode_version": unicodedata.unidata_version,
            "character_token_languages": sorted(CHARACTER_TOKEN_LANGUAGES),
            "character_tokenization": "jiwer_default_unicode_code_points_with_spaces",
            "word_tokenization": "whitespace",
            "comparison": "agreement_with_reference_asr",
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

    def score(self, reference: Transcript, separated: Transcript) -> TokenErrorResult:
        """Align a transcript pair with tokenization selected by its reference language."""
        language = reference.language
        assert language is not None
        if language in CHARACTER_TOKEN_LANGUAGES:
            process, token_type = self._process_characters, "character"
        else:
            process, token_type = self._process_words, "word"
        try:
            edits = process(reference.normalized, separated.normalized)
        except ValueError as exc:
            return TokenErrorResult("failed", reason=f"{token_type}_alignment_error: {exc}")
        reference_count = edits.hits + edits.substitutions + edits.deletions
        counts = TokenCounts(
            edits.substitutions, edits.deletions, edits.insertions, reference_count, token_type, language
        )
        return TokenErrorResult("scored", counts)
