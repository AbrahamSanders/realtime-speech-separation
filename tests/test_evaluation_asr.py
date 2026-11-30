"""Exercise the ASR adapter with a fake binding and opt-in native transcription."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from realtime_speech_separation.evaluation import asr, metrics
from realtime_speech_separation.evaluation.types import TokenCounts, Transcript


@pytest.fixture
def whisper_runtime(tmp_path, monkeypatch):
    """Inject a fake binding with a resolved model file."""
    path = tmp_path / "resolved-model.bin"
    path.write_bytes(b"test-model")
    monkeypatch.setattr(asr, "version", lambda name: f"test-{name}")
    monkeypatch.setattr(metrics, "version", lambda name: f"test-{name}")
    state = SimpleNamespace(path=path, detections=[], decodes=[], edits=[], probability=0.8)

    class Model:
        """Simulate the binding's persistent decode parameters and stripped segments."""

        def __init__(self, model, **options):
            """Record the requested name and CPU settings, then expose the resolved path."""
            state.loaded = (model, options)
            self.model_path = str(state.path)
            self.settings = {}

        @staticmethod
        def available_languages():
            """Offer two recognizable language codes."""
            return ["en", "fr", "ja"]

        def auto_detect_language(self, waveform, offset_ms):
            """Report a reference language from the waveform marker."""
            assert waveform.ndim == 1 and waveform.dtype == np.float32 and waveform.flags.c_contiguous
            state.detections.append((waveform.copy(), offset_ms))
            language = "en" if waveform[0] == 0 else "fr"
            return (language, np.float32(state.probability)), {language: state.probability}

        def transcribe(self, waveform, **settings):
            """Retain overrides between calls and return two segments."""
            assert waveform.ndim == 1 and waveform.dtype == np.float32 and waveform.flags.c_contiguous
            self.settings.update(settings)
            state.decodes.append((waveform.copy(), self.settings.copy()))
            self.settings.update(language="stale", no_context=False, initial_prompt="stale", prompt_tokens=[5])
            return [SimpleNamespace(text="One!"), SimpleNamespace(text="Two.")]

    def process_words(reference, separated):
        """Capture normalized text and return deterministic edit counts."""
        state.edits.append(("word", reference, separated))
        return SimpleNamespace(hits=2, substitutions=0, deletions=0, insertions=0)

    def process_characters(reference, separated):
        """Return the character counts for the model's fixed transcript."""
        assert reference == separated == "one two"
        state.edits.append(("character", reference, separated))
        return SimpleNamespace(hits=7, substitutions=0, deletions=0, insertions=0)

    monkeypatch.setitem(sys.modules, "pywhispercpp.model", SimpleNamespace(Model=Model))
    monkeypatch.setitem(
        sys.modules,
        "pywhispercpp.constants",
        SimpleNamespace(AVAILABLE_MODELS=[asr.DEFAULT_ASR_MODEL_NAME, "base.en", "base.en-q5_1"]),
    )
    monkeypatch.setitem(
        sys.modules, "jiwer", SimpleNamespace(process_words=process_words, process_characters=process_characters)
    )
    return state


def test_adapter_uses_full_contiguous_channels_and_resets_decode_settings(whisper_runtime):
    """Use only reference detections, reapply decode settings, and keep raw segment text."""
    state = whisper_runtime
    adapter = asr.WhisperAsr(asr.DEFAULT_ASR_MODEL_NAME, None)
    score = metrics.Ter()
    assert state.loaded == (
        asr.DEFAULT_ASR_MODEL_NAME,
        {"params_sampling_strategy": 0, "context_params": {"use_gpu": False, "flash_attn": False}},
    )
    channels = np.arange(32000, dtype=np.float64).reshape(-1, 2)
    for channel in (0, 1):
        reference = adapter.transcribe_reference(channels[:, channel])
        separated = adapter.transcribe_separated(channels[:, 1 - channel], reference.language)
        assert score(reference, separated).counts == TokenCounts(0, 0, 0, 2, "word", reference.language)
        assert separated == reference
    for index, (waveform, offset) in enumerate(state.detections):
        np.testing.assert_array_equal(waveform, channels[:, index])
        assert offset == 0
    assert len(state.detections) == 2
    expected = [(0, "en"), (1, "en"), (1, "fr"), (0, "fr")]
    for (waveform, settings), (channel, language) in zip(state.decodes, expected, strict=True):
        np.testing.assert_array_equal(waveform, channels[:, channel])
        assert settings == {"language": language, **asr.DECODE_OPTIONS}
    assert state.edits == [("word", "one two", "one two")] * 2
    assert reference == Transcript("One! Two.", "one two", "fr")


def test_override_and_invalid_detection(whisper_runtime):
    """Validate overrides before decoding and reject a silent native detection failure."""
    state = whisper_runtime
    waveform = np.zeros(16000, dtype=np.float32)
    adapter = asr.WhisperAsr(asr.DEFAULT_ASR_MODEL_NAME, " JA ")
    reference = adapter.transcribe_reference(waveform)
    separated = adapter.transcribe_separated(waveform, reference.language)
    assert separated.language == "ja"
    assert adapter.parameters["language_override"] == "ja"
    score = metrics.Ter()
    assert score(reference, separated).counts == TokenCounts(0, 0, 0, 7, "character", "ja")
    assert state.edits == [("character", "one two", "one two")]
    assert not state.detections
    with pytest.raises(RuntimeError, match="Unsupported --asr_language"):
        asr.WhisperAsr(asr.DEFAULT_ASR_MODEL_NAME, "invalid")
    state.probability = 0.0
    with pytest.raises(asr.AsrBackendError, match="language_detection_error"):
        asr.WhisperAsr(asr.DEFAULT_ASR_MODEL_NAME, None).transcribe_reference(waveform)


def test_fingerprints_the_file_resolved_by_the_binding(whisper_runtime):
    """Hash current bytes at the binding's path even when the requested name stays the same."""
    state = whisper_runtime
    for payload in (b"test-model", b"updated-model"):
        state.path.write_bytes(payload)
        adapter = asr.WhisperAsr("base.en", None)
        assert state.loaded[0] == adapter.parameters["model"] == "base.en"
        assert adapter.model_filename == state.path.name
        assert adapter.model_digest == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("name", ["base.en", "base.en-q5_1"])
def test_english_only_models_use_english_without_detection(whisper_runtime, name):
    """Use English for .en model variants and reject conflicting language overrides."""
    adapter = asr.WhisperAsr(name, None)
    waveform = np.ones(16000, dtype=np.float32)
    reference = adapter.transcribe_reference(waveform)
    assert reference.language == "en"
    assert adapter.parameters["language_policy"] == "english_only"
    assert not whisper_runtime.detections
    with pytest.raises(RuntimeError, match="requires --asr_language en"):
        asr.WhisperAsr(name, "fr")


def test_transcript_normalization():
    """Apply NFC and lowercase, delete Unicode punctuation, and preserve symbols."""
    assert asr.normalize_transcript("  CAFE\u0301 — CAN’T、\tA-B\nＹ！ + 💡\u00a0例。 ") == "café cant ab ｙ + 💡 例"


def test_jiwer_counts_known_pairs():
    """Check JiWER 4 edit counts with ordinary and empty transcripts when installed."""
    pytest.importorskip("jiwer", exc_type=ImportError)
    score = metrics.Ter()
    for reference, hypothesis, expected in (
        ("one. A B C", "one X B", TokenCounts(1, 1, 0, 4, "word", "en")),
        ("", "One two.", TokenCounts(0, 0, 2, 0, "word", "en")),
        ("one two", "", TokenCounts(0, 2, 0, 2, "word", "en")),
        ("", "", TokenCounts(0, 0, 0, 0, "word", "en")),
        ("CAFE\u0301 ! 🧪", "café🧪", TokenCounts(0, 1, 0, 6, "character", "ja")),
        ("你好！", "你们", TokenCounts(1, 0, 0, 2, "character", "zh")),
        ("", "あ い", TokenCounts(0, 0, 3, 0, "character", "ja")),
        ("あ い", "", TokenCounts(0, 3, 0, 3, "character", "ja")),
        ("", "", TokenCounts(0, 0, 0, 0, "character", "ja")),
    ):
        reference_text = Transcript(reference, asr.normalize_transcript(reference), expected.language)
        hypothesis_text = Transcript(hypothesis, asr.normalize_transcript(hypothesis), expected.language)
        result = score(reference_text, hypothesis_text)
        assert result.status == "scored"
        assert result.counts == expected


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_ASR") != "1", reason="requires local large-v3-turbo and JFK audio")
def test_native_large_v3_turbo(monkeypatch):
    """Verify the released binding's CPU language detection and repeatable speech decode."""
    from pywhispercpp import utils

    assets = Path(os.environ["RTSS_ASR_TEST_ASSETS"])
    monkeypatch.setattr(utils, "MODELS_DIR", assets)
    waveform, rate = sf.read(assets / "jfk.wav", dtype="float32")
    assert rate == 16000
    adapter = asr.WhisperAsr(asr.DEFAULT_ASR_MODEL_NAME, None)
    reference = adapter.transcribe_reference(waveform)
    assert reference.language == "en"
    assert "what your country can do for you" in reference.normalized
    separated = adapter.transcribe_separated(waveform, reference.language)
    assert separated == reference
    score = metrics.Ter()
    assert score(reference, separated).counts == TokenCounts(0, 0, 0, len(reference.normalized.split()), "word", "en")
