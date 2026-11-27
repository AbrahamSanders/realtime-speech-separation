"""Exercise the ASR adapter with a fake binding and opt-in native transcription."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from realtime_speech_separation.evaluation import asr
from realtime_speech_separation.evaluation.types import TokenCounts, Transcript


@pytest.fixture
def whisper_runtime(tmp_path, monkeypatch):
    """Inject fake optional modules and an asset with a matching checksum."""
    path = tmp_path / asr.MODEL_FILENAME
    path.write_bytes(b"test-model")
    monkeypatch.setattr(asr, "MODEL_SHA256", hashlib.sha256(b"test-model").hexdigest())
    monkeypatch.setattr(asr, "version", lambda name: f"test-{name}")
    state = SimpleNamespace(path=path, detections=[], decodes=[], edits=[], downloads=[], probability=0.8)

    class Model:
        """Simulate the binding's persistent decode parameters and stripped segments."""

        def __init__(self, model, **options):
            """Record the model path and CPU settings."""
            state.loaded = (model, options)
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

    def download_model(name, download_dir):
        """Simulate the binding's named download in the provided directory."""
        state.downloads.append(name)
        downloaded = Path(download_dir) / asr.MODEL_FILENAME
        downloaded.write_bytes(state.path.read_bytes())
        return str(downloaded)

    state.cache_dir = tmp_path / "cache"
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", SimpleNamespace(Model=Model))
    monkeypatch.setitem(sys.modules, "pywhispercpp.constants", SimpleNamespace(MODELS_DIR=state.cache_dir))
    monkeypatch.setitem(sys.modules, "pywhispercpp.utils", SimpleNamespace(download_model=download_model))
    monkeypatch.setitem(
        sys.modules, "jiwer", SimpleNamespace(process_words=process_words, process_characters=process_characters)
    )
    return state


def test_adapter_uses_full_contiguous_channels_and_resets_decode_settings(whisper_runtime):
    """Use only reference detections, reapply decode settings, and keep raw segment text."""
    state = whisper_runtime
    adapter = asr.WhisperAsr(state.path, None)
    assert state.loaded == (
        str(state.path),
        {"params_sampling_strategy": 0, "context_params": {"use_gpu": False, "flash_attn": False}},
    )
    channels = np.arange(32000, dtype=np.float64).reshape(-1, 2)
    for channel in (0, 1):
        reference = adapter.transcribe_reference(channels[:, channel])
        separated = adapter.transcribe_separated(channels[:, 1 - channel], reference.language)
        assert adapter.score(reference, separated).counts == TokenCounts(0, 0, 0, 2, "word", reference.language)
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
    adapter = asr.WhisperAsr(state.path, " JA ")
    reference = adapter.transcribe_reference(waveform)
    separated = adapter.transcribe_separated(waveform, reference.language)
    assert separated.language == "ja"
    assert adapter.parameters["language_override"] == "ja"
    assert adapter.score(reference, separated).counts == TokenCounts(0, 0, 0, 7, "character", "ja")
    assert state.edits == [("character", "one two", "one two")]
    assert not state.detections
    with pytest.raises(RuntimeError, match="Unsupported --asr_language"):
        asr.WhisperAsr(state.path, "invalid")
    state.probability = 0.0
    with pytest.raises(asr.AsrBackendError, match="language_detection_error"):
        asr.WhisperAsr(state.path, None).transcribe_reference(waveform)


def test_named_download_validates_and_reuses_native_cache(whisper_runtime):
    """Publish only a complete artifact and reuse it without another download."""
    state = whisper_runtime
    cache_path = state.cache_dir / asr.MODEL_FILENAME
    asr.WhisperAsr(None, None)
    assert cache_path.read_bytes() == b"test-model"
    assert state.loaded[0] == str(cache_path)
    asr.WhisperAsr(None, None)
    assert state.downloads == [asr.MODEL_NAME]

    cache_path.write_bytes(b"partial")
    asr.WhisperAsr(None, None)
    assert cache_path.read_bytes() == b"test-model"
    assert state.downloads == [asr.MODEL_NAME] * 2

    cache_path.unlink()
    state.path.write_bytes(b"corrupt download")
    with pytest.raises(RuntimeError, match="Unexpected Whisper model checksum"):
        asr.WhisperAsr(None, None)
    assert not list(state.cache_dir.iterdir())


def test_transcript_normalization():
    """Apply NFC and lowercase, delete Unicode punctuation, and preserve symbols."""
    assert asr.normalize_transcript("  CAFE\u0301 — CAN’T、\tA-B\nＹ！ + 💡\u00a0例。 ") == "café cant ab ｙ + 💡 例"


def test_jiwer_counts_known_pairs():
    """Check JiWER 4 edit counts with ordinary and empty transcripts when installed."""
    jiwer = pytest.importorskip("jiwer", exc_type=ImportError)
    adapter = asr.WhisperAsr.__new__(asr.WhisperAsr)
    adapter._process_words = jiwer.process_words
    adapter._process_characters = jiwer.process_characters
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
        result = adapter.score(reference_text, hypothesis_text)
        assert result.status == "scored"
        assert result.counts == expected


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_ASR") != "1", reason="requires local large-v3-turbo and JFK audio")
def test_native_large_v3_turbo():
    """Verify the released binding's CPU language detection and repeatable speech decode."""
    assets = Path(os.environ["RTSS_ASR_TEST_ASSETS"])
    waveform, rate = sf.read(assets / "jfk.wav", dtype="float32")
    assert rate == 16000
    adapter = asr.WhisperAsr(assets / asr.MODEL_FILENAME, None)
    reference = adapter.transcribe_reference(waveform)
    assert reference.language == "en"
    assert "what your country can do for you" in reference.normalized
    separated = adapter.transcribe_separated(waveform, reference.language)
    assert separated == reference
    assert adapter.score(reference, separated).counts == TokenCounts(
        0, 0, 0, len(reference.normalized.split()), "word", "en"
    )
