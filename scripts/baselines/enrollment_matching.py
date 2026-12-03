"""Assign the enrollment-matched channel of a duplex baseline WAV to the left."""

import json
from importlib.metadata import version
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from realtime_speech_separation.evaluation.audio import EVALUATION_SAMPLE_RATE
from realtime_speech_separation.evaluation.speaker import MODEL_REVISION, WeSpeaker

_RESAMPLER = "soxr_hq"


def enrollment_matching_log_path(wav_path: Path) -> Path:
    """Return the enrollment matching log path beside a separated WAV."""
    return wav_path.with_name(f"{wav_path.stem}_enroll_matching.json")


class EnrollmentMatcher:
    """Use one CPU WeSpeaker session to match whole channels for duplex baselines."""

    def __init__(self) -> None:
        """Load the pinned WeSpeaker export and collect the settings used for matching."""
        self._speaker = WeSpeaker(device="cpu")
        self.settings = {
            "model_revision": MODEL_REVISION,
            "model_sha256": self._speaker.model_digest,
            "backend_versions": self._speaker.versions,
            "embedding": {
                key: value
                for key, value in self._speaker.parameters.items()
                if key not in ("min_active_samples", "reference_average")
            },
            "resampler": _RESAMPLER,
            "audio_versions": {
                **{name: version(name) for name in ("librosa", "soxr", "soundfile")},
                "libsndfile": sf.__libsndfile_version__,
            },
            "embedding_audio": "whole_channel",
            "enrollment_downmix": "channel_mean",
            "silence": "all_zero_samples",
            "tie_break": "left",
        }

    def _unit_embedding(
        self, samples: NDArray[np.float32] | NDArray[np.float64], sample_rate: int, label: str
    ) -> NDArray[np.float64] | None:
        """Embed a whole mono channel or return None for exact digital silence."""
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError(f"{label} has empty or nonfinite audio")
        if not np.any(samples):
            return None
        waveform = np.ascontiguousarray(samples, dtype=np.float32)
        if sample_rate != EVALUATION_SAMPLE_RATE:
            waveform = librosa.resample(
                waveform, orig_sr=sample_rate, target_sr=EVALUATION_SAMPLE_RATE, res_type=_RESAMPLER
            )
        frame_ms = self._speaker.parameters["fbank"]["frame_length"]
        if waveform.size < frame_ms * EVALUATION_SAMPLE_RATE // 1000:
            raise ValueError(f"{label} is shorter than one {frame_ms} ms WeSpeaker analysis frame")
        embedding, status, reason = self._speaker(waveform)
        if embedding is None or status != "scored":
            raise RuntimeError(f"Cannot embed {label}: {reason or status}")
        norm = np.linalg.norm(embedding)
        return embedding / norm

    def match(self, separated_wav: Path, enrollment: Path) -> None:
        """Match a raw stereo WAV in place and record scores in original channel order.

        Raise on unreadable or unusable audio, two silent channels, or embedding
        errors. Swapping preserves the WAV's sample rate, frame count and subtype.
        """
        info = sf.info(separated_wav)
        if info.channels != 2 or info.format not in ("WAV", "WAVEX", "RF64"):
            raise ValueError(f"Expected a two-channel WAV at {separated_wav}")
        # Keep the precision of PCM32 and double-precision samples when swapping channels.
        dtype = np.float64 if info.subtype in ("PCM_32", "DOUBLE") else np.float32
        samples, rate = librosa.load(separated_wav, sr=None, mono=False, dtype=dtype)

        # Embed the full enrollment and each original channel using the same frontend.
        enrollment_mono, enrollment_rate = librosa.load(enrollment, sr=None, mono=True, dtype=np.float32)
        target = self._unit_embedding(enrollment_mono, enrollment_rate, f"enrollment {enrollment}")
        if target is None:
            raise ValueError(f"Enrollment is silent: {enrollment}")
        scores = {}
        for channel, name in enumerate(("left", "right")):
            embedding = self._unit_embedding(samples[channel], rate, f"{name} channel of {separated_wav}")
            cosine = None if embedding is None else np.dot(target, embedding)
            scores[name] = None if cosine is None else float(np.clip(cosine, -1.0, 1.0))

        left, right = scores["left"], scores["right"]
        if left is None and right is None:
            raise ValueError(f"Both output channels are silent: {separated_wav}")
        swapped = right is not None and (left is None or right > left)
        record = {
            "cosine_scores": scores,
            "selected_original_channel": "right" if swapped else "left",
            "swapped": swapped,
        }

        # Record completion only after the WAV has its final channel order.
        matching_log = enrollment_matching_log_path(separated_wav)
        if swapped:
            stereo = samples[::-1].T
            sf.write(separated_wav, stereo, rate, format=info.format, subtype=info.subtype)
        try:
            matching_log.write_text(json.dumps(record, indent=4, allow_nan=False) + "\n", encoding="utf-8")
        except OSError:
            matching_log.unlink(missing_ok=True)
            raise
