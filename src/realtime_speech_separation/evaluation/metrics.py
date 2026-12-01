"""Lazy metric adapters for the evaluation pipeline.

Interval adapters declare their duration threshold in `parameters`. Their
`intrusive` flag indicates whether scoring requires a reference waveform.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .audio import EVALUATION_SAMPLE_RATE
from .model_cache import cache_verified_model
from .onnx_backend import CUDA_PROVIDER, CUDA_SETUP, load_onnxruntime, verify_cuda_session
from .reporting import content_digest
from .speaker import ReferencePrototype, WeSpeaker
from .types import IntervalResultStatus, TokenCounts, TokenErrorResult, Transcript
from .vad import OVERLAP_MIN_ACTIVE_SAMPLES, UTTERANCE_MIN_ACTIVE_SAMPLES

if TYPE_CHECKING:
    import torch

MODEL_QUALITY_MIN_ACTIVE_SAMPLES = 3 * EVALUATION_SAMPLE_RATE
DNSMOS_MODEL_REVISION = "785ab12275d5cf9341c5e946b0eee9f8825ece3b"
DNSMOS_MODEL_URL = f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{DNSMOS_MODEL_REVISION}/DNSMOS/DNSMOS"
DNSMOS_MODEL_DIGESTS = {
    "model_v8.onnx": "9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91",
    "sig_bak_ovr.onnx": "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
}
_DNSMOS_SESSION_LOCK = Lock()
CHARACTER_TOKEN_LANGUAGES = frozenset({"bo", "ja", "km", "lo", "my", "th", "yue", "zh"})


class Ter:
    """Score normalized full-channel transcript pairs with JiWER."""

    def __init__(self) -> None:
        """Load the alignment backend and describe its tokenization settings."""
        try:
            from jiwer import process_characters, process_words
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Install the JiWER runtime with the eval extra: {exc}") from exc
        self._process_words = process_words
        self._process_characters = process_characters
        self.versions = {"jiwer": version("jiwer")}
        self.parameters = {
            "character_token_languages": sorted(CHARACTER_TOKEN_LANGUAGES),
            "character_tokenization": "jiwer_default_unicode_code_points_with_spaces",
            "word_tokenization": "whitespace",
        }

    def __call__(self, reference: Transcript, separated: Transcript) -> TokenErrorResult:
        """Count edits with tokenization selected by the resolved reference language."""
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


@dataclass(frozen=True)
class MetricScore:
    """An adapter outcome without interval bounds, also used for mixture baselines."""

    status: IntervalResultStatus
    value: float | None = None
    reason: str | None = None


def finite_score(value: float) -> MetricScore:
    """Convert backend scalars to ordinary finite floats for strict result JSON."""
    value = float(value)
    if not np.isfinite(value):
        return MetricScore("failed", reason="nonfinite_score")
    return MetricScore("scored", value)


class SpeakerCosine:
    """Score separated utterances against one channel's reference prototype."""

    intrusive: Literal[False] = False

    def __init__(self, extractor: WeSpeaker) -> None:
        """Share the extractor and its resolved settings across channel scorers."""
        self._extractor = extractor
        self._prototype: ReferencePrototype | None = None
        self.parameters = extractor.parameters
        self.versions = extractor.versions

    def with_prototype(self, prototype: ReferencePrototype) -> SpeakerCosine:
        """Bind a channel prototype for scoring while sharing the extractor."""
        scorer = SpeakerCosine(self._extractor)
        scorer._prototype = prototype
        return scorer

    def __call__(self, estimate: NDArray[np.float32]) -> MetricScore:
        """Return raw cosine or the reason an eligible 16 kHz utterance could not score."""
        assert self._prototype is not None
        target = self._prototype.unit_vector
        if target is None:
            outcome = self._prototype.outcome
            status = "failed" if outcome.status == "failed" else "undefined"
            return MetricScore(status, reason=outcome.reason)
        embedding, status, reason = self._extractor(estimate)
        if embedding is None:
            return MetricScore(status, reason=reason)
        unit_embedding = embedding / np.linalg.norm(embedding)
        cosine = np.dot(target, unit_embedding)
        clipped_cosine = np.clip(cosine, -1.0, 1.0)
        return MetricScore("scored", float(clipped_cosine))


def centered_zero_energy(samples: NDArray[np.float32]) -> bool:
    """Test exact centered silence without squaring away quiet nonzero samples.

    Float64 centering avoids rounding a constant float32 channel's mean away
    from its sample value. No positive energy threshold is applied.
    """
    centered = samples.astype(np.float64) - samples.mean(dtype=np.float64)
    has_energy = np.any(centered)
    return not bool(has_energy)


class SiSdr:
    """TorchMetrics functional SI-SDR, receiving (reference, estimate) at 16 kHz.

    Inputs are equal-length mono float32 arrays. Centered zero-energy references
    are ineligible and centered zero-energy estimates are undefined. Runtime
    scoring errors become failed outcomes; unexpected programming errors escape.
    The optional call is injectable for offline tests.
    """

    intrusive: Literal[True] = True

    def __init__(self, call: Callable | None = None, *, device: str | torch.device = "cpu") -> None:
        """Resolve the optional functional runtime and the scoring device once."""
        try:
            import torch

            if call is None:
                from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio

                call = scale_invariant_signal_distortion_ratio
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"SI-SDR initialization failed. Install the eval extra: {exc}") from exc
        self._torch = torch
        self._device = device
        self._call = call
        self.versions = {"torch": str(torch.__version__), "torchmetrics": version("torchmetrics")}
        dtype = "float32"
        self.parameters = {
            "zero_mean": True,
            "dtype": dtype,
            "device": str(device),
            "min_active_samples": OVERLAP_MIN_ACTIVE_SAMPLES,
            "epsilon": float(np.finfo(dtype).eps),
            "epsilon_placement": "projection_numerator_denominator_and_both_energy_sums",
            "centered_zero_energy": "exact_float64_centering_without_positive_cutoff",
        }

    def __call__(self, reference: NDArray[np.float32], estimate: NDArray[np.float32]) -> MetricScore:
        """Preserve undefined silence rather than accepting epsilon placeholders."""
        if centered_zero_energy(reference):
            return MetricScore("ineligible", reason="zero_energy_reference")
        if centered_zero_energy(estimate):
            return MetricScore("undefined", reason="zero_energy_estimate")
        contiguous_reference = np.ascontiguousarray(reference, dtype=self.parameters["dtype"])
        contiguous_estimate = np.ascontiguousarray(estimate, dtype=self.parameters["dtype"])
        try:
            target = self._torch.as_tensor(contiguous_reference, device=self._device)
            prediction = self._torch.as_tensor(contiguous_estimate, device=self._device)
            score = self._call(prediction, target, zero_mean=self.parameters["zero_mean"])
            return finite_score(score)
        except RuntimeError as exc:
            return MetricScore("failed", reason=f"si_sdr_backend_error: {exc}")


class Stoi:
    """Classical pystoi with reference first and no additional signal processing.

    The documented insufficient-STFT-frame warning is ineligible, independently
    of the returned numerical sentinel. Other warnings retain normal handling;
    a genuine zero score is valid. Inputs are equal-length mono float32 arrays.
    """

    intrusive: Literal[True] = True

    def __init__(self, call: Callable | None = None) -> None:
        """Resolve the optional function once; allow injected calls in tests."""
        if call is None:
            from pystoi import stoi

            call = stoi
        self._call = call
        self.versions = {name: version(name) for name in ("pystoi", "scipy", "numpy")}
        self.parameters = {
            "sample_rate": EVALUATION_SAMPLE_RATE,
            "extended": False,
            "min_active_samples": UTTERANCE_MIN_ACTIVE_SAMPLES,
        }

    def __call__(self, reference: NDArray[np.float32], estimate: NDArray[np.float32]) -> MetricScore:
        """Exclude the library's insufficient-speech sentinel using its warning."""
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="Not enough STFT frames.*", category=RuntimeWarning)
                score = self._call(
                    reference, estimate, self.parameters["sample_rate"], extended=self.parameters["extended"]
                )
        except RuntimeWarning as exc:
            if str(exc).startswith("Not enough STFT frames"):
                return MetricScore("ineligible", reason="insufficient_stoi_frames")
            raise
        return finite_score(score)


class Pesq:
    """Wideband PESQ MOS-LQO for aligned mono float32 reference and estimate slices.

    Unusable reference speech and short buffers are ineligible. Native scoring
    errors and nonfinite scores are failed outcomes.
    """

    intrusive: Literal[True] = True

    def __init__(self) -> None:
        """Resolve the PESQ wrapper and its typed errors."""
        import pesq

        self._backend = pesq
        self.versions = {"pesq": version("pesq")}
        self.parameters = {
            "sample_rate": EVALUATION_SAMPLE_RATE,
            "mode": "wb",
            "on_error": "RAISE_EXCEPTION",
            "min_active_samples": UTTERANCE_MIN_ACTIVE_SAMPLES,
        }

    def __call__(self, reference: NDArray[np.float32], estimate: NDArray[np.float32]) -> MetricScore:
        """Score a reference utterance using the wrapper's typed error mode."""
        backend = self._backend
        error_mode = getattr(backend.PesqError, self.parameters["on_error"])
        try:
            score = backend.pesq(
                self.parameters["sample_rate"], reference, estimate, mode=self.parameters["mode"], on_error=error_mode
            )
        except backend.BufferTooShortError:
            return MetricScore("ineligible", reason="pesq_buffer_too_short")
        except backend.NoUtterancesError:
            return MetricScore("ineligible", reason="pesq_no_utterances")
        except backend.PesqError as exc:
            return MetricScore("failed", reason=f"pesq_backend_error: {exc}")
        except ValueError as exc:
            # pesq 0.0.4 tries to decode a native NaN as an integer error code.
            if str(exc) == "cannot convert float NaN to integer":
                return MetricScore("failed", reason="nonfinite_score")
            raise
        return finite_score(score)


class Visqol:
    """ViSQOL speech-mode MOS-LQO through speequal for aligned mono float32 slices.

    The pipeline requires three seconds of detected reference speech. Eligible
    inputs use up to nine seconds of the utterance and half a second of silence
    at each edge. Native scoring errors and nonfinite scores are failed outcomes.
    """

    intrusive: Literal[True] = True

    def __init__(self) -> None:
        """Load the installed CPU binding and its bundled speech model once."""
        try:
            from speequal import visqol
            from speequal.visqol import visqol_lib_py
            from speequal.visqol.pb2 import visqol_config_pb2

            # Register the result protobuf and retrieve the status type installed by the extension.
            import_module("speequal.visqol.pb2.similarity_result_pb2")
            self._status_error = import_module("pybind11_abseil.status").StatusNotOk
        except (ImportError, OSError, TypeError, RuntimeError) as exc:
            raise RuntimeError(
                f"Install the speequal wheel for ViSQOL. See the README's managed install. {exc}"
            ) from exc

        extension = Path(visqol_lib_py.__file__)
        model_name = Path(visqol_lib_py.DefaultSpeechModelFile()).name
        model_path = extension.parent / "model" / model_name
        self.model_digest = content_digest(model_path)
        self.versions = {name: version(name) for name in ("speequal", "protobuf")}
        self.parameters = {
            "sample_rate": EVALUATION_SAMPLE_RATE,
            "mode": "speech",
            "use_lattice_model": True,
            "search_window_radius": 60,
            "min_active_samples": MODEL_QUALITY_MIN_ACTIVE_SAMPLES,
            "max_span_samples": 9 * EVALUATION_SAMPLE_RATE,
            "edge_padding_samples": EVALUATION_SAMPLE_RATE // 2,
            "dtype": "float64",
            "extension_sha256": content_digest(extension),
        }
        upstream_revision = getattr(visqol, "UPSTREAM_COMMIT", None)
        if upstream_revision is not None:
            self.parameters["upstream_revision"] = upstream_revision

        # Configure the bundled model once for reuse across all utterances.
        config = visqol_config_pb2.VisqolConfig()
        config.audio.sample_rate = self.parameters["sample_rate"]
        config.options.use_speech_scoring = self.parameters["mode"] == "speech"
        config.options.use_lattice_model = self.parameters["use_lattice_model"]
        config.options.svr_model_path = str(model_path)
        config.options.search_window_radius = self.parameters["search_window_radius"]
        self._api = visqol_lib_py.VisqolApi()
        try:
            self._api.Create(config)
        except self._status_error as exc:
            raise RuntimeError(f"ViSQOL could not initialize its speech model: {exc}") from exc
        except TypeError as exc:
            raise RuntimeError(
                f"ViSQOL could not read its configuration with the installed speequal and Protobuf versions: {exc}"
            ) from exc

    def __call__(self, reference: NDArray[np.float32], estimate: NDArray[np.float32]) -> MetricScore:
        """Score the same padded utterance prefix in both signals, reference first."""
        if min(reference.size, estimate.size) < self.parameters["min_active_samples"]:
            return MetricScore("ineligible", reason="visqol_buffer_too_short")
        # Trim both signals at the same sample and put identical silence around them.
        span = self.parameters["max_span_samples"]
        padding = self.parameters["edge_padding_samples"]
        dtype = self.parameters["dtype"]
        reference_prefix = np.ascontiguousarray(reference[:span], dtype=dtype)
        estimate_prefix = np.ascontiguousarray(estimate[:span], dtype=dtype)
        padded_reference = np.pad(reference_prefix, padding)
        padded_estimate = np.pad(estimate_prefix, padding)
        try:
            result = self._api.Measure(padded_reference, padded_estimate)
        except (self._status_error, RuntimeError, IndexError) as exc:
            return MetricScore("failed", reason=f"visqol_backend_error: {exc}")
        return finite_score(result.moslqo)


class DnsmosP808:
    """TorchMetrics DNSMOS-P.808 for nonempty mono float32 separated utterances.

    The pipeline requires three seconds of detected separated speech. TorchMetrics
    extends short inputs and averages their internal window scores. Native
    scoring failures and nonfinite P.808 scores are failed outcomes.
    """

    intrusive: Literal[False] = False

    def __init__(self, *, device: str | torch.device = "cpu") -> None:
        """Provision both verified assets and preload their TorchMetrics sessions."""
        import torch

        self._device = torch.device(device)
        use_cuda = self._device.type == "cuda"
        ort = load_onnxruntime("DNSMOS", cuda=use_cuda)
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
        from torchmetrics.functional.audio import dnsmos

        self._call = dnsmos.deep_noise_suppression_mean_opinion_score
        self._torch = torch
        self._scoring_errors = (
            RuntimeError,
            ort_errors.Fail,
            ort_errors.InvalidArgument,
            ort_errors.RuntimeException,
            ort_errors.EPFail,
        )
        self.versions = {
            "torchmetrics": version("torchmetrics"),
            "onnxruntime": ort.__version__,
            "requests": version("requests"),
        }
        self.parameters = {
            "sample_rate": EVALUATION_SAMPLE_RATE,
            "device": str(self._device),
            "personalized": False,
            "cache_session": True,
            "component": "p808_mos",
            "window_seconds": dnsmos.INPUT_LENGTH,
            "min_active_samples": MODEL_QUALITY_MIN_ACTIVE_SAMPLES,
        }
        self._session_paths = {name: f"{dnsmos.DNSMOS_DIR}/DNSMOS/{name}" for name in DNSMOS_MODEL_DIGESTS}
        self.model_digests = {}
        for name, session_path in self._session_paths.items():
            path = Path(session_path).expanduser()
            url = f"{DNSMOS_MODEL_URL}/{name}"
            try:
                digest = cache_verified_model(url, path, DNSMOS_MODEL_DIGESTS[name])
            except RuntimeError as exc:
                raise RuntimeError(f"Cannot cache DNSMOS model at {path}: {exc}") from exc
            self.model_digests[f"dnsmos/{name}"] = digest

        self._load_session = dnsmos._cached_load_session
        self._load_errors = (
            *self._scoring_errors,
            OSError,
            ort_errors.InvalidProtobuf,
            ort_errors.InvalidGraph,
            ort_errors.NoModel,
            ort_errors.NoSuchFile,
        )
        with _DNSMOS_SESSION_LOCK:
            self._load_session.cache_clear()
            self._preload_sessions()
        if use_cuda:
            self.parameters["provider"] = CUDA_PROVIDER

    def _preload_sessions(self) -> None:
        """Use the functional API's unexpanded paths and session cache keys."""
        use_cuda = self._device.type == "cuda"
        for session_path in self._session_paths.values():
            path = Path(session_path).expanduser()
            try:
                session = self._load_session(session_path, self._device, None)
            except self._load_errors as exc:
                setup = f". {CUDA_SETUP}" if use_cuda else ""
                raise RuntimeError(f"Cannot load DNSMOS model at {path}: {exc}{setup}") from exc
            if use_cuda:
                verify_cuda_session(session, f"DNSMOS model at {path}")

    def __call__(self, estimate: NDArray[np.float32]) -> MetricScore:
        """Score a complete separated utterance at 16 kHz and retain P.808 MOS."""
        if estimate.size < self.parameters["min_active_samples"]:
            return MetricScore("ineligible", reason="dnsmos_buffer_too_short")
        contiguous_estimate = np.ascontiguousarray(estimate)
        prediction = self._torch.from_numpy(contiguous_estimate)
        try:
            with _DNSMOS_SESSION_LOCK:
                # Another pipeline may have cleared the shared TorchMetrics cache.
                if self._device.type == "cuda":
                    self._preload_sessions()
                scores = self._call(
                    prediction,
                    self.parameters["sample_rate"],
                    personalized=self.parameters["personalized"],
                    device=self.parameters["device"],
                    num_threads=None,
                    cache_session=self.parameters["cache_session"],
                )
        except self._scoring_errors as exc:
            return MetricScore("failed", reason=f"dnsmos_backend_error: {exc}")
        components = ("p808_mos", "mos_sig", "mos_bak", "mos_ovr")
        component_index = components.index(self.parameters["component"])
        return finite_score(scores[component_index])
