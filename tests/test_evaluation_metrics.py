"""Metric adapter contracts with fake runtimes and opt-in native smoke tests."""

import builtins
import json
import os
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from http.client import IncompleteRead
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from realtime_speech_separation.evaluation import metrics, model_cache
from realtime_speech_separation.evaluation.pipeline import _interval_result
from realtime_speech_separation.evaluation.types import Interval
from realtime_speech_separation.evaluation.vad import overlap_regions, utterance_regions


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ordinary adapter tests free of optional runtime imports."""

    def as_tensor(samples, *, device):
        """Mimic CPU tensor conversion without importing PyTorch."""
        assert device == "cpu"
        return np.asarray(samples)

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(__version__="test", from_numpy=np.asarray, as_tensor=as_tensor)
    )
    monkeypatch.setattr(metrics, "version", lambda name: "test")


def test_si_sdr_argument_order_dtype_and_zero_mean(fake_runtime: None) -> None:
    """The functional API takes prediction first while the adapter takes reference first."""
    reference = np.arange(8, dtype=np.float32)
    estimate = reference[::-1]
    call = Mock(return_value=np.float32(6))
    adapter = metrics.SiSdr(call)
    score = adapter(reference, estimate)
    assert score == metrics.MetricScore("scored", 6.0)
    prediction, target = call.call_args.args
    np.testing.assert_array_equal(prediction, estimate)
    np.testing.assert_array_equal(target, reference)
    assert prediction.dtype == target.dtype == np.float32
    assert prediction.flags.c_contiguous
    assert call.call_args.kwargs == {"zero_mean": True}
    assert adapter.parameters["min_active_samples"] == 3200
    assert adapter.parameters["epsilon"] == 2**-23
    adapter.parameters["zero_mean"] = False
    adapter(reference, estimate)
    assert call.call_args.kwargs == {"zero_mean": False}


def test_si_sdr_places_both_tensors_on_the_resolved_device(fake_runtime: None, monkeypatch) -> None:
    """Both waveforms reach TorchMetrics on the same device as float32 tensors."""
    device = "cuda:0"
    tensor = Mock(side_effect=lambda samples, *, device: samples)
    monkeypatch.setattr(sys.modules["torch"], "as_tensor", tensor)
    call = Mock(return_value=np.float32(6))
    adapter = metrics.SiSdr(call, device=device)
    reference = np.arange(8, dtype=np.float64)
    estimate = reference[::-1]
    assert adapter(reference, estimate) == metrics.MetricScore("scored", 6.0)
    assert adapter.parameters["device"] == device
    assert [conversion.kwargs["device"] for conversion in tensor.call_args_list] == [device, device]
    prediction, target = call.call_args.args
    assert prediction.dtype == target.dtype == np.float32


@pytest.mark.parametrize("constant", [0, 0.1, -2])
def test_centered_silence_and_quiet_nonzero(fake_runtime: None, constant: float) -> None:
    """Constant offsets are zero energy; quiet changing estimates have no cutoff."""
    reference = np.linspace(-1, 1, 8000, dtype=np.float32)
    silence = np.full(8000, constant, dtype=np.float32)
    call = Mock(return_value=2)
    adapter = metrics.SiSdr(call)
    assert adapter(reference, silence).status == "undefined"
    assert adapter(silence, reference).status == "ineligible"
    call.assert_not_called()
    quiet = reference * np.float32(1e-30)
    assert adapter(reference, quiet).value == 2
    call.assert_called_once()


def test_si_sdr_failures_and_unexpected_errors(fake_runtime: None) -> None:
    """Runtime/nonfinite scores fail locally; programming errors remain visible."""
    samples = np.arange(8, dtype=np.float32)
    for value in (np.nan, np.inf, -np.inf):
        assert metrics.SiSdr(Mock(return_value=value))(samples, samples).reason == "nonfinite_score"
    failed = metrics.SiSdr(Mock(side_effect=RuntimeError("native failure")))(samples, samples)
    assert failed.status == "failed"
    assert "native failure" in failed.reason
    with pytest.raises(TypeError, match="bug"):
        metrics.SiSdr(Mock(side_effect=TypeError("bug")))(samples, samples)


def test_stoi_reference_first_valid_zero_and_warning(fake_runtime: None) -> None:
    """Warning identity, rather than score magnitude, identifies insufficient speech."""
    reference = np.arange(8000, dtype=np.float32)
    estimate = -reference
    call = Mock(return_value=0)
    adapter = metrics.Stoi(call)
    assert adapter(reference, estimate) == metrics.MetricScore("scored", 0.0)
    args = call.call_args.args
    assert args[0] is reference and args[1] is estimate and args[2] == 16000
    assert call.call_args.kwargs == {"extended": False}
    adapter.parameters.update(sample_rate=8000, extended=True)
    adapter(reference, estimate)
    assert call.call_args.args[2] == 8000
    assert call.call_args.kwargs == {"extended": True}

    def insufficient(*args, **kwargs):
        """Mimic pystoi's documented warning and numerical sentinel."""
        warnings.warn(
            "Not enough STFT frames to compute intermediate intelligibility measure", RuntimeWarning, stacklevel=2
        )
        return 1e-5

    unavailable = metrics.Stoi(insufficient)(reference, estimate)
    assert unavailable.status == "ineligible"
    assert unavailable.reason == "insufficient_stoi_frames"
    assert metrics.Stoi(Mock(return_value=1e-5))(reference, estimate).status == "scored"
    assert metrics.Stoi(Mock(return_value=np.nan))(reference, estimate).status == "failed"


def test_other_stoi_warnings_and_programming_errors_escape(fake_runtime: None) -> None:
    """Only the documented insufficient-frame warning has special treatment."""
    samples = np.arange(8, dtype=np.float32)

    def unrelated(*args, **kwargs):
        """Emit a warning that must remain visible to callers."""
        warnings.warn("some other warning", RuntimeWarning, stacklevel=2)
        return 0.2

    with pytest.warns(RuntimeWarning, match="some other warning"):
        assert metrics.Stoi(unrelated)(samples, samples).value == 0.2
    with pytest.raises(ValueError, match="bug"):
        metrics.Stoi(Mock(side_effect=ValueError("bug")))(samples, samples)


@pytest.fixture
def fake_pesq(monkeypatch: pytest.MonkeyPatch, fake_runtime: None) -> SimpleNamespace:
    """Expose the wrapper's callable and exception hierarchy without loading native code."""

    class PesqError(RuntimeError):
        """Match the wrapper's base exception and error-mode constant."""

        RAISE_EXCEPTION = 0

    class BufferTooShortError(PesqError):
        """Represent an unsupported buffer duration."""

    class NoUtterancesError(PesqError):
        """Represent the lack of a detectable utterance."""

    backend = SimpleNamespace(
        pesq=Mock(return_value=np.float32(3.25)),
        PesqError=PesqError,
        BufferTooShortError=BufferTooShortError,
        NoUtterancesError=NoUtterancesError,
    )
    monkeypatch.setitem(sys.modules, "pesq", backend)
    return backend


def test_pesq_wideband_arguments_and_provenance(fake_pesq: SimpleNamespace) -> None:
    """Pass unmodified mono waveform slices to the wideband exception-mode API."""
    reference = np.linspace(-1, 1, 8000, dtype=np.float32)
    estimate = reference[::-1]
    adapter = metrics.Pesq()
    assert adapter(reference, estimate) == metrics.MetricScore("scored", 3.25)
    call = fake_pesq.pesq
    sample_rate, ref_arg, est_arg = call.call_args.args
    assert sample_rate == 16000 and ref_arg is reference and est_arg is estimate
    assert call.call_args.kwargs == {"mode": "wb", "on_error": fake_pesq.PesqError.RAISE_EXCEPTION}
    assert adapter.parameters == {
        "sample_rate": 16000,
        "mode": "wb",
        "on_error": "RAISE_EXCEPTION",
        "min_active_samples": 8000,
    }
    assert adapter.versions == {"pesq": "test"}
    adapter.parameters.update(sample_rate=8000, mode="nb")
    adapter(reference, estimate)
    assert call.call_args.args[0] == 8000
    assert call.call_args.kwargs["mode"] == "nb"


@pytest.mark.parametrize(
    ("error_type", "status", "reason"),
    [
        ("BufferTooShortError", "ineligible", "pesq_buffer_too_short"),
        ("NoUtterancesError", "ineligible", "pesq_no_utterances"),
        ("PesqError", "failed", "pesq_backend_error: native error"),
    ],
)
def test_pesq_typed_native_errors(fake_pesq: SimpleNamespace, error_type: str, status: str, reason: str) -> None:
    """Keep documented eligibility exclusions distinct from scoring failures."""
    samples = np.arange(8000, dtype=np.float32)
    fake_pesq.pesq.side_effect = getattr(fake_pesq, error_type)("native error")
    assert metrics.Pesq()(samples, samples) == metrics.MetricScore(status, reason=reason)


def test_pesq_nonfinite_scores_and_unexpected_errors(fake_pesq: SimpleNamespace) -> None:
    """Handle the wrapper's native NaN conversion failure while exposing other bugs."""
    samples = np.arange(8000, dtype=np.float32)
    adapter = metrics.Pesq()
    failed = metrics.MetricScore("failed", reason="nonfinite_score")
    for value in (np.nan, np.inf, -np.inf):
        fake_pesq.pesq.return_value = value
        assert adapter(samples, samples) == failed
    fake_pesq.pesq.side_effect = ValueError("cannot convert float NaN to integer")
    assert adapter(samples, samples) == failed
    fake_pesq.pesq.side_effect = ValueError("unexpected error")
    with pytest.raises(ValueError, match="unexpected error"):
        adapter(samples, samples)


@pytest.fixture
def fake_visqol(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_runtime: None) -> SimpleNamespace:
    """Stand in for speequal's native binding, generated protobufs, and local assets."""

    class StatusNotOk(Exception):
        """Match the native binding's Abseil status exception."""

    model_path = tmp_path / "model" / "speech.tflite"
    model_path.parent.mkdir()
    model_path.write_bytes(b"speech lattice model")
    extension = tmp_path / "visqol_lib_py.so"
    extension.write_bytes(b"native library")
    api = SimpleNamespace(Create=Mock(), Measure=Mock(return_value=SimpleNamespace(moslqo=3.5)))
    config = SimpleNamespace(audio=SimpleNamespace(), options=SimpleNamespace())
    native = SimpleNamespace(
        __file__=str(extension), DefaultSpeechModelFile=lambda: "/model/speech.tflite", VisqolApi=Mock(return_value=api)
    )
    visqol = SimpleNamespace(visqol_lib_py=native)
    protobuf = SimpleNamespace(VisqolConfig=Mock(return_value=config))
    monkeypatch.setitem(sys.modules, "speequal", SimpleNamespace(visqol=visqol))
    monkeypatch.setitem(sys.modules, "speequal.visqol", visqol)
    monkeypatch.setitem(sys.modules, "speequal.visqol.pb2", SimpleNamespace(visqol_config_pb2=protobuf))
    monkeypatch.setitem(sys.modules, "speequal.visqol.pb2.similarity_result_pb2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "pybind11_abseil.status", SimpleNamespace(StatusNotOk=StatusNotOk))
    return SimpleNamespace(
        api=api, config=config, model_path=model_path, extension=extension, status_error=StatusNotOk, visqol=visqol
    )


@pytest.mark.parametrize("revision", ["test-revision", None])
def test_visqol_speech_configuration(fake_visqol: SimpleNamespace, revision: str | None) -> None:
    """Use the packaged lattice model and record the entire input policy."""
    if revision is not None:
        fake_visqol.visqol.UPSTREAM_COMMIT = revision
    adapter = metrics.Visqol()
    config = fake_visqol.config
    fake_visqol.api.Create.assert_called_once_with(config)
    assert config.audio.sample_rate == 16000
    assert config.options.use_speech_scoring is config.options.use_lattice_model is True
    assert config.options.search_window_radius == 60
    assert config.options.svr_model_path == str(fake_visqol.model_path)
    assert adapter.model_digest == sha256(fake_visqol.model_path.read_bytes()).hexdigest()
    assert adapter.parameters["extension_sha256"] == sha256(fake_visqol.extension.read_bytes()).hexdigest()
    assert adapter.versions == {"speequal": "test", "protobuf": "test"}
    if revision is None:
        assert "upstream_revision" not in adapter.parameters
    else:
        assert adapter.parameters["upstream_revision"] == revision
    assert adapter.parameters["min_active_samples"] == 48000
    assert adapter.parameters["max_span_samples"] == 144000
    assert adapter.parameters["edge_padding_samples"] == 8000


@pytest.mark.parametrize(("size", "scored_samples"), [(48000, 48000), (144000, 144000), (160000, 144000)])
def test_visqol_trims_and_pads_aligned_inputs(fake_visqol: SimpleNamespace, size: int, scored_samples: int) -> None:
    """Score the same prefix in both signals and add exactly half a second at each edge."""
    adapter = metrics.Visqol()
    reference = np.linspace(-1, 1, size, dtype=np.float32)
    estimate = reference[::-1]
    short = metrics.MetricScore("ineligible", reason="visqol_buffer_too_short")
    assert adapter(reference[:47999], estimate) == short
    assert adapter(reference, estimate[:47999]) == short
    fake_visqol.api.Measure.assert_not_called()
    assert adapter(reference, estimate) == metrics.MetricScore("scored", 3.5)
    ref_arg, est_arg = fake_visqol.api.Measure.call_args.args
    for padded, original in ((ref_arg, reference), (est_arg, estimate)):
        assert padded.size == scored_samples + 16000
        np.testing.assert_array_equal(padded[8000:-8000], original[:scored_samples])
        assert not np.any(padded[:8000]) and not np.any(padded[-8000:])
        assert padded.dtype == np.float64 and padded.flags.c_contiguous


def test_visqol_native_failures_and_nonfinite_scores(fake_visqol: SimpleNamespace) -> None:
    """Fail preflight for model loading errors and isolate failures during scoring."""
    fake_visqol.api.Create.side_effect = fake_visqol.status_error("invalid model")
    with pytest.raises(RuntimeError, match="ViSQOL could not initialize.*invalid model"):
        metrics.Visqol()
    fake_visqol.api.Create.side_effect = TypeError("incompatible function arguments")
    with pytest.raises(RuntimeError, match="installed speequal and Protobuf versions"):
        metrics.Visqol()
    fake_visqol.api.Create.side_effect = None
    adapter = metrics.Visqol()
    samples = np.ones(48000, dtype=np.float32)
    fake_visqol.api.Measure.return_value = SimpleNamespace(moslqo=np.nan)
    assert adapter(samples, samples) == metrics.MetricScore("failed", reason="nonfinite_score")
    for error in (
        fake_visqol.status_error("scoring failed"),
        RuntimeError("scoring failed"),
        IndexError("scoring failed"),
    ):
        fake_visqol.api.Measure.side_effect = error
        assert adapter(samples, samples) == metrics.MetricScore("failed", reason="visqol_backend_error: scoring failed")
    fake_visqol.api.Measure.side_effect = TypeError("unexpected bug")
    with pytest.raises(TypeError, match="unexpected bug"):
        adapter(samples, samples)


@pytest.fixture
def fake_dnsmos(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_runtime: None) -> SimpleNamespace:
    """Serve synthetic models without network access or native runtimes."""
    model_dir = tmp_path / "DNSMOS"
    models = {name: name.encode() for name in ("model_v8.onnx", "sig_bak_ovr.onnx")}
    digests = {name: sha256(content).hexdigest() for name, content in models.items()}
    monkeypatch.setattr(metrics, "DNSMOS_MODEL_DIGESTS", digests)

    def open_model(url: str, *, timeout: int) -> BytesIO:
        """Return a fresh response stream for the requested asset."""
        return BytesIO(models[url.rsplit("/", 1)[-1]])

    download = Mock(side_effect=open_model)
    monkeypatch.setattr(model_cache, "urlopen", download)
    native = SimpleNamespace(
        **{
            name: type(name, (Exception,), {})
            for name in (
                "Fail",
                "InvalidArgument",
                "RuntimeException",
                "EPFail",
                "InvalidProtobuf",
                "InvalidGraph",
                "NoModel",
                "NoSuchFile",
            )
        }
    )
    backend = SimpleNamespace(
        DNSMOS_DIR=str(tmp_path),
        INPUT_LENGTH=9.01,
        deep_noise_suppression_mean_opinion_score=Mock(return_value=np.array([3.5, 1, 2, np.nan])),
        _cached_load_session=Mock(),
    )

    class Device(str):
        """Provide a hashable Torch-style device without importing PyTorch."""

        @property
        def type(self) -> str:
            """Return the device type before any ordinal."""
            return self.partition(":")[0]

    runtime = SimpleNamespace(
        __version__="test-onnx-module",
        get_available_providers=Mock(return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]),
        preload_dlls=Mock(),
    )
    monkeypatch.setattr(sys.modules["torch"], "device", Device, raising=False)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", SimpleNamespace(onnxruntime_pybind11_state=native))
    monkeypatch.setitem(sys.modules, "torchmetrics.functional.audio", SimpleNamespace(dnsmos=backend))
    return SimpleNamespace(
        model_dir=model_dir, models=models, native=native, backend=backend, download=download, runtime=runtime
    )


def test_dnsmos_first_run_provisions_both_assets_and_reuses_offline(fake_dnsmos: SimpleNamespace) -> None:
    """Both files must be published before opening either CPU session."""

    def check_models(*args):
        """Verify both final files are present at each session load."""
        assert {path.name: path.read_bytes() for path in fake_dnsmos.model_dir.iterdir()} == fake_dnsmos.models

    load_session = fake_dnsmos.backend._cached_load_session
    load_session.side_effect = check_models
    adapter = metrics.DnsmosP808()
    source = (
        "https://raw.githubusercontent.com/microsoft/DNS-Challenge/"
        "785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS"
    )
    assert [call.args[0] for call in fake_dnsmos.download.call_args_list] == [
        f"{source}/{name}" for name in fake_dnsmos.models
    ]
    assert load_session.call_count == 2

    fake_dnsmos.download.reset_mock()
    fake_dnsmos.download.side_effect = AssertionError("Verified DNSMOS cache should work offline")
    offline_adapter = metrics.DnsmosP808()
    assert offline_adapter.model_digests == adapter.model_digests
    fake_dnsmos.download.assert_not_called()


def test_dnsmos_selects_p808_and_passes_complete_utterance(fake_dnsmos: SimpleNamespace) -> None:
    """Select the first component and preserve the original waveform for TorchMetrics."""
    adapter = metrics.DnsmosP808()
    backend = fake_dnsmos.backend
    backend._cached_load_session.cache_clear.assert_called_once_with()
    assert [call.args for call in backend._cached_load_session.call_args_list] == [
        (str(fake_dnsmos.model_dir / name), "cpu", None) for name in ("model_v8.onnx", "sig_bak_ovr.onnx")
    ]
    assert adapter.model_digests == {
        f"dnsmos/{name}": sha256(name.encode()).hexdigest() for name in ("model_v8.onnx", "sig_bak_ovr.onnx")
    }
    assert adapter.versions == {"torchmetrics": "test", "onnxruntime": "test-onnx-module", "requests": "test"}
    fake_dnsmos.runtime.preload_dlls.assert_not_called()
    fake_dnsmos.runtime.get_available_providers.assert_not_called()
    assert "provider" not in adapter.parameters
    assert adapter.parameters["min_active_samples"] == 48000
    call = backend.deep_noise_suppression_mean_opinion_score
    short = np.ones(47999, dtype=np.float32)
    assert adapter(short) == metrics.MetricScore("ineligible", reason="dnsmos_buffer_too_short")
    call.assert_not_called()
    for size in (48000, 208000):
        samples = np.arange(size, dtype=np.float32)[::-1]
        assert adapter(samples) == metrics.MetricScore("scored", 3.5)
        prediction, rate = call.call_args.args
        assert rate == 16000
        assert prediction.dtype == np.float32
        assert prediction.flags.c_contiguous
        np.testing.assert_array_equal(prediction, samples)
        assert call.call_args.kwargs == {
            "personalized": False,
            "device": "cpu",
            "num_threads": None,
            "cache_session": True,
        }


def test_dnsmos_cuda_scores_with_preflight_sessions(fake_dnsmos: SimpleNamespace, monkeypatch) -> None:
    """Scoring reuses the indexed CUDA sessions verified during preflight."""
    backend = fake_dnsmos.backend
    device_type = sys.modules["torch"].device
    device = device_type("cuda:0")
    paths = tuple(str(fake_dnsmos.model_dir / name) for name in fake_dnsmos.models)
    created_sessions = []

    @lru_cache
    def load_session(path, device, threads):
        """Simulate TorchMetrics caching by its exact session arguments."""
        if device.type == "cuda":
            fake_dnsmos.runtime.preload_dlls.assert_called_once_with()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
        )
        session = Mock()
        session.get_providers.return_value = providers
        created_sessions.append((path, device, threads, session))
        return session

    def score(prediction, sample_rate, *, personalized, device, cache_session, num_threads):
        """Simulate TorchMetrics looking up and running each verified session."""
        assert prediction.dtype == np.float32
        assert sample_rate == 16000
        assert not personalized and cache_session
        assert type(device) is str
        for path in paths:
            session = load_session(path, device_type(device), num_threads)
            assert session.disable_fallback.called
        return np.array([3.5, 1, 2, 3])

    monkeypatch.setattr(backend, "_cached_load_session", load_session)
    monkeypatch.setattr(backend, "deep_noise_suppression_mean_opinion_score", score)
    adapter = metrics.DnsmosP808(device=device)
    assert [(path, device, threads) for path, device, threads, _ in created_sessions] == [
        (path, "cuda:0", None) for path in paths
    ]
    assert adapter.parameters["device"] == "cuda:0"
    assert adapter.parameters["provider"] == "CUDAExecutionProvider"
    samples = np.ones(48000, dtype=np.float32)
    assert adapter(samples) == metrics.MetricScore("scored", 3.5)
    assert load_session.cache_info().misses == 2

    assert adapter(samples) == metrics.MetricScore("scored", 3.5)
    assert load_session.cache_info().misses == 2
    assert load_session.cache_info().hits == 4


@pytest.mark.parametrize("fallback_index", [0, 1])
def test_dnsmos_cuda_rejects_fallback_on_either_model(fake_dnsmos: SimpleNamespace, fallback_index: int) -> None:
    """Both models must initialize CUDA before the adapter can score."""
    cuda, cpu = Mock(), Mock()
    cuda.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cpu.get_providers.return_value = ["CPUExecutionProvider"]
    sessions = [cuda, cuda]
    sessions[fallback_index] = cpu
    fake_dnsmos.backend._cached_load_session.side_effect = sessions
    model = tuple(fake_dnsmos.models)[fallback_index]
    with pytest.raises(RuntimeError, match=rf"DNSMOS model at .*{model} did not initialize CUDAExecutionProvider"):
        metrics.DnsmosP808(device="cuda:0")
    assert cuda.disable_fallback.call_count == fallback_index
    cpu.disable_fallback.assert_not_called()


def test_dnsmos_reports_unloadable_runtime(fake_dnsmos: SimpleNamespace, monkeypatch) -> None:
    """Identify the missing shared library and the wheel choices before downloading models."""
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        """Simulate an ONNX wheel with an unavailable native dependency."""
        if name == "onnxruntime":
            raise OSError("missing shared library")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(
        RuntimeError, match=r"DNSMOS could not import ONNX Runtime.*onnxruntime-gpu.*missing shared library"
    ):
        metrics.DnsmosP808()
    fake_dnsmos.download.assert_not_called()


@pytest.mark.parametrize("old_contents", [None, b"invalid model"])
def test_dnsmos_fetches_only_missing_or_invalid_companion(
    fake_dnsmos: SimpleNamespace, old_contents: bytes | None
) -> None:
    """Keep the valid model already in the TorchMetrics cache and provision its companion."""
    fake_dnsmos.model_dir.mkdir()
    primary_path = fake_dnsmos.model_dir / "model_v8.onnx"
    primary_path.write_bytes(fake_dnsmos.models[primary_path.name])
    companion_path = fake_dnsmos.model_dir / "sig_bak_ovr.onnx"
    if old_contents is not None:
        companion_path.write_bytes(old_contents)

    metrics.DnsmosP808()
    assert companion_path.read_bytes() == fake_dnsmos.models[companion_path.name]
    fake_dnsmos.download.assert_called_once_with(f"{metrics.DNSMOS_MODEL_URL}/{companion_path.name}", timeout=60)


def test_dnsmos_checksum_failure_leaves_only_verified_model(fake_dnsmos: SimpleNamespace) -> None:
    """Reject unexpected bytes before publishing the companion or opening sessions."""
    fake_dnsmos.download.side_effect = [BytesIO(fake_dnsmos.models["model_v8.onnx"]), BytesIO(b"wrong model")]
    with pytest.raises(RuntimeError, match=r"sig_bak_ovr\.onnx: .*did not match the expected SHA-256"):
        metrics.DnsmosP808()
    assert [path.name for path in fake_dnsmos.model_dir.iterdir()] == ["model_v8.onnx"]
    fake_dnsmos.backend._cached_load_session.assert_not_called()


@pytest.mark.parametrize("old_contents", [None, b"invalid model"])
def test_dnsmos_interrupted_download_leaves_cache_unchanged(
    fake_dnsmos: SimpleNamespace, old_contents: bytes | None
) -> None:
    """Remove partial staging data and preserve any existing cache entry after failure."""

    class InterruptedResponse(BytesIO):
        """Yield bytes once before simulating a broken connection."""

        def read(self, size: int = -1) -> bytes:
            """Raise after the copy has written a partial file."""
            if self.tell():
                raise IncompleteRead(b"")
            return super().read(size)

    primary_path = fake_dnsmos.model_dir / "model_v8.onnx"
    if old_contents is not None:
        fake_dnsmos.model_dir.mkdir()
        primary_path.write_bytes(old_contents)
    fake_dnsmos.download.side_effect = [InterruptedResponse(b"partial download")]
    with pytest.raises(RuntimeError, match=r"model_v8\.onnx: .*IncompleteRead"):
        metrics.DnsmosP808()
    expected_files = {} if old_contents is None else {primary_path.name: old_contents}
    assert {path.name: path.read_bytes() for path in fake_dnsmos.model_dir.iterdir()} == expected_files
    fake_dnsmos.backend._cached_load_session.assert_not_called()


def test_concurrent_cache_downloads_publish_only_verified_model(fake_dnsmos: SimpleNamespace) -> None:
    """Two writers can stage the same model and atomically publish the same verified bytes."""
    path = fake_dnsmos.model_dir / "model_v8.onnx"
    url = f"{metrics.DNSMOS_MODEL_URL}/{path.name}"
    content = fake_dnsmos.models[path.name]
    digest = sha256(content).hexdigest()
    downloads_started = Barrier(2, timeout=5)

    def open_model(*args, **kwargs):
        """Wait until both writers are staging and the final path is still empty."""
        assert not path.exists()
        downloads_started.wait()
        return BytesIO(content)

    fake_dnsmos.download.side_effect = open_model
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(model_cache.cache_verified_model, url, path, digest)
        second = executor.submit(model_cache.cache_verified_model, url, path, digest)
        assert first.result() == second.result() == digest
    assert list(fake_dnsmos.model_dir.iterdir()) == [path]
    assert path.read_bytes() == content


def test_dnsmos_load_failure_identifies_affected_model(fake_dnsmos: SimpleNamespace) -> None:
    """Report the companion path when its native session fails to load."""
    load_session = fake_dnsmos.backend._cached_load_session
    load_session.side_effect = [None, fake_dnsmos.native.InvalidProtobuf("invalid model")]
    with pytest.raises(RuntimeError, match=r"Cannot load DNSMOS model at .*sig_bak_ovr\.onnx: invalid model"):
        metrics.DnsmosP808()


def test_dnsmos_native_failures_and_nonfinite_p808(fake_dnsmos: SimpleNamespace) -> None:
    """Keep backend failures local and leave programming errors visible."""
    adapter = metrics.DnsmosP808()
    samples = np.ones(48000, dtype=np.float32)
    call = fake_dnsmos.backend.deep_noise_suppression_mean_opinion_score
    call.return_value = np.array([np.nan, 3, 2, 1])
    assert adapter(samples) == metrics.MetricScore("failed", reason="nonfinite_score")
    call.side_effect = fake_dnsmos.native.Fail("scoring failed")
    assert adapter(samples) == metrics.MetricScore("failed", reason="dnsmos_backend_error: scoring failed")
    call.side_effect = fake_dnsmos.native.EPFail("provider failed")
    assert adapter(samples) == metrics.MetricScore("failed", reason="dnsmos_backend_error: provider failed")
    call.side_effect = TypeError("unexpected bug")
    with pytest.raises(TypeError, match="unexpected bug"):
        adapter(samples)


@pytest.mark.parametrize(
    ("baseline", "status", "input_score"),
    [
        (metrics.MetricScore("scored", -2), "scored", -2),
        (metrics.MetricScore("undefined", reason="zero_energy_estimate"), "undefined", None),
        (metrics.MetricScore("ineligible", reason="insufficient_stoi_frames"), "undefined", None),
        (metrics.MetricScore("failed", reason="nonfinite_score"), "failed", None),
    ],
)
def test_paired_scores_preserve_output_when_baseline_unavailable(baseline, status, input_score) -> None:
    """An unavailable mixture baseline does not erase a valid separated score."""
    result = _interval_result(Interval(0, 8000), "reference_utterance", metrics.MetricScore("scored", 3), baseline)
    assert result.status == status
    assert result.input_score == input_score
    assert result.output_score == 3
    assert result.value == (5 if status == "scored" else None)


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_METRIC_BACKENDS") != "1", reason="opt-in installed SI-SDR backend")
def test_real_si_sdr_mixture_as_estimate_has_zero_improvement() -> None:
    """Exercise the actual float32 functional implementation on CPU only."""
    rng = np.random.default_rng(42)
    reference = rng.normal(size=16000).astype(np.float32)
    noise = rng.normal(scale=0.4, size=16000).astype(np.float32)
    mixture = reference + noise
    adapter = metrics.SiSdr()
    baseline = adapter(reference, mixture)
    output = adapter(reference, mixture.copy())
    result = _interval_result(Interval(0, 16000), "reference_utterance", output, baseline)
    assert result.status == "scored"
    assert result.value == 0


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_EVAL_CUDA") != "1", reason="requires CUDA-enabled evaluation runtimes")
def test_real_si_sdr_cuda_matches_cpu_on_eligible_utterance_and_overlap() -> None:
    """Compare baseline, output, and improvement on fixed eligible audio slices."""
    import torch

    rng = np.random.default_rng(42)
    reference = rng.normal(size=16000).astype(np.float32)
    residual = rng.normal(size=16000).astype(np.float32)
    mixture = reference + residual
    separated = reference + 0.2 * residual
    target_activity = (Interval(1000, 11000),)
    residual_activity = (Interval(7000, 15000),)
    (utterance,) = utterance_regions(target_activity)
    (overlap,) = overlap_regions(target_activity, residual_activity, reference.size)
    cpu = metrics.SiSdr()
    cuda = metrics.SiSdr(device=torch.device("cuda:0"))

    for region, source in ((utterance, "reference_utterance"), (overlap, "reference_overlap")):
        bounds = region.interval
        samples = slice(bounds.start, bounds.end)
        cpu_baseline = cpu(reference[samples], mixture[samples])
        cpu_output = cpu(reference[samples], separated[samples])
        cuda_baseline = cuda(reference[samples], mixture[samples])
        cuda_output = cuda(reference[samples], separated[samples])
        expected = _interval_result(bounds, source, cpu_output, cpu_baseline)
        observed = _interval_result(bounds, source, cuda_output, cuda_baseline)
        assert observed.status == expected.status == "scored"
        assert observed.input_score == pytest.approx(expected.input_score, abs=1e-4)
        assert observed.output_score == pytest.approx(expected.output_score, abs=1e-4)
        assert observed.value == pytest.approx(expected.value, abs=1e-4)


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_METRIC_BACKENDS") != "1", reason="opt-in installed metric backends")
def test_real_pesq_scores_signal_and_reports_native_exceptions() -> None:
    """Exercise the native wrapper using a deterministic modulated signal."""
    rng = np.random.default_rng(42)
    time = np.arange(32000) / 16000
    envelope = np.maximum(np.sin(2 * np.pi * 3 * time), 0)
    carrier = np.sin(2 * np.pi * 190 * time) + 0.3 * rng.standard_normal(time.size)
    signal = (envelope * carrier).astype(np.float32)
    silence = np.zeros_like(signal)
    adapter = metrics.Pesq()
    score = adapter(signal, signal.copy())
    assert score.status == "scored"
    assert score.value == pytest.approx(4.64, abs=0.02)
    assert adapter(signal[:3200], signal[:3200]) == metrics.MetricScore("ineligible", reason="pesq_buffer_too_short")
    assert adapter(silence, signal) == metrics.MetricScore("ineligible", reason="pesq_no_utterances")
    assert adapter(signal, silence) == metrics.MetricScore("failed", reason="nonfinite_score")


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_VISQOL") != "1", reason="opt-in installed ViSQOL backend")
def test_real_visqol_speech_minimum_and_mos_lqo() -> None:
    """Verify the native minimum and the padded protocol inputs on the real API."""
    rng = np.random.default_rng(42)
    time = np.arange(160000) / 16000
    envelope = 0.4 * (0.65 + 0.35 * np.sin(2 * np.pi * 3 * time))
    carrier = np.sin(2 * np.pi * 190 * time) + 0.3 * rng.standard_normal(time.size)
    signal = (envelope * carrier).astype(np.float32)
    adapter = metrics.Visqol()
    for size in (8000, 10239):
        samples = signal[:size]
        native_samples = samples.astype(np.float64)
        with pytest.raises(IndexError, match=r"Mat::rows\(\): indices out of bounds"):
            adapter._api.Measure(native_samples, native_samples)
    native_boundary = signal[:10240].astype(np.float64)
    assert 4.0 <= adapter._api.Measure(native_boundary, native_boundary).moslqo <= 5.0
    too_short = signal[:47999]
    assert adapter(too_short, too_short) == metrics.MetricScore("ineligible", reason="visqol_buffer_too_short")
    for size in (48000, 144000, 160000):
        samples = signal[:size]
        score = adapter(samples, samples)
        assert score.status == "scored"
        assert 4.0 <= score.value <= 5.0


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_VISQOL_PARITY") != "1", reason="opt-in comparison with Google ViSQOL")
def test_real_visqol_matches_google_binding(tmp_path: Path) -> None:
    """Compare both bindings on the same clean and degraded 16 kHz speech."""
    import librosa

    adapter = metrics.Visqol()
    speech = files("speequal.visqol").joinpath("testdata", "clean_speech", "CA01_01.wav")
    with speech.open("rb") as stream:
        clip, _ = librosa.load(stream, sr=16000, mono=True, dtype=np.float32)
    # Repeat the packaged 2.74-second clip to exercise the eligible protocol span.
    reference = np.tile(clip, 3)
    assert reference.size >= 48000
    rng = np.random.default_rng(42)
    noise = rng.normal(scale=0.025, size=reference.size).astype(np.float32)
    degraded = np.clip(reference + noise, -1, 1)
    inputs = tmp_path / "inputs.npz"
    np.savez(inputs, reference=reference, degraded=degraded)

    # Keep the legacy extension in its own process to avoid duplicate native and protobuf registrations.
    google_script = """\
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from visqol import visqol_lib_py
from visqol.pb2 import similarity_result_pb2, visqol_config_pb2

extension = Path(visqol_lib_py.__file__)
model_name = Path(visqol_lib_py.DefaultSpeechModelFile()).name
model = extension.parent / "model" / model_name
config = visqol_config_pb2.VisqolConfig()
config.audio.sample_rate = 16000
config.options.use_speech_scoring = config.options.use_lattice_model = True
config.options.svr_model_path = str(model)
config.options.search_window_radius = 60
api = visqol_lib_py.VisqolApi()
api.Create(config)
with np.load(sys.argv[1]) as inputs:
    reference = np.pad(inputs["reference"][:144000].astype(np.float64), 8000)
    degraded = np.pad(inputs["degraded"][:144000].astype(np.float64), 8000)
scores = [api.Measure(reference, estimate).moslqo for estimate in (reference, degraded)]
print(json.dumps({"model_digest": hashlib.sha256(model.read_bytes()).hexdigest(), "scores": scores}))
"""
    google_run = subprocess.run(
        [sys.executable, "-c", google_script, str(inputs)], capture_output=True, text=True, timeout=30, check=False
    )
    assert google_run.returncode == 0, google_run.stderr
    google = json.loads(google_run.stdout)
    expected_digest = "4bd031d6c95594ae2cd1d471aa6611bff26b3bbf816528431ff1741bcd798dc6"
    assert adapter.model_digest == google["model_digest"] == expected_digest
    outcomes = [adapter(reference, estimate) for estimate in (reference, degraded)]
    assert all(outcome.status == "scored" for outcome in outcomes)
    scores = [outcome.value for outcome in outcomes]
    print(f"ViSQOL MOS-LQO (identical, degraded): speequal={scores}, Google={google['scores']}")
    assert scores == pytest.approx(google["scores"], abs=1e-6, rel=0)
    assert scores[0] > scores[1]


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_DNSMOS") != "1", reason="opt-in DNSMOS with provisioned ONNX assets")
def test_real_dnsmos_scores_short_and_long_utterances(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Use both cached CPU models and exercise repetition and multiple windows offline."""
    from torchmetrics.functional.audio import dnsmos

    def unexpected_download(*args, **kwargs):
        """Fail the smoke test if either download path is used."""
        pytest.fail("DNSMOS attempted a download")

    source_dir = Path(dnsmos.DNSMOS_DIR).expanduser() / "DNSMOS"
    test_cache = tmp_path / "DNSMOS"
    model_dir = test_cache / "DNSMOS"
    model_dir.mkdir(parents=True)
    for name in metrics.DNSMOS_MODEL_DIGESTS:
        shutil.copyfile(source_dir / name, model_dir / name)
    monkeypatch.setattr(dnsmos, "DNSMOS_DIR", str(test_cache))
    monkeypatch.setattr(model_cache, "urlopen", unexpected_download)
    monkeypatch.setattr(dnsmos, "_prepare_dnsmos", unexpected_download)
    time = np.arange(208000) / 16000
    envelope = np.maximum(np.sin(2 * np.pi * 3 * time), 0)
    signal = (0.4 * envelope * np.sin(2 * np.pi * 190 * time)).astype(np.float32)
    adapter = metrics.DnsmosP808()
    for size in (48000, 208000):
        score = adapter(signal[:size])
        assert score.status == "scored"
        assert 1.0 <= score.value <= 5.0
    sessions = dnsmos._cached_load_session.cache_info()
    assert sessions.misses == 2
    assert sessions.hits == 4
