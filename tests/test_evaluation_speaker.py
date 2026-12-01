"""WeSpeaker cache tests and opt-in parity against the official CPU frontend."""

import importlib.util
import os
import sys
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile as sf

from realtime_speech_separation.evaluation import model_cache, speaker
from realtime_speech_separation.evaluation.speaker import MODEL_NAME, WeSpeaker


def test_speaker_cache_downloads_reuses_and_repairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A verified model works offline and a corrupt cache entry is replaced."""
    model = b"test model"
    requests = []

    def download(url: str, *, timeout: int) -> BytesIO:
        """Serve deterministic model bytes for each network request."""
        requests.append(url)
        return BytesIO(model)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(speaker, "MODEL_SHA256", sha256(model).hexdigest())
    monkeypatch.setattr(model_cache, "urlopen", download)
    path = speaker.cached_speaker_model()
    assert path == tmp_path / "rtss" / "wespeaker" / speaker.MODEL_REVISION / MODEL_NAME
    assert path.read_bytes() == model
    assert speaker.cached_speaker_model() == path
    assert requests == [speaker.MODEL_URL]
    path.write_bytes(b"corrupt cache")
    assert speaker.cached_speaker_model() == path
    assert path.read_bytes() == model
    assert requests == [speaker.MODEL_URL, speaker.MODEL_URL]


def test_speaker_cache_rejects_unverified_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checksum failures leave no model or temporary files in the cache."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(model_cache, "urlopen", lambda url, timeout: BytesIO(b"wrong model"))
    with pytest.raises(RuntimeError, match="did not match the expected SHA-256"):
        speaker.cached_speaker_model()
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


@pytest.fixture
def fake_wespeaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Expose the model interface with no ONNX Runtime or Torch dependency."""

    def parse_device(value: str) -> MagicMock:
        """Resolve the device type and ordinal and retain its string form."""
        kind, _, index = value.partition(":")
        result = MagicMock(type=kind, index=int(index) if index else None)
        result.__str__.return_value = value
        return result

    class EPFail(Exception):
        """Simulate ONNX Runtime's native provider exception."""

    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="feats", type="tensor(float)", shape=[1, "frames", 80])]
    session.get_outputs.return_value = [SimpleNamespace(name="embs", type="tensor(float)", shape=[1, 256])]
    session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    native = SimpleNamespace(
        Fail=RuntimeError,
        InvalidArgument=RuntimeError,
        RuntimeException=RuntimeError,
        EPFail=EPFail,
        InvalidGraph=RuntimeError,
        InvalidProtobuf=RuntimeError,
        NoSuchFile=RuntimeError,
        NotImplemented=RuntimeError,
    )
    runtime = SimpleNamespace(
        __version__="test",
        get_available_providers=Mock(return_value=session.get_providers.return_value),
        preload_dlls=Mock(),
        InferenceSession=Mock(return_value=session),
    )
    torch = SimpleNamespace(__version__="test", device=parse_device, as_tensor=MagicMock(), inference_mode=nullcontext)
    kaldi = SimpleNamespace(fbank=MagicMock())
    features = kaldi.fbank.return_value
    features.__sub__.return_value = features
    features.unsqueeze.return_value.numpy.return_value = np.zeros((1, 298, 80), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace(__version__="test"))
    monkeypatch.setitem(sys.modules, "torchaudio.compliance.kaldi", kaldi)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", SimpleNamespace(onnxruntime_pybind11_state=native))
    model = tmp_path / MODEL_NAME
    model.write_bytes(b"test model")
    return SimpleNamespace(model=model, runtime=runtime, session=session, torch=torch, ep_fail=EPFail)


def test_wespeaker_cuda_provider_ordinal_and_runtime_failure(fake_wespeaker: SimpleNamespace) -> None:
    """Request CUDA ordinal zero, pass CPU filterbanks, and surface a provider failure."""
    fake = fake_wespeaker
    extractor = WeSpeaker(fake.model, device="cuda:0")
    fake.runtime.preload_dlls.assert_called_once_with()
    fake.runtime.InferenceSession.assert_called_once_with(
        str(fake.model), providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    )
    fake.session.disable_fallback.assert_called_once_with()
    assert extractor.parameters["provider"] == "CUDAExecutionProvider"
    assert extractor.parameters["device"] == "cuda:0"
    fake.session.run.side_effect = fake.ep_fail("provider failed")
    samples = np.ones(48000, dtype=np.float32)
    assert extractor(samples) == (None, "failed", "speaker_backend_error: provider failed")
    assert fake.torch.as_tensor.call_args.kwargs == {"device": "cpu"}
    assert isinstance(fake.session.run.call_args.args[1]["feats"], np.ndarray)


def test_wespeaker_cpu_uses_only_cpu_provider(fake_wespeaker: SimpleNamespace) -> None:
    """Explicitly select CPU even with a CUDA-capable runtime."""
    fake = fake_wespeaker
    fake.session.get_providers.return_value = ["CPUExecutionProvider"]
    extractor = WeSpeaker(fake.model)
    fake.runtime.InferenceSession.assert_called_once_with(str(fake.model), providers=["CPUExecutionProvider"])
    fake.runtime.preload_dlls.assert_not_called()
    fake.runtime.get_available_providers.assert_not_called()
    assert extractor.parameters["provider"] == "CPUExecutionProvider"
    assert "device" not in extractor.parameters


def test_wespeaker_cuda_rejects_fallback(fake_wespeaker: SimpleNamespace) -> None:
    """Reject a CUDA-capable wheel whose WeSpeaker session only initializes CPU."""
    fake_wespeaker.session.get_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match=r"WeSpeaker model at .* did not initialize CUDAExecutionProvider"):
        WeSpeaker(fake_wespeaker.model, device="cuda:0")
    fake_wespeaker.session.disable_fallback.assert_not_called()


def test_wespeaker_cuda_rejects_missing_provider_before_provisioning(fake_wespeaker: SimpleNamespace) -> None:
    """Explain a missing CUDA provider before resolving the default model."""
    fake_wespeaker.runtime.get_available_providers.return_value = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="WeSpeaker requires ONNX Runtime CUDAExecutionProvider"):
        WeSpeaker(device="cuda:0")
    fake_wespeaker.runtime.InferenceSession.assert_not_called()


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_WESPEAKER") != "1", reason="requires local WeSpeaker assets")
def test_wespeaker_matches_official_onnx_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare raw embeddings at distinct lengths using one model and the official frontend."""
    import onnxruntime as ort
    import torch

    assets = Path(os.environ["RTSS_WESPEAKER_TEST_ASSETS"])
    model = assets / MODEL_NAME
    example = importlib.util.spec_from_file_location("wespeaker_infer_onnx", assets / "infer_onnx.py")
    assert example is not None and example.loader is not None
    official = importlib.util.module_from_spec(example)
    example.loader.exec_module(official)

    def load_wav(path: Path) -> tuple[torch.Tensor, int]:
        """Use the same float WAV decoder for both paths, without TorchCodec."""
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio.T)
        return waveform, rate

    monkeypatch.setattr(official.torchaudio, "load", load_wav)
    extractor = WeSpeaker(model)
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    official_session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])

    random = np.random.default_rng(812)
    for sample_count in (48000, 64321):
        waveform = random.uniform(-0.25, 0.25, size=sample_count).astype(np.float32)
        path = tmp_path / f"input_{sample_count}.wav"
        sf.write(path, waveform, 16000, subtype="FLOAT")
        features = official.compute_fbank(path).unsqueeze(0).numpy()
        (expected,) = official_session.run(["embs"], {"feats": features})
        actual, status, reason = extractor(waveform)
        assert (status, reason) == ("scored", None)
        assert actual is not None
        assert actual.shape == (256,)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected[0], rtol=1e-5, atol=1e-5)

    for value, outcome in ((0.0, ("undefined", "zero_norm_embedding")), (np.nan, ("failed", "nonfinite_embedding"))):
        invalid = np.full((1, 256), value, dtype=np.float32)
        monkeypatch.setattr(extractor._session, "run", lambda *_args, invalid=invalid: [invalid])
        assert extractor(waveform) == (None, *outcome)
