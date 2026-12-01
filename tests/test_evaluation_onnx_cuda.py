"""Opt-in profiling for the verified DNSMOS and WeSpeaker ONNX exports."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from realtime_speech_separation.evaluation.metrics import DNSMOS_MODEL_DIGESTS, DnsmosP808
from realtime_speech_separation.evaluation.speaker import MODEL_NAME, WeSpeaker


@pytest.mark.metric_backend
@pytest.mark.skipif(os.environ.get("RTSS_TEST_EVAL_ONNX_CUDA") != "1", reason="requires CUDA and local ONNX models")
def test_real_onnx_cuda_profiles_kernels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Score with CUDA OrtValue feeds and observe CUDA kernels in all three sessions."""
    import onnxruntime as ort
    from torchmetrics.functional.audio import dnsmos

    assets = Path(os.environ["RTSS_WESPEAKER_TEST_ASSETS"])
    session_factory = ort.InferenceSession
    sessions = {}

    def profile_session(path, *, sess_options=None, **kwargs):
        """Turn on profiling without changing provider settings."""
        name = Path(path).name
        options = ort.SessionOptions() if sess_options is None else sess_options
        options.enable_profiling = True
        options.profile_file_prefix = str(tmp_path / name)
        session = session_factory(path, sess_options=options, **kwargs)
        sessions[name] = session
        if name in DNSMOS_MODEL_DIGESTS:
            run = session.run

            def run_cuda_feeds(output_names, input_feed):
                """Require TorchMetrics to supply the DNSMOS input as a CUDA OrtValue."""
                value = input_feed["input_1"]
                assert isinstance(value, ort.OrtValue) and value.device_name().lower() == "cuda"
                return run(output_names, input_feed)

            session.run = run_cuda_feeds
        return session

    model_dir = Path(dnsmos.DNSMOS_DIR).expanduser() / "DNSMOS"
    assert all((model_dir / name).is_file() for name in DNSMOS_MODEL_DIGESTS)
    monkeypatch.setattr(ort, "InferenceSession", profile_session)
    monkeypatch.setattr(dnsmos, "InferenceSession", profile_session)
    time = np.arange(48000) / 16000
    envelope = np.maximum(np.sin(2 * np.pi * 3 * time), 0)
    samples = (0.4 * envelope * np.sin(2 * np.pi * 190 * time)).astype(np.float32)

    quality = DnsmosP808(device="cuda:0")
    speaker = WeSpeaker(assets / MODEL_NAME, device="cuda:0")
    assert quality(samples).status == "scored"
    embedding, status, reason = speaker(samples)
    assert (status, reason) == ("scored", None)
    assert embedding is not None and embedding.shape == (256,)
    assert dnsmos._cached_load_session.cache_info().misses == 2
    assert sessions.keys() == DNSMOS_MODEL_DIGESTS.keys() | {MODEL_NAME}
    for session in sessions.values():
        assert session.get_provider_options()["CUDAExecutionProvider"]["device_id"] == "0"
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text())
        cuda_kernels = [
            event
            for event in events
            if event["cat"] == "Node" and event["args"].get("provider") == "CUDAExecutionProvider"
        ]
        assert cuda_kernels, f"No CUDA kernels recorded in {profile.name}"
