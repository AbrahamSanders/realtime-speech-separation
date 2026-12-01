"""Load the optional ONNX runtime and verify CUDA session placement."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
CUDA_SETUP = (
    "Install onnxruntime-gpu with matching CUDA and cuDNN libraries, "
    "and check the NVIDIA driver and CUDA_VISIBLE_DEVICES."
)


def load_onnxruntime(component: str, *, cuda: bool) -> ModuleType:
    """Import either wheel and make CUDA libraries available before model loading."""
    try:
        import onnxruntime as ort
    except (ImportError, OSError, RuntimeError) as exc:
        setup = CUDA_SETUP if cuda else "Install one ONNX Runtime wheel (onnxruntime or onnxruntime-gpu)."
        raise RuntimeError(f"{component} could not import ONNX Runtime. {setup} {exc}") from exc
    if not cuda:
        return ort
    try:
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            preload()
        providers = ort.get_available_providers()
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"{component} could not prepare ONNX Runtime for CUDA. {CUDA_SETUP} {exc}") from exc
    if CUDA_PROVIDER not in providers:
        raise RuntimeError(f"{component} requires ONNX Runtime {CUDA_PROVIDER}. {CUDA_SETUP}")
    return ort


def verify_cuda_session(session: InferenceSession, model: str) -> str:
    """Require CUDA as the first provider and prevent session-wide CPU retries."""
    providers = session.get_providers()
    if not providers or providers[0] != CUDA_PROVIDER:
        raise RuntimeError(f"{model} did not initialize {CUDA_PROVIDER} (active providers: {providers}). {CUDA_SETUP}")
    session.disable_fallback()
    return providers[0]
