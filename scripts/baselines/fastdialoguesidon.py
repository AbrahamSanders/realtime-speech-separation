"""Run FastDialogueSidon Triton on mixture/enrollment pairs and save target-left WAVs."""

from __future__ import annotations

import argparse
import logging
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf
from baseline_utils import get_mixture_enrollment_pairs
from enrollment_matching import EnrollmentMatcher, enrollment_matching_log_path

from realtime_speech_separation.evaluation.reporting import content_digest
from realtime_speech_separation.utils.cli_utils import write_inference_args

if TYPE_CHECKING:
    from fds_triton.runtime import TritonPipeline

logger = logging.getLogger(__name__)
MAX_SECONDS = 120
BUCKET_SECONDS = 10
DEFAULT_MODEL = "higurashi-ai/FastDialogueSidon"
_BUNDLE_FILES = (
    "config.json",
    "encoder/config.json",
    "encoder/model.safetensors",
    "diffusion_head/config.json",
    "diffusion_head/model.safetensors",
    "vocoder/config.json",
    "vocoder/model.safetensors",
    "stats.safetensors",
)


def _resolve_model(model_path: str) -> tuple[Path, dict[str, object]]:
    """Return the local bundle path and the provenance of its downloaded or local files."""
    local_path = Path(model_path).expanduser()
    if local_path.is_dir():
        digests = {name: content_digest(local_path / name) for name in _BUNDLE_FILES}
        return local_path, {"bundle_sha256": digests}

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        snapshot = snapshot_download(model_path, allow_patterns=list(_BUNDLE_FILES))
    except HfHubHTTPError as exc:
        raise RuntimeError(f"Cannot download model {model_path}: {exc}") from exc
    bundle = Path(snapshot)
    return bundle, {"repo_id": model_path, "revision": bundle.name}


def _run_settings(matcher: EnrollmentMatcher, model_provenance: dict[str, object], seed: int) -> dict[str, object]:
    """Record the installed Triton runtime, inference settings, and matcher settings."""
    import torch

    try:
        torchcodec_version = version("torchcodec")
    except PackageNotFoundError:
        torchcodec_version = None
    return {
        "baseline": "FastDialogueSidon",
        "checkpoint": "FastDialogueSidon",
        "upstream_version": version("fds-triton"),
        "model": model_provenance,
        "backend": "triton",
        "backend_versions": {
            **{name: version(name) for name in ("torch", "triton", "torchaudio", "transformers", "safetensors")},
            "cuda": torch.version.cuda,
            "torchcodec": torchcodec_version,
        },
        "device": "cuda",
        "dtype": "fp16",
        "use_graph": True,
        "bucket_seconds": BUCKET_SECONDS,
        "max_batch": 1,
        "gelu_tanh": True,
        "seed": seed,
        "enrollment_matching": matcher.settings,
    }


def _validate_mixture(mixture: str) -> None:
    """Reject empty or overlength audio using its original frame count and rate."""
    info = sf.info(mixture)
    if info.frames <= 0:
        raise ValueError("Mixture is empty")
    if info.frames > MAX_SECONDS * info.samplerate:
        raise ValueError(f"Mixture exceeds {MAX_SECONDS} seconds ({info.frames} frames at {info.samplerate} Hz)")


def _run_pair(
    pipe: TritonPipeline,
    matcher: EnrollmentMatcher,
    mixture: Path,
    enrollment: Path,
    output: Path,
    seed: int,
) -> None:
    """Separate one mixture and save its stereo WAV and enrollment matching log."""
    import torch
    from fds_triton.runtime import OUT_RATE, load_waveform

    # Reset the RNG before the upstream pipeline draws the window's noise.
    waveform = load_waveform(mixture)
    torch.manual_seed(seed)
    audio = pipe.separate(waveform)
    pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()

    # Interleave the native tracks and invalidate any old log before updating the WAV.
    stereo = pcm.T
    matching_log = enrollment_matching_log_path(output)
    matching_log.unlink(missing_ok=True)
    try:
        sf.write(output, stereo, OUT_RATE, subtype="PCM_16")
        matcher.match(output, enrollment)
    except Exception:
        output.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Discover, process and report selected pairs, returning nonzero on any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Root of the mixture and enrollment tree.")
    parser.add_argument("--input_filter", nargs="+", help="Case-insensitive substrings of mixture paths.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs for the same settings.")
    parser.add_argument(
        "--model_path", default=DEFAULT_MODEL, help=f"Local bundle directory or Hub ID ({DEFAULT_MODEL})."
    )
    parser.add_argument("--seed", type=int, default=42, help="PyTorch seed reset for each mixture (default 42).")
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Check original durations before loading any mixture through the truncating upstream loader.
    pairs = get_mixture_enrollment_pairs(str(args.input_dir), args.input_filter)
    if not pairs:
        logger.info("No mixture/enrollment pairs selected in %s", args.input_dir)
        return 0
    valid_pairs = []
    failed = False
    for mixture, enrollment in pairs:
        try:
            _validate_mixture(mixture)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            valid_pairs.append((Path(mixture), Path(enrollment)))
    if not valid_pairs:
        return 1

    # Resolve provenance once per invocation, with one matcher and at most one Triton pipeline.
    try:
        import torch
        from fds_triton import runtime

        bundle, model_provenance = _resolve_model(args.model_path)
        matcher = EnrollmentMatcher()
        settings = _run_settings(matcher, model_provenance, args.seed)
        inference_hash = write_inference_args(args.input_dir, settings)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Cannot prepare FastDialogueSidon inference: %s", exc)
        return 1

    pipe = None
    for mixture, enrollment in valid_pairs:
        output = mixture.with_name(f"{mixture.stem}_separated_{inference_hash}.wav")
        matching_log = enrollment_matching_log_path(output)
        if not args.overwrite and output.is_file() and matching_log.is_file():
            logger.info("Reusing %s", output)
            continue
        if pipe is None:
            try:
                pipe = runtime.TritonPipeline(bundle, bucket_seconds=BUCKET_SECONDS, dtype=torch.float16)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error("Cannot load FastDialogueSidon on CUDA: %s", exc)
                return 1
        try:
            _run_pair(pipe, matcher, mixture, enrollment, output, args.seed)
        except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            logger.info("Saved %s", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
