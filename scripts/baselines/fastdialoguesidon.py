"""Run FastDialogueSidon Triton on mixture/enrollment pairs and save target-left WAVs."""

from __future__ import annotations

import argparse
import fcntl
import logging
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from baseline_utils import get_mixture_enrollment_pairs
from enrollment_matching import EnrollmentMatcher, enrollment_matching_log_path
from numpy.typing import NDArray

from realtime_speech_separation.evaluation.reporting import content_digest
from realtime_speech_separation.utils.cli_utils import write_inference_args

if TYPE_CHECKING:
    from fds_triton.runtime import TritonPipeline

logger = logging.getLogger(__name__)
MAX_SECONDS = 120
BUCKET_SECONDS = 10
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


def _upstream_source(package: Path) -> dict[str, object]:
    """Identify the editable upstream checkout and fingerprint the imported Python sources."""
    git = ["git", "-C", str(package)]
    try:
        subprocess.run([*git, "ls-files", "--error-unmatch", "--", "runtime.py"], capture_output=True, check=True)
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Install the official FastDialogueSidon triton directory from a Git checkout with pip -e"
        ) from exc
    digests = {str(path.relative_to(package)): content_digest(path) for path in sorted(package.rglob("*.py"))}
    return {"repository": "higurashi-ai/FastDialogueSidon", "commit": revision, "source_sha256": digests}


def _validate_mixture(mixture: str) -> None:
    """Reject empty or overlength audio using its original frame count and rate."""
    info = sf.info(mixture)
    if info.frames <= 0:
        raise ValueError("Mixture is empty")
    if info.frames > MAX_SECONDS * info.samplerate:
        raise ValueError(f"Mixture exceeds {MAX_SECONDS} seconds ({info.frames} frames at {info.samplerate} Hz)")


def _save_native_tracks(wav: Path, pcm: NDArray[np.int16]) -> None:
    """Use the upstream mono WAV writer, then interleave its two native PCM tracks."""
    from fds_triton.runtime import write_wav_int16

    left_path, right_path = wav.parent / "spk0.wav", wav.parent / "spk1.wav"
    write_wav_int16(left_path, pcm[0])
    write_wav_int16(right_path, pcm[1])
    left, rate = sf.read(left_path, dtype="int16")
    right, right_rate = sf.read(right_path, dtype="int16")
    if rate != right_rate or left.shape != right.shape or left.ndim != 1:
        raise ValueError("Native speaker tracks must be mono with matching rates and frame counts")
    stereo = np.column_stack((left, right))
    sf.write(wav, stereo, rate, subtype="PCM_16")


def _run_pair(
    pipe: TritonPipeline,
    matcher: EnrollmentMatcher,
    mixture: Path,
    enrollment: Path,
    output: Path,
    seed: int,
    args_record: Path,
    overwrite: bool,
) -> None:
    """Separate, match, and publish both files for one validated mixture."""
    import torch
    from fds_triton.runtime import load_waveform

    # Reset the RNG before the upstream pipeline draws the window's noise.
    waveform = load_waveform(mixture)
    torch.manual_seed(seed)
    audio = pipe.separate(waveform)
    pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16).cpu().numpy()

    # Keep intermediate WAVs out of discovery and preserve complete previous runs on inference failure.
    matching_log = enrollment_matching_log_path(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.stem}.") as directory:
        staged = Path(directory) / output.name
        _save_native_tracks(staged, pcm)
        matcher.match(staged, enrollment)

        # Serialize publication for this inference hash and publish the matching log last.
        with args_record.open("rb+") as record:
            fcntl.flock(record, fcntl.LOCK_EX)
            if not overwrite and output.is_file() and matching_log.is_file():
                return
            matching_log.unlink(missing_ok=True)
            staged.replace(output)
            staged_log = enrollment_matching_log_path(staged)
            staged_log.replace(matching_log)


def main(argv: list[str] | None = None) -> int:
    """Discover, process and report selected pairs, returning nonzero on any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Root of the mixture and enrollment tree.")
    parser.add_argument("--input_filter", nargs="+", help="Case-insensitive substrings of mixture paths.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs for the same settings.")
    parser.add_argument("--bundle", type=Path, default=Path("weights"), help="FastDialogueSidon weights bundle.")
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

        upstream_path = Path(runtime.__file__).resolve().parent
        bundle = args.bundle.expanduser().resolve()
        try:
            torchcodec_version = version("torchcodec")
        except PackageNotFoundError:
            torchcodec_version = None
        settings = {
            "baseline": "FastDialogueSidon",
            "checkpoint": "FastDialogueSidon",
            "upstream": _upstream_source(upstream_path),
            "bundle_sha256": {name: content_digest(bundle / name) for name in _BUNDLE_FILES},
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
            "seed": args.seed,
        }
        matcher = EnrollmentMatcher()
        settings["enrollment_matching"] = matcher.settings
        inference_hash = write_inference_args(args.input_dir, settings)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Cannot prepare FastDialogueSidon inference: %s", exc)
        return 1

    pipe = None
    args_record = args.input_dir / f"args_{inference_hash}.json"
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
            _run_pair(pipe, matcher, mixture, enrollment, output, args.seed, args_record, args.overwrite)
        except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            logger.info("Saved %s", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
