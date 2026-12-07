"""Run Kezek on mixture/enrollment pairs and save target-left WAVs."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from baseline_utils import get_mixture_enrollment_pairs
from enrollment_matching import EnrollmentMatcher, enrollment_matching_log_path

from realtime_speech_separation.evaluation.reporting import content_digest
from realtime_speech_separation.utils.cli_utils import write_inference_args

if TYPE_CHECKING:
    from kezek import Kezek

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "manifestro/kezek-v1"
MODEL_FILES = ("stage1_pairnet.pt", "fingerprint.pt", "separator.pt")
DEVICE = "cuda"
SAMPLE_RATE = 16_000
WAV_SUBTYPE = "PCM_16"
NORMALIZATION_PEAK = 0.9
MINIMUM_PEAK = 1e-4


def _resolve_model(model_path: str) -> tuple[Path, dict[str, object]]:
    """Resolve Kezek weights from a local directory or an exact Hub snapshot."""
    bundle = Path(model_path).expanduser()
    if bundle.is_dir():
        digests = {name: content_digest(bundle / name) for name in MODEL_FILES}
        return bundle, {"bundle_sha256": digests}

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(model_path, allow_patterns=list(MODEL_FILES))
    bundle = Path(snapshot)
    for name in MODEL_FILES:
        if not (bundle / name).is_file():
            raise FileNotFoundError(f"Kezek model snapshot is missing {name}: {bundle}")
    return bundle, {"repo_id": model_path, "revision": bundle.name}


def _run_settings(matcher: EnrollmentMatcher, model_provenance: dict[str, object]) -> dict[str, object]:
    """Record the installed runtime and upstream inference defaults."""
    import torch

    return {
        "baseline": "Kezek",
        "upstream_version": version("kezek"),
        "model": model_provenance,
        "backend": "pytorch",
        "backend_versions": {
            **{name: version(name) for name in ("torch", "torchaudio", "numpy")},
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "device": DEVICE,
        "autocast_dtype": "bfloat16",
        "sample_rate": SAMPLE_RATE,
        "wav_subtype": WAV_SUBTYPE,
        "normalization_peak": NORMALIZATION_PEAK,
        "minimum_peak": MINIMUM_PEAK,
        "window_seconds": 8.0,
        "overlap_seconds": 2.0,
        "batch_size": 32,
        "activity_threshold": 0.3,
        "refinement_passes": 1,
        "spectral_seed": 0,
        "enrollment_matching": matcher.settings,
    }


def _load_model(bundle: Path) -> Kezek:
    """Load the installed upstream model once on the first visible CUDA device."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    # The standalone script has the same name as the installed package.
    script_dir = Path(__file__).resolve().parent
    original_path = sys.path[:]
    sys.path[:] = [entry for entry in original_path if Path(entry).resolve() != script_dir]
    try:
        from kezek import Kezek
    finally:
        sys.path[:] = original_path
    weights = [bundle / name for name in MODEL_FILES]
    return Kezek(*weights, dev=DEVICE)


def _run_pair(model: Kezek, matcher: EnrollmentMatcher, mixture: Path, enrollment: Path, output: Path) -> None:
    """Separate the full mixture, then save and match its native tracks."""
    from kezek.cli import read16k

    # Use Kezek's CLI loader and the same gain before and after model inference.
    waveform = read16k(mixture)
    if not waveform.size:
        raise ValueError("Mixture is empty")
    peak = max(float(np.abs(waveform).max()), MINIMUM_PEAK)
    normalized = (waveform * NORMALIZATION_PEAK / peak).astype(np.float32)
    tracks, _, diagnostics = model(normalized)
    stereo = (tracks * peak / NORMALIZATION_PEAK).T
    logger.info(
        "%s: %.1f s, A %.1f s, B %.1f s, overlap %.1f s",
        mixture,
        diagnostics["seconds"],
        diagnostics["speech_s"]["A"],
        diagnostics["speech_s"]["B"],
        diagnostics["overlap_s"],
    )

    # Mark the pair complete only after the matching log is written for the new WAV.
    matching_log = enrollment_matching_log_path(output)
    matching_log.unlink(missing_ok=True)
    try:
        sf.write(output, stereo, SAMPLE_RATE, subtype=WAV_SUBTYPE)
        matcher.match(output, enrollment)
    except Exception:
        output.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Run the selected pairs, reusing complete outputs and reporting any pair failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Root of the mixture and enrollment tree.")
    parser.add_argument("--input_filter", nargs="+", help="Case-insensitive substrings of mixture paths.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs for the same settings.")
    parser.add_argument(
        "--model_path", default=DEFAULT_MODEL, help=f"Local weights directory or Hub ID (default: {DEFAULT_MODEL})."
    )
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pairs = get_mixture_enrollment_pairs(str(args.input_dir), args.input_filter)
    if not pairs:
        logger.info("No mixture/enrollment pairs selected in %s", args.input_dir)
        return 0

    # Resolve the settings before looking for complete outputs with the same hash.
    try:
        matcher = EnrollmentMatcher()
        bundle, model_provenance = _resolve_model(args.model_path)
        settings = _run_settings(matcher, model_provenance)
        inference_hash = write_inference_args(args.input_dir, settings)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Cannot prepare Kezek inference: %s", exc)
        return 1

    model = None
    failed = False
    for mixture_path, enrollment_path in pairs:
        mixture = Path(mixture_path)
        enrollment = Path(enrollment_path)
        output = mixture.with_name(f"{mixture.stem}_separated_{inference_hash}.wav")
        matching_log = enrollment_matching_log_path(output)
        if not args.overwrite and output.is_file() and matching_log.is_file():
            logger.info("Reusing %s", output)
            continue
        if model is None:
            try:
                model = _load_model(bundle)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Cannot load Kezek: %s", exc)
                return 1
            logger.info("Loaded Kezek on %s", DEVICE)
        try:
            _run_pair(model, matcher, mixture, enrollment, output)
        except (OSError, RuntimeError, ValueError, TypeError, AssertionError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            logger.info("Saved %s", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
