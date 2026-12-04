"""Run DialogueSidon2 on mixture/enrollment pairs and save target-left WAVs."""

from __future__ import annotations

import argparse
import json
import logging
from importlib.metadata import distribution, version
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf
from baseline_utils import get_mixture_enrollment_pairs
from enrollment_matching import EnrollmentMatcher, enrollment_matching_log_path

from realtime_speech_separation.evaluation.reporting import content_digest
from realtime_speech_separation.utils.cli_utils import write_inference_args

if TYPE_CHECKING:
    from sidon.model.dialoguesidon2.lightning_module import DialogueSidon2

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "sarulab-speech/DialogueSidon2"
WINDOW_SECONDS = 30.0
OVERLAP_SECONDS = 5.0
WAV_SUBTYPE = "FLOAT"
_RELEASE_FILES = ("config.json", "model.safetensors")


def _resolve_model(model_path: str) -> tuple[Path, dict[str, object]]:
    """Resolve a native release directory and identify its weights for the argument record."""
    local_path = Path(model_path).expanduser()
    if local_path.is_dir():
        digests = {name: content_digest(local_path / name) for name in _RELEASE_FILES}
        return local_path, {"bundle_sha256": digests}

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        snapshot = snapshot_download(model_path, allow_patterns=list(_RELEASE_FILES))
    except HfHubHTTPError as exc:
        raise RuntimeError(f"Cannot download model {model_path}: {exc}") from exc
    bundle = Path(snapshot)
    return bundle, {"repo_id": model_path, "revision": bundle.name}


def _upstream_provenance() -> dict[str, str]:
    """Read the exact Sidon commit recorded by pip when installing from Git."""
    package = distribution("sidon")
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    revision = origin.get("vcs_info", {}).get("commit_id")
    if not revision:
        raise RuntimeError("Install Sidon from Git with dialoguesidon2_setup.sh to record its revision")
    return {"version": package.version, "revision": revision}


def _run_pair(model: DialogueSidon2, matcher: EnrollmentMatcher, mixture: Path, enrollment: Path, output: Path) -> None:
    """Separate the whole mixture, then save its native rate and match the target channel."""
    import torchaudio
    from sidon.dialoguesidon2 import infer

    # Sidon handles the downmix, resampling, window alignment and crossfades.
    waveform, sample_rate = torchaudio.load(str(mixture))
    if not waveform.numel():
        raise ValueError("Mixture is empty")
    tracks = infer.separate(model, waveform, sample_rate, WINDOW_SECONDS, OVERLAP_SECONDS)
    stereo = tracks.T.numpy()

    # Invalidate any old log before updating the WAV. Matching writes a new log on success.
    matching_log = enrollment_matching_log_path(output)
    matching_log.unlink(missing_ok=True)
    try:
        sf.write(output, stereo, infer.SAMPLE_RATE, subtype=WAV_SUBTYPE)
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
        "--model_path", default=DEFAULT_MODEL, help=f"Local release directory or Hub ID ({DEFAULT_MODEL})."
    )
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pairs = get_mixture_enrollment_pairs(str(args.input_dir), args.input_filter)
    if not pairs:
        logger.info("No mixture/enrollment pairs selected in %s", args.input_dir)
        return 0

    # Establish the run identity before checking for completed outputs.
    try:
        import torch
        from sidon.dialoguesidon2 import infer

        upstream = _upstream_provenance()
        bundle, model_provenance = _resolve_model(args.model_path)
        matcher = EnrollmentMatcher()
        device = torch.device("cuda:0")
        settings = {
            "baseline": "DialogueSidon2",
            "checkpoint": "DialogueSidon2",
            "upstream": upstream,
            "model": model_provenance,
            "backend": "pytorch",
            "backend_versions": {
                **{name: version(name) for name in ("torch", "torchaudio", "transformers", "descript-audio-codec")},
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
            },
            "device": str(device),
            "window_seconds": WINDOW_SECONDS,
            "overlap_seconds": OVERLAP_SECONDS,
            "sample_rate": infer.SAMPLE_RATE,
            "wav_subtype": WAV_SUBTYPE,
            "enrollment_matching": matcher.settings,
        }
        inference_hash = write_inference_args(args.input_dir, settings)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Cannot prepare DialogueSidon2 inference: %s", exc)
        return 1

    # Load the separator only if there is a pair that needs inference.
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
                from sidon.dialoguesidon2.release import load_model

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is unavailable")
                model = load_model(bundle, device)
                if model.device != device:
                    raise RuntimeError(f"Expected model on {device}, got {model.device}")
                logger.info("Loaded DialogueSidon2 on %s", device)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Cannot load DialogueSidon2: %s", exc)
                return 1
        try:
            _run_pair(model, matcher, mixture, enrollment, output)
        except (AssertionError, OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            logger.info("Saved %s", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
