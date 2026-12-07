"""Run WeSep Real-TSE on mixture/enrollment pairs and save mono target WAVs."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import soundfile as sf
from baseline_utils import get_mixture_enrollment_pairs

from realtime_speech_separation.evaluation.reporting import content_digest
from realtime_speech_separation.utils.cli_utils import write_inference_args

if TYPE_CHECKING:
    from wesep.cli.extractor import Extractor

logger = logging.getLogger(__name__)
CHECKPOINTS = ("tfmap_context_100", "tfmap_context_causal_100")
CHECKPOINT_FILES = ("avg_model.pt", "config.yaml")
CHECKPOINT_ARCHIVE_ID = "1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC"
CHECKPOINT_ARCHIVE_SHA256 = "0a7e44050b1235db209181d7cda29ac93487fbb981ec768d3062b3243c49ce98"
DEVICE = "cuda"
SAMPLE_RATE = 16_000
MAX_MIXTURE_SECONDS = 60


def _resolve_model(model_path: str) -> Path:
    """Resolve a local model directory or cache an official Real-TSE checkpoint."""
    local_path = Path(model_path).expanduser()
    if local_path.is_dir():
        return local_path
    if model_path not in CHECKPOINTS:
        choices = ", ".join(CHECKPOINTS)
        raise ValueError(f"Expected a Real-TSE checkpoint name ({choices}) or a local directory: {model_path}")

    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    pretrained_dir = cache_root / "rtss" / "baselines" / "wesep_real_tse"
    checkpoint = pretrained_dir / model_path
    if all((checkpoint / filename).is_file() for filename in CHECKPOINT_FILES):
        return checkpoint

    # Google Drive serves both variants in one archive behind a confirmation page.
    from gdown import download
    from gdown.exceptions import DownloadError

    pretrained_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pretrained_dir, prefix=".wesep-") as temporary:
        staging = Path(temporary)
        archive = staging / "checkpoints.zip"
        logger.info("Downloading the official WeSep Real-TSE checkpoint archive")
        try:
            downloaded = download(id=CHECKPOINT_ARCHIVE_ID, output=str(archive), use_cookies=False)
        except DownloadError as exc:
            raise RuntimeError(f"Google Drive checkpoint download failed: {exc}") from exc
        if downloaded is None:
            raise RuntimeError("Google Drive did not return the WeSep checkpoint archive")
        digest = content_digest(archive)
        if digest != CHECKPOINT_ARCHIVE_SHA256:
            raise RuntimeError(f"WeSep checkpoint archive SHA-256 mismatch: got {digest}")

        # Stage only the files used by the two Real-TSE variants.
        with ZipFile(archive) as bundle:
            for variant in CHECKPOINTS:
                target_dir = staging / variant
                target_dir.mkdir()
                for filename in CHECKPOINT_FILES:
                    member = f"{variant}/{filename}"
                    target = target_dir / filename
                    with bundle.open(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)

        # Publish each file atomically and retain any complete local checkpoint.
        for variant in CHECKPOINTS:
            destination = pretrained_dir / variant
            if all((destination / filename).is_file() for filename in CHECKPOINT_FILES):
                continue
            destination.mkdir(exist_ok=True)
            # Replace any file left by an incomplete run before filling the missing slot.
            filenames = sorted(CHECKPOINT_FILES, key=lambda filename: not (destination / filename).is_file())
            for filename in filenames:
                (staging / variant / filename).replace(destination / filename)
    return checkpoint


def _run_settings(checkpoint: Path, seed: int) -> dict[str, object]:
    """Record the checkpoint contents, installed runtime, and upstream inference defaults."""
    for filename in CHECKPOINT_FILES:
        path = checkpoint / filename
        if not path.is_file():
            raise FileNotFoundError(f"WeSep checkpoint is missing {path}")
    digests = {filename: content_digest(checkpoint / filename) for filename in CHECKPOINT_FILES}
    return {
        "baseline": "WeSep Real-TSE",
        "upstream_version": version("wesep"),
        "model": {"checkpoint": checkpoint.name, "sha256": digests},
        "backend": "pytorch",
        "backend_versions": {
            name: version(name)
            for name in ("torch", "torchaudio", "numpy", "soundfile", "wespeaker", "PyYAML", "silero-vad")
        },
        "device": DEVICE,
        "sample_rate": SAMPLE_RATE,
        "vad": False,
        "waveform_norm": True,
        "output_norm": True,
        "seed": seed,
        "cudnn_benchmark": True,
    }


def _validate_mixture(mixture: Path) -> None:
    """Reject empty mixtures and those over 60 seconds at the original sample rate."""
    info = sf.info(mixture)
    if info.frames <= 0:
        raise ValueError("Mixture is empty")
    if info.frames > MAX_MIXTURE_SECONDS * info.samplerate:
        duration = info.frames / info.samplerate
        raise ValueError(f"Mixture is {duration:.6f} seconds; WeSep accepts at most {MAX_MIXTURE_SECONDS} seconds")


def _load_model(checkpoint: Path) -> Extractor:
    """Load the installed WeSep extractor with its upstream CLI settings."""
    from wesep import load_model_local

    model = load_model_local(str(checkpoint))
    model.set_resample_rate(SAMPLE_RATE)
    model.set_vad(False)
    model.set_device(DEVICE)
    model.set_output_norm(True)
    return model


def _run_pair(model: Extractor, mixture: Path, enrollment: Path, output: Path, seed: int) -> None:
    """Extract the mono target with the loaded model and save it as a WAV."""
    from wesep.utils.utils import set_seed

    # Reset the enrollment filterbank dither for each pair, including the first.
    set_seed(seed)
    speech = model.extract_speech(str(mixture), str(enrollment))
    if speech is None or speech.ndim != 2 or speech.shape[0] < 1 or speech.shape[1] < 1:
        raise ValueError("WeSep did not return a nonempty target")
    target = speech[0]
    try:
        sf.write(output, target, SAMPLE_RATE)
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt):
        output.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Run selected mixture/enrollment pairs and reuse completed targets by hash."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Root of the mixture and enrollment tree.")
    parser.add_argument("--input_filter", nargs="+", help="Case-insensitive substrings of mixture paths.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs for the same settings.")
    parser.add_argument("--seed", type=int, default=42, help="WeSep seed reset for each mixture (default 42).")
    choices = ", ".join(CHECKPOINTS)
    parser.add_argument(
        "--model_path",
        required=True,
        help=f"Official Real-TSE checkpoint name ({choices}) or local directory with avg_model.pt and config.yaml.",
    )
    args = parser.parse_args(argv)
    # WeSep's seed helper also calls NumPy's unsigned 32-bit seeding API.
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pairs = get_mixture_enrollment_pairs(str(args.input_dir), args.input_filter)
    if not pairs:
        logger.info("No mixture/enrollment pairs selected in %s", args.input_dir)
        return 0

    try:
        checkpoint = _resolve_model(args.model_path)
        settings = _run_settings(checkpoint, args.seed)
        inference_hash = write_inference_args(args.input_dir, settings)
    except (ImportError, OSError, RuntimeError, ValueError, BadZipFile) as exc:
        logger.error("Cannot prepare WeSep inference: %s", exc)
        return 1

    model = None
    failed = False
    for mixture_path, enrollment_path in pairs:
        mixture = Path(mixture_path).absolute()
        enrollment = Path(enrollment_path).absolute()
        output = mixture.with_name(f"{mixture.stem}_separated_{inference_hash}.wav")
        if not args.overwrite and output.is_file():
            logger.info("Reusing %s", output)
            continue
        try:
            _validate_mixture(mixture)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
            continue
        if model is None:
            try:
                model = _load_model(checkpoint)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Cannot load WeSep: %s", exc)
                return 1
            logger.info("Loaded %s on %s", checkpoint.name, DEVICE)
        try:
            _run_pair(model, mixture, enrollment, output, args.seed)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", mixture, exc)
            failed = True
        else:
            logger.info("Saved %s", output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
