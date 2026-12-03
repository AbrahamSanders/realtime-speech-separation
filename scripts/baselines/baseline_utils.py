"""Shared utilities for the standalone baseline inference scripts."""

import logging
import os

from realtime_speech_separation.utils.data_utils import get_audio_files

logger = logging.getLogger(__name__)


def get_mixture_enrollment_pairs(input_dir: str, input_filter: str | list[str] | None = None) -> list[tuple[str, str]]:
    """Find sorted (mixture, enrollment) paths and skip mixtures without an enrollment."""
    mixtures = get_audio_files(
        input_dir,
        filter_include=input_filter,
        filter_exclude=["_enrollment.", "_reference.", "_separated_"],
    )
    pairs = []
    for mixture in mixtures:
        stem, extension = os.path.splitext(mixture)
        enrollment = f"{stem}_enrollment{extension}"
        if os.path.isfile(enrollment):
            pairs.append((mixture, enrollment))
        else:
            logger.warning("Skipping %s: missing enrollment %s", mixture, enrollment)
    return pairs
