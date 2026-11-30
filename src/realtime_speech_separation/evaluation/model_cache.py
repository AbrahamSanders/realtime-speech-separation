"""Download and cache checksum-pinned evaluation models."""

import shutil
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from .reporting import content_digest


def cache_verified_model(url: str, path: Path, expected_digest: str) -> str:
    """Return the verified SHA-256, downloading to `path` if needed.

    Raise RuntimeError for I/O or checksum failures. A failed download leaves
    the destination untouched.
    """
    try:
        if path.is_file():
            digest = content_digest(path)
            if digest == expected_digest:
                return digest

        # Stage on the same filesystem so concurrent runs only publish verified files.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
            temporary = Path(staging) / path.name
            with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            digest = content_digest(temporary)
            if digest != expected_digest:
                raise RuntimeError(
                    f"Downloaded file did not match the expected SHA-256 (expected {expected_digest}, got {digest})"
                )
            temporary.replace(path)
    except (OSError, HTTPException) as exc:
        raise RuntimeError(f"Model cache I/O failed: {exc}") from exc
    return digest
