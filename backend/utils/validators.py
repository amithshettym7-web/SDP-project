"""Input validation helpers for uploaded and live audio payloads."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from werkzeug.datastructures import FileStorage


class ValidationError(ValueError):
    """Raised when an API request payload fails validation."""


def validate_audio_upload(
    file_storage: FileStorage | None,
    allowed_extensions: Iterable[str],
    max_bytes: int,
) -> Tuple[bytes, str]:
    """Validate an uploaded audio file and return (raw_bytes, safe_filename)."""
    if file_storage is None or not file_storage.filename:
        raise ValidationError("No audio file was provided in the 'file' form field.")

    filename = Path(file_storage.filename).name
    ext = Path(filename).suffix.lower()
    allowed = {e.lower() for e in allowed_extensions}
    if ext not in allowed:
        raise ValidationError(
            f"Unsupported audio format '{ext or 'unknown'}'. Allowed formats: {', '.join(sorted(allowed))}."
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValidationError(f"Uploaded file '{filename}' is empty.")

    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValidationError(
            f"Uploaded file '{filename}' exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    return raw_bytes, filename
