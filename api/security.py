"""Identifiers, filesystem boundaries, and local browser access."""

import re
from pathlib import Path

from fastapi import HTTPException

ORIGINS = (
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:4173", "http://127.0.0.1:4173",
)
EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
MAX_FILES = 12
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(10)
}


def problem(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


def run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value) or value.upper() in RESERVED:
        raise problem(422, "invalid_run_id", "Use up to 80 letters, numbers, underscores, or hyphens for the run ID.")
    return value


def filename(value: str) -> str:
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,119}", value)
        or value.rstrip(" .") != value
        or value.split(".")[0].rstrip().upper() in RESERVED
    ):
        raise problem(422, "invalid_filename", "Choose a simple document filename without path separators.")
    if Path(value).suffix.lower() not in EXTENSIONS:
        raise problem(422, "unsupported_document", "Supported document formats are PDF, TXT, MD, and CSV.")
    return value


def local_entry(parent: Path, name: str) -> Path | None:
    """Refuse symlinks and junctions even when they point back inside the root."""
    path = parent / name
    try:
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or path.resolve().parent != parent:
            return None
    except (OSError, RuntimeError):
        return None
    return path