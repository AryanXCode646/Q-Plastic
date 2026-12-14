"""Crash-safe helpers for writing JSON artifacts."""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any


def atomic_write_json(path: str | pathlib.Path, payload: Any) -> None:
    """Replace a JSON artifact only after serialization and flushing succeed."""
    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
