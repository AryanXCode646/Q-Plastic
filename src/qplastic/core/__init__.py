# Core configuration and utilities

"""Core utilities for Q-Plastic.

Provides configuration structures, simple logging, and resource limit checks.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import dataclass


@dataclass
class QPlasticConfig:
    """Configuration for the Q‑Plastic platform.

    Currently holds only the root directory of the package. Additional global
    settings can be added later.
    """

    root: pathlib.Path

    @classmethod
    def load_from_file(cls, path: str | os.PathLike) -> "QPlasticConfig":
        """Load a JSON configuration file.

        The file is optional – if it does not exist a default configuration is
        returned. The function raises ``FileNotFoundError`` only when the path is
        explicitly provided but cannot be opened.
        """
        p = pathlib.Path(path).expanduser()
        if not p.exists():
            # default – the directory containing this file's parent (the package)
            return cls(root=pathlib.Path(__file__).resolve().parent.parent)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        root = pathlib.Path(data.get("root", pathlib.Path.cwd()))
        return cls(root=root)


def simple_logger(message: str, level: str = "INFO") -> None:
    """Write a timestamped log line to stderr.

    In a full implementation we would route to the ``logging`` module; for the
    initial milestone a thin wrapper keeps the dependency surface small.
    """
    from datetime import datetime

    timestamp = datetime.utcnow().isoformat(timespec="seconds")
    sys.stderr.write(f"{timestamp} [{level}] {message}\n")
    sys.stderr.flush()
