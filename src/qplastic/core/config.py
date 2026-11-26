"""Configuration utilities for Q-Plastic.

Provides a thin wrapper around a JSON configuration file. The default
behaviour loads a config that points to the project root.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any


@dataclass
class QPlasticConfig:
    """Root configuration object.

    Attributes
    ----------
    root: pathlib.Path
        Absolute path to the top-level directory of the Q-Plastic project.
    """

    root: pathlib.Path

    @classmethod
    def load_from_file(cls, path: str | pathlib.Path | None = None) -> "QPlasticConfig":
        """Load configuration from *path* if it exists.

        If *path* is ``None``, empty, or the file does not exist, a default
        configuration pointing at the project root (three levels above
        ``src/qplastic/core/config.py``) is returned.
        """
        default_root = pathlib.Path(__file__).resolve().parents[3]
        if not path:
            return cls(root=default_root)
        p = pathlib.Path(path).expanduser()
        if not p.is_file():
            return cls(root=default_root)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        root = pathlib.Path(data.get("root", pathlib.Path.cwd()))
        return cls(root=root)

    def as_dict(self) -> dict[str, Any]:
        return {"root": str(self.root)}


__all__ = ["QPlasticConfig"]
