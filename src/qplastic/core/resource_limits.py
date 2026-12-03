"""Resource limit utilities for quantum simulations.

Provides estimators for statevector and density-matrix memory usage, including
conservative workspace/result-buffer overhead, and checks against available RAM.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None


def _available_ram_bytes() -> Optional[int]:
    """Return the amount of *available* RAM in bytes, or ``None`` if unavailable."""
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except Exception:
        pass
    return None


def get_process_rss_bytes() -> Optional[int]:
    """Return the current process resident set size (RSS) in bytes, or ``None`` if unavailable."""
    if psutil is not None:
        try:
            return int(psutil.Process().memory_info().rss)
        except Exception:
            pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except Exception:
        pass
    return None


def estimate_memory(
    n_qubits: int,
    method: Literal["statevector", "density"] = "statevector",
    *,
    precision: Literal["complex64", "complex128"] = "complex128",
) -> int:
    """Estimate raw array memory in bytes for a simulation state.

    * ``statevector`` – ``bytes_per_amp * 2^n``
    * ``density`` – ``bytes_per_amp * 4^n``
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    if precision not in ("complex64", "complex128"):
        raise ValueError(f"Unsupported precision {precision!r}")
    bytes_per_amp = 8 if precision == "complex64" else 16
    if method == "statevector":
        return bytes_per_amp * (2**n_qubits)
    if method == "density":
        return bytes_per_amp * (4**n_qubits)
    raise ValueError(f"Unsupported method {method}")


def estimate_total_footprint(
    n_qubits: int,
    method: Literal["statevector", "density"] = "statevector",
    *,
    precision: Literal["complex64", "complex128"] = "complex128",
    workspace_multiplier: float = 2.5,
) -> int:
    """Estimate conservative total simulation footprint (state + temporary buffers)."""
    if (
        isinstance(workspace_multiplier, bool)
        or not math.isfinite(workspace_multiplier)
        or workspace_multiplier <= 0.0
    ):
        raise ValueError("workspace_multiplier must be a finite positive number")
    raw = estimate_memory(n_qubits, method=method, precision=precision)
    return int(raw * workspace_multiplier)


def check_memory(
    n_qubits: int,
    method: Literal["statevector", "density"] = "statevector",
    *,
    safety_factor: float = 0.8,
    precision: Literal["complex64", "complex128"] = "complex128",
) -> None:
    """Validate that a simulation fits comfortably into available memory.

    Raises ``MemoryError`` with an informative message if the estimated total
    footprint exceeds ``safety_factor * available_ram``.
    """
    if (
        isinstance(safety_factor, bool)
        or not math.isfinite(safety_factor)
        or not (0.0 < safety_factor <= 1.0)
    ):
        raise ValueError("safety_factor must be finite and in (0, 1]")
    required = estimate_total_footprint(n_qubits, method=method, precision=precision)
    avail = _available_ram_bytes()
    if avail is None:
        return
    if required > safety_factor * avail:
        raise MemoryError(
            f"Requested {method} simulation for {n_qubits} qubits ({precision}) is estimated "
            f"to need {required / (1024**2):.2f} MiB (with workspace overhead), "
            f"but only {avail / (1024**2):.2f} MiB is available."
        )


def check_array_allocation(
    n_bytes: int,
    *,
    label: str = "array",
    safety_factor: float = 0.8,
    workspace_multiplier: float = 2.5,
) -> None:
    """Preflight check for an arbitrary byte allocation before creating a large array."""
    if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes < 0:
        raise ValueError(f"n_bytes must be a non-negative integer, got {n_bytes!r}")
    if (
        isinstance(safety_factor, bool)
        or not math.isfinite(safety_factor)
        or not (0.0 < safety_factor <= 1.0)
    ):
        raise ValueError("safety_factor must be finite and in (0, 1]")
    if (
        isinstance(workspace_multiplier, bool)
        or not math.isfinite(workspace_multiplier)
        or workspace_multiplier <= 0.0
    ):
        raise ValueError("workspace_multiplier must be a finite positive number")
    required = int(n_bytes * workspace_multiplier)
    avail = _available_ram_bytes()
    if avail is None:
        return
    if required > safety_factor * avail:
        raise MemoryError(
            f"Requested {label} allocation is estimated to need {required / (1024**2):.2f} MiB "
            f"(with workspace overhead), but only {avail / (1024**2):.2f} MiB is available."
        )


__all__ = [
    "estimate_memory",
    "estimate_total_footprint",
    "check_memory",
    "check_array_allocation",
    "_available_ram_bytes",
    "get_process_rss_bytes",
]
