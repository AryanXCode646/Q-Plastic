"""Resource limit utilities for quantum simulations.

Provides a simple estimator for statevector and density‑matrix memory usage and
checks against the system's available RAM.
"""

from __future__ import annotations

from typing import Literal

# Optional psutil import – if unavailable we fall back to /proc/meminfo.
try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None


def _available_ram_bytes() -> int:
    """Return the amount of *available* RAM in bytes.

    Uses ``psutil`` when present; otherwise parses ``/proc/meminfo`` on Linux.
    """
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available)
        except Exception:
            pass
    # Fallback – read /proc/meminfo (Linux only)
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024  # kB to bytes
    except Exception:
        pass
    # If all else fails, return 0 to indicate unknown.
    return 0


def estimate_memory(
    n_qubits: int, method: Literal["statevector", "density"] = "statevector"
) -> int:
    """Estimate memory needed for a simulation.

    * ``statevector`` – 16 × 2ⁿ bytes (complex128 per amplitude)
    * ``density`` – 16 × 4ⁿ bytes (full density matrix)
    """
    if method == "statevector":
        return 16 * (2**n_qubits)
    if method == "density":
        return 16 * (4**n_qubits)
    raise ValueError(f"Unsupported method {method}")


def check_memory(
    n_qubits: int,
    method: Literal["statevector", "density"] = "statevector",
    *,
    safety_factor: float = 0.8,
) -> None:
    """Validate that a simulation fits into memory.

    Raises ``MemoryError`` with an informative message if the required memory
    exceeds ``safety_factor`` × available RAM.
    """
    required = estimate_memory(n_qubits, method)
    avail = _available_ram_bytes()
    if required > safety_factor * avail:
        raise MemoryError(
            f"Requested {method} simulation for {n_qubits} qubits would need "
            f"{required / (1024**2):.2f} MiB, "
            f"but only {avail / (1024**2):.2f} MiB is available."
        )


__all__ = ["estimate_memory", "check_memory"]
