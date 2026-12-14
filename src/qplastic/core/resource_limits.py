"""Resource limit utilities for quantum simulations.

Provides estimators for statevector and density-matrix memory usage, including
conservative workspace/result-buffer overhead, Linux cgroup-aware memory
detection, and a validated conservative fallback policy when OS memory
measurements are unavailable.

Note on memory quantities:
- **Raw state storage**: Exact byte size of the primary statevector (``16 * 2^n``)
  or density matrix (``16 * 4^n``) in ``complex128``.
- **Temporary workspace estimate**: Conservative heuristic multiplier covering
  intermediate buffers (e.g. Kronecker products, Hermiticity checks, LAPACK
  ``eigvalsh`` workspace). This is a preflight estimate, not a guarantee of
  exact peak RSS.
- **Current process RSS**: Resident set size reported by ``psutil`` or
  ``/proc/self/status`` (``VmRSS``).
- **Measured peak RSS**: OS-level high-water mark (not predicted by preflight).
- **Available memory**: Minimum of host available RAM and any finite Linux
  cgroup remaining memory budget. When neither can be measured, a documented
  conservative fallback policy budget is enforced (not actual measured free RAM).
"""

from __future__ import annotations

import math
import os
import pathlib
import sys
from typing import Any, Dict, Literal, Optional, Tuple

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None

DEFAULT_FALLBACK_MEMORY_MB: int = 512
FALLBACK_MEMORY_ENV_VAR: str = "QPLASTIC_FALLBACK_MEMORY_MB"
_CGROUP_V1_UNLIMITED_THRESHOLD: int = 1 << 60


def get_fallback_memory_budget_bytes() -> int:
    """Return the validated conservative fallback memory budget in bytes.

    Reads ``QPLASTIC_FALLBACK_MEMORY_MB`` if set; otherwise uses
    ``DEFAULT_FALLBACK_MEMORY_MB`` (512 MiB). This is a policy limit applied
    only when measured host/container memory is unavailable, not actual free RAM.
    """
    raw = os.environ.get(FALLBACK_MEMORY_ENV_VAR)
    if raw is None or raw.strip() == "":
        return DEFAULT_FALLBACK_MEMORY_MB * 1024 * 1024
    try:
        mb = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{FALLBACK_MEMORY_ENV_VAR} must be a finite positive number of MiB, got {raw!r}"
        ) from exc
    if not math.isfinite(mb) or mb <= 0.0:
        raise ValueError(
            f"{FALLBACK_MEMORY_ENV_VAR} must be a finite positive number of MiB, got {raw!r}"
        )
    return max(1, int(mb * 1024 * 1024))


def _read_int_file(path: pathlib.Path) -> Optional[int]:
    """Read a non-negative integer from *path*, or return ``None`` if unavailable/malformed."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        val = int(text)
    except ValueError:
        return None
    if val < 0:
        return None
    return val


def _host_available_ram_bytes(
    *, proc_meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo")
) -> Optional[int]:
    """Return host-wide available RAM in bytes, or ``None`` if unavailable."""
    if psutil is not None:
        try:
            avail = int(psutil.virtual_memory().available)
            if avail >= 0:
                return avail
        except Exception:
            pass
    try:
        with proc_meminfo_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        if kb >= 0:
                            return kb * 1024
    except Exception:
        pass
    return None


def _cgroup_memory_info(
    *,
    cgroup_v2_dir: pathlib.Path = pathlib.Path("/sys/fs/cgroup"),
    cgroup_v1_dir: pathlib.Path = pathlib.Path("/sys/fs/cgroup/memory"),
) -> Tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
    """Inspect Linux cgroup v2/v1 memory limits and usage.

    Returns ``(version, limit_bytes, usage_bytes, remaining_bytes)``.
    Unlimited or unreadable limits yield ``None`` for ``limit_bytes`` and
    ``remaining_bytes`` (never misinterpreting unlimited as zero).
    """
    v2_max = cgroup_v2_dir / "memory.max"
    v2_cur = cgroup_v2_dir / "memory.current"
    if v2_max.is_file():
        try:
            raw_max = v2_max.read_text(encoding="utf-8").strip()
        except OSError:
            raw_max = ""
        if raw_max == "max":
            usage = _read_int_file(v2_cur)
            return ("v2", None, usage, None)
        if raw_max:
            try:
                limit = int(raw_max)
            except ValueError:
                limit = -1
            if limit > 0:
                usage = _read_int_file(v2_cur)
                remaining = max(0, limit - usage) if usage is not None else None
                return ("v2", limit, usage, remaining)
            # Malformed (e.g. non-integer or negative) -> treat as unavailable
            return ("v2", None, _read_int_file(v2_cur), None)

    v1_limit = cgroup_v1_dir / "memory.limit_in_bytes"
    v1_usage = cgroup_v1_dir / "memory.usage_in_bytes"
    if v1_limit.is_file():
        v1_limit_val = _read_int_file(v1_limit)
        usage = _read_int_file(v1_usage)
        if v1_limit_val is None or v1_limit_val == 0:
            return ("v1", None, usage, None)
        if v1_limit_val >= _CGROUP_V1_UNLIMITED_THRESHOLD:
            return ("v1", None, usage, None)
        remaining = max(0, v1_limit_val - usage) if usage is not None else None
        return ("v1", v1_limit_val, usage, remaining)

    return (None, None, None, None)


def _available_ram_bytes() -> Optional[int]:
    """Return effective available RAM in bytes (respecting cgroups), or ``None`` if unavailable."""
    host_avail = _host_available_ram_bytes()
    cg_version, cg_limit, cg_usage, cgroup_avail = _cgroup_memory_info()
    if cg_version is not None and cg_limit is not None and cg_usage is None:
        # A finite container cap is active but usage is unreadable. Fail closed
        # instead of treating the full limit as free or falling back to host RAM.
        return 0
    if host_avail is not None and cgroup_avail is not None:
        return min(host_avail, cgroup_avail)
    if host_avail is not None:
        return host_avail
    if cgroup_avail is not None:
        return cgroup_avail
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


def get_memory_diagnostics() -> Dict[str, Any]:
    """Return structured memory-measurement and fallback-policy diagnostics."""
    host_avail = _host_available_ram_bytes()
    cg_ver, cg_limit, cg_usage, cg_avail = _cgroup_memory_info()
    effective = _available_ram_bytes()
    fallback_budget = get_fallback_memory_budget_bytes()
    rss = get_process_rss_bytes()
    fallback_active = effective is None
    return {
        "host_available_bytes": host_avail,
        "cgroup_version": cg_ver,
        "cgroup_limit_bytes": cg_limit,
        "cgroup_usage_bytes": cg_usage,
        "cgroup_available_bytes": cg_avail,
        "effective_available_bytes": effective,
        "measurement_status": (
            "unavailable"
            if cg_ver is not None and cg_limit is not None and cg_usage is None
            else "available"
            if effective is not None
            else "unavailable"
        ),
        "fallback_budget_bytes": fallback_budget,
        "fallback_active": fallback_active,
        "fallback_policy_note": (
            "A finite cgroup cap has unreadable usage; checks fail closed at zero available bytes."
            if cg_ver is not None and cg_limit is not None and cg_usage is None
            else "Conservative policy budget applied when measured memory is unavailable; "
            "not actual measured free RAM."
        ),
        "process_rss_bytes": rss,
        "rss_measurement_status": "available" if rss is not None else "unavailable",
    }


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
    if method not in ("statevector", "density"):
        raise ValueError(f"Unsupported method {method}")
    bytes_per_amp = 8 if precision == "complex64" else 16
    exponent = n_qubits if method == "statevector" else 2 * n_qubits
    max_exponent = (sys.maxsize // bytes_per_amp).bit_length() - 1
    if exponent > max_exponent:
        raise MemoryError(
            f"Estimated {method} allocation for {n_qubits} qubits exceeds the platform "
            "addressable-size limit"
        )
    return bytes_per_amp * (1 << exponent)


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
    if workspace_multiplier > sys.maxsize / raw:
        raise MemoryError(
            "Estimated simulation workspace exceeds the platform addressable-size limit"
        )
    return int(raw * workspace_multiplier)


def _enforce_budget(
    required_bytes: int,
    *,
    label: str,
    safety_factor: float,
    avail: Optional[int],
) -> None:
    if required_bytes > sys.maxsize:
        raise MemoryError(f"Requested {label} exceeds the platform addressable-size limit")
    if avail is not None:
        if required_bytes > safety_factor * avail:
            raise MemoryError(
                f"Requested {label} is estimated to need {required_bytes / (1024**2):.2f} MiB "
                f"(with workspace overhead), but only {avail / (1024**2):.2f} MiB "
                f"of measured memory is available."
            )
        return

    fallback_budget = get_fallback_memory_budget_bytes()
    if required_bytes > safety_factor * fallback_budget:
        raise MemoryError(
            f"Requested {label} is estimated to need {required_bytes / (1024**2):.2f} MiB "
            f"(with workspace overhead). Measured available RAM is unavailable, so the "
            f"conservative fallback policy budget ({fallback_budget / (1024**2):.2f} MiB, "
            f"safety_factor={safety_factor}) was exceeded."
        )


def check_memory(
    n_qubits: int,
    method: Literal["statevector", "density"] = "statevector",
    *,
    safety_factor: float = 0.8,
    precision: Literal["complex64", "complex128"] = "complex128",
) -> None:
    """Validate that a simulation fits comfortably into available memory.

    When measured host/cgroup memory is unavailable, enforces the validated
    conservative fallback policy budget rather than failing open.
    """
    if (
        isinstance(safety_factor, bool)
        or not math.isfinite(safety_factor)
        or not (0.0 < safety_factor <= 1.0)
    ):
        raise ValueError("safety_factor must be finite and in (0, 1]")
    required = estimate_total_footprint(n_qubits, method=method, precision=precision)
    avail = _available_ram_bytes()
    _enforce_budget(
        required,
        label=f"{method} simulation for {n_qubits} qubits ({precision})",
        safety_factor=safety_factor,
        avail=avail,
    )


def check_array_allocation(
    n_bytes: int,
    *,
    label: str = "array",
    safety_factor: float = 0.8,
    workspace_multiplier: float = 2.5,
) -> None:
    """Preflight check for an arbitrary byte allocation before creating a large array.

    When measured host/cgroup memory is unavailable, enforces the validated
    conservative fallback policy budget rather than failing open.
    """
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
    if n_bytes > sys.maxsize or (n_bytes > 0 and workspace_multiplier > sys.maxsize / n_bytes):
        required = sys.maxsize + 1
    else:
        required = int(n_bytes * workspace_multiplier)
    avail = _available_ram_bytes()
    _enforce_budget(
        required,
        label=f"{label} allocation",
        safety_factor=safety_factor,
        avail=avail,
    )


__all__ = [
    "DEFAULT_FALLBACK_MEMORY_MB",
    "FALLBACK_MEMORY_ENV_VAR",
    "estimate_memory",
    "estimate_total_footprint",
    "check_memory",
    "check_array_allocation",
    "get_fallback_memory_budget_bytes",
    "get_memory_diagnostics",
    "_available_ram_bytes",
    "_host_available_ram_bytes",
    "_cgroup_memory_info",
    "get_process_rss_bytes",
]
