# -*- coding: utf-8 -*-
"""Validation utilities for noise configurations and density matrices."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from ..core.resource_limits import check_array_allocation
from .config import NoiseConfig


def validate_noise_config(cfg: NoiseConfig) -> None:
    """Re-validate a :class:`NoiseConfig` instance."""
    NoiseConfig.model_validate(cfg.to_dict())


def estimate_density_validation_bytes(dim: int, *, needs_conversion: bool = False) -> int:
    """Estimate memory (bytes) for density-matrix validation buffers.

    Includes potential ``complex128`` conversion, Hermiticity difference/abs
    temporaries, symmetrization, ``eigvalsh`` workspace, and ``rho @ rho``
    purity product. This is a conservative heuristic preflight estimate, not an
    exact peak-RSS guarantee.
    """
    matrix_bytes = int(dim) * int(dim) * 16
    conversion_bytes = matrix_bytes if needs_conversion else 0
    # ~1.5x Hermiticity (diff + abs), ~1.0x symmetrized, ~2.0x eigvalsh, ~1.0x matmul
    workspace_bytes = int(5.5 * matrix_bytes)
    return conversion_bytes + workspace_bytes


def validate_density_matrix(rho: np.ndarray, *, tol: float = 1e-8) -> Dict[str, Any]:
    """Validate physical density-matrix properties within ``tol``.

    Checks:
    1. Square 2D array of dimension ``2^n x 2^n``.
    2. Memory preflight for dtype conversion and validation workspace.
    3. Trace normalization: ``|Tr(rho) - 1| <= tol``.
    4. Hermiticity: ``max|rho - rho^dagger| <= tol``.
    5. Positive semidefiniteness: ``min_eig(rho) >= -tol``.

    Returns a dictionary of computed metrics and boolean validity flags.
    """
    if isinstance(tol, bool) or not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Tolerance must be finite and >= 0, got {tol!r}")
    raw = np.asarray(rho)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"Density matrix must be square 2D, got shape {raw.shape}")
    dim = int(raw.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Density matrix dimension must be 2^n, got {dim}")

    needs_conversion = raw.dtype != np.complex128
    est_bytes = estimate_density_validation_bytes(dim, needs_conversion=needs_conversion)
    check_array_allocation(
        est_bytes,
        label="validate_density_matrix",
        workspace_multiplier=1.0,
    )

    mat = raw if not needs_conversion else np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(mat)):
        raise ValueError("Density matrix contains non-finite values (NaN or Inf)")

    tr = complex(np.trace(mat))
    trace_ok = bool(abs(tr - 1.0) <= tol)
    hermitian_err = float(np.max(np.abs(mat - mat.conj().T)))
    hermitian_ok = bool(hermitian_err <= tol)
    evals = np.linalg.eigvalsh((mat + mat.conj().T) / 2.0)
    min_eval = float(np.min(evals))
    psd_ok = bool(min_eval >= -tol)
    pur = float(np.real(np.trace(mat @ mat)))

    valid = trace_ok and hermitian_ok and psd_ok
    if not valid:
        raise ValueError(
            f"Invalid density matrix: trace={tr:.6g}, hermitian_err={hermitian_err:.3e}, "
            f"min_eigenvalue={min_eval:.3e}"
        )

    return {
        "valid": valid,
        "trace": float(np.real(tr)),
        "hermitian_error": hermitian_err,
        "min_eigenvalue": min_eval,
        "purity": pur,
    }


__all__ = ["validate_noise_config", "validate_density_matrix"]
