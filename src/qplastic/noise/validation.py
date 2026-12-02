# -*- coding: utf-8 -*-
"""Validation utilities for noise configurations and density matrices."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .config import NoiseConfig


def validate_noise_config(cfg: NoiseConfig) -> None:
    """Re-validate a :class:`NoiseConfig` instance."""
    NoiseConfig.model_validate(cfg.to_dict())


def validate_density_matrix(rho: np.ndarray, *, tol: float = 1e-8) -> Dict[str, Any]:
    """Validate physical density-matrix properties within ``tol``.

    Checks:
    1. Square 2D array of dimension ``2^n x 2^n``.
    2. Trace normalization: ``|Tr(rho) - 1| <= tol``.
    3. Hermiticity: ``max|rho - rho^dagger| <= tol``.
    4. Positive semidefiniteness: ``min_eig(rho) >= -tol``.

    Returns a dictionary of computed metrics and boolean validity flags.
    """
    if isinstance(tol, bool) or not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Tolerance must be finite and >= 0, got {tol!r}")
    mat = np.asarray(rho, dtype=np.complex128)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Density matrix must be square 2D, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Density matrix contains non-finite values (NaN or Inf)")
    dim = mat.shape[0]
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Density matrix dimension must be 2^n, got {dim}")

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
