# -*- coding: utf-8 -*-
"""Analytical quantum noise channel helpers and density-matrix metrics."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .validation import validate_density_matrix


def _validate_prob(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
    return float(val)


def _validate_rho_1q(rho: np.ndarray, *, tol: float = 1e-8) -> np.ndarray:
    mat = np.asarray(rho, dtype=np.complex128)
    if mat.shape != (2, 2):
        raise ValueError(f"Expected 2x2 single-qubit density matrix, got shape {mat.shape}")
    validate_density_matrix(mat, tol=tol)
    return mat


def analytical_depolarizing_1q(rho: np.ndarray, p: float) -> np.ndarray:
    """Analytical 1-qubit depolarizing channel: ``(1 - p) rho + p * I / 2``."""
    prob = _validate_prob(p, "Depolarizing probability")
    mat = _validate_rho_1q(rho)
    return (1.0 - prob) * mat + (prob / 2.0) * np.eye(2, dtype=np.complex128)


def analytical_amplitude_damping_1q(rho: np.ndarray, gamma: float) -> np.ndarray:
    """Analytical zero-temperature 1-qubit amplitude-damping channel.

    Kraus operators: ``K0 = [[1, 0], [0, sqrt(1-gamma)]]``, ``K1 = [[0, sqrt(gamma)], [0, 0]]``.
    For input ``|1><1|``, output populations are ``P(0) = gamma`` and ``P(1) = 1 - gamma``.
    """
    g = _validate_prob(gamma, "Amplitude-damping gamma")
    mat = _validate_rho_1q(rho)
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
    return k0 @ mat @ k0.conj().T + k1 @ mat @ k1.conj().T


def analytical_phase_damping_1q(rho: np.ndarray, lam: float) -> np.ndarray:
    """Analytical 1-qubit phase-damping channel.

    Preserves computational-basis populations while scaling off-diagonal coherences
    by ``sqrt(1 - lam)``.
    """
    l = _validate_prob(lam, "Phase-damping lambda")
    mat = _validate_rho_1q(rho)
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - l)]], dtype=np.complex128)
    k1 = np.array([[0.0, 0.0], [0.0, np.sqrt(l)]], dtype=np.complex128)
    return k0 @ mat @ k0.conj().T + k1 @ mat @ k1.conj().T


def readout_assignment_matrix(p1_given_0: float, p0_given_1: float) -> np.ndarray:
    """Return 2x2 assignment matrix ``[[P(0|0), P(1|0)], [P(0|1), P(1|1)]]``."""
    p10 = _validate_prob(p1_given_0, "p1_given_0")
    p01 = _validate_prob(p0_given_1, "p0_given_1")
    return np.array(
        [[1.0 - p10, p10], [p01, 1.0 - p01]],
        dtype=np.float64,
    )


def state_fidelity_pure_vs_density(
    pure_state: np.ndarray, rho: np.ndarray, *, tol: float = 1e-8
) -> float:
    """Compute fidelity ``<psi| rho |psi>`` for a normalized pure state and density matrix."""
    mat = np.asarray(rho, dtype=np.complex128)
    validate_density_matrix(mat, tol=tol)

    psi_raw = np.asarray(pure_state, dtype=np.complex128)
    if psi_raw.ndim != 1:
        raise ValueError(f"Pure reference state must be 1D, got shape {psi_raw.shape}")
    if not np.all(np.isfinite(psi_raw)):
        raise ValueError("Pure reference state contains non-finite values (NaN or Inf)")
    if psi_raw.shape[0] != mat.shape[0]:
        raise ValueError(
            f"Pure state length ({psi_raw.shape[0]}) != density matrix dimension ({mat.shape[0]})"
        )
    norm = float(np.linalg.norm(psi_raw))
    if abs(norm - 1.0) > max(tol, 1e-7):
        raise ValueError(f"Pure reference state must be normalized (||psi|| = {norm:.6g})")

    val = np.vdot(psi_raw, mat @ psi_raw)
    if abs(float(np.imag(val))) > max(tol, 1e-8):
        raise ValueError(f"Fidelity has non-negligible imaginary component: {np.imag(val)}")
    return float(np.real(val))


def density_matrix_summary(
    rho: np.ndarray, reference_state: np.ndarray | None = None, *, tol: float = 1e-8
) -> Dict[str, float]:
    """Compute purity, trace, coherence, and optional fidelity for a physical density matrix."""
    mat = np.asarray(rho, dtype=np.complex128)
    val_info = validate_density_matrix(mat, tol=tol)
    out: Dict[str, float] = {
        "purity": val_info["purity"],
        "trace": val_info["trace"],
    }
    if mat.shape == (2, 2):
        out["coherence_l1"] = float(2.0 * abs(mat[0, 1]))
    else:
        off_diag = mat - np.diag(np.diag(mat))
        out["coherence_l1"] = float(np.sum(np.abs(off_diag)))
    if reference_state is not None:
        out["fidelity_vs_ideal"] = state_fidelity_pure_vs_density(reference_state, mat, tol=tol)
    return out


__all__ = [
    "analytical_depolarizing_1q",
    "analytical_amplitude_damping_1q",
    "analytical_phase_damping_1q",
    "readout_assignment_matrix",
    "state_fidelity_pure_vs_density",
    "density_matrix_summary",
]
