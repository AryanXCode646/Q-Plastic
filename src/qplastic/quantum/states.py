"""Utilities for handling quantum state vectors.

Only pure-state vectors are supported for VQP 0.1. The functions operate on
NumPy ``ndarray`` objects with ``dtype=complex128`` using canonical big-endian
qubit ordering: ``|q0 q1 ... q_{n-1}>`` where ``q0`` is the most-significant
qubit (leftmost Kronecker factor).
"""

from __future__ import annotations

import numpy as np


def zero_state(n_qubits: int) -> np.ndarray:
    """Return the computational basis state ``|0...0>`` for ``n_qubits``."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    state = np.zeros(2**n_qubits, dtype=np.complex128)
    state[0] = 1.0 + 0.0j
    return state


def basis_state(bitstring: str) -> np.ndarray:
    """Return the computational basis vector for a bitstring such as ``'01'``."""
    if not bitstring or any(ch not in ("0", "1") for ch in bitstring):
        raise ValueError(f"Invalid computational basis bitstring: {bitstring!r}")
    n_qubits = len(bitstring)
    idx = int(bitstring, 2)
    state = np.zeros(2**n_qubits, dtype=np.complex128)
    state[idx] = 1.0 + 0.0j
    return state


def tensor_product(*states: np.ndarray) -> np.ndarray:
    """Return the Kronecker (tensor) product of the given state vectors.

    The leftmost argument corresponds to qubit ``0`` (most-significant) and the
    rightmost to qubit ``n-1`` (least-significant).
    """
    if not states:
        raise ValueError("At least one state vector required")
    result = np.asarray(states[0], dtype=np.complex128)
    for s in states[1:]:
        result = np.kron(result, np.asarray(s, dtype=np.complex128))
    return result


def normalize(state: np.ndarray) -> np.ndarray:
    """Return a normalized copy of ``state``.

    Raises ``ValueError`` if the norm is zero.
    """
    arr = np.asarray(state, dtype=np.complex128)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise ValueError("Zero-norm state cannot be normalized")
    return arr / norm


def is_normalized(state: np.ndarray, atol: float = 1e-9) -> bool:
    """Check whether ``state`` is normalized within absolute tolerance ``atol``."""
    arr = np.asarray(state, dtype=np.complex128)
    return bool(abs(float(np.linalg.norm(arr)) - 1.0) <= atol)


def state_equal(state1: np.ndarray, state2: np.ndarray, atol: float = 1e-9) -> bool:
    """Compare two state vectors up to a global phase.

    The vectors are considered equal if there exists a complex scalar ``phase``
    with ``|phase| = 1`` such that ``state1 ≈ phase * state2`` within ``atol``.
    """
    s1 = np.asarray(state1, dtype=np.complex128)
    s2 = np.asarray(state2, dtype=np.complex128)
    if s1.shape != s2.shape:
        return False
    idx = np.flatnonzero(np.abs(s2) > atol)
    if idx.size == 0:
        return bool(np.allclose(s1, s2, atol=atol))
    first = idx[0]
    if abs(s1.flat[first]) <= atol:
        return False
    phase = s1.flat[first] / s2.flat[first]
    if not np.isclose(abs(phase), 1.0, atol=atol):
        return False
    return bool(np.allclose(s1, phase * s2, atol=atol))


def probability_distribution(state: np.ndarray) -> np.ndarray:
    """Return the probability of each computational basis state."""
    arr = np.asarray(state, dtype=np.complex128)
    probs = np.abs(arr) ** 2
    total = float(probs.sum())
    if total == 0.0:
        raise ValueError("Zero-norm state has no probability distribution")
    if not np.isclose(total, 1.0):
        probs = probs / total
    return probs


def probability_dict(state: np.ndarray, n_qubits: int | None = None) -> dict[str, float]:
    """Return ``{bitstring: probability}`` in canonical big-endian order."""
    probs = probability_distribution(state)
    if n_qubits is None:
        n_qubits = int(round(np.log2(len(probs))))
    if 2**n_qubits != len(probs):
        raise ValueError("Statevector length does not match 2**n_qubits")
    return {format(i, f"0{n_qubits}b"): float(probs[i]) for i in range(len(probs))}


def expectation_value(state: np.ndarray, operator: np.ndarray) -> float:
    """Return the real expectation value ``<psi|O|psi>`` for a Hermitian operator."""
    s = np.asarray(state, dtype=np.complex128)
    op = np.asarray(operator, dtype=np.complex128)
    if op.shape != (s.size, s.size):
        raise ValueError(f"Operator shape {op.shape} incompatible with state size {s.size}")
    val = np.vdot(s, op @ s)
    return float(np.real(val))


def reduced_density_matrix_two_qubit(state: np.ndarray, keep_qubit: int = 0) -> np.ndarray:
    """Compute the 2x2 reduced density matrix of a two-qubit pure state."""
    s = normalize(np.asarray(state, dtype=np.complex128))
    if s.shape != (4,):
        raise ValueError(
            "reduced_density_matrix_two_qubit requires a 2-qubit statevector of shape (4,)"
        )
    if keep_qubit not in (0, 1):
        raise ValueError("keep_qubit must be 0 or 1")
    mat = s.reshape((2, 2))
    if keep_qubit == 0:
        return mat @ mat.conj().T
    return mat.T @ mat.conj()


def purity(rho: np.ndarray) -> float:
    """Return ``Tr(rho^2)`` for a density matrix."""
    r = np.asarray(rho, dtype=np.complex128)
    return float(np.real(np.trace(r @ r)))


def concurrence_two_qubit(state: np.ndarray) -> float:
    """Compute Wootters concurrence ``2*|a00*a11 - a01*a10|`` for a 2-qubit pure state."""
    s = normalize(np.asarray(state, dtype=np.complex128))
    if s.shape != (4,):
        raise ValueError("concurrence_two_qubit requires a 2-qubit statevector of shape (4,)")
    a00, a01, a10, a11 = s[0], s[1], s[2], s[3]
    c = 2.0 * abs(a00 * a11 - a01 * a10)
    return float(min(1.0, max(0.0, c)))


__all__ = [
    "zero_state",
    "basis_state",
    "tensor_product",
    "normalize",
    "is_normalized",
    "state_equal",
    "probability_distribution",
    "probability_dict",
    "expectation_value",
    "reduced_density_matrix_two_qubit",
    "purity",
    "concurrence_two_qubit",
]
