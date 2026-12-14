"""Utilities for handling quantum state vectors.

Only pure-state vectors are supported for VQP 0.1. The functions operate on
NumPy ``ndarray`` objects with ``dtype=complex128`` using canonical big-endian
qubit ordering: ``|q0 q1 ... q_{n-1}>`` where ``q0`` is the most-significant
qubit (leftmost Kronecker factor).
"""

from __future__ import annotations

import math

import numpy as np

from ..core.resource_limits import check_array_allocation, check_memory
from ..noise.validation import validate_density_matrix


def _as_finite_complex_array(values: np.ndarray, *, name: str = "array") -> np.ndarray:
    """Convert ``values`` to ``complex128`` and reject any NaN or Inf entries."""
    arr = np.asarray(values, dtype=np.complex128)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return arr


def _validate_atol(atol: float) -> float:
    if isinstance(atol, bool):
        raise ValueError(f"Tolerance must be a non-negative float, got {atol!r}")
    val = float(atol)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Tolerance must be finite and >= 0, got {atol!r}")
    return val


def _scale_statevector(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Scale a finite statevector before norm/probability calculations."""
    scale = float(max(np.max(np.abs(arr.real)), np.max(np.abs(arr.imag))))
    if scale == 0.0:
        return arr, 0.0, 0.0
    scaled = arr / scale
    scaled_norm = float(np.sqrt(np.sum(scaled.real * scaled.real + scaled.imag * scaled.imag)))
    return scaled, scale, scaled_norm


def zero_state(n_qubits: int) -> np.ndarray:
    """Return the computational basis state ``|0...0>`` for ``n_qubits``."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    check_memory(n_qubits, method="statevector", precision="complex128")
    state = np.zeros(2**n_qubits, dtype=np.complex128)
    state[0] = 1.0 + 0.0j
    return state


def basis_state(bitstring: str) -> np.ndarray:
    """Return the computational basis vector for a bitstring such as ``'01'``."""
    if (
        not isinstance(bitstring, str)
        or not bitstring
        or any(ch not in ("0", "1") for ch in bitstring)
    ):
        raise ValueError(f"Invalid computational basis bitstring: {bitstring!r}")
    n_qubits = len(bitstring)
    check_memory(n_qubits, method="statevector", precision="complex128")
    idx = int(bitstring, 2)
    state = np.zeros(2**n_qubits, dtype=np.complex128)
    state[idx] = 1.0 + 0.0j
    return state


def estimate_tensor_product_bytes(*states: np.ndarray) -> int:
    """Estimate output + dtype-conversion buffer bytes for ``tensor_product(*states)``."""
    if not states:
        raise ValueError("At least one state vector required")
    total_elements = 1
    conversion_bytes = 0
    for s in states:
        arr = np.asarray(s)
        if arr.size == 0:
            raise ValueError("state must not be empty")
        n_elem = int(arr.size)
        total_elements *= n_elem
        if arr.dtype != np.complex128:
            conversion_bytes += n_elem * 16
    output_bytes = total_elements * 16
    return output_bytes + conversion_bytes


def tensor_product(*states: np.ndarray) -> np.ndarray:
    """Return the Kronecker (tensor) product of the given state vectors.

    The leftmost argument corresponds to qubit ``0`` (most-significant) and the
    rightmost to qubit ``n-1`` (least-significant).
    Inspects shapes and dtypes and enforces memory preflight *before* performing
    any ``complex128`` dtype conversions or Kronecker allocations.
    """
    if not states:
        raise ValueError("At least one state vector required")
    raw_arrays = []
    total_elements = 1
    conversion_bytes = 0
    for s in states:
        arr = np.asarray(s)
        if arr.size == 0:
            raise ValueError("state must not be empty")
        n_elem = int(arr.size)
        total_elements *= n_elem
        if arr.dtype != np.complex128:
            conversion_bytes += n_elem * 16
        raw_arrays.append(arr)

    output_bytes = total_elements * 16
    check_array_allocation(output_bytes + conversion_bytes, label="tensor_product")

    arrays = [_as_finite_complex_array(arr, name="state") for arr in raw_arrays]
    result = arrays[0]
    for arr in arrays[1:]:
        result = np.kron(result, arr)
    return result


def normalize(state: np.ndarray) -> np.ndarray:
    """Return a normalized copy of ``state``.

    Raises ``ValueError`` if ``state`` contains non-finite values or has zero norm.
    """
    arr = _as_finite_complex_array(state, name="statevector")
    if arr.ndim != 1:
        raise ValueError(f"Statevector must be 1D, got shape {arr.shape}")
    scaled, _, norm = _scale_statevector(arr)
    if norm == 0.0:
        raise ValueError("Zero-norm state cannot be normalized")
    # Normalize the scaled representation to avoid overflow in the raw norm.
    return scaled / norm


def is_normalized(state: np.ndarray, atol: float = 1e-9) -> bool:
    """Check whether ``state`` is normalized within absolute tolerance ``atol``."""
    tol = _validate_atol(atol)
    arr = _as_finite_complex_array(state, name="statevector")
    if arr.ndim != 1:
        raise ValueError(f"Statevector must be 1D, got shape {arr.shape}")
    _, scale, scaled_norm = _scale_statevector(arr)
    if scale == 0.0 or scale > 1.0 + tol:
        return False
    norm = scale * scaled_norm
    return bool(abs(norm - 1.0) <= tol)


def state_equal(state1: np.ndarray, state2: np.ndarray, atol: float = 1e-9) -> bool:
    """Compare two state vectors up to a global phase.

    The vectors are considered equal if there exists a complex scalar ``phase``
    with ``|phase| = 1`` such that ``state1 ≈ phase * state2`` within ``atol``.
    """
    tol = _validate_atol(atol)
    s1 = _as_finite_complex_array(state1, name="state1")
    s2 = _as_finite_complex_array(state2, name="state2")
    if s1.shape != s2.shape:
        return False
    idx = np.flatnonzero(np.abs(s2) > tol)
    if idx.size == 0:
        return bool(np.allclose(s1, s2, atol=tol))
    first = idx[0]
    if abs(s1.flat[first]) <= tol:
        return False
    phase = s1.flat[first] / s2.flat[first]
    if not np.isclose(abs(phase), 1.0, atol=tol):
        return False
    return bool(np.allclose(s1, phase * s2, atol=tol))


def probability_distribution(state: np.ndarray) -> np.ndarray:
    """Return the probability of each computational basis state (normalizes internally)."""
    arr = _as_finite_complex_array(state, name="statevector")
    if arr.ndim != 1:
        raise ValueError(f"Statevector must be 1D, got shape {arr.shape}")
    scaled, scale, scaled_norm = _scale_statevector(arr)
    if scale == 0.0 or scaled_norm == 0.0:
        raise ValueError("Zero-norm state has no probability distribution")
    probs = scaled.real * scaled.real + scaled.imag * scaled.imag
    total = float(probs.sum())
    return probs / total


def probability_dict(state: np.ndarray, n_qubits: int | None = None) -> dict[str, float]:
    """Return ``{bitstring: probability}`` in canonical big-endian order."""
    probs = probability_distribution(state)
    if n_qubits is None:
        n_qubits = int(round(np.log2(len(probs))))
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    if 2**n_qubits != len(probs):
        raise ValueError("Statevector length does not match 2**n_qubits")
    return {format(i, f"0{n_qubits}b"): float(probs[i]) for i in range(len(probs))}


def expectation_value(state: np.ndarray, operator: np.ndarray, *, atol: float = 1e-9) -> float:
    """Return the real expectation value ``<psi|O|psi>`` for a Hermitian operator.

    Requires ``state`` to be a normalized 1D vector and ``operator`` to be a
    finite Hermitian matrix of compatible shape within ``atol``.
    """
    tol = _validate_atol(atol)
    s = _as_finite_complex_array(state, name="statevector")
    op = _as_finite_complex_array(operator, name="operator")
    if s.ndim != 1:
        raise ValueError(f"Statevector must be 1D, got shape {s.shape}")
    if not is_normalized(s, atol=max(tol, 1e-7)):
        raise ValueError("Statevector must be normalized for expectation_value")
    if op.ndim != 2 or op.shape != (s.size, s.size):
        raise ValueError(f"Operator shape {op.shape} incompatible with state size {s.size}")
    if not np.allclose(op, op.conj().T, atol=tol):
        raise ValueError("Operator must be Hermitian within tolerance for real expectation value")
    val = np.vdot(s, op @ s)
    if abs(float(np.imag(val))) > max(tol, 1e-8):
        raise ValueError(
            f"Expectation value has non-negligible imaginary component: {np.imag(val)}"
        )
    return float(np.real(val))


def reduced_density_matrix_two_qubit(state: np.ndarray, keep_qubit: int = 0) -> np.ndarray:
    """Compute the 2x2 reduced density matrix of a two-qubit pure state."""
    s = normalize(state)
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


def purity(rho: np.ndarray, *, tol: float = 1e-8) -> float:
    """Return ``Tr(rho^2)`` for a validated physical density matrix."""
    mat = np.asarray(rho, dtype=np.complex128)
    val_info = validate_density_matrix(mat, tol=tol)
    return float(val_info["purity"])


def concurrence_two_qubit(state: np.ndarray) -> float:
    """Compute Wootters concurrence ``2*|a00*a11 - a01*a10|`` for a 2-qubit pure state."""
    s = normalize(state)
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
