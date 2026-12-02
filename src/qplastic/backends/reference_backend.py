"""Reference NumPy backend for small-qubit verification.

Applies compact local gate matrices (``2x2`` or ``4x4``) sequentially to an
initial ``|0...0>`` statevector via tensor contraction, avoiding ``2^n x 2^n``
dense operator matrices while preserving canonical big-endian qubit order.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ..quantum.circuits import GateOp
from ..quantum.states import zero_state

MAX_REFERENCE_QUBITS = 8


def _apply_local_gate(state_tensor: np.ndarray, op: GateOp) -> np.ndarray:
    """Apply a 1-qubit or 2-qubit ``GateOp`` directly to a ``(2,)*n`` state tensor."""
    if len(op.targets) == 1:
        q = op.targets[0]
        res = np.tensordot(op.local_matrix, state_tensor, axes=([1], [q]))
        return np.moveaxis(res, 0, q)
    if len(op.targets) == 2:
        q1, q2 = op.targets
        u4 = op.local_matrix.reshape(2, 2, 2, 2)
        res = np.tensordot(u4, state_tensor, axes=([2, 3], [q1, q2]))
        return np.moveaxis(res, [0, 1], [q1, q2])
    raise ValueError(f"Unsupported gate arity {len(op.targets)} for '{op.name}'")


def execute_reference(gate_ops: List[GateOp], n_qubits: int) -> np.ndarray:
    """Apply operations sequentially to ``|0...0>`` using pure NumPy."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if n_qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Reference NumPy backend is limited to <= {MAX_REFERENCE_QUBITS} qubits "
            f"(got {n_qubits})"
        )
    state_tensor = zero_state(n_qubits).reshape((2,) * n_qubits)
    for op in gate_ops:
        state_tensor = _apply_local_gate(state_tensor, op)
    return np.ascontiguousarray(state_tensor.reshape(-1), dtype=np.complex128)


__all__ = ["execute_reference", "MAX_REFERENCE_QUBITS"]
