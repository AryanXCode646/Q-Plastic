"""Reference NumPy backend for small-qubit verification.

The backend takes a list of :class:`qplastic.quantum.circuits.GateOp` objects,
applies the matrices sequentially to an initial ``|0...0>`` statevector, and
returns the final state as a NumPy ``complex128`` array. It is deliberately
limited to small qubit counts because full operator matrices grow as ``4^n``.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ..quantum.circuits import GateOp
from ..quantum.states import zero_state

MAX_REFERENCE_QUBITS = 8


def execute_reference(gate_ops: List[GateOp], n_qubits: int) -> np.ndarray:
    """Apply operations sequentially to ``|0...0>`` using pure NumPy."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if n_qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Reference NumPy backend is limited to <= {MAX_REFERENCE_QUBITS} qubits "
            f"(got {n_qubits})"
        )
    state = zero_state(n_qubits)
    for op in gate_ops:
        state = op.matrix @ state
    return state


__all__ = ["execute_reference", "MAX_REFERENCE_QUBITS"]
