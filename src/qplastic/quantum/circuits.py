"""Circuit construction utilities.

Provides a builder that converts a declarative list of gate specifications into
a list of :class:`GateOp` objects with compact local matrix representations
(``2x2`` for single-qubit gates, ``4x4`` for two-qubit gates) to avoid
allocating ``2^n x 2^n`` dense matrices as qubit count grows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.resource_limits import check_memory
from .gates import (
    CNOT,
    CZ,
    SWAP,
    H,
    I,
    S,
    T,
    X,
    Y,
    Z,
    rotation_x,
    rotation_y,
    rotation_z,
)

SINGLE_QUBIT_GATES = {"I", "X", "Y", "Z", "H", "S", "T"}
PARAM_SINGLE_QUBIT_GATES = {"RX", "RY", "RZ"}
TWO_QUBIT_GATES = {"CNOT", "CX", "CZ", "SWAP"}


def _embed_single(gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Embed a single-qubit gate into the full ``2**n`` space."""
    ops = [gate if i == qubit else I for i in range(n_qubits)]
    mat = ops[0]
    for op in ops[1:]:
        mat = np.kron(mat, op)
    return mat


def _embed_two(gate: np.ndarray, q1: int, q2: int, n_qubits: int) -> np.ndarray:
    """Embed a two-qubit gate (CNOT, CZ, SWAP) into the full ``2**n`` space."""
    dim = 2**n_qubits
    full = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(dim):
        bits = [(i >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        sub = (bits[q1] << 1) | bits[q2]
        for out_sub in range(4):
            amp = gate[out_sub, sub]
            if amp == 0:
                continue
            out_bits = bits.copy()
            out_bits[q1] = (out_sub >> 1) & 1
            out_bits[q2] = out_sub & 1
            out_idx = 0
            for b in out_bits:
                out_idx = (out_idx << 1) | b
            full[out_idx, i] += amp
    return full


@dataclass
class GateOp:
    """Compact representation of a gate operation.

    ``name`` – canonical gate identifier,
    ``targets`` – tuple of target qubit indices,
    ``local_matrix`` – ``2x2`` or ``4x4`` operator matrix in local qubit order,
    ``params`` – optional numerical parameters (e.g., rotation angles),
    ``n_qubits`` – optional circuit qubit count for on-demand full-matrix embedding.
    """

    name: str
    targets: Tuple[int, ...]
    local_matrix: np.ndarray
    params: Tuple[float, ...] = ()
    n_qubits: Optional[int] = None

    @property
    def matrix(self) -> np.ndarray:
        """Compute full ``2^n x 2^n`` matrix on demand (for small-n inspection only).

        Enforces a memory preflight check before allocating ``2^n x 2^n`` arrays.
        """
        if self.n_qubits is None:
            return self.local_matrix
        check_memory(self.n_qubits, method="density", precision="complex128")
        if len(self.targets) == 1:
            return _embed_single(self.local_matrix, self.targets[0], self.n_qubits)
        if len(self.targets) == 2:
            return _embed_two(self.local_matrix, self.targets[0], self.targets[1], self.n_qubits)
        raise ValueError(f"Unsupported arity for full embedding: {len(self.targets)}")

    def __repr__(self) -> str:
        tgt = ",".join(map(str, self.targets))
        return f"{self.name}({tgt})"


def _validate_qubit(q: int, n_qubits: int) -> None:
    if isinstance(q, bool) or not isinstance(q, int) or q < 0 or q >= n_qubits:
        raise ValueError(f"Qubit index {q!r} out of range for {n_qubits}-qubit circuit")


def build_circuit(
    gate_sequence: Sequence[Tuple[str, Tuple[int, ...], Tuple[float, ...]]],
    n_qubits: int,
) -> List[GateOp]:
    """Create a list of compact :class:`GateOp` objects from a declarative description.

    ``gate_sequence`` elements are ``(gate_name, targets, params)`` where
    ``gate_name`` matches the identifiers defined in ``gates.py``.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer >= 1")

    ops: List[GateOp] = []
    for raw_name, targets, params in gate_sequence:
        name = raw_name.upper()
        if name in SINGLE_QUBIT_GATES:
            if len(targets) != 1:
                raise ValueError(f"Gate '{name}' requires exactly 1 target qubit, got {targets}")
            if len(params) != 0:
                raise ValueError(f"Gate '{name}' takes no parameters, got {params}")
            _validate_qubit(targets[0], n_qubits)
            gate_map = {"I": I, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "T": T}
            local_mat = np.array(gate_map[name], dtype=np.complex128, copy=True)
        elif name in PARAM_SINGLE_QUBIT_GATES:
            if len(targets) != 1:
                raise ValueError(f"Gate '{name}' requires exactly 1 target qubit, got {targets}")
            if len(params) != 1:
                raise ValueError(f"Gate '{name}' requires exactly 1 parameter, got {params}")
            _validate_qubit(targets[0], n_qubits)
            if isinstance(params[0], bool):
                raise ValueError(f"Gate '{name}' parameter cannot be boolean: {params[0]!r}")
            theta = float(params[0])
            if not math.isfinite(theta):
                raise ValueError(f"Gate '{name}' parameter must be finite, got {params[0]!r}")
            rot_map = {"RX": rotation_x, "RY": rotation_y, "RZ": rotation_z}
            local_mat = np.array(rot_map[name](theta), dtype=np.complex128, copy=True)
        elif name in TWO_QUBIT_GATES:
            if len(targets) != 2:
                raise ValueError(f"Gate '{name}' requires exactly 2 target qubits, got {targets}")
            if len(params) != 0:
                raise ValueError(f"Gate '{name}' takes no parameters, got {params}")
            _validate_qubit(targets[0], n_qubits)
            _validate_qubit(targets[1], n_qubits)
            if targets[0] == targets[1]:
                raise ValueError(f"Gate '{name}' requires distinct target qubits, got {targets}")
            canonical_name = "CNOT" if name == "CX" else name
            two_map = {"CNOT": CNOT, "CZ": CZ, "SWAP": SWAP}
            local_mat = np.array(two_map[canonical_name], dtype=np.complex128, copy=True)
            name = canonical_name
        else:
            raise ValueError(f"Unsupported gate '{raw_name}'")
        local_mat.setflags(write=False)
        ops.append(
            GateOp(
                name=name,
                targets=tuple(targets),
                local_matrix=local_mat,
                params=tuple(float(p) for p in params),
                n_qubits=n_qubits,
            )
        )
    return ops


__all__ = ["GateOp", "build_circuit"]
