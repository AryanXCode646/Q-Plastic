"""Circuit construction utilities.

Provides a builder that converts a declarative list of gate specifications into
a list of :class:`GateOp` objects with full matrix representations. This is
used by both the Aer backend and the NumPy reference backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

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


@dataclass
class GateOp:
    """Representation of a gate operation.

    ``name`` – short identifier, ``targets`` – tuple of qubit indices,
    ``matrix`` – full-Hilbert-space matrix for the operation,
    ``params`` – optional numerical parameters (e.g., rotation angles).
    """

    name: str
    targets: Tuple[int, ...]
    matrix: np.ndarray
    params: Tuple[float, ...] = ()

    def __repr__(self) -> str:
        tgt = ",".join(map(str, self.targets))
        return f"{self.name}({tgt})"


def _validate_qubit(q: int, n_qubits: int) -> None:
    if not isinstance(q, int) or q < 0 or q >= n_qubits:
        raise ValueError(f"Qubit index {q} out of range for {n_qubits}-qubit circuit")


def _embed_single(gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Embed a single-qubit gate into the full ``2**n`` space.

    Canonical big-endian ordering is used: qubit 0 is the most significant bit.
    """
    ops = [gate if i == qubit else I for i in range(n_qubits)]
    mat = ops[0]
    for op in ops[1:]:
        mat = np.kron(mat, op)
    return mat


def _embed_two(gate: np.ndarray, q1: int, q2: int, n_qubits: int) -> np.ndarray:
    """Embed a two-qubit gate (CNOT, CZ, SWAP) into the full space.

    The ``gate`` matrix acts on the ordered pair ``(q1, q2)``.
    """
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


def build_circuit(
    gate_sequence: Sequence[Tuple[str, Tuple[int, ...], Tuple[float, ...]]],
    n_qubits: int,
) -> List[GateOp]:
    """Create a list of ``GateOp`` objects from a declarative description.

    ``gate_sequence`` elements are ``(gate_name, targets, params)`` where
    ``gate_name`` matches the identifiers defined in ``gates.py``.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")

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
            mat = _embed_single(gate_map[name], targets[0], n_qubits)
        elif name in PARAM_SINGLE_QUBIT_GATES:
            if len(targets) != 1:
                raise ValueError(f"Gate '{name}' requires exactly 1 target qubit, got {targets}")
            if len(params) != 1:
                raise ValueError(f"Gate '{name}' requires exactly 1 parameter, got {params}")
            _validate_qubit(targets[0], n_qubits)
            theta = float(params[0])
            rot_map = {"RX": rotation_x, "RY": rotation_y, "RZ": rotation_z}
            mat = _embed_single(rot_map[name](theta), targets[0], n_qubits)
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
            mat = _embed_two(two_map[canonical_name], targets[0], targets[1], n_qubits)
            name = canonical_name
        else:
            raise ValueError(f"Unsupported gate '{raw_name}'")
        ops.append(GateOp(name=name, targets=tuple(targets), matrix=mat, params=tuple(params)))
    return ops


__all__ = ["GateOp", "build_circuit"]
