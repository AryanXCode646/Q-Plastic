"""Circuit construction utilities.

Provides a builder that converts a declarative list of gate specifications into
a list of :class:`GateOp` objects with compact local matrix representations
(``2x2`` for single-qubit gates, ``4x4`` for two-qubit gates) to avoid
allocating ``2^n x 2^n`` dense matrices as qubit count grows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.resource_limits import check_memory
from .gates import (
    SINGLE_QUBIT_FIXED_GATES,
    TWO_QUBIT_GATES,
    I,
    canonical_gate_spec,
)

SINGLE_QUBIT_GATES = SINGLE_QUBIT_FIXED_GATES
# Preserve backward-compatible module-level name with aliases included
TWO_QUBIT_GATES_WITH_ALIASES = TWO_QUBIT_GATES | {"CX"}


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


@dataclass(frozen=True)
class GateOp:
    """Immutable, validated compact representation of a gate operation.

    ``name`` – canonical gate identifier,
    ``targets`` – immutable tuple of distinct target qubit indices,
    ``local_matrix`` – bytes-backed read-only ``2x2`` or ``4x4`` operator matrix,
    ``params`` – immutable tuple of numerical parameters (e.g., rotation angles),
    ``n_qubits`` – optional circuit qubit count for on-demand full-matrix embedding.
    """

    name: str
    targets: Tuple[int, ...]
    local_matrix: np.ndarray
    params: Tuple[float, ...] = ()
    n_qubits: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.params, (str, bytes)):
            raise ValueError(f"Gate params must be a tuple/sequence of floats, got {self.params!r}")
        canon_name, arity, expected_mat, norm_params = canonical_gate_spec(self.name, self.params)

        if isinstance(self.targets, (str, bytes)) or not isinstance(self.targets, Sequence):
            raise ValueError(f"Gate targets must be a sequence of integers, got {self.targets!r}")
        norm_targets: list[int] = []
        for q in self.targets:
            if isinstance(q, bool) or not isinstance(q, int):
                raise ValueError(f"Gate target must be an integer (not bool), got {q!r}")
            if q < 0:
                raise ValueError(f"Gate target index must be >= 0, got {q}")
            norm_targets.append(q)
        if len(norm_targets) != arity:
            raise ValueError(
                f"Gate '{canon_name}' requires {arity} target qubit(s), got {tuple(norm_targets)}"
            )
        if len(set(norm_targets)) != len(norm_targets):
            raise ValueError(
                f"Gate '{canon_name}' requires distinct target qubits, got {tuple(norm_targets)}"
            )

        if self.n_qubits is not None:
            if (
                isinstance(self.n_qubits, bool)
                or not isinstance(self.n_qubits, int)
                or self.n_qubits < 1
            ):
                raise ValueError(f"n_qubits must be a positive integer >= 1, got {self.n_qubits!r}")
            for q in norm_targets:
                if q >= self.n_qubits:
                    raise ValueError(
                        f"Qubit index {q} out of range for {self.n_qubits}-qubit circuit"
                    )

        mat = np.asarray(self.local_matrix, dtype=np.complex128)
        expected_shape = (2**arity, 2**arity)
        if mat.shape != expected_shape:
            raise ValueError(
                f"Gate '{canon_name}' requires local_matrix of shape {expected_shape}, "
                f"got {mat.shape}"
            )
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"Gate '{canon_name}' local_matrix contains non-finite values")
        if not np.allclose(mat, expected_mat, atol=1e-12, rtol=0.0):
            raise ValueError(
                f"Gate '{canon_name}' local_matrix does not match canonical gate definition"
            )

        object.__setattr__(self, "name", canon_name)
        object.__setattr__(self, "targets", tuple(norm_targets))
        object.__setattr__(self, "params", norm_params)
        object.__setattr__(self, "local_matrix", expected_mat)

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
    gate_sequence: Sequence[Tuple[str, Sequence[int], Sequence[float]]],
    n_qubits: int,
) -> List[GateOp]:
    """Create a list of immutable :class:`GateOp` objects from a declarative description.

    ``gate_sequence`` elements are ``(gate_name, targets, params)`` where
    ``gate_name`` matches the identifiers defined in ``gates.py``.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer >= 1")

    ops: List[GateOp] = []
    for raw_name, targets, params in gate_sequence:
        canon_name, arity, local_mat, norm_params = canonical_gate_spec(raw_name, params)
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
            raise ValueError(f"Gate targets must be a sequence of integers, got {targets!r}")
        if len(targets) != arity:
            raise ValueError(f"Gate '{canon_name}' requires {arity} target qubit(s), got {targets}")
        for q in targets:
            _validate_qubit(q, n_qubits)
        if len(set(targets)) != len(targets):
            raise ValueError(f"Gate '{canon_name}' requires distinct target qubits, got {targets}")

        ops.append(
            GateOp(
                name=canon_name,
                targets=tuple(targets),
                local_matrix=local_mat,
                params=norm_params,
                n_qubits=n_qubits,
            )
        )
    return ops


__all__ = ["GateOp", "build_circuit"]
