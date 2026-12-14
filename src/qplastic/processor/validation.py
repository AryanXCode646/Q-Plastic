# -*- coding: utf-8 -*-
"""Processor validation utilities.

Verifies that a list of ``GateOp`` objects and execution parameters conform to
a :class:`~qplastic.processor.config.ProcessorConfig`: qubit count, allowed
single- and two-qubit gate sets, topology connectivity (directed and
undirected), and simulation shot/resource limits.
"""

from __future__ import annotations

from typing import Optional, Sequence, Set

import numpy as np

from ..quantum.circuits import GateOp
from ..quantum.gates import canonical_gate_spec
from .config import Coupling, ProcessorConfig
from .topology import resolve_topology

_CANON_ALIASES = {"CX": "CNOT", "ID": "I"}


def _canonical_gate_name(name: str) -> str:
    up = name.strip().upper()
    return _CANON_ALIASES.get(up, up)


def _coupling_allowed(
    op: GateOp, couplings: Sequence[Coupling], targets: Sequence[int] | None = None
) -> bool:
    """Check whether a two-qubit operation respects the processor topology.

    For directed couplings ``[a, b]``, ``op.targets`` must be ``(a, b)``
    (control=a, target=b). For undirected couplings, ``{a, b}`` matches either
    orientation. In both cases, the gate must be listed in ``coupling.gates``.
    """
    if len(op.targets) != 2:
        return True
    q0, q1 = op.targets if targets is None else targets
    gate_name = _canonical_gate_name(op.name)
    for c in couplings:
        a, b = c.qubits
        allowed_here = {_canonical_gate_name(g) for g in c.gates}
        if c.directed:
            if (q0, q1) == (a, b):
                return gate_name in allowed_here
        else:
            if {q0, q1} == {a, b}:
                return gate_name in allowed_here
    return False


def _validate_gate_op_integrity(op: object) -> GateOp:
    """Validate that ``op`` is a well-formed, self-consistent ``GateOp``."""
    if not isinstance(op, GateOp):
        raise ValueError(f"Expected GateOp instance, got {type(op).__name__}")
    canon_name, arity, expected_mat, _ = canonical_gate_spec(op.name, op.params)
    if len(op.targets) != arity:
        raise ValueError(f"Gate '{canon_name}' requires {arity} target(s), got {op.targets}")
    for q in op.targets:
        if isinstance(q, bool) or not isinstance(q, int) or q < 0:
            raise ValueError(f"Invalid target qubit {q!r} in gate '{canon_name}'")
    if len(set(op.targets)) != len(op.targets):
        raise ValueError(f"Gate '{canon_name}' requires distinct targets, got {op.targets}")
    mat = np.asarray(op.local_matrix, dtype=np.complex128)
    if mat.shape != expected_mat.shape or not np.all(np.isfinite(mat)):
        raise ValueError(
            f"Gate '{canon_name}' has invalid local_matrix shape or non-finite entries"
        )
    if not np.allclose(mat, expected_mat, atol=1e-12, rtol=0.0):
        raise ValueError(f"Gate '{canon_name}' local_matrix is inconsistent with gate definition")
    return op


def validate_circuit(
    gate_ops: Sequence[GateOp],
    cfg: ProcessorConfig,
    *,
    n_qubits: Optional[int] = None,
    physical_layout: Optional[Sequence[int]] = None,
) -> int:
    """Validate ``gate_ops`` and circuit width against ``cfg`` without mutating ``cfg``.

    Enforces ``1 <= n_circuit <= cfg.qubits`` and ``0 <= q < n_circuit`` for all
    targets, plus global and declared per-qubit gate availability, gate-set,
    arity, parameter, matrix, and connectivity rules. ``physical_layout`` maps
    logical indices to physical qubits during compilation; omitted means the
    identity mapping used by direct execution.
    Returns the validated effective circuit width ``n_circuit``.
    """
    couplings = resolve_topology(cfg)

    if n_qubits is not None:
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
            raise ValueError(f"n_qubits must be a positive integer >= 1, got {n_qubits!r}")

    for raw_op in gate_ops:
        _validate_gate_op_integrity(raw_op)

    inferred_from_ops = max((max(op.targets) for op in gate_ops), default=-1) + 1
    declared_in_ops = [op.n_qubits for op in gate_ops if op.n_qubits is not None]

    if n_qubits is not None:
        for op_nq in declared_in_ops:
            if op_nq > n_qubits:
                raise ValueError(
                    f"GateOp declares n_qubits={op_nq}, exceeding circuit width n_qubits={n_qubits}"
                )
        if inferred_from_ops > n_qubits:
            raise ValueError(
                f"Gate target index {inferred_from_ops - 1} out of range for "
                f"declared circuit width {n_qubits}"
            )
        eff_qubits = n_qubits
    else:
        max_declared = max(declared_in_ops, default=0)
        eff_qubits = max(inferred_from_ops, max_declared, 1)

    if eff_qubits > cfg.qubits:
        raise ValueError(
            f"Circuit width ({eff_qubits} qubits) exceeds processor '{cfg.name}' "
            f"capacity ({cfg.qubits} qubits)"
        )

    layout = tuple(range(eff_qubits)) if physical_layout is None else tuple(physical_layout)
    if len(layout) != eff_qubits:
        raise ValueError("physical_layout must map every circuit qubit to a unique physical qubit")
    if any(
        isinstance(q, bool) or not isinstance(q, int) or q < 0 or q >= cfg.qubits for q in layout
    ):
        raise ValueError("physical_layout contains an invalid physical qubit")
    if len(set(layout)) != eff_qubits:
        raise ValueError("physical_layout must map every circuit qubit to a unique physical qubit")

    allowed_single: Set[str] = {_canonical_gate_name(g) for g in cfg.gate_set.single_qubit}
    allowed_two: Set[str] = {_canonical_gate_name(g) for g in cfg.gate_set.two_qubit}
    qubit_properties = {item.qubit: item for item in cfg.processor.qubit_properties}

    for op in gate_ops:
        name = _canonical_gate_name(op.name)
        if len(op.targets) == 1:
            if name not in allowed_single:
                raise ValueError(
                    f"Single-qubit gate '{name}' is not allowed on processor '{cfg.name}'"
                )
            physical_qubit = layout[op.targets[0]]
            properties = qubit_properties.get(physical_qubit)
            if properties and properties.available_gates and name not in properties.available_gates:
                raise ValueError(
                    f"Single-qubit gate '{name}' is not available on physical qubit "
                    f"{physical_qubit} of processor '{cfg.name}'"
                )
        elif len(op.targets) == 2:
            if name not in allowed_two:
                raise ValueError(
                    f"Two-qubit gate '{name}' is not allowed on processor '{cfg.name}'"
                )
            physical_targets = (layout[op.targets[0]], layout[op.targets[1]])
            if not _coupling_allowed(op, couplings, physical_targets):
                raise ValueError(
                    f"Gate '{name}' on physical qubits {physical_targets} violates processor "
                    f"'{cfg.name}' topology"
                )
        else:
            raise ValueError(f"Unsupported gate arity ({len(op.targets)}) for '{name}'")

    return eff_qubits


def validate_execution_limits(
    cfg: ProcessorConfig,
    *,
    shots: Optional[int] = None,
    n_qubits: Optional[int] = None,
) -> None:
    """Validate requested execution parameters against processor simulation limits."""
    if shots is not None:
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError(f"shots must be a positive integer >= 1, got {shots!r}")
        if cfg.simulation.max_shots is not None and shots > cfg.simulation.max_shots:
            raise ValueError(
                f"Requested {shots} shots exceeds processor '{cfg.name}' max_shots "
                f"({cfg.simulation.max_shots})"
            )
    if n_qubits is not None and cfg.simulation.max_qubits is not None:
        if n_qubits > cfg.simulation.max_qubits:
            raise ValueError(
                f"Requested {n_qubits} qubits exceeds processor '{cfg.name}' max_qubits "
                f"({cfg.simulation.max_qubits})"
            )


__all__ = ["validate_circuit", "validate_execution_limits"]
