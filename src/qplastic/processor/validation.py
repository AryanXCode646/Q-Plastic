# -*- coding: utf-8 -*-
"""Processor validation utilities.

Verifies that a list of ``GateOp`` objects and execution parameters conform to
a :class:`~qplastic.processor.config.ProcessorConfig`: qubit count, allowed
single- and two-qubit gate sets, topology connectivity (directed and
undirected), and simulation shot/resource limits.
"""

from __future__ import annotations

from typing import List, Optional, Set

from ..quantum.circuits import GateOp
from .config import ProcessorConfig
from .topology import apply_topology

_CANON_ALIASES = {"CX": "CNOT", "ID": "I"}


def _canonical_gate_name(name: str) -> str:
    up = name.strip().upper()
    return _CANON_ALIASES.get(up, up)


def _coupling_allowed(op: GateOp, cfg: ProcessorConfig) -> bool:
    """Check whether a two-qubit operation respects the processor topology.

    For directed couplings ``[a, b]``, ``op.targets`` must be ``(a, b)``
    (control=a, target=b). For undirected couplings, ``{a, b}`` matches either
    orientation. In both cases, the gate must be listed in ``coupling.gates``.
    """
    if len(op.targets) != 2:
        return True
    q0, q1 = op.targets
    gate_name = _canonical_gate_name(op.name)
    for c in cfg.topology.couplings or []:
        a, b = c.qubits
        allowed_here = {_canonical_gate_name(g) for g in c.gates}
        if c.directed:
            if (q0, q1) == (a, b):
                return gate_name in allowed_here
        else:
            if {q0, q1} == {a, b}:
                return gate_name in allowed_here
    return False


def validate_circuit(gate_ops: List[GateOp], cfg: ProcessorConfig) -> None:
    """Validate ``gate_ops`` against ``cfg``.

    Raises ``ValueError`` with a descriptive message on the first violation.
    """
    apply_topology(cfg)

    max_idx = max((max(op.targets) for op in gate_ops), default=-1)
    if max_idx + 1 > cfg.qubits:
        raise ValueError(
            f"Circuit uses {max_idx + 1} qubits but processor '{cfg.name}' "
            f"declares only {cfg.qubits}"
        )

    allowed_single: Set[str] = {_canonical_gate_name(g) for g in cfg.gate_set.single_qubit}
    allowed_two: Set[str] = {_canonical_gate_name(g) for g in cfg.gate_set.two_qubit}

    for op in gate_ops:
        name = _canonical_gate_name(op.name)
        if len(op.targets) == 1:
            if name not in allowed_single:
                raise ValueError(
                    f"Single-qubit gate '{name}' is not allowed on processor '{cfg.name}'"
                )
        elif len(op.targets) == 2:
            if name not in allowed_two:
                raise ValueError(
                    f"Two-qubit gate '{name}' is not allowed on processor '{cfg.name}'"
                )
            if not _coupling_allowed(op, cfg):
                raise ValueError(
                    f"Gate '{name}' on qubits {op.targets} violates processor '{cfg.name}' topology"
                )
        else:
            raise ValueError(f"Unsupported gate arity ({len(op.targets)}) for '{name}'")


def validate_execution_limits(
    cfg: ProcessorConfig,
    *,
    shots: Optional[int] = None,
    n_qubits: Optional[int] = None,
) -> None:
    """Validate requested execution parameters against processor simulation limits."""
    if shots is not None and cfg.simulation.max_shots is not None:
        if shots > cfg.simulation.max_shots:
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
