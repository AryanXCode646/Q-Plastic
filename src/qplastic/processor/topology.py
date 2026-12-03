# -*- coding: utf-8 -*-
"""Topology generation utilities for processor configurations.

Provides functions to create standard couplings (line, ring, fully connected)
given the number of qubits and the allowed two‑qubit gates.
"""

from __future__ import annotations

from typing import List, Sequence

from .config import Coupling, ProcessorConfig


def _make_couplings(qubits: int, gates: Sequence[str], directed: bool = False) -> List[Coupling]:
    """Create a list of ``Coupling`` objects connecting every pair of qubits.

    ``gates`` is a sequence of two‑qubit gate names that are permitted on each edge.
    """
    gate_tuple = tuple(gates)
    couplings: List[Coupling] = []
    for i in range(qubits):
        for j in range(i + 1, qubits):
            couplings.append(Coupling(qubits=(i, j), directed=directed, gates=gate_tuple))
    return couplings


def generate_line(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a linear chain topology.

    Connect qubit *i* to *i+1* for ``i = 0 .. n-2``.
    """
    n = cfg.qubits
    gates = tuple(cfg.gate_set.two_qubit)
    couplings: List[Coupling] = []
    for i in range(n - 1):
        couplings.append(Coupling(qubits=(i, i + 1), directed=False, gates=gates))
    return couplings


def generate_ring(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a ring topology (line plus wrap-around edge for ``n >= 3``).

    - ``n == 1``: 0 edges (no 2-qubit couplings possible).
    - ``n == 2``: 1 undirected edge ``[0, 1]`` (avoids duplicate reversed ``[1, 0]``).
    - ``n >= 3``: ``n`` undirected edges forming a closed cycle.
    """
    n = cfg.qubits
    gates = tuple(cfg.gate_set.two_qubit)
    if n <= 1:
        return []
    couplings = generate_line(cfg)
    if n >= 3:
        couplings.append(Coupling(qubits=(n - 1, 0), directed=False, gates=gates))
    return couplings


def generate_fully_connected(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a fully connected topology (all-to-all)."""
    return _make_couplings(cfg.qubits, cfg.gate_set.two_qubit)


def resolve_topology(cfg: ProcessorConfig) -> List[Coupling]:
    """Derive the runtime list of couplings without mutating ``cfg``.

    For ``custom`` topology, returns defensive copies of ``cfg.topology.couplings``.
    For ``line``, ``ring``, and ``fully_connected``, deterministically generates
    the corresponding couplings.
    """
    if cfg.topology.type == "custom":
        return [c.model_copy(deep=True) for c in (cfg.topology.couplings or ())]
    if cfg.topology.type == "line":
        return generate_line(cfg)
    if cfg.topology.type == "ring":
        return generate_ring(cfg)
    if cfg.topology.type == "fully_connected":
        return generate_fully_connected(cfg)
    raise ValueError(f"Unsupported topology type: {cfg.topology.type}")


def apply_topology(cfg: ProcessorConfig) -> None:
    """Populate ``cfg.topology.couplings`` for non-custom topologies.

    Deprecated in favor of non-mutating :func:`resolve_topology`; retained for
    backward compatibility.
    """
    if cfg.topology.type == "custom":
        return
    if cfg.topology.couplings is not None:
        return  # already set
    object.__setattr__(cfg.topology, "couplings", tuple(resolve_topology(cfg)))


__all__ = [
    "apply_topology",
    "resolve_topology",
    "generate_line",
    "generate_ring",
    "generate_fully_connected",
]
