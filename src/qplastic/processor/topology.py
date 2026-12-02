# -*- coding: utf-8 -*-
"""Topology generation utilities for processor configurations.

Provides functions to create standard couplings (line, ring, fully connected)
given the number of qubits and the allowed two‑qubit gates.
"""

from __future__ import annotations

from typing import List

from .config import Coupling, ProcessorConfig


def _make_couplings(qubits: int, gates: List[str], directed: bool = False) -> List[Coupling]:
    """Create a list of ``Coupling`` objects connecting every pair of qubits.

    ``gates`` is a list of two‑qubit gate names that are permitted on each edge.
    """
    couplings: List[Coupling] = []
    for i in range(qubits):
        for j in range(i + 1, qubits):
            couplings.append(Coupling(qubits=[i, j], directed=directed, gates=gates))
    return couplings


def generate_line(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a linear chain topology.

    Connect qubit *i* to *i+1* for ``i = 0 .. n-2``.
    """
    n = cfg.qubits
    gates = cfg.gate_set.two_qubit
    couplings: List[Coupling] = []
    for i in range(n - 1):
        couplings.append(Coupling(qubits=[i, i + 1], directed=False, gates=gates))
    return couplings


def generate_ring(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a ring topology (line plus wrap‑around edge)."""
    n = cfg.qubits
    gates = cfg.gate_set.two_qubit
    couplings = generate_line(cfg)
    if n > 1:
        couplings.append(Coupling(qubits=[n - 1, 0], directed=False, gates=gates))
    return couplings


def generate_fully_connected(cfg: ProcessorConfig) -> List[Coupling]:
    """Generate a fully connected topology (all‑to‑all)."""
    return _make_couplings(cfg.qubits, cfg.gate_set.two_qubit)


def apply_topology(cfg: ProcessorConfig) -> None:
    """Populate ``cfg.topology.couplings`` for non‑custom topologies.

    This mutates the config in‑place. It is idempotent – if couplings already
    exist they are left unchanged.
    """
    if cfg.topology.type == "custom":
        return
    if cfg.topology.couplings is not None:
        return  # already set
    if cfg.topology.type == "line":
        cfg.topology.couplings = generate_line(cfg)
    elif cfg.topology.type == "ring":
        cfg.topology.couplings = generate_ring(cfg)
    elif cfg.topology.type == "fully_connected":
        cfg.topology.couplings = generate_fully_connected(cfg)
    else:
        raise ValueError(f"Unsupported topology type: {cfg.topology.type}")


__all__ = ["apply_topology", "generate_line", "generate_ring", "generate_fully_connected"]
