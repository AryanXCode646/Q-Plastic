"""Aer backend for executing quantum circuits.

Provides a thin wrapper around ``qiskit_aer.AerSimulator`` that accepts the list
of :class:`~qplastic.quantum.circuits.GateOp` objects produced by the circuit
builder and returns measurement counts and the final statevector in Q-Plastic's
canonical big-endian qubit order ``|q0 q1 ... q_{n-1}>``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from ..quantum.circuits import GateOp


def _gateop_to_qiskit(gate: GateOp, qc: QuantumCircuit) -> None:
    """Append a single ``GateOp`` to the provided ``QuantumCircuit``."""
    name = gate.name.upper()
    targets = gate.targets
    params = gate.params

    if name == "I":
        qc.id(targets[0])
    elif name == "X":
        qc.x(targets[0])
    elif name == "Y":
        qc.y(targets[0])
    elif name == "Z":
        qc.z(targets[0])
    elif name == "H":
        qc.h(targets[0])
    elif name == "S":
        qc.s(targets[0])
    elif name == "T":
        qc.t(targets[0])
    elif name == "RX":
        qc.rx(params[0], targets[0])
    elif name == "RY":
        qc.ry(params[0], targets[0])
    elif name == "RZ":
        qc.rz(params[0], targets[0])
    elif name in ("CNOT", "CX"):
        qc.cx(targets[0], targets[1])
    elif name == "CZ":
        qc.cz(targets[0], targets[1])
    elif name == "SWAP":
        qc.swap(targets[0], targets[1])
    else:
        raise ValueError(f"Unsupported gate for Aer backend: {name}")


def _qiskit_sv_to_big_endian(sv: np.ndarray, n_qubits: int) -> np.ndarray:
    """Convert Qiskit little-endian statevector ``|q_{n-1}...q0>`` to ``|q0...q_{n-1}>``."""
    if n_qubits == 1:
        return np.asarray(sv, dtype=np.complex128)
    dim = 2**n_qubits
    out = np.zeros(dim, dtype=np.complex128)
    for qiskit_idx in range(dim):
        # Reverse bit order of qiskit_idx over n_qubits bits
        big_idx = 0
        for b in range(n_qubits):
            if (qiskit_idx >> b) & 1:
                big_idx |= 1 << (n_qubits - 1 - b)
        out[big_idx] = sv[qiskit_idx]
    return out


def execute_circuit(
    gate_ops: List[GateOp],
    n_qubits: int,
    *,
    shots: int = 1024,
    seed: int | None = None,
) -> Tuple[Dict[str, int], np.ndarray]:
    """Execute a circuit locally on the Qiskit Aer statevector simulator.

    Returns ``(counts, final_state)`` where ``counts`` keys are big-endian
    bitstrings ``q0 q1 ... q_{n-1}`` and ``final_state`` is the pre-measurement
    statevector in canonical big-endian order.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if shots < 1:
        raise ValueError("shots must be >= 1")

    qc = QuantumCircuit(n_qubits, n_qubits)
    for op in gate_ops:
        _gateop_to_qiskit(op, qc)
    qc.save_statevector()
    qc.measure(range(n_qubits), range(n_qubits))

    backend = AerSimulator(method="statevector")
    run_kwargs: dict = {"shots": shots}
    if seed is not None:
        run_kwargs["seed_simulator"] = seed

    result = backend.run(qc, **run_kwargs).result()
    if not result.success:
        raise RuntimeError(f"Aer simulation failed: {result.status}")

    raw_counts = result.get_counts(qc)
    # Qiskit bitstrings are c_{n-1}...c_0; reverse to match logical q_0...q_{n-1}.
    counts = {bitstr[::-1]: int(count) for bitstr, count in raw_counts.items()}

    raw_sv = np.asarray(result.get_statevector(qc).data, dtype=np.complex128)
    final_state = _qiskit_sv_to_big_endian(raw_sv, n_qubits)
    return counts, final_state


__all__ = ["execute_circuit"]
