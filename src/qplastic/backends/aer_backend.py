"""Aer backend for executing ideal and noisy quantum circuits.

Provides wrappers around ``qiskit_aer.AerSimulator`` that accept lists of
:class:`~qplastic.quantum.circuits.GateOp` objects and return measurement counts
and state representations in Q-Plastic's canonical big-endian qubit order
``|q0 q1 ... q_{n-1}>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from ..core.resource_limits import check_memory
from ..noise.validation import validate_density_matrix
from ..quantum.circuits import GateOp


@dataclass
class NoisyExecutionResult:
    """Result returned by :func:`execute_noisy_circuit`."""

    counts: Dict[str, int]
    density_matrix: np.ndarray
    simulator_method: str
    transpiled_gate_counts: Dict[str, int]
    density_validation: Dict[str, Any]
    transpiled_operations: List[Tuple[str, Tuple[int, ...]]] = field(default_factory=list)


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


def _bit_reverse(idx: int, n_qubits: int) -> int:
    rev = 0
    for b in range(n_qubits):
        if (idx >> b) & 1:
            rev |= 1 << (n_qubits - 1 - b)
    return rev


def _qiskit_sv_to_big_endian(sv: np.ndarray, n_qubits: int) -> np.ndarray:
    """Convert Qiskit little-endian statevector ``|q_{n-1}...q0>`` to ``|q0...q_{n-1}>``."""
    if n_qubits == 1:
        return np.asarray(sv, dtype=np.complex128)
    dim = 2**n_qubits
    perm = [_bit_reverse(i, n_qubits) for i in range(dim)]
    return np.asarray(sv, dtype=np.complex128)[perm]


def _qiskit_dm_to_big_endian(dm: np.ndarray, n_qubits: int) -> np.ndarray:
    """Convert Qiskit little-endian density matrix to ``|q0...q_{n-1}>``."""
    mat = np.asarray(dm, dtype=np.complex128)
    if n_qubits == 1:
        return mat
    dim = 2**n_qubits
    perm = [_bit_reverse(i, n_qubits) for i in range(dim)]
    return mat[np.ix_(perm, perm)]


def _resolve_measurements(measurements: Optional[Sequence[int]], n_qubits: int) -> List[int]:
    if measurements is None:
        return list(range(n_qubits))
    if isinstance(measurements, (str, bytes)) or len(measurements) == 0:
        raise ValueError("measurements must be a non-empty sequence of qubit indices")
    out: List[int] = []
    for q in measurements:
        if isinstance(q, bool) or not isinstance(q, int) or q < 0 or q >= n_qubits:
            raise ValueError(f"Measurement qubit {q!r} out of range for {n_qubits}-qubit circuit")
        out.append(q)
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate qubits in measurements: {list(measurements)}")
    return out


def _build_qiskit_circuit(
    gate_ops: List[GateOp], n_qubits: int, n_clbits: Optional[int] = None
) -> QuantumCircuit:
    clbits = n_qubits if n_clbits is None else n_clbits
    qc = QuantumCircuit(n_qubits, clbits)
    for op in gate_ops:
        _gateop_to_qiskit(op, qc)
    return qc


def execute_circuit(
    gate_ops: List[GateOp],
    n_qubits: int,
    *,
    shots: int = 1024,
    seed: int | None = None,
    measurements: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, int], np.ndarray]:
    """Execute an ideal circuit locally on the Qiskit Aer statevector simulator.

    Returns ``(counts, final_state)`` where ``counts`` keys are big-endian
    bitstrings ``q0 q1 ... q_{n-1}`` (or selected ``measurements``) and ``final_state``
    is the pre-measurement statevector in canonical big-endian order.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be an integer >= 1")
    meas_qubits = _resolve_measurements(measurements, n_qubits)
    check_memory(n_qubits, method="statevector")

    qc = _build_qiskit_circuit(gate_ops, n_qubits, len(meas_qubits))
    qc.save_statevector()
    for c_idx, q_idx in enumerate(meas_qubits):
        qc.measure(q_idx, c_idx)

    backend = AerSimulator(method="statevector")
    run_kwargs: dict = {"shots": shots}
    if seed is not None:
        run_kwargs["seed_simulator"] = seed

    result = backend.run(qc, **run_kwargs).result()
    if not result.success:
        raise RuntimeError(f"Aer simulation failed: {result.status}")

    raw_counts = result.get_counts(qc)
    counts = {bitstr[::-1]: int(count) for bitstr, count in raw_counts.items()}

    raw_sv = np.asarray(result.get_statevector(qc).data, dtype=np.complex128)
    final_state = _qiskit_sv_to_big_endian(raw_sv, n_qubits)
    return counts, final_state


def execute_noisy_circuit(
    gate_ops: List[GateOp],
    n_qubits: int,
    *,
    noise_model: NoiseModel,
    shots: int = 1024,
    seed: int | None = None,
    measurements: Optional[Sequence[int]] = None,
) -> NoisyExecutionResult:
    """Execute a noisy circuit on the Qiskit Aer density-matrix simulator.

    Transpiles with ``optimization_level=0`` so circuit gates are preserved and
    mapped onto instructions targeted by ``noise_model``. Saves the pre-measurement
    density matrix in canonical big-endian order and validates its physical
    properties (trace, Hermiticity, positive semidefiniteness).
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be an integer >= 1")
    meas_qubits = _resolve_measurements(measurements, n_qubits)
    check_memory(n_qubits, method="density")

    qc = _build_qiskit_circuit(gate_ops, n_qubits, len(meas_qubits))
    backend = AerSimulator(method="density_matrix", noise_model=noise_model)
    tqc = transpile(qc, backend=backend, optimization_level=0)
    transpiled_counts = {str(k): int(v) for k, v in tqc.count_ops().items()}
    transpiled_operations = [
        (
            item.operation.name,
            tuple(tqc.find_bit(qubit).index for qubit in item.qubits),
        )
        for item in tqc.data
    ]

    tqc.save_density_matrix()
    for c_idx, q_idx in enumerate(meas_qubits):
        tqc.measure(q_idx, c_idx)

    run_kwargs: dict = {"shots": shots}
    if seed is not None:
        run_kwargs["seed_simulator"] = seed

    result = backend.run(tqc, **run_kwargs).result()
    if not result.success:
        raise RuntimeError(f"Aer noisy simulation failed: {result.status}")

    raw_counts = result.get_counts(tqc)
    counts = {bitstr[::-1]: int(count) for bitstr, count in raw_counts.items()}

    raw_dm = np.asarray(result.data(0)["density_matrix"], dtype=np.complex128)
    dm_big = _qiskit_dm_to_big_endian(raw_dm, n_qubits)
    dm_val = validate_density_matrix(dm_big)

    return NoisyExecutionResult(
        counts=counts,
        density_matrix=dm_big,
        simulator_method="density_matrix",
        transpiled_gate_counts=transpiled_counts,
        density_validation=dm_val,
        transpiled_operations=transpiled_operations,
    )


def execute_noisy_circuit_state(
    gate_ops: List[GateOp],
    n_qubits: int,
    *,
    noise_model: NoiseModel,
) -> np.ndarray:
    """Return the density matrix after noisy gates, before measurement."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be an integer >= 1")
    check_memory(n_qubits, method="density")
    qc = _build_qiskit_circuit(gate_ops, n_qubits)
    qc.save_density_matrix()
    backend = AerSimulator(method="density_matrix", noise_model=noise_model)
    tqc = transpile(qc, backend=backend, optimization_level=0)
    result = backend.run(tqc, shots=1).result()
    if not result.success:
        raise RuntimeError(f"Aer noisy state simulation failed: {result.status}")
    density = _qiskit_dm_to_big_endian(
        np.asarray(result.data(0)["density_matrix"], dtype=np.complex128), n_qubits
    )
    validate_density_matrix(density)
    return density


__all__ = [
    "execute_circuit",
    "execute_noisy_circuit",
    "execute_noisy_circuit_state",
    "NoisyExecutionResult",
]
