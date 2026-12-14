"""Small VQE workload for the transverse-field Ising model."""

from __future__ import annotations

import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..core.json_io import atomic_write_json
from ..core.resource_limits import check_array_allocation, check_memory
from ..quantum.circuits import GateOp, build_circuit
from ..quantum.gates import X, Z


def ising_hamiltonian(
    n_qubits: int, edges: Sequence[Tuple[int, int]], *, coupling: float, field: float
) -> np.ndarray:
    """Build H = -J sum_(i,j) ZiZj - h sum_i Xi in canonical big-endian order."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 1 <= n_qubits <= 8:
        raise ValueError("VQE exact reference supports between 1 and 8 qubits")
    check_memory(n_qubits, method="density")
    if (
        isinstance(coupling, bool)
        or isinstance(field, bool)
        or not np.isfinite(coupling)
        or not np.isfinite(field)
    ):
        raise ValueError("coupling and field must be finite")
    ident = np.eye(2, dtype=np.complex128)

    def embed(operators: dict[int, np.ndarray]) -> np.ndarray:
        result = np.array([[1.0 + 0.0j]])
        for q in range(n_qubits):
            result = np.kron(result, operators.get(q, ident))
        return result

    hamiltonian = np.zeros((1 << n_qubits, 1 << n_qubits), dtype=np.complex128)
    seen: set[Tuple[int, int]] = set()
    for pair in edges:
        if len(pair) != 2:
            raise ValueError("Each Ising edge must have two endpoints")
        a, b = pair
        if any(isinstance(q, bool) or not isinstance(q, int) for q in pair):
            raise ValueError("Ising edge endpoints must be integer qubit indices")
        if a == b or min(a, b) < 0 or max(a, b) >= n_qubits:
            raise ValueError(f"Invalid Ising edge {pair}")
        normalized = (min(a, b), max(a, b))
        if normalized in seen:
            raise ValueError(f"Duplicate Ising edge {normalized}")
        seen.add(normalized)
        hamiltonian -= coupling * embed({a: Z, b: Z})
    for q in range(n_qubits):
        hamiltonian -= field * embed({q: X})
    return hamiltonian


def variational_circuit(n_qubits: int, layers: int, parameters: Sequence[float]) -> list[GateOp]:
    """Hardware-efficient RY/RZ layers joined by a nearest-neighbor CNOT chain."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 1 <= n_qubits <= 8:
        raise ValueError("Variational reference circuit supports between 1 and 8 qubits")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
        raise ValueError("layers must be a positive integer")
    expected = 2 * n_qubits * layers
    if len(parameters) != expected:
        raise ValueError(f"Expected {expected} ansatz parameters, received {len(parameters)}")
    operation_count = layers * (3 * n_qubits - 1)
    check_array_allocation(
        operation_count * 512,
        label="VQE circuit construction",
        workspace_multiplier=1.0,
    )
    seq: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
    offset = 0
    for _ in range(layers):
        for q in range(n_qubits):
            seq.append(("RY", (q,), (float(parameters[offset]),)))
            offset += 1
        for q in range(n_qubits):
            seq.append(("RZ", (q,), (float(parameters[offset]),)))
            offset += 1
        for q in range(n_qubits - 1):
            seq.append(("CNOT", (q, q + 1), ()))
    return build_circuit(seq, n_qubits)


def run_vqe_ising(
    n_qubits: int,
    edges: Sequence[Tuple[int, int]],
    *,
    coupling: float = 1.0,
    field: float = 1.0,
    layers: int = 2,
    seed: int = 7,
    maxiter: int = 200,
    shots: int | None = None,
    results_dir: str | pathlib.Path = "results/vqe",
) -> Dict[str, Any]:
    """Optimize a variational state and persist energy and exact-reference metrics."""
    if (
        isinstance(n_qubits, bool)
        or not isinstance(n_qubits, int)
        or not 1 <= n_qubits <= MAX_REFERENCE_QUBITS
    ):
        raise ValueError(f"Reference VQE backend supports at most {MAX_REFERENCE_QUBITS} qubits")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
        raise ValueError("layers must be a positive integer")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if shots is not None and (isinstance(shots, bool) or not isinstance(shots, int) or shots < 1):
        raise ValueError("shots must be a positive integer when supplied")
    parameter_dimension = 2 * n_qubits * layers
    check_array_allocation(
        parameter_dimension**2 * 128 + parameter_dimension * maxiter * 16,
        label="VQE optimizer workspace",
        workspace_multiplier=1.0,
    )
    graph = tuple(edges)
    hamiltonian = ising_hamiltonian(n_qubits, graph, coupling=coupling, field=field)
    exact_energies, exact_states = eigh(hamiltonian)
    exact_energy = float(exact_energies[0])
    degeneracy_tol = 1e-9
    ground_manifold = exact_states[:, exact_energies <= exact_energies[0] + degeneracy_tol]

    rng = np.random.default_rng(seed)

    def evaluate(parameters: np.ndarray, *, sample: bool) -> tuple[float, float | None]:
        state = execute_reference(
            variational_circuit(n_qubits, layers, parameters.tolist()), n_qubits
        )
        if not sample or shots is None:
            return float(np.vdot(state, hamiltonian @ state).real), None

        energy_estimate = 0.0
        variance = 0.0
        for a, b in graph:
            probabilities = np.abs(state) ** 2
            indices = np.arange(1 << n_qubits)
            mask_a = 1 << (n_qubits - 1 - a)
            mask_b = 1 << (n_qubits - 1 - b)
            eigenvalues = np.where(
                ((indices & mask_a) != 0) == ((indices & mask_b) != 0), 1.0, -1.0
            )
            mean = float(np.dot(probabilities, eigenvalues))
            positive_count = rng.binomial(shots, (1.0 + mean) / 2.0)
            sampled_mean = float(2 * positive_count / shots - 1)
            energy_estimate -= coupling * sampled_mean
            variance += coupling**2 * max(0.0, 1.0 - mean**2) / shots

        for q in range(n_qubits):
            indices = np.arange(1 << n_qubits)
            mask = 1 << (n_qubits - 1 - q)
            mean = float(np.vdot(state, state[indices ^ mask]).real)
            positive_count = rng.binomial(shots, (1.0 + mean) / 2.0)
            sampled_mean = float(2 * positive_count / shots - 1)
            energy_estimate -= field * sampled_mean
            variance += field**2 * max(0.0, 1.0 - mean**2) / shots
        return energy_estimate, float(np.sqrt(variance))

    def energy(parameters: np.ndarray) -> float:
        return evaluate(parameters, sample=shots is not None)[0]

    initial = rng.uniform(-np.pi, np.pi, 2 * n_qubits * layers)
    optimized = minimize(energy, initial, method="COBYLA", options={"maxiter": maxiter})
    optimal_parameters = np.asarray(optimized.x, dtype=np.float64)
    final_state = execute_reference(
        variational_circuit(n_qubits, layers, optimal_parameters.tolist()), n_qubits
    )
    final_energy, energy_standard_error = evaluate(optimal_parameters, sample=True)
    exact_variational_energy = evaluate(optimal_parameters, sample=False)[0]
    ground_fidelity = float(np.linalg.norm(ground_manifold.conj().T @ final_state) ** 2)
    record: Dict[str, Any] = {
        "schema_version": 1,
        "workload": "vqe_transverse_field_ising",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_qubits": n_qubits,
        "edges": [list(pair) for pair in graph],
        "hamiltonian": "-J sum_edges Zi Zj - h sum_i Xi",
        "coupling_J": coupling,
        "field_h": field,
        "ansatz": "RY-RZ layers with nearest-neighbor CNOT chain",
        "layers": layers,
        "seed": seed,
        "optimizer": "COBYLA",
        "optimizer_maxiter": maxiter,
        "optimizer_success": bool(optimized.success),
        "optimizer_message": str(optimized.message),
        "objective_evaluations": int(optimized.nfev),
        "parameters": optimal_parameters.tolist(),
        "variational_energy": final_energy,
        "exact_statevector_energy_at_parameters": exact_variational_energy,
        "shots_per_pauli_term_per_objective_evaluation": shots,
        "final_evaluation_shots_per_pauli_term": shots,
        "energy_standard_error": energy_standard_error,
        "exact_ground_energy": exact_energy,
        "energy_error": final_energy - exact_energy,
        "exact_statevector_energy_error": exact_variational_energy - exact_energy,
        "ground_subspace_fidelity": ground_fidelity,
        "ground_state_degeneracy": int(ground_manifold.shape[1]),
        "exact_reference": "scipy.linalg.eigh of the full 2^n Hamiltonian",
        "simulation_backend": "NumPy reference statevector",
        "id": str(uuid.uuid4()),
    }
    path = pathlib.Path(results_dir).expanduser().resolve() / f"{record['id']}.json"
    atomic_write_json(path, record)
    record["artifact_path"] = str(path)
    return record


__all__ = ["ising_hamiltonian", "variational_circuit", "run_vqe_ising"]
