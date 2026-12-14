"""Small, CPU-based QAOA MaxCut workload with exact classical comparison."""

from __future__ import annotations

import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..core.json_io import atomic_write_json
from ..core.resource_limits import check_array_allocation, check_memory
from ..quantum.circuits import GateOp, build_circuit
from ..quantum.states import probability_distribution


def maxcut_circuit(
    n_qubits: int, edges: Sequence[Tuple[int, int]], gammas: Sequence[float], betas: Sequence[float]
) -> list[GateOp]:
    """Construct a p-layer QAOA circuit for unweighted MaxCut.

    Uses U_C(gamma)=exp(-i gamma (I-ZZ)/2), decomposed up to global phase as
    CNOT-RZ(-gamma)-CNOT, and U_B(beta)=product RX(2 beta).
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 1 <= n_qubits <= 8:
        raise ValueError("QAOA reference circuit supports between 1 and 8 qubits")
    if len(gammas) != len(betas) or not gammas:
        raise ValueError("gammas and betas must have the same positive length")
    graph = _normalize_graph(n_qubits, edges)
    operation_count = n_qubits + len(gammas) * (3 * len(graph) + n_qubits)
    check_array_allocation(
        operation_count * 512,
        label="QAOA circuit construction",
        workspace_multiplier=1.0,
    )
    seq: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = [
        ("H", (q,), ()) for q in range(n_qubits)
    ]
    for gamma, beta in zip(gammas, betas):
        for a, b in graph:
            seq.extend(
                [
                    ("CNOT", (a, b), ()),
                    ("RZ", (b,), (-float(gamma),)),
                    ("CNOT", (a, b), ()),
                ]
            )
        seq.extend(("RX", (q,), (2.0 * float(beta),)) for q in range(n_qubits))
    return build_circuit(seq, n_qubits)


def _cut_value(bitstring: str, edges: Sequence[Tuple[int, int]]) -> int:
    return sum(bitstring[a] != bitstring[b] for a, b in edges)


def _normalize_graph(
    n_qubits: int, edges: Sequence[Tuple[int, int]]
) -> Tuple[Tuple[int, int], ...]:
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 1 <= n_qubits <= 12:
        raise ValueError("n_qubits must be between 1 and 12 for this exact-comparison workload")
    normalized = []
    seen = set()
    for pair in edges:
        if len(pair) != 2:
            raise ValueError("Each graph edge must have two endpoints")
        a, b = pair
        if any(isinstance(q, bool) or not isinstance(q, int) for q in pair):
            raise ValueError("Graph endpoints must be integer qubit indices")
        if a == b or min(a, b) < 0 or max(a, b) >= n_qubits:
            raise ValueError(f"Invalid graph edge {pair}")
        edge = (min(a, b), max(a, b))
        if edge in seen:
            raise ValueError(f"Duplicate graph edge {edge}")
        seen.add(edge)
        normalized.append(edge)
    if not normalized:
        raise ValueError("MaxCut graph must contain at least one edge")
    return tuple(normalized)


def run_qaoa_maxcut(
    n_qubits: int,
    edges: Sequence[Tuple[int, int]],
    *,
    p: int = 1,
    seed: int = 7,
    maxiter: int = 150,
    shots: int | None = None,
    results_dir: str | pathlib.Path = "results/qaoa",
) -> Dict[str, Any]:
    """Optimize a QAOA parameterization and persist a reproducible JSON record."""
    graph = _normalize_graph(n_qubits, edges)
    if n_qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(f"Reference QAOA backend supports at most {MAX_REFERENCE_QUBITS} qubits")
    check_memory(n_qubits, method="statevector")
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError("p must be a positive integer")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if shots is not None and (isinstance(shots, bool) or not isinstance(shots, int) or shots < 1):
        raise ValueError("shots must be a positive integer when supplied")
    parameter_dimension = 2 * p
    check_array_allocation(
        parameter_dimension**2 * 128 + parameter_dimension * maxiter * 16,
        label="QAOA optimizer workspace",
        workspace_multiplier=1.0,
    )

    rng = np.random.default_rng(seed)

    def evaluate(parameters: np.ndarray, *, sample: bool) -> tuple[float, float | None]:
        gammas = parameters[:p]
        betas = parameters[p:]
        state = execute_reference(
            maxcut_circuit(n_qubits, graph, gammas.tolist(), betas.tolist()), n_qubits
        )
        probs = probability_distribution(state)
        values = np.asarray(
            [_cut_value(format(index, f"0{n_qubits}b"), graph) for index in range(1 << n_qubits)],
            dtype=np.float64,
        )
        exact_value = float(np.dot(probs, values))
        if not sample or shots is None:
            return exact_value, None
        outcomes = rng.multinomial(shots, probs)
        sampled_mean = float(np.dot(outcomes, values) / shots)
        variance = max(0.0, float(np.dot(probs, values**2)) - exact_value**2)
        return sampled_mean, float(np.sqrt(variance / shots))

    def expectation(parameters: np.ndarray) -> float:
        return evaluate(parameters, sample=shots is not None)[0]

    initial = np.concatenate((rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)))
    optimized = minimize(
        lambda x: -expectation(x), initial, method="COBYLA", options={"maxiter": maxiter}
    )
    final_expectation, final_standard_error = evaluate(np.asarray(optimized.x), sample=True)
    exact = max(_cut_value(format(bits, f"0{n_qubits}b"), graph) for bits in range(1 << n_qubits))
    state = execute_reference(
        maxcut_circuit(n_qubits, graph, optimized.x[:p].tolist(), optimized.x[p:].tolist()),
        n_qubits,
    )
    probabilities = probability_distribution(state)
    probability_threshold = 1e-12
    best_sampled = max(
        _cut_value(format(index, f"0{n_qubits}b"), graph)
        for index, probability in enumerate(probabilities)
        if probability > probability_threshold
    )
    record: Dict[str, Any] = {
        "schema_version": 1,
        "workload": "qaoa_maxcut",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_qubits": n_qubits,
        "edges": [list(edge) for edge in graph],
        "p": p,
        "seed": seed,
        "optimizer": "COBYLA",
        "optimizer_maxiter": maxiter,
        "optimizer_success": bool(optimized.success),
        "optimizer_message": str(optimized.message),
        "objective_evaluations": int(optimized.nfev),
        "gammas": [float(x) for x in optimized.x[:p]],
        "betas": [float(x) for x in optimized.x[p:]],
        "expected_cut": final_expectation,
        "exact_statevector_expected_cut_at_parameters": evaluate(
            np.asarray(optimized.x), sample=False
        )[0],
        "shots_per_objective_evaluation": shots,
        "final_evaluation_shots": shots,
        "expected_cut_standard_error": final_standard_error,
        "exact_classical_maxcut": int(exact),
        "best_nonzero_probability_cut": int(best_sampled),
        "best_cut_probability_threshold": probability_threshold,
        "approximation_ratio": final_expectation / exact if exact else None,
        "exact_statevector_approximation_ratio": (
            evaluate(np.asarray(optimized.x), sample=False)[0] / exact if exact else None
        ),
        "classical_reference": "exhaustive enumeration of all 2^n bit assignments",
        "simulation_backend": "NumPy reference statevector",
        "id": str(uuid.uuid4()),
    }
    path = pathlib.Path(results_dir).expanduser().resolve() / f"{record['id']}.json"
    atomic_write_json(path, record)
    record["artifact_path"] = str(path)
    return record


__all__ = ["maxcut_circuit", "run_qaoa_maxcut"]
