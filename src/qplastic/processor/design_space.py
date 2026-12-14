"""Reproducible circuit comparison across virtual processor candidates."""

from __future__ import annotations

import json
import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Sequence

import numpy as np

from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..quantum.circuit_io import CircuitSpec, circuit_spec_to_gate_ops
from ..quantum.states import probability_distribution
from .compiler import compile_and_schedule
from .config import ProcessorConfig
from .topology import resolve_topology


def _logical_probabilities(
    physical_state: np.ndarray,
    physical_qubits: int,
    logical_to_physical: Sequence[int],
) -> Dict[str, float]:
    physical_probabilities = probability_distribution(physical_state)
    logical_count = len(logical_to_physical)
    result = {format(index, f"0{logical_count}b"): 0.0 for index in range(1 << logical_count)}
    used = set(logical_to_physical)
    for index, probability in enumerate(physical_probabilities):
        bits = format(index, f"0{physical_qubits}b")
        logical = "".join(bits[logical_to_physical[q]] for q in range(logical_count))
        if any(bits[q] == "1" for q in set(range(physical_qubits)) - used):
            continue
        result[logical] += float(probability)
    total = sum(result.values())
    if not np.isclose(total, 1.0, atol=1e-9):
        raise ValueError("Compiled circuit leaked probability into unused physical qubits")
    return result


def _candidate_report(spec: CircuitSpec, config: ProcessorConfig) -> Dict[str, Any]:
    logical_ops = circuit_spec_to_gate_ops(spec)
    if config.qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Ideal comparison backend supports at most {MAX_REFERENCE_QUBITS} physical qubits"
        )
    compilation = compile_and_schedule(logical_ops, config, n_qubits=spec.n_qubits)
    state = execute_reference(list(compilation.operations), config.qubits)
    probabilities = _logical_probabilities(state, config.qubits, compilation.logical_to_physical)
    qubit_properties = {item.qubit: item for item in config.processor.qubit_properties}
    edge_errors: Dict[tuple[int, int], float | None] = {}
    for edge in resolve_topology(config):
        error = edge.properties.gate_error if edge.properties else None
        edge_errors[(min(edge.qubits), max(edge.qubits))] = error
    error_terms = []
    unknown_errors = 0
    for scheduled in compilation.schedule:
        op = scheduled.operation
        if len(op.targets) == 1:
            props = qubit_properties.get(op.targets[0])
            error = props.single_qubit_error if props else None
        else:
            error = edge_errors.get((min(op.targets), max(op.targets)))
        if error is None:
            unknown_errors += 1
        else:
            error_terms.append(error)
    return {
        "processor": config.name,
        "processor_config_hash": config.hash(),
        "model_type": config.model_type,
        "physical_qubits": config.qubits,
        "logical_qubits": spec.n_qubits,
        "gate_count_logical": len(logical_ops),
        "gate_count_physical": len(compilation.operations),
        "swap_count": compilation.swap_count,
        "logical_to_physical": list(compilation.logical_to_physical),
        "makespan_s": compilation.makespan_s,
        "ideal_output_probabilities": probabilities,
        "declared_gate_error_terms": len(error_terms),
        "unknown_gate_error_terms": unknown_errors,
        "union_bound_gate_error_budget": min(1.0, float(sum(error_terms)))
        if unknown_errors == 0
        else None,
        "error_budget_interpretation": (
            "Capped sum of declared per-operation error probabilities; not a noisy simulation"
        ),
        "status": "ok",
    }


def compare_processor_designs(
    circuit: CircuitSpec,
    candidates: Sequence[ProcessorConfig],
    *,
    output_path: str | pathlib.Path,
) -> Dict[str, Any]:
    """Compile, schedule, and ideally simulate one workload on candidate devices."""
    if len(candidates) < 2:
        raise ValueError("At least two processor candidates are required for comparison")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("Candidate processor names must be unique")
    rows = []
    for candidate in candidates:
        try:
            rows.append(_candidate_report(circuit, candidate))
        except (ValueError, MemoryError) as exc:
            rows.append(
                {
                    "processor": candidate.name,
                    "processor_config_hash": candidate.hash(),
                    "status": "infeasible",
                    "reason": str(exc),
                }
            )
    report: Dict[str, Any] = {
        "schema_version": 1,
        "report_type": "processor_design_comparison",
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workload": {
            "name": circuit.name,
            "n_qubits": circuit.n_qubits,
            "operations": [op.model_dump(mode="json") for op in circuit.operations],
        },
        "candidates": rows,
        "notes": (
            "Ideal state probabilities do not include noise. Error-budget values are conservative "
            "sums only when every operation has a declared error; unknown terms remain unestimated."
        ),
    }
    destination = pathlib.Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report["artifact_path"] = str(destination)
    return report


__all__ = ["compare_processor_designs"]
