"""Reproducible circuit comparison across virtual processor candidates."""

from __future__ import annotations

import json
import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..backends.aer_backend import execute_noisy_circuit, execute_noisy_circuit_state
from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..noise.aer_adapter import build_device_noise_model
from ..quantum.circuit_io import CircuitSpec, circuit_spec_to_gate_ops
from ..quantum.states import probability_distribution
from .compiler import compile_and_schedule, verify_compilation_equivalence
from .config import ProcessorConfig
from .topology import resolve_topology
from .validation import validate_execution_limits


class CandidateComparison(BaseModel):
    """Version-1 per-candidate comparison row."""

    model_config = ConfigDict(extra="forbid")

    processor: str
    processor_config_hash: str
    status: Literal["ok", "infeasible"]
    reason: str | None = None
    model_type: str | None = None
    physical_qubits: int | None = None
    logical_qubits: int | None = None
    gate_count_logical: int | None = None
    gate_count_physical: int | None = None
    swap_count: int | None = None
    logical_to_physical: list[int] | None = None
    makespan_s: float | None = None
    routing_strategy: str | None = None
    original_depth: int | None = None
    compiled_depth: int | None = None
    single_qubit_gate_count: int | None = None
    two_qubit_gate_count: int | None = None
    added_gate_overhead: int | None = None
    compiled_operations: list[Dict[str, Any]] | None = None
    schedule: list[Dict[str, Any]] | None = None
    equivalence_verified: bool | None = None
    ideal_output_probabilities: Dict[str, float] | None = None
    ideal_measured_probabilities: Dict[str, float] | None = None
    device_noise: Dict[str, Any] | None = None
    noisy_output_probabilities: Dict[str, float] | None = None
    noisy_counts: Dict[str, int] | None = None
    noisy_density_summary: Dict[str, Any] | None = None
    noisy_probability_standard_errors: Dict[str, float] | None = None
    measurements_logical: list[int] | None = None
    shots: int | None = None
    seed: int | None = None
    declared_gate_error_terms: int | None = None
    unknown_gate_error_terms: int | None = None
    union_bound_gate_error_budget: float | None = None
    error_budget_interpretation: str | None = None

    @model_validator(mode="after")
    def validate_status_fields(self) -> "CandidateComparison":
        if self.status == "ok":
            required = (
                self.model_type,
                self.physical_qubits,
                self.logical_qubits,
                self.gate_count_logical,
                self.gate_count_physical,
                self.swap_count,
                self.logical_to_physical,
                self.makespan_s,
                self.ideal_output_probabilities,
                self.device_noise,
                self.routing_strategy,
                self.compiled_operations,
                self.schedule,
                self.equivalence_verified,
            )
            if any(value is None for value in required) or self.reason is not None:
                raise ValueError(
                    "Successful candidate rows require compilation and simulation data"
                )
        elif not self.reason:
            raise ValueError("Infeasible candidate rows require a reason")
        return self


class ComparisonReport(BaseModel):
    """Versioned JSON schema for a reproducible processor comparison."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    report_type: Literal["processor_design_comparison"]
    simulation_methodology: Dict[str, str]
    shots: int = Field(ge=1)
    seed: int | None
    id: str
    timestamp: str
    workload: Dict[str, Any]
    candidates: list[CandidateComparison] = Field(min_length=2)
    notes: str
    artifact_path: str


class ProcessorAssessmentReport(BaseModel):
    """Versioned, single-processor compile/schedule/simulate analysis artifact."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    report_type: Literal["processor_design_assessment"]
    simulation_methodology: Dict[str, str]
    shots: int = Field(ge=1)
    seed: int | None
    id: str
    timestamp: str
    workload: Dict[str, Any]
    candidate: CandidateComparison
    notes: str
    artifact_path: str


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


def _candidate_report(
    spec: CircuitSpec,
    config: ProcessorConfig,
    *,
    shots: int,
    seed: int | None,
) -> Dict[str, Any]:
    logical_ops = circuit_spec_to_gate_ops(spec)
    if config.qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Ideal comparison backend supports at most {MAX_REFERENCE_QUBITS} physical qubits"
        )
    validate_execution_limits(config, shots=shots, n_qubits=config.qubits)
    compilation = compile_and_schedule(logical_ops, config, n_qubits=spec.n_qubits)
    equivalent = verify_compilation_equivalence(logical_ops, compilation, n_qubits=spec.n_qubits)
    if not equivalent:
        raise ValueError("Compiled circuit failed exhaustive equivalence verification")
    ideal_state = execute_reference(list(compilation.operations), config.qubits)
    ideal_probabilities = _logical_probabilities(
        ideal_state, config.qubits, compilation.logical_to_physical
    )
    measured_logical = (
        list(spec.measurements) if spec.measurements is not None else list(range(spec.n_qubits))
    )
    ideal_measured_probabilities: Dict[str, float] = {}
    for bitstring, probability in ideal_probabilities.items():
        measured_key = "".join(bitstring[q] for q in measured_logical)
        ideal_measured_probabilities[measured_key] = (
            ideal_measured_probabilities.get(measured_key, 0.0) + probability
        )
    ideal_measured_probabilities = dict(sorted(ideal_measured_probabilities.items()))
    noise_build = build_device_noise_model(config)
    noisy_probabilities = None
    noisy_counts = None
    density_summary = None
    noisy_probability_standard_errors = None
    if noise_build.noise_model is not None:
        if spec.measurements is None:
            measured_qubits = list(compilation.logical_to_physical)
        else:
            measured_qubits = [compilation.logical_to_physical[q] for q in spec.measurements]
        noisy_result = execute_noisy_circuit(
            list(compilation.operations),
            config.qubits,
            noise_model=noise_build.noise_model,
            shots=shots,
            seed=seed,
            measurements=measured_qubits,
        )
        noisy_counts = noisy_result.counts
        logical_counts: Dict[str, int] = {}
        for physical_key, count in noisy_counts.items():
            if spec.measurements is None:
                logical_key = "".join(
                    physical_key[compilation.logical_to_physical[q]] for q in range(spec.n_qubits)
                )
            else:
                logical_key = physical_key
            logical_counts[logical_key] = logical_counts.get(logical_key, 0) + count
        noisy_counts = dict(sorted(logical_counts.items()))
        n_measured = len(measured_qubits)
        noisy_probabilities = {
            format(index, f"0{n_measured}b"): noisy_counts.get(format(index, f"0{n_measured}b"), 0)
            / shots
            for index in range(1 << n_measured)
        }
        noisy_probability_standard_errors = {
            key: float(np.sqrt(value * (1.0 - value) / shots))
            for key, value in noisy_probabilities.items()
        }
        noisy_dm = execute_noisy_circuit_state(
            list(compilation.operations), config.qubits, noise_model=noise_build.noise_model
        )
        density_summary = {
            "trace": float(np.trace(noisy_dm).real),
            "purity": float(np.trace(noisy_dm @ noisy_dm).real),
            "ideal_state_fidelity": float(np.real(np.vdot(ideal_state, noisy_dm @ ideal_state))),
            "validation": noisy_result.density_validation,
        }
    qubit_properties = {item.qubit: item for item in config.processor.qubit_properties}
    topology_edges = resolve_topology(config)
    error_terms = []
    unknown_errors = 0
    for scheduled in compilation.schedule:
        op = scheduled.operation
        if len(op.targets) == 1:
            props = qubit_properties.get(op.targets[0])
            error = props.error_for(op.name) if props else None
        else:
            edge = next(
                (
                    item
                    for item in topology_edges
                    if op.name in item.gates
                    and (
                        item.qubits == op.targets
                        if item.directed
                        else set(item.qubits) == set(op.targets)
                    )
                ),
                None,
            )
            error = edge.properties.error_for(op.name) if edge and edge.properties else None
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
        "routing_strategy": compilation.routing_strategy,
        "original_depth": compilation.original_depth,
        "compiled_depth": compilation.compiled_depth,
        "single_qubit_gate_count": compilation.single_qubit_gate_count,
        "two_qubit_gate_count": compilation.two_qubit_gate_count,
        "added_gate_overhead": compilation.added_gate_overhead,
        "compiled_operations": [
            {"gate": op.name, "targets": list(op.targets), "params": list(op.params)}
            for op in compilation.operations
        ],
        "schedule": [
            {
                "gate": item.operation.name,
                "targets": list(item.operation.targets),
                "start_s": item.start_s,
                "end_s": item.end_s,
                "control_group": item.control_group,
            }
            for item in compilation.schedule
        ],
        "equivalence_verified": equivalent,
        "ideal_output_probabilities": ideal_probabilities,
        "ideal_measured_probabilities": ideal_measured_probabilities,
        "device_noise": noise_build.metadata,
        "noisy_output_probabilities": noisy_probabilities,
        "noisy_counts": noisy_counts,
        "noisy_density_summary": density_summary,
        "noisy_probability_standard_errors": noisy_probability_standard_errors
        if noisy_counts is not None
        else None,
        "measurements_logical": measured_logical,
        "shots": shots if noisy_counts is not None else None,
        "seed": seed if noisy_counts is not None else None,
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
    shots: int = 4096,
    seed: int | None = None,
) -> Dict[str, Any]:
    """Compile, schedule, and ideal/noisy simulate one workload on candidate devices."""
    if len(candidates) < 2:
        raise ValueError("At least two processor candidates are required for comparison")
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be a positive integer")
    names = [candidate.name for candidate in candidates]
    if len(set(names)) != len(names):
        raise ValueError("Candidate processor names must be unique")
    rows = []
    for candidate in candidates:
        try:
            rows.append(_candidate_report(circuit, candidate, shots=shots, seed=seed))
        except (ValueError, MemoryError) as exc:
            rows.append(
                {
                    "processor": candidate.name,
                    "processor_config_hash": candidate.hash(),
                    "status": "infeasible",
                    "reason": str(exc),
                }
            )
    destination = pathlib.Path(output_path).expanduser().resolve()
    report_payload: Dict[str, Any] = {
        "schema_version": 1,
        "report_type": "processor_design_comparison",
        "simulation_methodology": {
            "ideal": "independent NumPy reference statevector",
            "noisy": "Qiskit Aer density-matrix simulation sampled with the same shots and seed",
            "device_noise": "per-qubit/per-edge processor parameters; unavailable values omitted",
        },
        "shots": shots,
        "seed": seed,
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
        "artifact_path": str(destination),
    }
    report = ComparisonReport.model_validate(report_payload).model_dump(mode="json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def assess_processor_design(
    circuit: CircuitSpec,
    processor: ProcessorConfig,
    *,
    output_path: str | pathlib.Path,
    shots: int = 4096,
    seed: int | None = None,
) -> Dict[str, Any]:
    """Compile, verify, schedule, simulate, analyze, and export for one processor."""
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be a positive integer")
    candidate = _candidate_report(circuit, processor, shots=shots, seed=seed)
    if candidate["status"] != "ok":
        raise ValueError(candidate.get("reason", "Processor assessment failed"))
    destination = pathlib.Path(output_path).expanduser().resolve()
    payload = {
        "schema_version": 1,
        "report_type": "processor_design_assessment",
        "simulation_methodology": {
            "ideal": "independent NumPy reference statevector",
            "noisy": "Qiskit Aer density-matrix simulation using declared processor parameters",
            "device_noise": "per-qubit/per-edge processor parameters; unavailable values omitted",
        },
        "shots": shots,
        "seed": seed,
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workload": {
            "name": circuit.name,
            "n_qubits": circuit.n_qubits,
            "operations": [op.model_dump(mode="json") for op in circuit.operations],
            "measurements": circuit.measurements,
        },
        "candidate": candidate,
        "notes": (
            "Compilation equivalence is exhaustively verified for computational-basis inputs. "
            "Ideal probabilities exclude noise; stochastic metrics use the recorded shots and seed."
        ),
        "artifact_path": str(destination),
    }
    report = ProcessorAssessmentReport.model_validate(payload).model_dump(mode="json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


__all__ = ["assess_processor_design", "compare_processor_designs"]
