"""Reproducible circuit comparison across virtual processor candidates."""

from __future__ import annotations

import pathlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Sequence, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..backends.aer_backend import execute_noisy_circuit, execute_noisy_circuit_state
from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..core.json_io import atomic_write_json
from ..noise.aer_adapter import build_device_noise_model, evaluate_circuit_noise_provenance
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
    parameter_uncertainty_bounds: Dict[str, Dict[str, Any]] | None = None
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
    union_bound_gate_error_budget_interval: Dict[str, Any] | None = None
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


class SensitivityReport(BaseModel):
    """Version-1 schema for workload-specific processor sensitivity results."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    report_type: Literal["processor_sensitivity_analysis"]
    simulation_methodology: str
    shots: int = Field(ge=1)
    seed: int
    processor: str
    processor_config_hash: str
    workload: Dict[str, Any]
    baseline_metrics: Dict[str, float | None]
    baseline_probability_standard_errors: Dict[str, float] | None
    parameters_ranked_by_observed_impact: list[Dict[str, Any]] = Field(min_length=1)
    interpretation: str
    artifact_path: str


def _parameter_uncertainty_bounds(config: ProcessorConfig) -> Dict[str, Dict[str, Any]]:
    """Return explicit absolute bounds for declared quantitative uncertainties."""
    bounds: Dict[str, Dict[str, Any]] = {}

    def record(
        name: str,
        value: float | None,
        provenance: Any,
        field: str,
        *,
        probability: bool = False,
        positive: bool = False,
    ) -> None:
        if value is None or provenance is None:
            return
        uncertainty = provenance.uncertainty_bound(field)
        if uncertainty is None:
            return
        lower = value - uncertainty
        upper = value + uncertainty
        if probability:
            lower = max(0.0, lower)
            upper = min(1.0, upper)
        elif positive:
            lower = max(0.0, lower)
        bounds[name] = {
            "nominal": value,
            "absolute_bound": uncertainty,
            "lower_bound": lower,
            "upper_bound": upper,
            "provenance": provenance.model_dump(mode="json"),
        }

    for item in config.processor.qubit_properties:
        for field in (
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
            "frequency_hz",
        ):
            value = getattr(item, field)
            source = item.provenance_by_parameter.get(field, item.provenance)
            record(
                f"qubit[{item.qubit}].{field}",
                value,
                source,
                field,
                probability=field in {"readout_p01", "readout_p10", "single_qubit_error"},
                positive=field in {"t1_s", "t2_s", "single_qubit_duration_s", "frequency_hz"},
            )
        for calibration in item.gate_calibrations:
            for field in ("error_probability", "duration_s"):
                value = getattr(calibration, field)
                source = calibration.provenance_by_parameter.get(field, calibration.provenance)
                record(
                    f"qubit[{item.qubit}].gate[{calibration.gate}].{field}",
                    value,
                    source,
                    field,
                    probability=field == "error_probability",
                    positive=field == "duration_s",
                )
    for edge in resolve_topology(config):
        properties = edge.properties
        if properties is None:
            continue
        pair = ",".join(str(q) for q in sorted(edge.qubits))
        for field in ("gate_error", "duration_s"):
            value = getattr(properties, field)
            source = properties.provenance_by_parameter.get(field, properties.provenance)
            record(
                f"coupler[{pair}].{field}",
                value,
                source,
                field,
                probability=field == "gate_error",
                positive=field == "duration_s",
            )
        for calibration in properties.gate_calibrations:
            for field in ("error_probability", "duration_s"):
                value = getattr(calibration, field)
                source = calibration.provenance_by_parameter.get(field, calibration.provenance)
                record(
                    f"coupler[{pair}].gate[{calibration.gate}].{field}",
                    value,
                    source,
                    field,
                    probability=field == "error_probability",
                    positive=field == "duration_s",
                )
    return bounds


def _operation_error_parameter(
    operation: Any,
    qubit_properties: Dict[int, Any],
    topology_edges: Sequence[Any],
) -> tuple[float | None, str | None, float | None]:
    if len(operation.targets) == 1:
        qubit = operation.targets[0]
        props = qubit_properties.get(qubit)
        if props is None:
            return None, f"qubit[{qubit}].gate[{operation.name}].error_probability", None
        calibration = props.calibration_for(operation.name)
        if calibration is not None and calibration.error_probability is not None:
            source = calibration.provenance_by_parameter.get(
                "error_probability", calibration.provenance
            )
            field = "error_probability"
            key = f"qubit[{qubit}].gate[{operation.name}].{field}"
            error = calibration.error_probability
        else:
            source = props.provenance_by_parameter.get("single_qubit_error", props.provenance)
            field = "single_qubit_error"
            key = f"qubit[{qubit}].{field}"
            error = props.single_qubit_error
    else:
        edge = next(
            (
                item
                for item in topology_edges
                if operation.name in item.gates
                and (
                    item.qubits == operation.targets
                    if item.directed
                    else set(item.qubits) == set(operation.targets)
                )
            ),
            None,
        )
        if edge is None or edge.properties is None:
            pair = ",".join(str(q) for q in sorted(operation.targets))
            return None, f"coupler[{pair}].gate[{operation.name}].error_probability", None
        pair = ",".join(str(q) for q in sorted(edge.qubits))
        props = edge.properties
        calibration = props.calibration_for(operation.name)
        if calibration is not None and calibration.error_probability is not None:
            source = calibration.provenance_by_parameter.get(
                "error_probability", calibration.provenance
            )
            field = "error_probability"
            key = f"coupler[{pair}].gate[{operation.name}].{field}"
            error = calibration.error_probability
        else:
            source = props.provenance_by_parameter.get("gate_error", props.provenance)
            field = "gate_error"
            key = f"coupler[{pair}].{field}"
            error = props.gate_error
    uncertainty = source.uncertainty_bound(field) if source is not None else None
    return error, key, uncertainty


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
    noise_provenance = None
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
        noise_provenance = evaluate_circuit_noise_provenance(
            None,
            None,
            noisy_result.transpiled_gate_counts,
            measured_qubits,
            raw_noise_model=noise_build.noise_model,
            transpiled_operations=noisy_result.transpiled_operations,
            device_noise_metadata=noise_build.metadata,
        ).to_metadata()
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
    error_bound_terms: Dict[str, Dict[str, float | int]] = {}
    unknown_errors = 0
    unknown_error_uncertainties = 0
    unavailable_gate_error_parameters: set[str] = set()
    unavailable_uncertainty_parameters: set[str] = set()
    for scheduled in compilation.schedule:
        op = scheduled.operation
        error, parameter_key, uncertainty = _operation_error_parameter(
            op, qubit_properties, topology_edges
        )
        if error is None:
            unknown_errors += 1
            if parameter_key is not None:
                unavailable_gate_error_parameters.add(parameter_key)
        else:
            error_terms.append(error)
            if uncertainty is None or parameter_key is None:
                unknown_error_uncertainties += 1
                if parameter_key is not None:
                    unavailable_uncertainty_parameters.add(parameter_key)
            else:
                current = error_bound_terms.setdefault(
                    parameter_key, {"nominal": error, "absolute_bound": uncertainty, "count": 0}
                )
                current["count"] = int(current["count"]) + 1
    parameter_uncertainty_bounds = _parameter_uncertainty_bounds(config)
    device_noise_metadata = dict(noise_build.metadata)
    device_noise_metadata["parameter_uncertainty_bounds"] = parameter_uncertainty_bounds
    device_noise_metadata["circuit_provenance"] = noise_provenance
    device_noise_metadata["uncertainty_interpretation"] = (
        "absolute bounds are reported separately; Aer simulations use nominal parameter values"
    )
    gate_error_budget_interval: Dict[str, Any] | None = None
    if unknown_errors == 0 and unknown_error_uncertainties == 0:
        lower = sum(
            int(item["count"]) * max(0.0, float(item["nominal"]) - float(item["absolute_bound"]))
            for item in error_bound_terms.values()
        )
        upper = sum(
            int(item["count"]) * min(1.0, float(item["nominal"]) + float(item["absolute_bound"]))
            for item in error_bound_terms.values()
        )
        gate_error_budget_interval = {
            "lower_bound": min(1.0, lower),
            "nominal": min(1.0, float(sum(error_terms))),
            "upper_bound": min(1.0, upper),
            "uncertainty_terms_complete": True,
            "parameter_uncertainties": error_bound_terms,
            "interpretation": (
                "capped interval for the union-bound proxy using declared absolute parameter "
                "bounds; repeated uses of a shared parameter receive the same bound"
            ),
        }
    else:
        gate_error_budget_interval = {
            "lower_bound": None,
            "nominal": min(1.0, float(sum(error_terms))) if unknown_errors == 0 else None,
            "upper_bound": None,
            "uncertainty_terms_complete": False,
            "unknown_error_terms": unknown_errors,
            "unknown_uncertainty_terms": unknown_error_uncertainties,
            "unavailable_gate_error_parameters": sorted(unavailable_gate_error_parameters),
            "unavailable_uncertainty_parameters": sorted(unavailable_uncertainty_parameters),
            "parameter_uncertainties": error_bound_terms,
            "interpretation": (
                "no interval is estimated when a declared gate error or its uncertainty "
                "bound is unknown"
            ),
        }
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
        "device_noise": device_noise_metadata,
        "parameter_uncertainty_bounds": parameter_uncertainty_bounds,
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
        "union_bound_gate_error_budget_interval": gate_error_budget_interval,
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
    atomic_write_json(destination, report)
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
    atomic_write_json(destination, report)
    return report


def _set_sweep_value(config_data: Dict[str, Any], parameter: str, value: float) -> None:
    """Set one supported quantitative device parameter for a sensitivity case."""
    import re

    body = config_data["processor"]
    qubit_match = re.fullmatch(r"qubit\[(\d+)\]\.([a-z][a-z0-9_]*)", parameter)
    edge_match = re.fullmatch(r"coupler\[(\d+),(\d+)\]\.([a-z][a-z0-9_]*)", parameter)
    gate_match = re.fullmatch(
        r"(qubit\[(\d+)\]|coupler\[(\d+),(\d+)\])\.gate\[([A-Za-z]+)\]\."
        r"(error_probability|duration_s)",
        parameter,
    )
    if qubit_match:
        qubit_id, field = qubit_match.groups()
        if field not in {
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
        }:
            raise ValueError(f"Unsupported qubit sensitivity parameter {parameter!r}")
        record = next(
            (item for item in body["qubit_properties"] if item["qubit"] == int(qubit_id)), None
        )
        if record is None:
            raise ValueError(f"Sensitivity parameter refers to unspecified qubit {qubit_id}")
        record[field] = value
        record.setdefault("provenance_by_parameter", {})[field] = {
            "kind": "SYNTHETIC",
            "notes": "controlled sensitivity perturbation",
        }
        return

    if edge_match:
        q0, q1, field = edge_match.groups()
        if field not in {"gate_error", "duration_s"}:
            raise ValueError(f"Unsupported coupler sensitivity parameter {parameter!r}")
        pair = {int(q0), int(q1)}
        edges = body["topology"].get("couplings")
        if edges is None:
            edges = [
                edge.model_dump(mode="python")
                for edge in resolve_topology(ProcessorConfig.model_validate(config_data))
            ]
            body["topology"] = {"type": "custom", "couplings": edges}
        record = next((item for item in edges if set(item["qubits"]) == pair), None)
        if record is None:
            raise ValueError(f"Sensitivity parameter refers to unknown coupler {q0},{q1}")
        record["properties"] = record.get("properties") or {}
        record["properties"][field] = value
        record["properties"].setdefault("provenance_by_parameter", {})[field] = {
            "kind": "SYNTHETIC",
            "notes": "controlled sensitivity perturbation",
        }
        return

    if gate_match:
        entity, qubit_id, q0, q1, gate, field = gate_match.groups()
        gate = gate.upper()
        if entity.startswith("qubit["):
            record = next(
                (item for item in body["qubit_properties"] if item["qubit"] == int(qubit_id)),
                None,
            )
            if record is None:
                raise ValueError(f"Sensitivity parameter refers to unspecified qubit {qubit_id}")
        else:
            pair = {int(q0), int(q1)}
            edges = body["topology"].get("couplings")
            if edges is None:
                edges = [
                    edge.model_dump(mode="python")
                    for edge in resolve_topology(ProcessorConfig.model_validate(config_data))
                ]
                body["topology"] = {"type": "custom", "couplings": edges}
            edge = next((item for item in edges if set(item["qubits"]) == pair), None)
            if edge is None:
                raise ValueError(f"Sensitivity parameter refers to unknown coupler {q0},{q1}")
            edge["properties"] = edge.get("properties") or {}
            record = edge["properties"]
        calibrations = record.setdefault("gate_calibrations", [])
        calibration = next((item for item in calibrations if item["gate"] == gate), None)
        if calibration is None:
            calibration = {"gate": gate}
            calibrations.append(calibration)
        calibration[field] = value
        calibration.setdefault("provenance_by_parameter", {})[field] = {
            "kind": "SYNTHETIC",
            "notes": "controlled sensitivity perturbation",
        }
        return

    raise ValueError(f"Unsupported sensitivity parameter syntax {parameter!r}")


def _get_sweep_value(config: ProcessorConfig, parameter: str) -> float:
    import re

    qubit_match = re.fullmatch(r"qubit\[(\d+)\]\.([a-z][a-z0-9_]*)", parameter)
    edge_match = re.fullmatch(r"coupler\[(\d+),(\d+)\]\.([a-z][a-z0-9_]*)", parameter)
    gate_match = re.fullmatch(
        r"(qubit\[(\d+)\]|coupler\[(\d+),(\d+)\])\.gate\[([A-Za-z]+)\]\."
        r"(error_probability|duration_s)",
        parameter,
    )
    if qubit_match:
        qubit_id, field = qubit_match.groups()
        if field not in {
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
        }:
            raise ValueError(f"Unsupported qubit sensitivity parameter {parameter!r}")
        item = next(
            (row for row in config.processor.qubit_properties if row.qubit == int(qubit_id)), None
        )
        if item is None or not hasattr(item, field):
            raise ValueError(f"Unsupported sensitivity parameter {parameter!r}")
        value = getattr(item, field)
        if value is None:
            raise ValueError(f"Sensitivity baseline {parameter!r} is unknown")
        return float(value)
    if edge_match:
        q0, q1, field = edge_match.groups()
        if field not in {"gate_error", "duration_s"}:
            raise ValueError(f"Unsupported coupler sensitivity parameter {parameter!r}")
        edge = next(
            (row for row in resolve_topology(config) if set(row.qubits) == {int(q0), int(q1)}), None
        )
        if edge is None or edge.properties is None or not hasattr(edge.properties, field):
            raise ValueError(f"Sensitivity baseline {parameter!r} is unknown")
        value = getattr(edge.properties, field)
        if value is None:
            raise ValueError(f"Sensitivity baseline {parameter!r} is unknown")
        return float(value)
    if gate_match:
        entity, qubit_id, q0, q1, gate, field = gate_match.groups()
        if entity.startswith("qubit["):
            record = next(
                (row for row in config.processor.qubit_properties if row.qubit == int(qubit_id)),
                None,
            )
            calibration = record.calibration_for(gate) if record else None
            generic = (
                record.error_for(gate)
                if field == "error_probability" and record
                else (record.duration_for(gate) if record else None)
            )
        else:
            edge = next(
                (row for row in resolve_topology(config) if set(row.qubits) == {int(q0), int(q1)}),
                None,
            )
            calibration = (
                edge.properties.calibration_for(gate) if edge and edge.properties else None
            )
            generic = (
                edge.properties.error_for(gate)
                if field == "error_probability" and edge and edge.properties
                else (edge.properties.duration_for(gate) if edge and edge.properties else None)
            )
        value = getattr(calibration, field, None) if calibration else generic
        if value is None:
            raise ValueError(f"Sensitivity baseline {parameter!r} is unknown")
        return float(value)
    raise ValueError(f"Unsupported sensitivity parameter syntax {parameter!r}")


def _sensitivity_metrics(candidate: Dict[str, Any]) -> Dict[str, float | None]:
    ideal = candidate["ideal_measured_probabilities"]
    noisy = candidate["noisy_output_probabilities"]
    total_variation = None
    if noisy is not None:
        total_variation = 0.5 * sum(
            abs(float(ideal.get(key, 0.0)) - float(noisy.get(key, 0.0)))
            for key in set(ideal) | set(noisy)
        )
    density = candidate["noisy_density_summary"]
    return {
        "total_variation_from_ideal": total_variation,
        "ideal_state_fidelity": (
            float(density["ideal_state_fidelity"]) if density is not None else None
        ),
        "makespan_s": float(candidate["makespan_s"]),
        "union_bound_gate_error_budget": candidate["union_bound_gate_error_budget"],
    }


def analyze_processor_sensitivity(
    circuit: CircuitSpec,
    processor: ProcessorConfig,
    sweeps: Dict[str, Sequence[float]],
    *,
    output_path: str | pathlib.Path,
    shots: int = 4096,
    seed: int = 42,
    max_cases: int = 100,
) -> Dict[str, Any]:
    """Run explicit one-parameter-at-a-time device sweeps through real simulation."""
    if not sweeps:
        raise ValueError("At least one parameter sweep is required")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Sensitivity analysis requires an integer seed for reproducibility")
    if not 1 <= len(sweeps) <= 16:
        raise ValueError("Sensitivity analysis supports 1 to 16 parameters per report")
    if isinstance(max_cases, bool) or not 1 <= max_cases <= 100:
        raise ValueError("max_cases must be between 1 and 100")
    cases = 0
    for parameter, values in sweeps.items():
        if not isinstance(parameter, str) or not parameter:
            raise ValueError("Sensitivity parameter names must be non-empty strings")
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError(f"Sensitivity values for {parameter!r} must be a numeric sequence")
        if len(values) == 0:
            raise ValueError(f"Sensitivity sweep {parameter!r} has no values")
        cases += len(values)
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise ValueError(f"Sensitivity values for {parameter!r} must be finite numbers")
    if cases < 1 or cases > max_cases:
        raise ValueError(f"Sensitivity sweep contains {cases} cases; limit is {max_cases}")

    prepared: list[tuple[str, float, list[tuple[float, ProcessorConfig]]]] = []
    for parameter, values in sweeps.items():
        baseline_value = _get_sweep_value(processor, parameter)
        variants: list[tuple[float, ProcessorConfig]] = []
        for value in values:
            config_data = processor.model_dump(mode="python")
            _set_sweep_value(config_data, parameter, float(value))
            variants.append((float(value), ProcessorConfig.model_validate(config_data)))
        prepared.append((parameter, baseline_value, variants))

    baseline = _candidate_report(circuit, processor, shots=shots, seed=seed)
    baseline_metrics = _sensitivity_metrics(baseline)
    rows: list[Dict[str, Any]] = []
    for parameter, baseline_value, variants in prepared:
        parameter_rows: list[Dict[str, Any]] = []
        for value, variant in variants:
            candidate = _candidate_report(circuit, variant, shots=shots, seed=seed)
            metrics = _sensitivity_metrics(candidate)
            deltas = {
                key: (
                    cast(float, metrics[key]) - cast(float, baseline_metrics[key])
                    if metrics[key] is not None and baseline_metrics[key] is not None
                    else None
                )
                for key in metrics
            }
            parameter_rows.append(
                {
                    "value": float(value),
                    "metrics": metrics,
                    "delta_from_baseline": deltas,
                    "probability_standard_errors": candidate["noisy_probability_standard_errors"],
                }
            )
        finite_impacts = [
            abs(cast(float, row["delta_from_baseline"][metric]))
            for row in parameter_rows
            for metric in ("total_variation_from_ideal", "ideal_state_fidelity")
            if row["delta_from_baseline"][metric] is not None
        ]
        rows.append(
            {
                "parameter": parameter,
                "baseline_value": baseline_value,
                "cases": parameter_rows,
                "max_absolute_observed_output_impact": max(finite_impacts, default=None),
                "impact_metric": "maximum absolute change in TV distance or ideal-state fidelity",
            }
        )
    rows.sort(
        key=lambda row: (
            row["max_absolute_observed_output_impact"] is not None,
            row["max_absolute_observed_output_impact"] or 0.0,
        ),
        reverse=True,
    )
    destination = pathlib.Path(output_path).expanduser().resolve()
    report_data = {
        "schema_version": 1,
        "report_type": "processor_sensitivity_analysis",
        "simulation_methodology": (
            "one-at-a-time explicit parameter sweeps; each case recompiles and simulates "
            "the workload"
        ),
        "shots": shots,
        "seed": seed,
        "processor": processor.name,
        "processor_config_hash": processor.hash(),
        "workload": {"name": circuit.name, "n_qubits": circuit.n_qubits},
        "baseline_metrics": baseline_metrics,
        "baseline_probability_standard_errors": baseline["noisy_probability_standard_errors"],
        "parameters_ranked_by_observed_impact": rows,
        "interpretation": (
            "Observed impacts apply only to the supplied parameter values and workload; "
            "ranking is descriptive and not a causal or statistical confidence claim."
        ),
        "artifact_path": str(destination),
    }
    report = SensitivityReport.model_validate(report_data).model_dump(mode="json")
    atomic_write_json(destination, report)
    return report


__all__ = ["assess_processor_design", "compare_processor_designs", "analyze_processor_sensitivity"]
