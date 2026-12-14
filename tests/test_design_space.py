import json

import pytest
from pydantic import ValidationError

from qplastic.processor import (
    ProcessorConfig,
    analyze_processor_sensitivity,
    assess_processor_design,
    compare_processor_designs,
)
from qplastic.processor.design_space import ComparisonReport
from qplastic.quantum.circuit_io import CircuitSpec


def _processor(name: str, pairs: list[tuple[int, int]]) -> ProcessorConfig:
    return ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": name,
                "model_type": "constrained_logical",
                "qubits": 3,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 10e-9,
                        "single_qubit_error": 0.001,
                        "provenance": {"kind": "SYNTHETIC"},
                    }
                    for q in range(3)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": list(pair),
                            "directed": False,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 100e-9,
                                "gate_error": 0.02,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                        for pair in pairs
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx", "swap"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )


def test_design_comparison_reports_tradeoffs_and_exports(tmp_path) -> None:
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "remote-cnot",
            "n_qubits": 3,
            "operations": [{"gate": "h", "targets": [0]}, {"gate": "cx", "targets": [0, 2]}],
        }
    )
    line = _processor("line", [(0, 1), (1, 2)])
    mesh = _processor("mesh", [(0, 1), (1, 2), (0, 2)])
    path = tmp_path / "comparison.json"
    report = compare_processor_designs(circuit, [line, mesh], output_path=path, shots=512, seed=21)
    rows = {row["processor"]: row for row in report["candidates"]}
    assert rows["line"]["swap_count"] == 1
    assert rows["mesh"]["swap_count"] == 0
    assert rows["line"]["makespan_s"] > rows["mesh"]["makespan_s"]
    assert rows["line"]["ideal_output_probabilities"] == rows["mesh"]["ideal_output_probabilities"]
    assert rows["line"]["unknown_gate_error_terms"] == 0
    assert rows["line"]["device_noise"]["effective_noise_applied"] is True
    assert sum(rows["line"]["noisy_counts"].values()) == 512
    assert sum(rows["mesh"]["noisy_counts"].values()) == 512
    assert rows["line"]["noisy_output_probabilities"] != rows["mesh"]["noisy_output_probabilities"]
    assert rows["line"]["noisy_density_summary"]["trace"] == pytest.approx(1.0)
    assert report["shots"] == 512
    assert report["seed"] == 21
    assert ComparisonReport.model_validate(report).report_type == "processor_design_comparison"
    assert (
        json.loads(path.read_text(encoding="utf-8"))["report_type"] == "processor_design_comparison"
    )


def test_comparison_report_schema_rejects_unknown_or_missing_fields() -> None:
    with pytest.raises(ValidationError):
        ComparisonReport.model_validate(
            {
                "report_type": "processor_design_comparison",
                "shots": 1,
                "candidates": [],
            }
        )


def test_design_comparison_remaps_selected_measurements_to_logical_order(tmp_path) -> None:
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "selected-measurement-order",
            "n_qubits": 3,
            "operations": [
                {"gate": "h", "targets": [0]},
                {"gate": "cx", "targets": [0, 2]},
            ],
            "measurements": [2, 0],
        }
    )
    candidates = [
        _processor("line", [(0, 1), (1, 2)]),
        _processor("mesh", [(0, 1), (1, 2), (0, 2)]),
    ]
    report = compare_processor_designs(
        circuit, candidates, output_path=tmp_path / "selected.json", shots=256, seed=8
    )
    for row in report["candidates"]:
        assert row["measurements_logical"] == [2, 0]
        assert row["ideal_measured_probabilities"] == pytest.approx(
            {"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5}
        )
        assert sum(row["noisy_counts"].values()) == 256
        assert set(row["noisy_counts"]).issubset({"00", "01", "10", "11"})


def test_design_report_uses_operation_specific_error_probability(tmp_path) -> None:
    data = _processor("per-gate", [(0, 1), (1, 2)]).model_dump(mode="python")
    data["processor"]["qubit_properties"][0]["gate_calibrations"] = [
        {
            "gate": "h",
            "error_probability": 0.004,
            "provenance": {"kind": "SYNTHETIC"},
        }
    ]
    data["processor"]["topology"]["couplings"][1]["properties"]["gate_calibrations"] = [
        {
            "gate": "cx",
            "error_probability": 0.07,
            "provenance": {"kind": "SYNTHETIC"},
        }
    ]
    processor = ProcessorConfig.model_validate(data)
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "per-gate-budget",
            "n_qubits": 3,
            "operations": [{"gate": "h", "targets": [0]}, {"gate": "cx", "targets": [0, 2]}],
        }
    )
    report = compare_processor_designs(
        circuit,
        [processor, _processor("mesh", [(0, 1), (1, 2), (0, 2)])],
        output_path=tmp_path / "per-gate.json",
        shots=32,
        seed=2,
    )
    row = next(item for item in report["candidates"] if item["processor"] == "per-gate")
    assert row["union_bound_gate_error_budget"] == pytest.approx(0.004 + 0.02 + 0.07)


def test_sensitivity_analysis_recompiles_and_simulates_explicit_sweeps(tmp_path) -> None:
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "sensitivity-x",
            "n_qubits": 3,
            "operations": [
                {"gate": "H", "targets": [0]},
                {"gate": "CNOT", "targets": [0, 1]},
            ],
        }
    )
    config = _processor("sensitivity", [(0, 1), (1, 2)])
    output = tmp_path / "sensitivity.json"
    report = analyze_processor_sensitivity(
        circuit,
        config,
        {"coupler[0,1].gate_error": [0.001, 0.04]},
        output_path=output,
        shots=512,
        seed=29,
    )
    assert report["report_type"] == "processor_sensitivity_analysis"
    parameter = report["parameters_ranked_by_observed_impact"][0]
    assert parameter["baseline_value"] == pytest.approx(0.02)
    assert [row["value"] for row in parameter["cases"]] == [0.001, 0.04]
    assert parameter["cases"][0]["delta_from_baseline"]["total_variation_from_ideal"] is not None
    assert output.is_file()


def test_sensitivity_analysis_rejects_unknown_and_oversized_sweeps(tmp_path) -> None:
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "sensitivity-x",
            "n_qubits": 3,
            "operations": [{"gate": "H", "targets": [0]}],
        }
    )
    config = _processor("sensitivity", [(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="baseline"):
        analyze_processor_sensitivity(
            circuit,
            config,
            {"coupler[0,2].gate_error": [0.01]},
            output_path=tmp_path / "unknown.json",
            shots=128,
        )
    with pytest.raises(ValueError, match="limit"):
        analyze_processor_sensitivity(
            circuit,
            config,
            {"qubit[0].t1_s": list(range(101))},
            output_path=tmp_path / "large.json",
            shots=128,
        )


def test_assessment_propagates_absolute_gate_error_bounds(tmp_path) -> None:
    data = _processor("bounded-errors", [(0, 1), (1, 2)]).model_dump(mode="python")
    qubit = data["processor"]["qubit_properties"][0]
    qubit["provenance_by_parameter"]["single_qubit_error"] = {
        "kind": "SYNTHETIC",
        "uncertainty": 0.0002,
    }
    edge_properties = data["processor"]["topology"]["couplings"][0]["properties"]
    edge_properties["provenance_by_parameter"]["gate_error"] = {
        "kind": "SYNTHETIC",
        "uncertainty": 0.005,
    }
    processor = ProcessorConfig.model_validate(data)
    circuit = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "bounded-error-circuit",
            "n_qubits": 3,
            "operations": [
                {"gate": "H", "targets": [0]},
                {"gate": "CNOT", "targets": [0, 1]},
            ],
        }
    )
    report = assess_processor_design(
        circuit, processor, output_path=tmp_path / "bounded.json", shots=256, seed=11
    )
    candidate = report["candidate"]
    interval = candidate["union_bound_gate_error_budget_interval"]
    assert interval["uncertainty_terms_complete"] is True
    assert interval["nominal"] == pytest.approx(0.021)
    assert interval["lower_bound"] == pytest.approx(0.0158)
    assert interval["upper_bound"] == pytest.approx(0.0262)
    error_bounds = candidate["parameter_uncertainty_bounds"]["qubit[0].single_qubit_error"]
    assert error_bounds["nominal"] == pytest.approx(0.001)
    assert error_bounds["absolute_bound"] == pytest.approx(0.0002)
    assert error_bounds["lower_bound"] == pytest.approx(0.0008)
    assert error_bounds["upper_bound"] == pytest.approx(0.0012)
