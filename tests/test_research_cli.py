import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qplastic.cli.app import app
from qplastic.processor import ProcessorConfig

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_processor_inspect_and_circuit_compile_export(tmp_path) -> None:
    processor = ROOT / "configs/processors/research-line-3q.yaml"
    circuit = ROOT / "examples/circuits/remote-cnot.json"
    inspected = runner.invoke(app, ["processor", "inspect", str(processor)])
    assert inspected.exit_code == 0, inspected.output
    inspection = json.loads(inspected.stdout)
    assert inspection["processor"] == "research-line-3q"
    assert inspection["unknown_parameters"]

    output = tmp_path / "compiled.json"
    result = runner.invoke(
        app,
        [
            "circuit",
            "compile",
            str(circuit),
            "--processor",
            str(processor),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["equivalence_verified"] is True
    assert artifact["swap_count"] == 1
    assert artifact["added_gate_overhead"] == 1
    assert artifact["original_gate_count"] == 2
    assert artifact["compiled_gate_count"] == 3
    assert artifact["original_depth"] == 2
    assert artifact["compiled_depth"] == 3
    assert artifact["makespan_s"] == pytest.approx(208e-9)
    assert all("control_group" in item for item in artifact["schedule"])


def test_research_processor_examples_are_heterogeneous_synthetic_devices() -> None:
    line = ProcessorConfig.load(ROOT / "configs/processors/research-line-3q.yaml")
    mesh = ProcessorConfig.load(ROOT / "configs/processors/research-mesh-3q.yaml")
    line_qubits = line.processor.qubit_properties
    assert len({item.t1_s for item in line_qubits}) > 1
    line_edges = line.topology.couplings
    mesh_edges = mesh.topology.couplings
    assert line_edges is not None and mesh_edges is not None
    line_errors = {edge.properties.gate_error for edge in line_edges if edge.properties}
    mesh_errors = {edge.properties.gate_error for edge in mesh_edges if edge.properties}
    assert len(line_errors) > 1
    assert len(mesh_errors) > 1
    assert all(item.provenance and item.provenance.kind == "SYNTHETIC" for item in line_qubits)
    assert line_qubits[0].error_for("h") == 0.0007
    assert line_qubits[0].duration_for("h") == 8e-9


def test_circuit_assess_runs_single_processor_vertical_workflow(tmp_path) -> None:
    output = tmp_path / "assessment.json"
    result = runner.invoke(
        app,
        [
            "circuit",
            "assess",
            str(ROOT / "examples/circuits/remote-cnot.json"),
            "--processor",
            str(ROOT / "configs/processors/research-line-3q.yaml"),
            "--shots",
            "256",
            "--seed",
            "42",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    candidate = report["candidate"]
    assert report["report_type"] == "processor_design_assessment"
    assert candidate["equivalence_verified"] is True
    assert candidate["swap_count"] == 1
    assert candidate["makespan_s"] == pytest.approx(208e-9)
    assert candidate["union_bound_gate_error_budget"] == pytest.approx(0.0387)
    assert candidate["compiled_operations"][0]["gate"] == "H"
    assert [item["gate"] for item in candidate["schedule"]] == ["H", "SWAP", "CNOT"]
    assert all("control_group" in item for item in candidate["schedule"])
    assert sum(candidate["noisy_counts"].values()) == 256
    budget_interval = candidate["union_bound_gate_error_budget_interval"]
    assert budget_interval["uncertainty_terms_complete"] is False
    assert budget_interval["lower_bound"] is None
    assert budget_interval["unavailable_uncertainty_parameters"]


def test_workload_sensitivity_cli_exports_reproducible_sweep(tmp_path) -> None:
    sweeps = tmp_path / "sweeps.json"
    sweeps.write_text(
        json.dumps({"qubit[0].single_qubit_error": [0.0001, 0.002]}), encoding="utf-8"
    )
    output = tmp_path / "sensitivity.json"
    result = runner.invoke(
        app,
        [
            "workload",
            "sensitivity",
            str(ROOT / "examples/circuits/remote-cnot.json"),
            "--processor",
            str(ROOT / "configs/processors/research-line-3q.yaml"),
            "--sweeps",
            str(sweeps),
            "--shots",
            "128",
            "--seed",
            "5",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["report_type"] == "processor_sensitivity_analysis"
    assert report["seed"] == 5
    assert len(report["parameters_ranked_by_observed_impact"][0]["cases"]) == 2


def test_processor_compare_calibration_cli_exports_snapshot_differences(tmp_path) -> None:
    source = ProcessorConfig.load(ROOT / "configs/processors/research-line-3q.yaml")
    older_data = source.model_dump(mode="python")
    newer_data = source.model_dump(mode="python")
    older_data["processor"]["name"] = "snapshot-device"
    newer_data["processor"]["name"] = "snapshot-device"
    older_data["processor"]["qubit_properties"][0]["single_qubit_error"] = 0.001
    newer_data["processor"]["qubit_properties"][0]["single_qubit_error"] = 0.003
    older = tmp_path / "older.yaml"
    newer = tmp_path / "newer.yaml"
    older.write_text(yaml.safe_dump(older_data), encoding="utf-8")
    newer.write_text(yaml.safe_dump(newer_data), encoding="utf-8")
    output = tmp_path / "comparison.json"
    result = runner.invoke(
        app,
        [
            "processor",
            "compare-calibration",
            str(older),
            str(newer),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["report_type"] == "calibration_snapshot_comparison"
    assert report["comparability"] == "parameter_comparable_chronology_unknown"
    changed = next(
        item
        for item in report["parameter_changes"]
        if item["parameter"] == "qubit[0].single_qubit_error"
    )
    assert changed["absolute_difference"] == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("command", "expected_workload", "arguments"),
    [
        (
            "qaoa-maxcut",
            "qaoa_maxcut",
            ["--qubits", "2", "--edge", "0,1", "--maxiter", "4"],
        ),
        (
            "vqe-ising",
            "vqe_transverse_field_ising",
            ["--qubits", "2", "--edge", "0,1", "--layers", "1", "--maxiter", "6"],
        ),
    ],
)
def test_research_workload_cli_exports_seeded_json(
    tmp_path, command: str, expected_workload: str, arguments: list[str]
) -> None:
    output_dir = tmp_path / command
    result = runner.invoke(
        app,
        ["workload", command, *arguments, "--seed", "17", "--output-dir", str(output_dir)],
    )
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["workload"] == expected_workload
    assert record["seed"] == 17
    artifact = Path(record["artifact_path"])
    assert artifact.is_file()
    assert json.loads(artifact.read_text(encoding="utf-8"))["workload"] == expected_workload
