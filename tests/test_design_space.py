import json

from qplastic.processor import ProcessorConfig, compare_processor_designs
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
    report = compare_processor_designs(circuit, [line, mesh], output_path=path)
    rows = {row["processor"]: row for row in report["candidates"]}
    assert rows["line"]["swap_count"] == 1
    assert rows["mesh"]["swap_count"] == 0
    assert rows["line"]["makespan_s"] > rows["mesh"]["makespan_s"]
    assert rows["line"]["ideal_output_probabilities"] == rows["mesh"]["ideal_output_probabilities"]
    assert rows["line"]["unknown_gate_error_terms"] == 0
    assert (
        json.loads(path.read_text(encoding="utf-8"))["report_type"] == "processor_design_comparison"
    )
