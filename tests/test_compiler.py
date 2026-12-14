import pytest

from qplastic.processor import ProcessorConfig
from qplastic.processor.compiler import compile_and_schedule, verify_compilation_equivalence
from qplastic.quantum.circuits import build_circuit


def test_routes_nonlocal_gate_and_schedules_with_declared_durations() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "line3",
                "model_type": "constrained_logical",
                "qubits": 3,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 10e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    }
                    for q in range(3)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [q, q + 1],
                            "directed": False,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 100e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                        for q in range(2)
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx", "swap"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    logical = build_circuit([("H", (0,), ()), ("CNOT", (0, 2), ())], 3)
    result = compile_and_schedule(logical, cfg, n_qubits=3)
    assert result.swap_count == 1
    assert [op.name for op in result.operations] == ["H", "SWAP", "CNOT"]
    assert result.logical_to_physical == (1, 0, 2)
    assert result.makespan_s == 210e-9
    assert all(item.end_s > item.start_s for item in result.schedule)
    assert verify_compilation_equivalence(logical, result, n_qubits=3)


def test_directed_swap_links_are_traversable_but_cnot_direction_is_preserved() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "directed-line",
                "model_type": "constrained_logical",
                "qubits": 3,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 10e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    }
                    for q in range(3)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [q, q + 1],
                            "directed": True,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 100e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                        for q in range(2)
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx", "swap"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    logical = build_circuit([("CNOT", (0, 2), ())], 3)
    compiled = compile_and_schedule(logical, cfg, n_qubits=3)
    assert compiled.swap_count == 1
    assert verify_compilation_equivalence(logical, compiled, n_qubits=3)

    reverse = build_circuit([("CNOT", (2, 0), ())], 3)
    with pytest.raises(ValueError, match="supported CNOT edge"):
        compile_and_schedule(reverse, cfg, n_qubits=3)
