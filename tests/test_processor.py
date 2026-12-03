"""Category A: Processor configuration, topology, validation, and service tests."""

import pathlib

import pytest
from pydantic import ValidationError

from qplastic.processor import (
    ProcessorConfig,
    ProcessorService,
    apply_topology,
    validate_circuit,
)
from qplastic.quantum.circuits import build_circuit

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_load_example_processor_configs() -> None:
    for fname, expected_q, expected_edges in [
        ("ideal-2q.yaml", 2, 1),
        ("linear-3q.yaml", 3, 2),
        ("ring-4q.yaml", 4, 4),
    ]:
        cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / fname)
        apply_topology(cfg)
        assert cfg.qubits == expected_q
        assert cfg.topology.couplings is not None
        assert len(cfg.topology.couplings) == expected_edges
        assert len(cfg.hash()) == 64


def test_processor_schema_validation_rejects_invalid_configs(tmp_path: pathlib.Path) -> None:
    def _write_and_load(content: str) -> ProcessorConfig:
        p = tmp_path / "bad.yaml"
        p.write_text(content, encoding="utf-8")
        return ProcessorConfig.load(p)

    # Unsupported schema version
    with pytest.raises(ValidationError, match="schema_version"):
        _write_and_load(
            """
schema_version: 2
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  topology: {type: line}
  gate_set: {single_qubit: [x], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )

    # Unknown field (extra="forbid")
    with pytest.raises(ValidationError, match="unknown_typo_field"):
        _write_and_load(
            """
schema_version: 1
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  unknown_typo_field: 123
  topology: {type: line}
  gate_set: {single_qubit: [x], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )

    # Self-connection
    with pytest.raises(ValidationError, match="itself"):
        _write_and_load(
            """
schema_version: 1
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  topology:
    type: custom
    couplings:
      - qubits: [0, 0]
        directed: false
        gates: [cx]
  gate_set: {single_qubit: [x], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )

    # Duplicate connection
    with pytest.raises(ValidationError, match="Duplicate coupling"):
        _write_and_load(
            """
schema_version: 1
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  topology:
    type: custom
    couplings:
      - qubits: [0, 1]
        directed: false
        gates: [cx]
      - qubits: [1, 0]
        directed: false
        gates: [cx]
  gate_set: {single_qubit: [x], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )

    # Out-of-range qubit index
    with pytest.raises(ValidationError, match="out of range"):
        _write_and_load(
            """
schema_version: 1
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  topology:
    type: custom
    couplings:
      - qubits: [0, 2]
        directed: false
        gates: [cx]
  gate_set: {single_qubit: [x], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )

    # Unsupported gate name
    with pytest.raises(ValidationError, match="Unsupported single-qubit gate"):
        _write_and_load(
            """
schema_version: 1
processor:
  name: bad
  model_type: ideal_logical
  qubits: 2
  topology: {type: line}
  gate_set: {single_qubit: [magic_gate], two_qubit: [cx]}
  simulation: {default_backend: aer}
"""
        )


def test_directed_vs_undirected_and_gate_restrictions(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "directed.yaml"
    p.write_text(
        """
schema_version: 1
processor:
  name: directed-2q
  model_type: ideal_logical
  qubits: 2
  topology:
    type: custom
    couplings:
      - qubits: [0, 1]
        directed: true
        gates: [cx]
  gate_set:
    single_qubit: [h, x]
    two_qubit: [cx, cz]
  simulation:
    default_backend: aer
    max_shots: 1000
""",
        encoding="utf-8",
    )
    cfg = ProcessorConfig.load(p)

    # CNOT(0, 1) allowed
    validate_circuit(build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2), cfg)

    # Reversed CNOT(1, 0) must be rejected on directed [0, 1]
    with pytest.raises(ValueError, match="topology"):
        validate_circuit(build_circuit([("CNOT", (1, 0), ())], 2), cfg)

    # CZ(0, 1) not listed in coupling.gates even though in two_qubit gate_set
    with pytest.raises(ValueError, match="topology"):
        validate_circuit(build_circuit([("CZ", (0, 1), ())], 2), cfg)

    # Single-qubit gate S not in gate_set.single_qubit
    with pytest.raises(ValueError, match="not allowed"):
        validate_circuit(build_circuit([("S", (0,), ())], 2), cfg)

    # Shot limit enforcement via ProcessorService
    svc = ProcessorService(cfg)
    with pytest.raises(ValueError, match="max_shots"):
        svc.execute(build_circuit([("H", (0,), ())], 2), shots=2000)


def test_fully_connected_and_linear_topology_enforcement() -> None:
    lin_cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "linear-3q.yaml")
    # CNOT(0, 2) violates linear-3q topology
    with pytest.raises(ValueError, match="topology"):
        validate_circuit(build_circuit([("CNOT", (0, 2), ())], 3), lin_cfg)

    # Fully connected 3q allows CNOT(0, 2)
    fc_cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "fc-3q",
                "model_type": "ideal_logical",
                "qubits": 3,
                "topology": {"type": "fully_connected"},
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "aer"},
            },
        }
    )
    validate_circuit(build_circuit([("CNOT", (0, 2), ())], 3), fc_cfg)
