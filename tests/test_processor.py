"""Category A: Processor configuration, topology, validation, and service tests."""

import hashlib
import pathlib
from typing import Any, cast

import pytest
import yaml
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


def test_empty_gate_calibration_defaults_preserve_legacy_hash_serialization() -> None:
    config = ProcessorConfig.load(REPO_ROOT / "configs/processors/custom-processor.yaml")
    payload = config.model_dump(mode="json")
    processor = payload["processor"]
    for qubit in processor["qubit_properties"]:
        qubit.pop("gate_calibrations")
    for coupling in processor["topology"].get("couplings") or ():
        if coupling["properties"] is not None:
            coupling["properties"].pop("gate_calibrations")
    legacy_hash = hashlib.sha256(yaml.safe_dump(payload, sort_keys=True).encode()).hexdigest()
    assert config.hash() == legacy_hash
    exported = cast(Any, config.to_dict())
    assert all(
        "gate_calibrations" not in item for item in exported["processor"]["qubit_properties"]
    )


def test_heterogeneous_device_parameters_are_optional_and_validated() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "heterogeneous",
                "model_type": "noisy_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": 0,
                        "t1_s": 30e-6,
                        "t2_s": 20e-6,
                        "readout_p01": 0.02,
                        "single_qubit_duration_s": 25e-9,
                        "available_gates": ["h", "x"],
                        "provenance": {"kind": "ASSUMED", "notes": "example only"},
                    },
                    {
                        "qubit": 1,
                        "frequency_hz": 5.1e9,
                        "provenance": {"kind": "ASSUMED"},
                    },
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "directed": False,
                            "gates": ["cx"],
                            "properties": {
                                "gate_error": 0.012,
                                "duration_s": 220e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                    ],
                },
                "gate_set": {"single_qubit": ["h", "x"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    assert cfg.processor.qubit_properties[0].t1_s == 30e-6
    assert cfg.processor.qubit_properties[1].t1_s is None
    coupling = cfg.topology.couplings
    assert coupling is not None and coupling[0].properties is not None
    assert coupling[0].properties.gate_error == 0.012

    invalid = cast(Any, cfg.to_dict())
    invalid["processor"]["qubit_properties"][0]["t2_s"] = 61e-6
    with pytest.raises(ValidationError, match="T2 must satisfy"):
        ProcessorConfig.model_validate(invalid)

    invalid = cast(Any, cfg.to_dict())
    invalid["processor"]["qubit_properties"][0]["provenance"] = {"kind": "MEASURED"}
    with pytest.raises(ValidationError, match="MEASURED provenance"):
        ProcessorConfig.model_validate(invalid)

    invalid = cast(Any, cfg.to_dict())
    invalid["processor"]["qubit_properties"][0]["provenance"] = None
    with pytest.raises(ValidationError, match="require provenance"):
        ProcessorConfig.model_validate(invalid)

    invalid["processor"]["qubit_properties"][0]["provenance"] = {
        "kind": "MEASURED",
        "source": "dataset",
        "acquired_at": "not-a-timestamp",
    }
    with pytest.raises(ValidationError, match="ISO-8601"):
        ProcessorConfig.model_validate(invalid)

    invalid = cast(Any, cfg.to_dict())
    invalid["processor"]["qubit_properties"][0]["gate_calibrations"] = [
        {
            "gate": "rx",
            "duration_s": 10e-9,
            "provenance": {"kind": "ASSUMED"},
        }
    ]
    with pytest.raises(ValidationError, match="calibrates unsupported gates"):
        ProcessorConfig.model_validate(invalid)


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


def test_per_qubit_available_gate_allowlist_uses_physical_layout() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "per-qubit-gates",
                "model_type": "ideal_logical",
                "qubits": 2,
                "qubit_properties": [
                    {"qubit": 0, "available_gates": ["x"]},
                    {"qubit": 1, "available_gates": ["h"]},
                ],
                "topology": {"type": "fully_connected"},
                "gate_set": {"single_qubit": ["h", "x"], "two_qubit": []},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    with pytest.raises(ValueError, match="not available on physical qubit 0"):
        validate_circuit(build_circuit([("H", (0,), ())], 1), cfg)
    assert validate_circuit(build_circuit([("H", (0,), ())], 1), cfg, physical_layout=(1,)) == 1


def test_connectivity_validation_uses_physical_layout() -> None:
    cfg = ProcessorConfig.load("configs/processors/research-line-3q.yaml")
    with pytest.raises(ValueError, match=r"physical qubits \(0, 2\)"):
        validate_circuit(
            build_circuit([("CNOT", (0, 1), ())], 3),
            cfg,
            n_qubits=3,
            physical_layout=(0, 2, 1),
        )
    assert (
        validate_circuit(
            build_circuit([("CNOT", (0, 2), ())], 3),
            cfg,
            n_qubits=3,
            physical_layout=(0, 2, 1),
        )
        == 3
    )


def test_mapped_connectivity_preserves_directed_and_undirected_orientation() -> None:
    base = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "orientation",
                "model_type": "constrained_logical",
                "qubits": 2,
                "topology": {
                    "type": "custom",
                    "couplings": [{"qubits": [0, 1], "directed": True, "gates": ["cx"]}],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    layout = (1, 0)
    assert (
        validate_circuit(build_circuit([("CNOT", (1, 0), ())], 2), base, physical_layout=layout)
        == 2
    )
    with pytest.raises(ValueError, match=r"physical qubits \(1, 0\)"):
        validate_circuit(build_circuit([("CNOT", (0, 1), ())], 2), base, physical_layout=layout)
    undirected_data = base.model_dump(mode="python")
    undirected_data["processor"]["topology"]["couplings"][0]["directed"] = False
    undirected = ProcessorConfig.model_validate(undirected_data)
    assert (
        validate_circuit(
            build_circuit([("CNOT", (0, 1), ())], 2), undirected, physical_layout=layout
        )
        == 2
    )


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
