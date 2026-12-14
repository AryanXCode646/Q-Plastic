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

    restricted_data = cfg.model_dump(mode="python")
    restricted_data["processor"]["gate_set"]["single_qubit"] = ["h", "x"]
    restricted_data["processor"]["qubit_properties"][0]["available_gates"] = ["h"]
    restricted_data["processor"]["qubit_properties"][1]["available_gates"] = ["x"]
    restricted_data["processor"]["qubit_properties"][2]["available_gates"] = ["h", "x"]
    restricted = ProcessorConfig.model_validate(restricted_data)
    remapped_single_gate = build_circuit(
        [("H", (0,), ()), ("CNOT", (0, 2), ()), ("H", (0,), ())], 3
    )
    with pytest.raises(ValueError, match="not available on physical qubit 1"):
        compile_and_schedule(remapped_single_gate, restricted, n_qubits=3)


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


def test_gate_specific_durations_override_legacy_generic_durations() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "per-gate-timing",
                "model_type": "constrained_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 10e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                        "gate_calibrations": [
                            {
                                "gate": "h",
                                "duration_s": 50e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            }
                        ]
                        if q == 0
                        else [],
                    }
                    for q in range(2)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "gates": ["cx"],
                            "properties": {
                                "duration_s": 100e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                                "gate_calibrations": [
                                    {
                                        "gate": "cx",
                                        "duration_s": 250e-9,
                                        "provenance": {"kind": "SYNTHETIC"},
                                    }
                                ],
                            },
                        }
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    compilation = compile_and_schedule(
        build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2), cfg, n_qubits=2
    )
    assert compilation.schedule[0].end_s == pytest.approx(50e-9)
    assert compilation.schedule[1].end_s == pytest.approx(300e-9)


def test_scheduler_serializes_operations_sharing_declared_control_group() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "shared-control",
                "model_type": "constrained_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 20e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                        "gate_calibrations": [{"gate": "h", "control_group": "drive-a"}],
                    }
                    for q in range(2)
                ],
                "topology": {"type": "line"},
                "gate_set": {"single_qubit": ["h"], "two_qubit": []},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    logical = build_circuit([("H", (0,), ()), ("H", (1,), ())], 2)
    compiled = compile_and_schedule(logical, cfg, n_qubits=2)
    assert [item.start_s for item in compiled.schedule] == pytest.approx([0.0, 20e-9])
    assert [item.control_group for item in compiled.schedule] == ["drive-a", "drive-a"]

    parallel_data = cfg.model_dump(mode="python")
    for qubit in parallel_data["processor"]["qubit_properties"]:
        qubit["gate_calibrations"] = []
    parallel_cfg = ProcessorConfig.model_validate(parallel_data)
    parallel = compile_and_schedule(logical, parallel_cfg, n_qubits=2)
    assert [item.start_s for item in parallel.schedule] == pytest.approx([0.0, 0.0])
    assert [item.control_group for item in parallel.schedule] == [None, None]


def test_equivalence_rejects_basis_dependent_phase() -> None:
    from qplastic.processor.compiler import CompilationResult

    kwargs = {
        "logical_to_physical": (0,),
        "initial_layout": (0,),
        "swap_count": 0,
        "schedule": (),
        "makespan_s": 0.0,
        "original_gate_count": 0,
        "compiled_gate_count": 0,
        "original_depth": 0,
        "compiled_depth": 0,
        "single_qubit_gate_count": 0,
        "two_qubit_gate_count": 0,
        "added_gate_overhead": 0,
        "routing_strategy": "test",
    }
    identity = CompilationResult(operations=(), **kwargs)  # type: ignore[arg-type]
    phase = CompilationResult(
        operations=tuple(build_circuit([("Z", (0,), ())], 1)),
        **kwargs,  # type: ignore[arg-type]
    )
    assert verify_compilation_equivalence([], identity, n_qubits=1)
    assert not verify_compilation_equivalence([], phase, n_qubits=1)


def test_equivalence_rejects_leakage_on_unused_physical_qubit() -> None:
    from qplastic.processor.compiler import CompilationResult

    result = CompilationResult(
        operations=tuple(build_circuit([("X", (1,), ())], 2)),
        logical_to_physical=(0,),
        initial_layout=(0,),
        swap_count=0,
        schedule=(),
        makespan_s=0.0,
        original_gate_count=0,
        compiled_gate_count=1,
        original_depth=0,
        compiled_depth=1,
        single_qubit_gate_count=1,
        two_qubit_gate_count=0,
        added_gate_overhead=1,
        routing_strategy="test",
    )
    assert not verify_compilation_equivalence([], result, n_qubits=1)


def test_compiler_handles_nonidentity_layout_and_deterministic_multi_swap_route() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "line4-routing",
                "model_type": "constrained_logical",
                "qubits": 4,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 1e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    }
                    for q in range(4)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [q, q + 1],
                            "directed": False,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 10e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                        for q in range(3)
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx", "swap"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    remote = build_circuit([("CNOT", (0, 3), ())], 4)
    compiled = compile_and_schedule(remote, cfg, n_qubits=4)
    repeated = compile_and_schedule(remote, cfg, n_qubits=4)
    assert compiled.swap_count == 2
    assert [(op.name, op.targets) for op in compiled.operations] == [
        (op.name, op.targets) for op in repeated.operations
    ]
    assert compiled.logical_to_physical == (2, 0, 1, 3)
    assert [op.targets for op in compiled.operations] == [(0, 1), (1, 2), (2, 3)]
    assert compiled.compiled_gate_count == 3
    assert compiled.makespan_s == pytest.approx(30e-9)
    assert verify_compilation_equivalence(remote, compiled, n_qubits=4)

    nonidentity = compile_and_schedule(
        build_circuit([("CNOT", (0, 1), ())], 4),
        cfg,
        n_qubits=4,
        initial_layout=(3, 2, 1, 0),
    )
    assert nonidentity.initial_layout == (3, 2, 1, 0)
    assert nonidentity.swap_count == 0
    assert verify_compilation_equivalence(
        build_circuit([("CNOT", (0, 1), ())], 4), nonidentity, n_qubits=4
    )


def test_compiler_rejects_disconnected_routing_topology() -> None:
    cfg = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "disconnected",
                "model_type": "constrained_logical",
                "qubits": 4,
                "qubit_properties": [
                    {
                        "qubit": q,
                        "single_qubit_duration_s": 1e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    }
                    for q in range(4)
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "directed": False,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 10e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        },
                        {
                            "qubits": [2, 3],
                            "directed": False,
                            "gates": ["cx", "swap"],
                            "properties": {
                                "duration_s": 10e-9,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        },
                    ],
                },
                "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx", "swap"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )
    with pytest.raises(ValueError, match="No undirected routing path"):
        compile_and_schedule(build_circuit([("CNOT", (0, 3), ())], 4), cfg, n_qubits=4)
