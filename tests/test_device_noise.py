import numpy as np
import pytest

from qplastic.experiments.runner import replay_experiment, run_circuit_spec
from qplastic.noise import build_device_noise_model
from qplastic.processor import ProcessorConfig, ProcessorService
from qplastic.quantum.circuit_io import CircuitSpec
from qplastic.quantum.circuits import build_circuit


def _heterogeneous_processor() -> ProcessorConfig:
    return ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "heterogeneous-noise",
                "model_type": "noisy_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": 0,
                        "t1_s": 1e-6,
                        "t2_s": 2e-6,
                        "single_qubit_duration_s": 1e-6,
                        "readout_p01": 0.0,
                        "readout_p10": 0.0,
                        "available_gates": ["x"],
                        "provenance": {"kind": "SYNTHETIC", "source": "test"},
                    },
                    {
                        "qubit": 1,
                        "t1_s": 10e-6,
                        "t2_s": 20e-6,
                        "single_qubit_duration_s": 1e-6,
                        "readout_p01": 0.0,
                        "readout_p10": 0.0,
                        "available_gates": ["x"],
                        "provenance": {"kind": "SYNTHETIC", "source": "test"},
                    },
                ],
                "topology": {"type": "line"},
                "gate_set": {"single_qubit": ["x"], "two_qubit": []},
                "simulation": {"default_backend": "aer"},
            },
        }
    )


def test_device_noise_preserves_heterogeneous_relaxation_and_provenance() -> None:
    config = _heterogeneous_processor()
    build = build_device_noise_model(config)
    assert build.effective
    assert build.metadata["processor_config_hash"] == config.hash()
    assert len(build.metadata["applied_channels"]) == 2
    ops = build_circuit([("X", (0,), ()), ("X", (1,), ())], 2)
    result = ProcessorService(config).execute(
        ops, n_qubits=2, backend="aer", shots=1000, seed=2, device_noise=True
    )
    assert result.noise_enabled
    assert result.device_noise_metadata is not None
    assert result.device_noise_metadata["source"] == "processor_device_model"
    rho = result.density_matrix
    assert rho is not None
    p_q0_one = float(rho[2, 2].real + rho[3, 3].real)
    p_q1_one = float(rho[1, 1].real + rho[3, 3].real)
    assert p_q0_one == pytest.approx(np.exp(-1), abs=2e-7)
    assert p_q1_one == pytest.approx(np.exp(-0.1), abs=2e-7)


def test_device_noise_experiment_record_replays(tmp_path) -> None:
    config = _heterogeneous_processor()
    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "device-x",
            "n_qubits": 2,
            "operations": [{"gate": "x", "targets": [0]}],
        }
    )
    record = run_circuit_spec(
        spec,
        processor=config,
        device_noise=True,
        seed=23,
        shots=300,
        results_dir=tmp_path,
    )
    assert record["metadata"]["noise_enabled"]
    assert record["metadata"]["device_noise_details"]["source"] == "processor_device_model"
    replay = replay_experiment(record["metadata"]["experiment_id"], results_dir=tmp_path)
    assert replay["density_match"]
    assert replay["counts_match"]


def test_undirected_edge_thermal_noise_tracks_reversed_qarg_order() -> None:
    config = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "asymmetric-relaxation",
                "model_type": "noisy_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": 0,
                        "t1_s": 1e-6,
                        "t2_s": 1e-6,
                        "single_qubit_duration_s": 1e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    },
                    {
                        "qubit": 1,
                        "t1_s": 10e-6,
                        "t2_s": 10e-6,
                        "single_qubit_duration_s": 1e-9,
                        "provenance": {"kind": "SYNTHETIC"},
                    },
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "directed": False,
                            "gates": ["cz"],
                            "properties": {
                                "duration_s": 1e-6,
                                "provenance": {"kind": "SYNTHETIC"},
                            },
                        }
                    ],
                },
                "gate_set": {"single_qubit": ["x"], "two_qubit": ["cz"]},
                "simulation": {"default_backend": "aer"},
            },
        }
    )
    service = ProcessorService(config)
    q0_excited = service.execute(
        build_circuit([("X", (0,), ()), ("CZ", (0, 1), ())], 2),
        backend="aer",
        device_noise=True,
    )
    q1_excited = service.execute(
        build_circuit([("X", (1,), ()), ("CZ", (1, 0), ())], 2),
        backend="aer",
        device_noise=True,
    )
    assert q0_excited.density_matrix is not None
    assert q1_excited.density_matrix is not None
    assert q0_excited.density_matrix[2, 2].real == pytest.approx(np.exp(-1.001), abs=2e-7)
    assert q1_excited.density_matrix[1, 1].real == pytest.approx(np.exp(-0.1001), abs=2e-7)


def test_gate_specific_noise_parameters_override_generic_values() -> None:
    data = _heterogeneous_processor().model_dump(mode="python")
    q0 = data["processor"]["qubit_properties"][0]
    q0["single_qubit_error"] = 0.01
    q0["gate_calibrations"] = [
        {
            "gate": "x",
            "error_probability": 0.04,
            "duration_s": 0.25e-6,
            "provenance": {"kind": "SYNTHETIC", "source": "per-gate-test"},
        }
    ]
    config = ProcessorConfig.model_validate(data)
    build = build_device_noise_model(config)
    x_channel = next(
        item
        for item in build.metadata["applied_channels"]
        if item["qubits"] == [0] and item["instruction"] == "x"
    )
    assert x_channel["error_probability"] == pytest.approx(0.04)
    assert x_channel["duration_s"] == pytest.approx(0.25e-6)
    assert build.metadata["provenance"]["qubit[0].X.error_probability"]["source"] == (
        "per-gate-test"
    )
