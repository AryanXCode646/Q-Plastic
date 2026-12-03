"""Comprehensive VQP 0.2.1 integrity regression and adversarial tests."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from qplastic.backends.aer_backend import execute_noisy_circuit
from qplastic.cli.app import app
from qplastic.core import resource_limits
from qplastic.experiments.runner import replay_experiment, run_circuit_spec
from qplastic.noise import (
    NoiseConfig,
    build_aer_noise_details,
)
from qplastic.processor import ProcessorConfig, ProcessorService
from qplastic.quantum.circuit_io import CircuitSpec
from qplastic.quantum.circuits import build_circuit

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Circuit-specific noise provenance (Section 4)
# ---------------------------------------------------------------------------


def test_noise_provenance_x_targeted_on_h_only_circuit(tmp_path: pathlib.Path) -> None:
    noise_cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
            },
        }
    )
    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "h-only",
            "n_qubits": 1,
            "operations": [{"gate": "H", "targets": [0], "params": []}],
        }
    )
    rec = run_circuit_spec(
        spec, backend="aer", shots=128, seed=7, results_dir=tmp_path, noise_profile=noise_cfg
    )
    meta = rec["metadata"]
    prov = meta["noise_provenance_details"]
    assert meta["noise_enabled"] is False
    assert prov["noise_requested"] is True
    assert prov["noise_profile_enabled"] is True
    assert prov["noise_configured_nonzero"] is True
    assert prov["noise_model_constructed"] is True
    assert prov["noise_applied_to_circuit"] is False
    assert prov["effective_channels"] == []
    assert prov["matched_target_instructions"] == {"depolarizing_1q": []}
    assert prov["unmatched_target_instructions"] == {"depolarizing_1q": ["x"]}
    assert prov["skipped_channels"]["depolarizing_1q"] == "no_matching_circuit_instructions"
    assert prov["noise_skipped_reason"] == "no_matching_circuit_instructions"
    assert prov["readout_noise_applied"] is False


def test_noise_provenance_x_targeted_on_x_circuit(tmp_path: pathlib.Path) -> None:
    noise_cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
            },
        }
    )
    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "x-only",
            "n_qubits": 1,
            "operations": [{"gate": "X", "targets": [0], "params": []}],
        }
    )
    rec = run_circuit_spec(
        spec, backend="aer", shots=128, seed=7, results_dir=tmp_path, noise_profile=noise_cfg
    )
    meta = rec["metadata"]
    prov = meta["noise_provenance_details"]
    assert meta["noise_enabled"] is True
    assert prov["noise_applied_to_circuit"] is True
    assert prov["effective_channels"] == ["depolarizing_1q"]
    assert prov["matched_target_instructions"] == {"depolarizing_1q": ["x"]}
    assert prov["unmatched_target_instructions"] == {"depolarizing_1q": []}
    assert prov["noise_skipped_reason"] is None


def test_noise_provenance_1q_and_2q_mismatch_and_composite(tmp_path: pathlib.Path) -> None:
    # H-targeted noise on X-only circuit: Aer transpiles X -> H-RZ-H, so 'h' actually executes!
    h_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.1, "target_gates": ["h"]},
            },
        }
    )
    x_spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "x-only",
            "n_qubits": 1,
            "operations": [{"gate": "X", "targets": [0], "params": []}],
        }
    )
    rec_hx = run_circuit_spec(x_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=h_noise)
    prov_hx = rec_hx["metadata"]["noise_provenance_details"]
    assert rec_hx["metadata"]["noise_enabled"] is True
    assert "h" in prov_hx["transpiled_instructions"]
    assert prov_hx["matched_target_instructions"] == {"depolarizing_1q": ["h"]}

    # 1Q noise on 2Q-only circuit
    cx_spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "cx-only",
            "n_qubits": 2,
            "operations": [{"gate": "CNOT", "targets": [0, 1], "params": []}],
        }
    )
    rec_1q_on_2q = run_circuit_spec(
        cx_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=h_noise
    )
    assert rec_1q_on_2q["metadata"]["noise_enabled"] is False

    # 2Q noise on 1Q-only circuit
    two_q_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "two_qubit": {"probability": 0.1, "target_gates": ["cx"]},
            },
        }
    )
    rec_2q_on_1q = run_circuit_spec(
        x_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=two_q_noise
    )
    assert rec_2q_on_1q["metadata"]["noise_enabled"] is False

    # Composite: 1Q on x + 2Q on cx, executed on x-only circuit -> only 1Q is effective
    comp_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "composite",
                "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
                "two_qubit": {"probability": 0.1, "target_gates": ["cx"]},
            },
        }
    )
    rec_comp = run_circuit_spec(
        x_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=comp_noise
    )
    prov_comp = rec_comp["metadata"]["noise_provenance_details"]
    assert rec_comp["metadata"]["noise_enabled"] is True
    assert prov_comp["effective_channels"] == ["depolarizing_1q"]
    assert prov_comp["skipped_channels"]["depolarizing_2q"] == "no_matching_circuit_instructions"


def test_noise_provenance_readout_and_disabled_and_zero_prob(tmp_path: pathlib.Path) -> None:
    ro_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "readout",
                "readout": {"p1_given_0": 0.05, "p0_given_1": 0.02},
            },
        }
    )
    spec_subset = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "ro-subset",
            "n_qubits": 2,
            "operations": [{"gate": "H", "targets": [0], "params": []}],
            "measurements": [1],
        }
    )
    rec_ro = run_circuit_spec(
        spec_subset, shots=128, seed=42, results_dir=tmp_path, noise_profile=ro_noise
    )
    prov_ro = rec_ro["metadata"]["noise_provenance_details"]
    assert rec_ro["metadata"]["noise_enabled"] is True
    assert prov_ro["readout_noise_applied"] is True
    assert prov_ro["readout_measured_qubits"] == [1]
    assert prov_ro["effective_channels"] == ["readout"]

    # Zero-probability vs disabled
    zero_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.0, "target_gates": ["x"]},
            },
        }
    )
    disabled_noise = NoiseConfig.model_validate(
        {"schema_version": 1, "noise": {"enabled": False, "model": "depolarizing"}}
    )
    x_spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "x",
            "n_qubits": 1,
            "operations": [{"gate": "X", "targets": [0], "params": []}],
        }
    )
    rec_zero = run_circuit_spec(
        x_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=zero_noise
    )
    rec_dis = run_circuit_spec(
        x_spec, shots=64, seed=1, results_dir=tmp_path, noise_profile=disabled_noise
    )
    assert rec_zero["metadata"]["noise_enabled"] is False
    assert (
        rec_zero["metadata"]["noise_provenance_details"]["noise_skipped_reason"]
        == "zero_parameter_only"
    )
    assert rec_dis["metadata"]["noise_enabled"] is False
    assert (
        rec_dis["metadata"]["noise_provenance_details"]["noise_skipped_reason"]
        == "noise_profile_disabled"
    )


def test_processor_service_noise_enabled_reflects_circuit_match() -> None:
    cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml")
    svc = ProcessorService(cfg)
    x_noise = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
            },
        }
    )
    nm = build_aer_noise_details(x_noise).noise_model
    ops_h = build_circuit([("H", (0,), ())], 2)
    res = svc.execute(ops_h, n_qubits=2, backend="aer", shots=64, seed=1, noise_model=nm)
    assert res.noise_enabled is False


# ---------------------------------------------------------------------------
# 2. Thermal relaxation semantics (Section 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dt1", "dt2", "expected_eff", "expected_skipped"),
    [
        (5.0, 10.0, ["thermal_relaxation_1q", "thermal_relaxation_2q"], {}),
        (
            0.0,
            10.0,
            ["thermal_relaxation_2q"],
            {"thermal_relaxation_1q": "zero_gate_time"},
        ),
        (
            5.0,
            0.0,
            ["thermal_relaxation_1q"],
            {"thermal_relaxation_2q": "zero_gate_time"},
        ),
        (
            0.0,
            0.0,
            [],
            {
                "thermal_relaxation_1q": "zero_gate_time",
                "thermal_relaxation_2q": "zero_gate_time",
            },
        ),
    ],
)
def test_thermal_relaxation_independent_1q_2q_durations(
    dt1: float,
    dt2: float,
    expected_eff: list[str],
    expected_skipped: dict[str, str],
) -> None:
    cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "thermal_relaxation",
                "thermal_relaxation": {
                    "t1": 50.0,
                    "t2": 70.0,
                    "single_qubit_gate_time": dt1,
                    "two_qubit_gate_time": dt2,
                    "time_unit": "us",
                    "excited_state_population": 0.0,
                    "single_qubit_gates": ["x"],
                    "two_qubit_gates": ["cx"],
                },
            },
        }
    )
    det = build_aer_noise_details(cfg)
    assert det.effective_channels == expected_eff
    assert det.skipped_channels == expected_skipped
    if not expected_eff:
        assert det.noise_model is None
        assert det.zero_parameter_only is True
    else:
        assert det.noise_model is not None
        insts = set(det.noise_model.noise_instructions)
        if "thermal_relaxation_1q" not in expected_eff:
            assert "x" not in insts
        if "thermal_relaxation_2q" not in expected_eff:
            assert "cx" not in insts


def test_thermal_relaxation_units_and_excited_population_analytical() -> None:
    # Analytical check: starting from |1> = X|0>, T1 decay with excited_state_population=pe
    # gives P(1) = (1 - exp(-dt/T1)) * pe + exp(-dt/T1) * 1.0
    t1_us = 50.0
    dt_us = 10.0
    pe = 0.2
    expected_p1 = (1.0 - math.exp(-dt_us / t1_us)) * pe + math.exp(-dt_us / t1_us)

    unit_scales = [("ns", 1e3), ("us", 1.0), ("ms", 1e-3), ("s", 1e-6)]
    ops_x = build_circuit([("X", (0,), ())], 1)
    for unit, factor in unit_scales:
        cfg = NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "thermal_relaxation",
                    "thermal_relaxation": {
                        "t1": t1_us * factor,
                        "t2": t1_us * factor,
                        "single_qubit_gate_time": dt_us * factor,
                        "two_qubit_gate_time": 0.0,
                        "time_unit": unit,
                        "excited_state_population": pe,
                        "single_qubit_gates": ["x"],
                    },
                },
            }
        )
        nm = build_aer_noise_details(cfg).noise_model
        assert nm is not None
        res = execute_noisy_circuit(ops_x, 1, noise_model=nm, shots=64, seed=1)
        assert np.isclose(np.real(res.density_matrix[1, 1]), expected_p1, atol=1e-9)

    with pytest.raises(ValidationError, match="T2"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "thermal_relaxation",
                    "thermal_relaxation": {
                        "t1": 10.0,
                        "t2": 25.0,
                        "single_qubit_gate_time": 1.0,
                        "two_qubit_gate_time": 0.0,
                    },
                },
            }
        )


# ---------------------------------------------------------------------------
# 3. Processor configuration immutability (Section 7)
# ---------------------------------------------------------------------------


def test_processor_config_and_service_immutability() -> None:
    cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "custom-processor.yaml")
    orig_hash = cfg.hash()
    svc = ProcessorService(cfg)
    assert svc.processor_hash == orig_hash

    # Top-level mutation rejected
    with pytest.raises(ValidationError):
        cfg.processor.qubits = 99  # type: ignore[misc]

    # Nested coupling mutation rejected
    assert cfg.topology.couplings is not None
    with pytest.raises((TypeError, AttributeError)):
        cfg.topology.couplings[0].qubits[0] = 99  # type: ignore[index]

    # Returned service properties cannot mutate service state
    returned_cfg = svc.config
    with pytest.raises(ValidationError):
        returned_cfg.processor.qubits = 99  # type: ignore[misc]
    returned_couplings = svc.couplings
    returned_couplings.clear()
    assert len(svc.couplings) > 0
    assert svc.processor_hash == orig_hash


# ---------------------------------------------------------------------------
# 4. Resource preflight with unavailable RAM & RSS (Section 10)
# ---------------------------------------------------------------------------


def test_resource_preflight_unavailable_memory_does_not_falsely_reject(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: None)
    monkeypatch.setattr(resource_limits, "get_process_rss_bytes", lambda: None)

    resource_limits.check_memory(2, method="statevector")
    resource_limits.check_array_allocation(64, label="test_array")

    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "rss-unavail",
            "n_qubits": 1,
            "operations": [{"gate": "H", "targets": [0], "params": []}],
        }
    )
    monkeypatch.setattr("qplastic.experiments.runner.get_process_rss_bytes", lambda: None)
    rec = run_circuit_spec(spec, shots=32, seed=1, results_dir=tmp_path)
    assert rec["metadata"]["process_rss_bytes"] is None
    assert rec["metadata"]["memory_measurement_status"] == "unavailable"


# ---------------------------------------------------------------------------
# 5. Experiment replay edge cases (Section 11)
# ---------------------------------------------------------------------------


def test_replay_unseeded_and_measurement_subset(tmp_path: pathlib.Path) -> None:
    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "unseeded-subset",
            "n_qubits": 2,
            "operations": [{"gate": "H", "targets": [0], "params": []}],
            "measurements": [0],
        }
    )
    rec = run_circuit_spec(spec, backend="aer", shots=128, seed=None, results_dir=tmp_path)
    rep = replay_experiment(rec["metadata"]["experiment_id"], results_dir=tmp_path)
    assert rep["deterministic"] is False
    assert rep["counts_match"] is None
    assert rep["state_match"] is True
    assert rep["measurements"] == [0]
    assert rep["simulator_method_match"] is True
    assert "counts_match" in rep["comparison_unavailable_reasons"]


def test_cli_doctor_runs_cleanly() -> None:
    res = cli_runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    assert "PASS" in res.output
