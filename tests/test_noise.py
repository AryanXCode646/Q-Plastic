"""Categories B, C & E: Noise validation, mathematical channels, and statistical tests."""

import math
import pathlib

import numpy as np
import pytest
from pydantic import ValidationError

from qplastic.backends.aer_backend import execute_circuit, execute_noisy_circuit
from qplastic.experiments.definitions import bell_state_circuit, theoretical_statevector
from qplastic.noise import (
    NoiseConfig,
    analytical_amplitude_damping_1q,
    analytical_depolarizing_1q,
    analytical_phase_damping_1q,
    build_aer_noise_model,
    density_matrix_summary,
    validate_density_matrix,
)
from qplastic.quantum.circuits import build_circuit

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_load_example_noise_configs_and_reject_invalid(tmp_path: pathlib.Path) -> None:
    for fname in [
        "depolarizing-low.yaml",
        "amplitude-damping-demo.yaml",
        "phase-damping-demo.yaml",
        "readout-asymmetric.yaml",
    ]:
        cfg = NoiseConfig.load(REPO_ROOT / "configs" / "noise" / fname)
        assert cfg.enabled is True
        assert cfg.provenance == "ASSUMED"
        nm = build_aer_noise_model(cfg)
        assert nm is not None

    # Out-of-range probability
    bad_prob = tmp_path / "bad_prob.yaml"
    bad_prob.write_text(
        """
schema_version: 1
noise:
  enabled: true
  model: amplitude_damping
  amplitude_damping:
    gamma: 1.5
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="gamma"):
        NoiseConfig.load(bad_prob)

    # Unphysical thermal relaxation: T2 > 2*T1
    bad_tr = tmp_path / "bad_tr.yaml"
    bad_tr.write_text(
        """
schema_version: 1
noise:
  enabled: true
  model: thermal_relaxation
  thermal_relaxation:
    t1: 50.0
    t2: 120.0
    single_qubit_gate_time: 0.05
    two_qubit_gate_time: 0.2
    time_unit: us
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="T2"):
        NoiseConfig.load(bad_tr)


def test_amplitude_damping_analytical_vs_aer() -> None:
    gamma = 0.25
    cfg = NoiseConfig.load(REPO_ROOT / "configs" / "noise" / "amplitude-damping-demo.yaml")
    nm = build_aer_noise_model(cfg)
    assert nm is not None

    ops = build_circuit([("X", (0,), ())], 1)
    res = execute_noisy_circuit(ops, 1, noise_model=nm, shots=4096, seed=42)

    rho_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    rho_expected = analytical_amplitude_damping_1q(rho_1, gamma)
    assert np.allclose(res.density_matrix, rho_expected, atol=1e-9)
    assert np.isclose(np.real(res.density_matrix[0, 0]), gamma)
    assert np.isclose(np.real(res.density_matrix[1, 1]), 1.0 - gamma)

    # Statistical check: P(0) = 0.25 within 4 sigma
    p0_meas = res.counts.get("0", 0) / 4096.0
    se = math.sqrt(gamma * (1.0 - gamma) / 4096.0)
    assert abs(p0_meas - gamma) < 4.0 * se


def test_phase_damping_preserves_populations_and_decays_coherence() -> None:
    lam = 0.5
    cfg = NoiseConfig.load(REPO_ROOT / "configs" / "noise" / "phase-damping-demo.yaml")
    nm = build_aer_noise_model(cfg)
    assert nm is not None

    ops = build_circuit([("H", (0,), ())], 1)
    res = execute_noisy_circuit(ops, 1, noise_model=nm, shots=4096, seed=42)

    rho_plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    rho_expected = analytical_phase_damping_1q(rho_plus, lam)
    assert np.allclose(res.density_matrix, rho_expected, atol=1e-9)
    # Populations unchanged
    assert np.isclose(np.real(res.density_matrix[0, 0]), 0.5)
    assert np.isclose(np.real(res.density_matrix[1, 1]), 0.5)
    # Off-diagonal coherence decayed by sqrt(1 - lam)
    assert np.isclose(abs(res.density_matrix[0, 1]), 0.5 * math.sqrt(1.0 - lam))


def test_depolarizing_channel_analytical_vs_aer() -> None:
    p = 0.2
    cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "provenance": "ASSUMED",
                "model": "depolarizing",
                "single_qubit": {"probability": p, "target_gates": ["id"]},
            },
        }
    )
    nm = build_aer_noise_model(cfg)
    assert nm is not None

    ops = build_circuit([("I", (0,), ())], 1)
    res = execute_noisy_circuit(ops, 1, noise_model=nm, shots=2048, seed=7)
    rho_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert np.allclose(res.density_matrix, analytical_depolarizing_1q(rho_0, p), atol=1e-9)


def test_asymmetric_readout_errors_on_0_and_1() -> None:
    cfg = NoiseConfig.load(REPO_ROOT / "configs" / "noise" / "readout-asymmetric.yaml")
    nm = build_aer_noise_model(cfg)
    assert nm is not None

    # |0> -> expect ~15% '1'
    res0 = execute_noisy_circuit(
        build_circuit([("I", (0,), ())], 1), 1, noise_model=nm, shots=4096, seed=42
    )
    p1_meas = res0.counts.get("1", 0) / 4096.0
    assert abs(p1_meas - 0.15) < 0.03
    # Physical pre-measurement density matrix is still |0><0|
    assert np.isclose(np.real(res0.density_matrix[0, 0]), 1.0)

    # |1> -> expect ~5% '0'
    res1 = execute_noisy_circuit(
        build_circuit([("X", (0,), ())], 1), 1, noise_model=nm, shots=4096, seed=42
    )
    p0_meas = res1.counts.get("0", 0) / 4096.0
    assert abs(p0_meas - 0.05) < 0.025


def test_channel_composition_order_matters() -> None:
    # Amplitude damping followed by depolarizing vs depolarizing followed by amplitude damping
    # produce distinct density matrices on |1> when combined with non-unital channel.
    cfg_ad_first = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "composite",
                "single_qubit": {"probability": 0.2, "target_gates": ["x"]},
                "amplitude_damping": {"gamma": 0.3, "target_gates": ["x"]},
                "composition_order": ["amplitude_damping", "depolarizing"],
            },
        }
    )
    cfg_dep_first = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "composite",
                "single_qubit": {"probability": 0.2, "target_gates": ["x"]},
                "amplitude_damping": {"gamma": 0.3, "target_gates": ["x"]},
                "composition_order": ["depolarizing", "amplitude_damping"],
            },
        }
    )
    ops = build_circuit([("X", (0,), ())], 1)
    r1 = execute_noisy_circuit(
        ops, 1, noise_model=build_aer_noise_model(cfg_ad_first), shots=512, seed=1
    )
    r2 = execute_noisy_circuit(
        ops, 1, noise_model=build_aer_noise_model(cfg_dep_first), shots=512, seed=1
    )
    assert not np.allclose(r1.density_matrix, r2.density_matrix, atol=1e-4)


def test_bell_state_noise_degradation() -> None:
    cfg = NoiseConfig.load(REPO_ROOT / "configs" / "noise" / "depolarizing-low.yaml")
    nm = build_aer_noise_model(cfg)
    assert nm is not None

    ops = bell_state_circuit()
    ideal_counts, _ = execute_circuit(ops, 2, shots=4096, seed=42)
    noisy_res = execute_noisy_circuit(ops, 2, noise_model=nm, shots=4096, seed=42)

    assert ideal_counts.get("01", 0) == 0 and ideal_counts.get("10", 0) == 0
    assert noisy_res.counts.get("01", 0) + noisy_res.counts.get("10", 0) > 0

    validate_density_matrix(noisy_res.density_matrix)
    summary = density_matrix_summary(
        noisy_res.density_matrix, reference_state=theoretical_statevector("bell-state")
    )
    assert summary["purity"] < 1.0
    assert summary["fidelity_vs_ideal"] < 1.0
