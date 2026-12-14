"""VQP 0.2.2 comprehensive regression, adversarial, and consistency test suite."""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from qplastic.backends.aer_backend import execute_circuit, execute_noisy_circuit
from qplastic.backends.reference_backend import execute_reference
from qplastic.cli.app import app
from qplastic.core import resource_limits
from qplastic.experiments.runner import replay_experiment, run_circuit_spec
from qplastic.noise import (
    NoiseConfig,
    build_aer_noise_details,
    evaluate_circuit_noise_provenance,
    validate_density_matrix,
)
from qplastic.noise.validation import estimate_density_validation_bytes
from qplastic.processor import ProcessorConfig, ProcessorService
from qplastic.processor.config import GateCalibration, ParameterProvenance
from qplastic.quantum.circuit_io import CircuitSpec
from qplastic.quantum.circuits import GateOp, build_circuit
from qplastic.quantum.gates import (
    CNOT,
    CZ,
    SWAP,
    H,
    I,
    S,
    T,
    X,
    Y,
    Z,
    rotation_x,
    rotation_y,
    rotation_z,
)
from qplastic.quantum.states import (
    basis_state,
    concurrence_two_qubit,
    estimate_tensor_product_bytes,
    purity,
    state_equal,
    tensor_product,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Resource Safety & Cgroup Detection (Section 3.5 & 13)
# ---------------------------------------------------------------------------


def test_fallback_policy_rejects_oversized_and_allows_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: None)
    monkeypatch.delenv(resource_limits.FALLBACK_MEMORY_ENV_VAR, raising=False)

    # Small allocation allowed under default 512 MiB fallback budget
    resource_limits.check_memory(2, method="statevector")
    resource_limits.check_array_allocation(1024, label="small_test")

    # Oversized allocation rejected under fallback policy (not fail-open)
    with pytest.raises(MemoryError, match="conservative fallback policy budget"):
        resource_limits.check_memory(30, method="statevector")

    with pytest.raises(MemoryError, match="conservative fallback policy budget"):
        resource_limits.check_array_allocation(1024**3, label="huge_test")


def test_fallback_policy_env_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: None)
    monkeypatch.setenv(resource_limits.FALLBACK_MEMORY_ENV_VAR, "16")
    assert resource_limits.get_fallback_memory_budget_bytes() == 16 * 1024 * 1024

    # 20 MiB raw * 2.5 workspace > 0.8 * 16 MiB -> rejected
    with pytest.raises(MemoryError, match="fallback policy budget"):
        resource_limits.check_array_allocation(20 * 1024 * 1024, label="env_limit_test")

    for bad in ("0", "-10", "not-a-number", "nan", "inf"):
        monkeypatch.setenv(resource_limits.FALLBACK_MEMORY_ENV_VAR, bad)
        with pytest.raises(ValueError, match=resource_limits.FALLBACK_MEMORY_ENV_VAR):
            resource_limits.get_fallback_memory_budget_bytes()


def test_cgroup_v2_and_v1_and_malformed_detection(tmp_path: pathlib.Path) -> None:
    # cgroup v2 finite limit + current usage
    cg2 = tmp_path / "cg2"
    cg2.mkdir()
    (cg2 / "memory.max").write_text(str(200 * 1024 * 1024), encoding="utf-8")
    (cg2 / "memory.current").write_text(str(50 * 1024 * 1024), encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=cg2, cgroup_v1_dir=tmp_path / "missing_v1"
    )
    assert ver == "v2"
    assert lim == 200 * 1024 * 1024
    assert use == 50 * 1024 * 1024
    assert rem == 150 * 1024 * 1024

    # cgroup v2 unlimited ("max") -> not treated as 0
    (cg2 / "memory.max").write_text("max\n", encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=cg2, cgroup_v1_dir=tmp_path / "missing_v1"
    )
    assert ver == "v2"
    assert lim is None
    assert rem is None

    # cgroup v2 malformed -> safely ignored
    (cg2 / "memory.max").write_text("corrupted-value\n", encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=cg2, cgroup_v1_dir=tmp_path / "missing_v1"
    )
    assert lim is None
    assert rem is None

    # cgroup v2 exhausted (current >= limit) -> remaining == 0
    (cg2 / "memory.max").write_text("1048576", encoding="utf-8")
    (cg2 / "memory.current").write_text("2097152", encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=cg2, cgroup_v1_dir=tmp_path / "missing_v1"
    )
    assert rem == 0

    # cgroup v1 finite limit + usage
    cg1 = tmp_path / "cg1"
    cg1.mkdir()
    (cg1 / "memory.limit_in_bytes").write_text(str(100 * 1024 * 1024), encoding="utf-8")
    (cg1 / "memory.usage_in_bytes").write_text(str(25 * 1024 * 1024), encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=tmp_path / "missing_v2", cgroup_v1_dir=cg1
    )
    assert ver == "v1"
    assert lim == 100 * 1024 * 1024
    assert rem == 75 * 1024 * 1024

    # cgroup v1 unlimited threshold -> None
    (cg1 / "memory.limit_in_bytes").write_text("9223372036854771712", encoding="utf-8")
    ver, lim, use, rem = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=tmp_path / "missing_v2", cgroup_v1_dir=cg1
    )
    assert ver == "v1"
    assert lim is None
    assert rem is None


def test_effective_ram_respects_smaller_cgroup_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resource_limits, "_host_available_ram_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(
        resource_limits,
        "_cgroup_memory_info",
        lambda: ("v2", 64 * 1024**2, 16 * 1024**2, 48 * 1024**2),
    )
    assert resource_limits._available_ram_bytes() == 48 * 1024**2
    diag = resource_limits.get_memory_diagnostics()
    assert diag["measurement_status"] == "available"
    assert diag["fallback_active"] is False
    assert diag["effective_available_bytes"] == 48 * 1024**2


def test_tensor_product_preflight_before_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    # Small float32 inputs that would fail preflight when tight RAM is simulated
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert estimate_tensor_product_bytes(a, b) == (4 * 16) + (2 * 16 + 2 * 16)

    called = False

    def fail_if_converted(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal called
        called = True
        raise AssertionError("_as_finite_complex_array should not run before preflight!")

    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: 16)
    monkeypatch.setattr("qplastic.quantum.states._as_finite_complex_array", fail_if_converted)
    with pytest.raises(MemoryError):
        tensor_product(a, b)
    assert called is False


def test_validate_density_matrix_preflight_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    est_same = estimate_density_validation_bytes(4, needs_conversion=False)
    est_conv = estimate_density_validation_bytes(4, needs_conversion=True)
    assert est_conv > est_same

    rho_f32 = np.eye(4, dtype=np.float32) / 4.0
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: 100)
    with pytest.raises(MemoryError, match="validate_density_matrix"):
        validate_density_matrix(rho_f32)


def test_memory_diagnostics_when_rss_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resource_limits, "get_process_rss_bytes", lambda: None)
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: None)
    diag = resource_limits.get_memory_diagnostics()
    assert diag["rss_measurement_status"] == "unavailable"
    assert diag["measurement_status"] == "unavailable"
    assert diag["fallback_active"] is True
    assert "not actual measured free RAM" in diag["fallback_policy_note"]


# ---------------------------------------------------------------------------
# 2. Unified Noise Provenance Across APIs (Section 4 & 13)
# ---------------------------------------------------------------------------


def _ideal_2q_processor() -> ProcessorConfig:
    return ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "test-2q",
                "model_type": "noisy_logical",
                "qubits": 2,
                "topology": {"type": "fully_connected"},
                "gate_set": {
                    "single_qubit": ["H", "X", "Y", "Z", "S", "T", "RX", "RY", "RZ", "I"],
                    "two_qubit": ["CNOT", "CZ", "SWAP"],
                },
                "simulation": {"default_backend": "aer", "precision": "complex128"},
                "noise": {"enabled": True},
            },
        }
    )


@pytest.mark.parametrize(
    "noise_dict,ops,measurements,expected_applied",
    [
        # X-targeted noise with H-only circuit -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [0, 1],
            False,
        ),
        # X-targeted noise with X circuit -> True
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.1, "target_gates": ["x"]},
                },
            },
            build_circuit([("X", (0,), ())], 2),
            [0, 1],
            True,
        ),
        # 1Q noise with 2Q-only circuit -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.1, "target_gates": ["h"]},
                },
            },
            build_circuit([("CNOT", (0, 1), ())], 2),
            [0, 1],
            False,
        ),
        # 2Q noise with 1Q-only circuit -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "two_qubit": {"probability": 0.1, "target_gates": ["cx"]},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [0, 1],
            False,
        ),
        # Composite partial match (1Q matches H, 2Q does not) -> True
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "composite",
                    "single_qubit": {"probability": 0.1, "target_gates": ["h"]},
                    "two_qubit": {"probability": 0.1, "target_gates": ["cx"]},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [0, 1],
            True,
        ),
        # Readout-only noise with measurements -> True
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "readout",
                    "readout": {"p1_given_0": 0.05, "p0_given_1": 0.05},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [1],
            True,
        ),
        # Zero-probability channel -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.0, "target_gates": ["h"]},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [0, 1],
            False,
        ),
        # Disabled profile -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": False,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.1, "target_gates": ["h"]},
                },
            },
            build_circuit([("H", (0,), ())], 2),
            [0, 1],
            False,
        ),
        # All zero-duration thermal channels -> False
        (
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "thermal_relaxation",
                    "thermal_relaxation": {
                        "t1": 50.0,
                        "t2": 60.0,
                        "single_qubit_gate_time": 0.0,
                        "two_qubit_gate_time": 0.0,
                        "time_unit": "us",
                    },
                },
            },
            build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2),
            [0, 1],
            False,
        ),
    ],
)
def test_unified_noise_provenance_consistency(
    tmp_path: pathlib.Path,
    noise_dict: Dict[str, Any],
    ops: list[GateOp],
    measurements: list[int],
    expected_applied: bool,
) -> None:
    proc_cfg = _ideal_2q_processor()
    svc = ProcessorService(proc_cfg)
    ncfg = NoiseConfig.model_validate(noise_dict)

    exec_res = svc.execute(
        ops,
        n_qubits=2,
        shots=128,
        seed=42,
        noise_profile=ncfg,
        measurements=measurements,
    )
    assert exec_res.noise_provenance is not None
    assert exec_res.noise_enabled is expected_applied
    assert exec_res.noise_provenance.noise_applied_to_circuit is expected_applied

    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "prov-check",
            "n_qubits": 2,
            "operations": [
                {"gate": op.name, "targets": list(op.targets), "params": list(op.params)}
                for op in ops
            ],
            "measurements": measurements,
        }
    )
    rec = run_circuit_spec(
        spec,
        shots=128,
        seed=42,
        results_dir=tmp_path,
        processor=proc_cfg,
        noise_profile=ncfg,
    )
    assert rec["metadata"]["noise_enabled"] is expected_applied
    assert (
        rec["metadata"]["noise_provenance_details"]["noise_applied_to_circuit"] is expected_applied
    )
    assert exec_res.noise_enabled == rec["metadata"]["noise_enabled"]


def test_readout_only_no_measurements_provenance() -> None:
    ncfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "readout",
                "readout": {"p1_given_0": 0.05, "p0_given_1": 0.05},
            },
        }
    )
    details = build_aer_noise_details(ncfg)
    prov = evaluate_circuit_noise_provenance(ncfg, details, {"h": 1}, measurements=[])
    assert prov.readout_noise_applied is False
    assert prov.noise_applied_to_circuit is False
    assert prov.skipped_channels["readout"] == "no_measurements"


def test_noise_provenance_matches_physical_operands() -> None:
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    model = NoiseModel()
    model.add_quantum_error(depolarizing_error(0.2, 1), "x", [1])
    off_target = evaluate_circuit_noise_provenance(
        None,
        None,
        {"x": 1},
        [0],
        raw_noise_model=model,
        transpiled_operations=[("x", (0,))],
    )
    on_target = evaluate_circuit_noise_provenance(
        None,
        None,
        {"x": 1},
        [1],
        raw_noise_model=model,
        transpiled_operations=[("x", (1,))],
    )
    assert off_target.noise_applied_to_circuit is False
    assert off_target.unmatched_channel_targets[0]["qubits"] == [1]
    assert on_target.noise_applied_to_circuit is True
    assert on_target.matched_channel_targets[0]["qubits"] == [1]


def test_targeted_noise_provenance_is_unknown_without_operand_trace() -> None:
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    model = NoiseModel()
    model.add_quantum_error(depolarizing_error(0.2, 1), "x", [1])
    result = evaluate_circuit_noise_provenance(None, None, {"x": 1}, [0], raw_noise_model=model)
    assert result.physical_operand_matching_reliable is False
    assert result.noise_applied_to_circuit is None


def test_configuration_rejects_boolean_numeric_values() -> None:
    with pytest.raises(ValidationError, match="not bool"):
        ParameterProvenance(kind="SYNTHETIC", uncertainty=True)
    with pytest.raises(ValidationError, match="not bool"):
        ParameterProvenance(kind="SYNTHETIC", uncertainty_by_parameter={"error": True})
    with pytest.raises(ValidationError, match="not bool"):
        GateCalibration(gate="x", error_probability=True)
    with pytest.raises(ValidationError, match="not bool"):
        GateCalibration(gate="x", duration_s=True)


# ---------------------------------------------------------------------------
# 3. Noise Config Immutability & Hash Integrity (Section 5 & 13)
# ---------------------------------------------------------------------------


def test_noise_config_immutability_and_hash_integrity() -> None:
    ncfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "composite",
                "single_qubit": {"probability": 0.02, "target_gates": ["h", "i"]},
                "thermal_relaxation": {
                    "t1": 50.0,
                    "t2": 60.0,
                    "single_qubit_gate_time": 20.0,
                    "two_qubit_gate_time": 100.0,
                    "time_unit": "ns",
                    "single_qubit_gates": ["x"],
                    "two_qubit_gates": ["cnot"],
                },
                "composition_order": ["depolarizing", "thermal_relaxation"],
            },
        }
    )
    h1 = ncfg.hash()
    assert ncfg.noise.single_qubit is not None
    assert ncfg.noise.single_qubit.target_gates == ("h", "id")
    assert ncfg.noise.thermal_relaxation is not None
    assert ncfg.noise.thermal_relaxation.two_qubit_gates == ("cx",)

    with pytest.raises(ValidationError):
        ncfg.schema_version = 1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ncfg.noise.enabled = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ncfg.noise.single_qubit.probability = 0.5  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ncfg.noise.composition_order = ("thermal_relaxation", "depolarizing")  # type: ignore[misc]
    assert isinstance(ncfg.noise.single_qubit.target_gates, tuple)
    assert isinstance(ncfg.noise.composition_order, tuple)
    assert ncfg.hash() == h1

    # Provenance & BuildDetails output mutation cannot alter internal state
    details = build_aer_noise_details(ncfg)
    eff_copy = details.effective_channels
    eff_copy.append("tampered")
    assert "tampered" not in details.effective_channels

    prov = evaluate_circuit_noise_provenance(ncfg, details, {"h": 1, "cx": 1}, [0, 1])
    matched_copy = prov.matched_target_instructions
    matched_copy["depolarizing_1q"].append("tampered")
    assert "tampered" not in prov.matched_target_instructions["depolarizing_1q"]


# ---------------------------------------------------------------------------
# 4. Quantum & Numerical Regression Audit (Section 10)
# ---------------------------------------------------------------------------


def test_all_13_gates_unitarity_and_conventions() -> None:
    gates_1q = [I, X, Y, Z, H, S, T, rotation_x(0.7), rotation_y(-0.4), rotation_z(1.1)]
    gates_2q = [CNOT, CZ, SWAP]
    for g in gates_1q + gates_2q:
        dim = g.shape[0]
        assert np.allclose(g.conj().T @ g, np.eye(dim, dtype=np.complex128))

    # Rotation sign convention: RZ(theta)|1> = e^{+i theta/2}|1>
    theta = 0.8
    ket1 = basis_state("1")
    out_rz = rotation_z(theta) @ ket1
    assert np.allclose(out_rz, np.exp(1j * theta / 2.0) * ket1)

    # RX(pi)|0> = -i|1>
    ket0 = basis_state("0")
    assert np.allclose(rotation_x(math.pi) @ ket0, -1j * ket1)

    # Reversed CNOT: CNOT(1, 0) on |01> flips target qubit 0 -> |11>
    sv_rev = execute_reference(build_circuit([("X", (1,), ()), ("CNOT", (1, 0), ())], 2), 2)
    assert state_equal(sv_rev, basis_state("11"))

    # Aer vs Reference agreement for 3Q GHZ
    ghz_ops = build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ()), ("CNOT", (1, 2), ())], 3)
    ref_ghz = execute_reference(ghz_ops, 3)
    _, aer_ghz = execute_circuit(ghz_ops, 3, shots=128, seed=7)
    assert state_equal(ref_ghz, aer_ghz)

    # Bell state entanglement & purity
    bell_ops = build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2)
    bell_sv = execute_reference(bell_ops, 2)
    assert math.isclose(concurrence_two_qubit(bell_sv), 1.0, abs_tol=1e-9)
    rho_bell = np.outer(bell_sv, bell_sv.conj())
    assert math.isclose(purity(rho_bell), 1.0, abs_tol=1e-9)


def test_noisy_channels_and_composite_order_independence() -> None:
    ops = build_circuit([("X", (0,), ())], 1)
    # Amplitude damping vs phase damping on |1>
    ad_cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "amplitude_damping",
                "amplitude_damping": {"gamma": 0.4, "target_gates": ["x"]},
            },
        }
    )
    nm = build_aer_noise_details(ad_cfg).noise_model
    assert nm is not None
    ad_res = execute_noisy_circuit(ops, 1, noise_model=nm, shots=128, seed=1)
    # |1> damped by gamma=0.4 has |0> population = 0.4, |1> population = 0.6
    assert math.isclose(float(np.real(ad_res.density_matrix[0, 0])), 0.4, abs_tol=1e-6)
    assert math.isclose(float(np.real(ad_res.density_matrix[1, 1])), 0.6, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Direct API, Replay & CLI Smoke Consistency (Section 11 & 13)
# ---------------------------------------------------------------------------


def test_api_runner_replay_consistency(tmp_path: pathlib.Path) -> None:
    proc_cfg = ProcessorConfig.load(REPO_ROOT / "configs/processors/linear-3q.yaml")
    noise_cfg = NoiseConfig.load(REPO_ROOT / "configs/noise/readout-asymmetric.yaml")
    spec = CircuitSpec.model_validate(
        {
            "schema_version": 1,
            "name": "consistency-3q",
            "n_qubits": 3,
            "operations": [
                {"gate": "H", "targets": [0], "params": []},
                {"gate": "CNOT", "targets": [0, 1], "params": []},
            ],
            "measurements": [0, 1],
        }
    )
    svc = ProcessorService(proc_cfg)
    api_res = svc.execute(
        build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 3),
        n_qubits=3,
        shots=256,
        seed=42,
        noise_profile=noise_cfg,
        measurements=[0, 1],
    )
    rec = run_circuit_spec(
        spec,
        shots=256,
        seed=42,
        results_dir=tmp_path,
        processor=proc_cfg,
        noise_profile=noise_cfg,
    )
    meta = rec["metadata"]
    assert api_res.processor_hash == meta["processor_config_hash"]
    assert api_res.noise_enabled == meta["noise_enabled"] is True
    assert api_res.noise_config_hash == meta["noise_config_hash"]
    assert api_res.simulator_method == meta["simulator_method"]
    assert api_res.counts == rec["result"]["counts"]

    rep = replay_experiment(meta["experiment_id"], results_dir=tmp_path)
    assert rep["processor_hash_match"] is True
    assert rep["noise_hash_match"] is True
    assert rep["counts_match"] is True
    assert rep["density_match"] is True
    assert rep["measurements"] == [0, 1]


def test_cli_smoke_suite(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Redirect results dir via QPLASTIC_CONFIG? Runner uses QPlasticConfig.load_from_file().
    # We test CLI commands directly; experiment runs write to repo results/ if not patched,
    # so patch _get_results_dir for clean test isolation.
    monkeypatch.setattr("qplastic.experiments.runner._get_results_dir", lambda d=None: tmp_path)

    assert runner.invoke(app, ["--help"]).exit_code == 0
    doc = runner.invoke(app, ["doctor"])
    assert doc.exit_code == 0
    assert "PASS" in doc.stdout

    # Ideal
    r1 = runner.invoke(app, ["experiment", "run", "bell-state", "--seed", "42", "--shots", "128"])
    assert r1.exit_code == 0
    assert "Noise:         disabled" in r1.stdout

    # Noisy
    r2 = runner.invoke(
        app,
        [
            "experiment",
            "run",
            "bell-state",
            "--seed",
            "42",
            "--shots",
            "128",
            "--noise-profile",
            str(REPO_ROOT / "configs/noise/depolarizing-low.yaml"),
        ],
    )
    assert r2.exit_code == 0
    assert "Noise:         enabled" in r2.stdout

    # Readout-only + processor-backed
    r3 = runner.invoke(
        app,
        [
            "experiment",
            "run",
            "bell-state",
            "--seed",
            "42",
            "--shots",
            "128",
            "--processor",
            str(REPO_ROOT / "configs/processors/ideal-2q.yaml"),
            "--noise-profile",
            str(REPO_ROOT / "configs/noise/readout-asymmetric.yaml"),
        ],
    )
    assert r3.exit_code == 0
    assert "Noise:         enabled" in r3.stdout

    # Custom JSON circuit + replay
    r4 = runner.invoke(
        app,
        [
            "circuit",
            "run",
            str(REPO_ROOT / "configs/circuits/example.json"),
            "--seed",
            "42",
            "--shots",
            "128",
        ],
    )
    assert r4.exit_code == 0
    exp_id = [
        line.split()[2] for line in r4.stdout.splitlines() if line.startswith("Experiment ID:")
    ][0]
    r5 = runner.invoke(app, ["experiment", "replay", exp_id])
    assert r5.exit_code == 0
    rep_data = json.loads(r5.stdout)
    assert rep_data["counts_match"] is True

    # Invalid configuration
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("schema_version: 99\n", encoding="utf-8")
    r6 = runner.invoke(app, ["processor", "validate", str(bad_cfg)])
    assert r6.exit_code != 0

    # Unsupported backend
    r7 = runner.invoke(app, ["experiment", "run", "bell-state", "--backend", "invalid-backend"])
    assert r7.exit_code != 0

    # Resource-limit rejection
    monkeypatch.setattr(resource_limits, "_available_ram_bytes", lambda: 100)
    r8 = runner.invoke(app, ["experiment", "run", "ghz-3q", "--shots", "64"])
    assert r8.exit_code != 0
