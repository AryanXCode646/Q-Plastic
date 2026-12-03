"""VQP 0.2.1 regression and adversarial test suite."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from qplastic.backends.aer_backend import execute_circuit, execute_noisy_circuit
from qplastic.backends.reference_backend import execute_reference
from qplastic.cli.app import app
from qplastic.core import resource_limits
from qplastic.experiments.runner import (
    list_experiments,
    replay_experiment,
    run_experiment,
    show_experiment,
)
from qplastic.noise import (
    NoiseConfig,
    analytical_amplitude_damping_1q,
    analytical_depolarizing_1q,
    build_aer_noise_details,
    build_aer_noise_model,
    density_matrix_summary,
    state_fidelity_pure_vs_density,
    validate_density_matrix,
)
from qplastic.processor import (
    ProcessorConfig,
    ProcessorService,
    resolve_topology,
)
from qplastic.quantum.circuit_io import load_circuit_spec
from qplastic.quantum.circuits import GateOp, build_circuit
from qplastic.quantum.gates import H, Z
from qplastic.quantum.states import purity, state_equal, tensor_product

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Processor capacity, target bounds, and GateOp integrity
# ---------------------------------------------------------------------------


def test_processor_capacity_and_width_enforcement() -> None:
    cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml")
    svc = ProcessorService(cfg)

    # Valid 2-qubit execution
    ops_ok = build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2)
    res = svc.execute(ops_ok, n_qubits=2, backend="reference")
    assert res.n_qubits == 2

    # Oversized circuit with idle trailing qubit (explicit n_qubits=3)
    with pytest.raises(ValueError, match="capacity"):
        svc.execute(ops_ok, n_qubits=3, backend="reference")

    # Oversized circuit built with n_qubits=3 even without explicit n_qubits arg
    ops_oversized = build_circuit([("H", (0,), ())], 3)
    with pytest.raises(ValueError, match="capacity"):
        svc.execute(ops_oversized, backend="reference")

    # Target exceeds declared circuit width on a 4Q processor
    cfg4 = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "ring-4q.yaml")
    svc4 = ProcessorService(cfg4)
    ops_oob = [
        GateOp(
            name="X", targets=(2,), local_matrix=build_circuit([("X", (0,), ())], 1)[0].local_matrix
        )
    ]
    with pytest.raises(ValueError, match="out of range"):
        svc4.validate(ops_oob, n_qubits=2)

    # Invalid explicit circuit width
    for bad_nq in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            svc.validate(ops_ok, n_qubits=bad_nq)  # type: ignore[arg-type]


def test_gateop_immutability_and_adversarial_construction() -> None:
    op = build_circuit([("H", (0,), ())], 1)[0]

    with pytest.raises(AttributeError):
        op.name = "X"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        op.targets = (1,)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        op.params = (0.5,)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        op.local_matrix = Z  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        op.local_matrix[0, 0] = 99.0 + 0.0j
    with pytest.raises(ValueError, match="WRITEABLE"):
        op.local_matrix.setflags(write=True)

    # Mismatched matrices and invalid arities/targets
    with pytest.raises(ValueError, match="canonical gate definition"):
        GateOp(name="H", targets=(0,), local_matrix=Z)
    with pytest.raises(ValueError, match="canonical gate definition"):
        GateOp(name="RX", targets=(0,), local_matrix=H, params=(0.5,))
    with pytest.raises(ValueError, match="target"):
        GateOp(name="H", targets=(0, 1), local_matrix=H)
    with pytest.raises(ValueError, match="bool"):
        GateOp(name="H", targets=(True,), local_matrix=H)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        GateOp(name="H", targets=(-1,), local_matrix=H)
    with pytest.raises(ValueError, match="distinct"):
        GateOp(
            name="CNOT",
            targets=(0, 0),
            local_matrix=build_circuit([("CNOT", (0, 1), ())], 2)[0].local_matrix,
        )


def test_cross_backend_agreement_all_supported_gates() -> None:
    gate_sequences: list[list[tuple[str, tuple[int, ...], tuple[float, ...]]]] = [
        [("I", (0,), ()), ("X", (0,), ()), ("Y", (0,), ()), ("Z", (0,), ())],
        [("H", (0,), ()), ("S", (0,), ()), ("T", (0,), ())],
        [("RX", (0,), (0.7,)), ("RY", (0,), (1.1,)), ("RZ", (0,), (-0.4,))],
        [("H", (0,), ()), ("CNOT", (0, 1), ())],
        [("X", (1,), ()), ("CNOT", (1, 0), ())],
        [("H", (0,), ()), ("X", (1,), ()), ("CZ", (0, 1), ()), ("SWAP", (0, 1), ())],
    ]
    for seq in gate_sequences:
        n_q = 2 if any(len(t) == 2 for _, t, _ in seq) else 1
        ops = build_circuit(seq, n_q)
        ref_sv = execute_reference(ops, n_q)
        _, aer_sv = execute_circuit(ops, n_q, shots=128, seed=42)
        assert state_equal(ref_sv, aer_sv, atol=1e-9), f"Disagreement for {seq}"


# ---------------------------------------------------------------------------
# 2. Canonical configuration, hash stability, topology, and strict schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fname",
    [
        "ideal-2q.yaml",
        "linear-3q.yaml",
        "ring-4q.yaml",
        "fully-connected-4q.yaml",
        "custom-processor.yaml",
    ],
)
def test_processor_hash_stability_and_round_trip(fname: str) -> None:
    cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / fname)
    hash_before = cfg.hash()
    _ = ProcessorService(cfg)
    hash_after = cfg.hash()
    assert hash_before == hash_after

    serialized = cfg.to_dict()
    restored = ProcessorConfig.model_validate(serialized)
    assert restored.hash() == hash_before


def test_ring_topology_edge_cases() -> None:
    def _ring_cfg(n: int) -> ProcessorConfig:
        return ProcessorConfig.model_validate(
            {
                "schema_version": 1,
                "processor": {
                    "name": f"ring-{n}",
                    "model_type": "ideal_logical",
                    "qubits": n,
                    "topology": {"type": "ring"},
                    "gate_set": {"single_qubit": ["x"], "two_qubit": ["cx"]},
                    "simulation": {"default_backend": "aer"},
                },
            }
        )

    assert resolve_topology(_ring_cfg(1)) == []
    c2 = resolve_topology(_ring_cfg(2))
    assert len(c2) == 1
    assert c2[0].qubits == (0, 1)
    assert len(resolve_topology(_ring_cfg(3))) == 3
    assert len(resolve_topology(_ring_cfg(4))) == 4


def test_strict_processor_schema_rejections() -> None:
    base = {
        "schema_version": 1,
        "processor": {
            "name": "p",
            "model_type": "ideal_logical",
            "qubits": 2,
            "topology": {"type": "line"},
            "gate_set": {"single_qubit": ["x"], "two_qubit": ["cx"]},
            "simulation": {"default_backend": "aer", "precision": "complex128"},
        },
    }

    # Unsupported model_type
    bad = json.loads(json.dumps(base))
    bad["processor"]["model_type"] = "arbitrary_magic_chip"
    with pytest.raises(ValidationError, match="model_type"):
        ProcessorConfig.model_validate(bad)

    # Unsupported complex64 precision
    bad = json.loads(json.dumps(base))
    bad["processor"]["simulation"]["precision"] = "complex64"
    with pytest.raises(ValidationError, match="precision"):
        ProcessorConfig.model_validate(bad)

    # Duplicate gate in gate_set (alias cx + CNOT)
    bad = json.loads(json.dumps(base))
    bad["processor"]["gate_set"]["two_qubit"] = ["cx", "CNOT"]
    with pytest.raises(ValidationError, match="Duplicate"):
        ProcessorConfig.model_validate(bad)

    # Boolean-as-integer coercion
    bad = json.loads(json.dumps(base))
    bad["processor"]["qubits"] = True
    with pytest.raises(ValidationError):
        ProcessorConfig.model_validate(bad)


# ---------------------------------------------------------------------------
# 3. Noise configuration, target instructions, composition, and physics
# ---------------------------------------------------------------------------


def test_noise_schema_strictness_and_composition_rules() -> None:
    # Unrelated channel in single-channel model
    with pytest.raises(ValidationError, match="unrelated channel"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01},
                    "amplitude_damping": {"gamma": 0.1},
                },
            }
        )

    # Empty target_gates must not silently default
    with pytest.raises(ValidationError, match="empty list"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01, "target_gates": []},
                },
            }
        )

    # Wrong arity target_gates (2Q gate in 1Q channel)
    with pytest.raises(ValidationError, match="single_qubit.target_gates"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01, "target_gates": ["cx"]},
                },
            }
        )

    # Empty composition_order when active quantum channels exist
    with pytest.raises(ValidationError, match="composition_order"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01},
                    "composition_order": [],
                },
            }
        )

    # Duplicate in composition_order
    with pytest.raises(ValidationError, match="Duplicate"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01},
                    "composition_order": ["depolarizing", "depolarizing"],
                },
            }
        )

    # Disabled vs explicit zero-probability noise
    disabled = NoiseConfig.model_validate(
        {"schema_version": 1, "noise": {"enabled": False, "model": "depolarizing"}}
    )
    d_det = build_aer_noise_details(disabled)
    assert d_det.noise_model is None
    assert d_det.effective_noise_applied is False

    zero_p = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "single_qubit": {"probability": 0.0, "target_gates": ["x"]},
            },
        }
    )
    z_det = build_aer_noise_details(zero_p)
    assert z_det.noise_model is None
    assert z_det.active_channels == ["depolarizing_1q"]
    assert z_det.effective_channels == []
    assert z_det.effective_noise_applied is False
    assert z_det.zero_parameter_only is True


def test_two_qubit_depolarizing_and_composite_analytical_reference() -> None:
    # 2Q depolarizing: (1 - p) rho + p * I/4
    p2 = 0.2
    cfg_2q = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "model": "depolarizing",
                "two_qubit": {"probability": p2, "target_gates": ["cx"]},
            },
        }
    )
    det_2q = build_aer_noise_details(cfg_2q)
    assert det_2q.target_instructions == {"depolarizing_2q": ["cx"]}
    ops_cx = build_circuit([("CNOT", (0, 1), ())], 2)
    res_2q = execute_noisy_circuit(ops_cx, 2, noise_model=det_2q.noise_model, shots=512, seed=42)
    rho_00 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
    expected_2q = (1.0 - p2) * rho_00 + (p2 / 4.0) * np.eye(4, dtype=np.complex128)
    assert np.allclose(res_2q.density_matrix, expected_2q, atol=1e-9)

    # Composite order analytical verification on |1> = X|0>:
    # Order 1: amplitude_damping(gamma=0.3) then depolarizing(p=0.2)
    # Order 2: depolarizing(p=0.2) then amplitude_damping(gamma=0.3)
    rho_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    expected_ad_then_dep = analytical_depolarizing_1q(
        analytical_amplitude_damping_1q(rho_1, 0.3), 0.2
    )
    expected_dep_then_ad = analytical_amplitude_damping_1q(
        analytical_depolarizing_1q(rho_1, 0.2), 0.3
    )

    cfg_1 = NoiseConfig.model_validate(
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
    cfg_2 = NoiseConfig.model_validate(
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
    ops_x = build_circuit([("X", (0,), ())], 1)
    r1 = execute_noisy_circuit(
        ops_x, 1, noise_model=build_aer_noise_model(cfg_1), shots=256, seed=1
    )
    r2 = execute_noisy_circuit(
        ops_x, 1, noise_model=build_aer_noise_model(cfg_2), shots=256, seed=1
    )
    assert np.allclose(r1.density_matrix, expected_ad_then_dep, atol=1e-9)
    assert np.allclose(r2.density_matrix, expected_dep_then_ad, atol=1e-9)


def test_thermal_relaxation_integration() -> None:
    cfg = NoiseConfig.model_validate(
        {
            "schema_version": 1,
            "noise": {
                "enabled": True,
                "provenance": "ASSUMED",
                "model": "thermal_relaxation",
                "thermal_relaxation": {
                    "t1": 50.0,
                    "t2": 70.0,
                    "single_qubit_gate_time": 5.0,
                    "two_qubit_gate_time": 10.0,
                    "time_unit": "us",
                    "excited_state_population": 0.0,
                    "single_qubit_gates": ["x"],
                    "two_qubit_gates": ["cx"],
                },
            },
        }
    )
    det = build_aer_noise_details(cfg)
    assert det.effective_noise_applied is True
    ops = build_circuit([("X", (0,), ()), ("CNOT", (0, 1), ())], 2)
    res = execute_noisy_circuit(ops, 2, noise_model=det.noise_model, shots=1024, seed=42)
    validate_density_matrix(res.density_matrix)
    # With t_1q=5us, t_2q=10us, T1=50us, excited population decays noticeably from |11>
    assert np.real(res.density_matrix[3, 3]) < 0.85


# ---------------------------------------------------------------------------
# 4. Density-matrix, fidelity, and resource-safety validation
# ---------------------------------------------------------------------------


def test_density_matrix_and_fidelity_validation() -> None:
    non_herm = np.array([[0.5, 1.0], [0.0, 0.5]], dtype=np.complex128)
    bad_trace = np.array([[0.5, 0.0], [0.0, 0.2]], dtype=np.complex128)
    non_psd = np.array([[1.2, 0.0], [0.0, -0.2]], dtype=np.complex128)

    for bad_dm in (non_herm, bad_trace, non_psd):
        with pytest.raises(ValueError, match="Invalid density matrix"):
            validate_density_matrix(bad_dm)
        with pytest.raises(ValueError, match="Invalid density matrix"):
            density_matrix_summary(bad_dm)
        with pytest.raises(ValueError, match="Invalid density matrix"):
            purity(bad_dm)
        with pytest.raises(ValueError, match="Invalid density matrix"):
            analytical_depolarizing_1q(bad_dm, 0.1)

    valid_dm = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match="normalized"):
        state_fidelity_pure_vs_density(np.array([2.0, 0.0]), valid_dm)
    with pytest.raises(ValueError, match="dimension"):
        state_fidelity_pure_vs_density(np.array([1.0, 0.0, 0.0, 0.0]), valid_dm)


def test_resource_preflight_and_rss_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Oversized tensor product rejected before allocation
    big_vec = np.ones(2**20, dtype=np.complex128)
    with pytest.raises(MemoryError, match="tensor_product"):
        tensor_product(big_vec, big_vec)

    # RSS unavailable returns None
    monkeypatch.setattr(resource_limits, "psutil", None)
    orig_open = open

    def _no_proc(path: object, *args: object, **kwargs: object) -> object:
        if str(path) == "/proc/self/status":
            raise OSError("unavailable")
        return orig_open(path, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr("builtins.open", _no_proc)
    assert resource_limits.get_process_rss_bytes() is None


# ---------------------------------------------------------------------------
# 5. Experiment replay, legacy VQP 0.1 records, and JSON circuit CLI
# ---------------------------------------------------------------------------


def test_experiment_replay_and_legacy_v01_compatibility(tmp_path: pathlib.Path) -> None:
    rec = run_experiment(
        "bell-state",
        backend="aer",
        shots=256,
        seed=42,
        results_dir=tmp_path,
        processor=REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml",
        noise_profile=REPO_ROOT / "configs" / "noise" / "depolarizing-low.yaml",
    )
    meta = rec["metadata"]
    assert meta["actual_precision"] == "complex128"
    assert meta["noise_enabled"] is True
    assert meta["noise_details"]["effective_noise_applied"] is True

    replay = replay_experiment(meta["experiment_id"], results_dir=tmp_path)
    assert replay["processor_hash_match"] is True
    assert replay["noise_hash_match"] is True
    assert replay["density_match"] is True
    assert replay["counts_match"] is True

    # Legacy VQP 0.1 record (lacks circuit_specification)
    legacy_id = "00000000-0000-0000-0000-000000000001"
    legacy_path = tmp_path / f"20260101T000000Z_bell-state_{legacy_id}.json"
    legacy_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "experiment_id": legacy_id,
                    "experiment": "bell-state",
                    "backend": "aer",
                    "status": "completed",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                "result": {"counts": {"00": 512, "11": 512}},
            }
        ),
        encoding="utf-8",
    )
    assert any(m["experiment_id"] == legacy_id for m in list_experiments(results_dir=tmp_path))
    loaded = show_experiment(legacy_id, results_dir=tmp_path)
    assert loaded["metadata"]["experiment_id"] == legacy_id
    with pytest.raises(ValueError, match="legacy record"):
        replay_experiment(legacy_id, results_dir=tmp_path)


def test_json_circuit_spec_and_cli(tmp_path: pathlib.Path) -> None:
    example = REPO_ROOT / "configs" / "circuits" / "example.json"
    spec = load_circuit_spec(example)
    assert spec.n_qubits == 2

    res_val = runner.invoke(
        app,
        [
            "circuit",
            "validate",
            str(example),
            "--processor",
            str(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml"),
        ],
    )
    assert res_val.exit_code == 0, res_val.output
    assert "Circuit valid" in res_val.output

    # Invalid JSON circuit (target out of range)
    bad_json = tmp_path / "bad_circuit.json"
    bad_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "bad",
                "n_qubits": 2,
                "operations": [{"gate": "H", "targets": [5], "params": []}],
            }
        ),
        encoding="utf-8",
    )
    res_bad = runner.invoke(app, ["circuit", "validate", str(bad_json)])
    assert res_bad.exit_code != 0

    # Partial measurements in JSON circuit spec: measure only qubit 0 on a 2Q Bell state
    partial_json = tmp_path / "partial_meas.json"
    partial_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "bell-partial",
                "n_qubits": 2,
                "operations": [
                    {"gate": "H", "targets": [0], "params": []},
                    {"gate": "CNOT", "targets": [0, 1], "params": []},
                ],
                "measurements": [0],
            }
        ),
        encoding="utf-8",
    )
    partial_spec = load_circuit_spec(partial_json)
    from qplastic.experiments.runner import run_circuit_spec

    partial_rec = run_circuit_spec(
        partial_spec, backend="aer", shots=256, seed=7, results_dir=tmp_path
    )
    assert set(partial_rec["result"]["counts"].keys()).issubset({"0", "1"})
    assert sum(partial_rec["result"]["counts"].values()) == 256
    partial_replay = replay_experiment(
        partial_rec["metadata"]["experiment_id"], results_dir=tmp_path
    )
    assert partial_replay["counts_match"] is True


def test_adversarial_edge_cases_v021(tmp_path: pathlib.Path) -> None:
    # 1. NoiseConfig rejects boolean schema_version
    with pytest.raises(ValidationError, match="not bool"):
        NoiseConfig.model_validate(
            {
                "schema_version": True,
                "noise": {"enabled": False, "model": "depolarizing"},
            }
        )

    # 2. Unsupported target_gates instruction & wrong 2Q arity
    with pytest.raises(ValidationError, match="Unsupported"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "single_qubit": {"probability": 0.01, "target_gates": ["toffoli"]},
                },
            }
        )
    with pytest.raises(ValidationError, match="two_qubit.target_gates"):
        NoiseConfig.model_validate(
            {
                "schema_version": 1,
                "noise": {
                    "enabled": True,
                    "model": "depolarizing",
                    "two_qubit": {"probability": 0.01, "target_gates": ["x"]},
                },
            }
        )

    # 3. ProcessorService.validate rejects invalid shots (0, -1, True)
    cfg = ProcessorConfig.load(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml")
    svc = ProcessorService(cfg)
    ops = build_circuit([("H", (0,), ())], 1)
    for bad_shots in (0, -1, True):
        with pytest.raises(ValueError, match="shots"):
            svc.validate(ops, n_qubits=1, shots=bad_shots)  # type: ignore[arg-type]

    # 4. Replay detects tampered processor_config_hash
    rec = run_experiment(
        "superposition",
        backend="aer",
        shots=64,
        seed=1,
        results_dir=tmp_path,
        processor=REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml",
    )
    art_path = pathlib.Path(rec["artifact_path"])
    tampered = json.loads(art_path.read_text(encoding="utf-8"))
    tampered["metadata"]["processor_config_hash"] = "0" * 64
    art_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="hash does not match"):
        replay_experiment(rec["metadata"]["experiment_id"], results_dir=tmp_path)
