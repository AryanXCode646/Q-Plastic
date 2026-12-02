"""Categories D, F, G & H: Integration, persistence, CLI, and resource-limit tests."""

import json
import pathlib

import pytest
from typer.testing import CliRunner

from qplastic.cli.app import app
from qplastic.core.resource_limits import check_memory, estimate_total_footprint
from qplastic.experiments.runner import list_experiments, run_experiment, show_experiment
from qplastic.quantum.circuits import build_circuit

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_persistence_with_processor_and_noise_and_vqp01_compat(tmp_path: pathlib.Path) -> None:
    proc_path = REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml"
    noise_path = REPO_ROOT / "configs" / "noise" / "depolarizing-low.yaml"

    rec = run_experiment(
        "bell-state",
        backend="aer",
        shots=1024,
        seed=42,
        results_dir=tmp_path,
        processor=proc_path,
        noise_profile=noise_path,
    )
    meta = rec["metadata"]
    assert meta["processor_name"] == "qplastic-ideal-2q"
    assert meta["processor_config_hash"] is not None
    assert meta["noise_enabled"] is True
    assert meta["noise_config_hash"] is not None
    assert meta["noise_provenance"] == "ASSUMED"
    assert meta["simulator_method"] == "density_matrix"
    assert meta["circuit_specification"] == [
        {"gate": "H", "targets": [0], "params": []},
        {"gate": "CNOT", "targets": [0, 1], "params": []},
    ]
    assert meta["process_rss_bytes"] >= 0
    assert "noisy_density_matrix" in rec["result"]
    assert "density_summary" in rec["result"]
    assert rec["result"]["density_validation"]["valid"] is True
    assert rec["result"]["entanglement"]["available"] is False

    # Simulate a legacy VQP 0.1 JSON record without processor/noise fields
    legacy_id = "11111111-1111-1111-1111-111111111111"
    legacy_path = tmp_path / f"20260101T000000Z_superposition_{legacy_id}.json"
    legacy_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "experiment_id": legacy_id,
                    "experiment": "superposition",
                    "backend": "aer",
                    "shots": 512,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "status": "completed",
                },
                "result": {"counts": {"0": 256, "1": 256}},
            }
        ),
        encoding="utf-8",
    )

    listed = list_experiments(results_dir=tmp_path)
    assert len(listed) == 2
    loaded_legacy = show_experiment(legacy_id, results_dir=tmp_path)
    assert loaded_legacy["metadata"]["experiment"] == "superposition"


def test_cli_processor_validate_and_experiment_flags(tmp_path: pathlib.Path) -> None:
    runner = CliRunner()

    ok_res = runner.invoke(
        app, ["processor", "validate", str(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml")]
    )
    assert ok_res.exit_code == 0
    assert "Processor valid: qplastic-ideal-2q" in ok_res.output

    bad_res = runner.invoke(app, ["processor", "validate", str(tmp_path / "missing.yaml")])
    assert bad_res.exit_code == 1

    # ghz-3q must be rejected on 2-qubit processor
    rej_res = runner.invoke(
        app,
        [
            "experiment",
            "run",
            "ghz-3q",
            "--processor",
            str(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml"),
        ],
    )
    assert rej_res.exit_code == 1


def test_compact_gateop_memory_and_footprint_limits() -> None:
    # Building a 12-qubit circuit must store tiny 2x2 / 4x4 local matrices, not dense 2^n x 2^n
    ops = build_circuit([("H", (0,), ()), ("CNOT", (0, 11), ())], n_qubits=12)
    assert ops[0].local_matrix.shape == (2, 2)
    assert ops[1].local_matrix.shape == (4, 4)
    assert sum(op.local_matrix.nbytes for op in ops) < 1024

    assert estimate_total_footprint(4, "density") > 16 * (4**4)
    with pytest.raises(MemoryError):
        check_memory(22, method="density")


def test_all_processor_configs_and_noisy_cli(tmp_path: pathlib.Path) -> None:
    runner = CliRunner()
    for fname in (
        "ideal-2q.yaml",
        "linear-3q.yaml",
        "ring-4q.yaml",
        "fully-connected-4q.yaml",
        "custom-processor.yaml",
    ):
        res = runner.invoke(
            app, ["processor", "validate", str(REPO_ROOT / "configs" / "processors" / fname)]
        )
        assert res.exit_code == 0, res.output

    # Noisy Bell-state CLI run with processor + noise-profile
    noisy_res = runner.invoke(
        app,
        [
            "experiment",
            "run",
            "bell-state",
            "--processor",
            str(REPO_ROOT / "configs" / "processors" / "ideal-2q.yaml"),
            "--noise-profile",
            str(REPO_ROOT / "configs" / "noise" / "depolarizing-low.yaml"),
            "--backend",
            "aer",
            "--shots",
            "512",
            "--seed",
            "42",
        ],
    )
    assert noisy_res.exit_code == 0, noisy_res.output
    assert "Entanglement:  unavailable" in noisy_res.output
