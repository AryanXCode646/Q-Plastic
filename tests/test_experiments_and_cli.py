"""Categories J & K: Experiment persistence and CLI tests."""

import pathlib

import pytest
from typer.testing import CliRunner

from qplastic.cli.app import app
from qplastic.experiments.runner import list_experiments, run_experiment, show_experiment


def test_experiment_persistence_and_retrieval(tmp_path: pathlib.Path) -> None:
    rec1 = run_experiment("superposition", backend="aer", shots=512, seed=42, results_dir=tmp_path)
    rec2 = run_experiment("bell-state", backend="reference", results_dir=tmp_path)

    assert rec1["metadata"]["experiment_id"] != rec2["metadata"]["experiment_id"]
    assert rec1["metadata"]["status"] == "completed"
    assert rec1["result"]["matches_reference_state"] is True
    assert rec2["result"]["entanglement"]["is_entangled"] is True
    assert abs(rec2["result"]["entanglement"]["concurrence"] - 1.0) < 1e-9

    listed = list_experiments(results_dir=tmp_path)
    assert len(listed) == 2

    loaded = show_experiment(rec1["metadata"]["experiment_id"], results_dir=tmp_path)
    assert loaded["metadata"]["experiment"] == "superposition"
    assert sum(loaded["result"]["counts"].values()) == 512

    with pytest.raises(FileNotFoundError):
        show_experiment("nonexistent-id", results_dir=tmp_path)


def test_cli_commands() -> None:
    runner = CliRunner()

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "doctor" in res_help.output
    assert "experiment" in res_help.output

    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0
    assert "2-qubit Bell-state self-check (Aer vs NumPy): PASS" in res_doc.output

    res_bad = runner.invoke(app, ["experiment", "run", "nonexistent"])
    assert res_bad.exit_code == 1
