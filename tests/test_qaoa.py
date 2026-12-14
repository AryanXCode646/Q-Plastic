import json

import pytest

from qplastic.experiments.qaoa import maxcut_circuit, run_qaoa_maxcut


def test_qaoa_maxcut_records_exact_reference_and_reproducible_parameters(tmp_path) -> None:
    first = run_qaoa_maxcut(3, [(0, 1), (1, 2), (0, 2)], seed=12, maxiter=60, results_dir=tmp_path)
    second = run_qaoa_maxcut(3, [(0, 1), (1, 2), (0, 2)], seed=12, maxiter=60, results_dir=tmp_path)
    assert first["exact_classical_maxcut"] == 2
    assert 0 <= first["expected_cut"] <= 2
    assert first["gammas"] == second["gammas"]
    assert first["betas"] == second["betas"]
    assert json.loads(open(first["artifact_path"], encoding="utf-8").read())["seed"] == 12
    assert len(maxcut_circuit(3, [(0, 1)], [0.4], [0.2])) == 3 + 3 + 3


def test_qaoa_rejects_invalid_graphs() -> None:
    with pytest.raises(ValueError, match="Duplicate graph edge"):
        run_qaoa_maxcut(2, [(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="Invalid graph edge"):
        run_qaoa_maxcut(2, [(0, 2)])
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        run_qaoa_maxcut(2, [(0, 1)], shots=0)
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        run_qaoa_maxcut(2, [(0, 1)], seed=True)
    with pytest.raises(ValueError, match="between 1 and 8 qubits"):
        maxcut_circuit(9, [(0, 1)], [0.2], [0.3])


def test_qaoa_shot_mode_is_seeded_and_reports_sampling_error(tmp_path) -> None:
    first = run_qaoa_maxcut(
        3, [(0, 1), (1, 2)], seed=13, maxiter=12, shots=256, results_dir=tmp_path
    )
    second = run_qaoa_maxcut(
        3, [(0, 1), (1, 2)], seed=13, maxiter=12, shots=256, results_dir=tmp_path
    )
    assert first["expected_cut"] == second["expected_cut"]
    assert first["expected_cut_standard_error"] == second["expected_cut_standard_error"]
    assert first["final_evaluation_shots"] == 256
    assert first["expected_cut_standard_error"] >= 0
    assert 0 <= first["exact_statevector_expected_cut_at_parameters"] <= 2
