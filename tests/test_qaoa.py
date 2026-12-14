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
