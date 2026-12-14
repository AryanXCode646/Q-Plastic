import json

import numpy as np
import pytest

from qplastic.experiments.vqe import ising_hamiltonian, run_vqe_ising


def test_vqe_ising_compares_to_exact_ground_state_and_persists(tmp_path) -> None:
    first = run_vqe_ising(2, [(0, 1)], layers=2, seed=19, maxiter=90, results_dir=tmp_path)
    second = run_vqe_ising(2, [(0, 1)], layers=2, seed=19, maxiter=90, results_dir=tmp_path)
    assert first["exact_ground_energy"] == pytest.approx(-np.sqrt(5))
    assert first["variational_energy"] >= first["exact_ground_energy"] - 1e-10
    assert 0 <= first["ground_subspace_fidelity"] <= 1 + 1e-10
    assert first["parameters"] == second["parameters"]
    with open(first["artifact_path"], encoding="utf-8") as handle:
        assert json.load(handle)["workload"] == "vqe_transverse_field_ising"


def test_ising_hamiltonian_rejects_invalid_edges() -> None:
    with pytest.raises(ValueError, match="Duplicate Ising edge"):
        ising_hamiltonian(2, [(0, 1), (1, 0)], coupling=1, field=1)
    with pytest.raises(ValueError, match="Invalid Ising edge"):
        ising_hamiltonian(2, [(0, 2)], coupling=1, field=1)
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        run_vqe_ising(1, [], shots=True)
    with pytest.raises(ValueError, match="non-negative integer"):
        run_vqe_ising(1, [], seed=True)


def test_vqe_shot_mode_reports_per_term_uncertainty_and_exact_energy(tmp_path) -> None:
    first = run_vqe_ising(
        2, [(0, 1)], layers=1, seed=21, maxiter=12, shots=256, results_dir=tmp_path
    )
    second = run_vqe_ising(
        2, [(0, 1)], layers=1, seed=21, maxiter=12, shots=256, results_dir=tmp_path
    )
    assert first["variational_energy"] == second["variational_energy"]
    assert first["energy_standard_error"] == second["energy_standard_error"]
    assert first["final_evaluation_shots_per_pauli_term"] == 256
    assert first["energy_standard_error"] >= 0
    assert first["exact_statevector_energy_at_parameters"] >= first["exact_ground_energy"] - 1e-10
    assert first["exact_statevector_energy_error"] >= -1e-10
