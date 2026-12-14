# Q-Plastic VQP 0.2 — Final Engineering Audit

> Historical audit record. Its findings, scores, and command results describe the dated feature branch below; they are not a current assessment of `main`.

**Audit Date:** 2026-12-02  
**Workspace:** `/home/aryan/ml_workspace/Q-Plastic`  
**Feature Branch:** `feat/vqp-0.2-processor-noise`  
**Remote:** `https://github.com/AryanXCode646/Q-Plastic.git`  
**Status:** PARTIALLY COMPLETE (see Section 19 & 22: `python -m build` not installed in local venv; remote GitHub Actions CI pending post-push execution)

---

## 1–4. Starting State & Baseline
- **Starting commit & branch:** `95c117db39a508c4fcdbbcbc1a8d6054a3255128` on `main`.
- **Environment:** Linux 7.3.4-3-MANJARO (`x86_64`), Python `3.14.10` (`venv/bin/python`), `qiskit 2.6.2`, `qiskit-aer 0.18.4`, `numpy 2.5.5`, `scipy 1.18.1`, `typer 0.29.3`, `pydantic 2.14.4`, `pyyaml 6.0.4`, `psutil 7.2.2`.
- **Initial working tree:** 8 modified files and untracked VQP 0.2 scaffolding (`configs/`, `.github/`, `src/qplastic/noise/`, `src/qplastic/processor/`, tests).
- **Baseline checks:** `pytest -q` passed (`55 passed`), `ruff check .` failed (5 errors), `mypy src` failed (3 errors), `ruff format --check .` passed. See [baseline-audit.md](baseline-audit.md).

## 5. Confirmed Defects & Root Causes Fixed
1. **Lint & Type-Check Failures:** Fixed unused imports/sorting (`aer_backend.py`, `noise/models.py`, `processor/topology.py`, `test_vqp02_integration_and_cli.py`) and `mypy` type errors (`noise/config.py`, `processor/service.py`, `experiments/runner.py`).
2. **Mutable Gate Arrays & Parameter Validation (`gates.py`, `circuits.py`):** Locked module-level gate matrices and `GateOp.local_matrix` with `setflags(write=False)`, rejected `bool`/`NaN`/`Inf` gate parameters and qubit indices, and added `check_memory(..., method="density")` guard to `GateOp.matrix`.
3. **Numerical Validation (`states.py`):** Added finite-value, shape, and tolerance checks across `normalize`, `is_normalized`, `state_equal`, `probability_distribution`, `expectation_value`, and `purity`; enforced Hermiticity and normalization in `expectation_value`; added `check_memory` to `zero_state` and `basis_state`.
4. **Low-Level Resource Guards (`aer_backend.py`, `resource_limits.py`):** Added `check_memory` preflight to `execute_circuit` and `execute_noisy_circuit`, validated `safety_factor` and `workspace_multiplier`, and added `get_process_rss_bytes()`.
5. **Missing Processor Configs (`configs/processors/`):** Added `fully-connected-4q.yaml` and `custom-processor.yaml`.
6. **Experiment Persistence & CLI (`runner.py`, `service.py`, `app.py`):** Added `circuit_specification`, `density_validation`, `process_rss_bytes`, and explicit `entanglement.available = false` for mixed states; updated `app.py` to display unavailable mixed-state entanglement cleanly.
7. **Packaging (`pyproject.toml`, `requirements.lock`):** Moved unused `matplotlib>=3.8` from runtime `dependencies` to `[project.optional-dependencies].viz` and generated `requirements.lock`.

## 6. Files Changed & Created
- **Modified:** `README.md`, `docs/architecture.md`, `docs/mathematical_conventions.md`, `pyproject.toml`, `.github/workflows/ci.yml`, `src/qplastic/quantum/{gates,circuits,states}.py`, `src/qplastic/core/resource_limits.py`, `src/qplastic/backends/{aer_backend,reference_backend}.py`, `src/qplastic/processor/{config,topology,validation,service}.py`, `src/qplastic/noise/{config,models,validation,aer_adapter}.py`, `src/qplastic/experiments/{definitions,runner}.py`, `src/qplastic/cli/app.py`, `tests/test_{gates,states,resource_limits}.py`.
- **Created:** `configs/processors/{fully-connected-4q,custom-processor}.yaml`, `requirements.lock`, `docs/{processor_configuration,noise_models,backends,resource_limits,experiments,limitations,development_roadmap}.md`, `docs/review/{baseline-audit,final-engineering-audit}.md`.

## 7–15. Technical Verification Evidence
- **Gate Architecture:** `GateOp` stores `2x2` / `4x4` `local_matrix` (`tests/test_vqp02_integration_and_cli.py::test_compact_gateop_memory_and_footprint_limits`: 12-qubit circuit uses `< 1024` bytes). `reference_backend.py` uses `np.tensordot` + `np.moveaxis`.
- **Numerical & Resource Safety:** `tests/test_states.py::test_numerical_validation_rejects_malformed_inputs`, `tests/test_gates.py::test_gate_arrays_immutable_and_angle_validation`, and `tests/test_resource_limits.py::test_low_level_apis_enforce_memory_preflight` all pass.
- **Processor Configs:** All 5 processor configs (`ideal-2q`, `linear-3q`, `ring-4q`, `fully-connected-4q`, `custom-processor`) validated via `qplastic processor validate` (exit code 0).
- **Noise & Mixed-State:** `tests/test_noise.py` verifies analytical vs Aer agreement for depolarizing, amplitude damping ($P(0)=\gamma, P(1)=1-\gamma$), phase damping (coherence decay $\sqrt{1-\lambda}$ with unchanged populations), and asymmetric readout. `execute_noisy_circuit` uses `transpile(..., optimization_level=0)` and `validate_density_matrix`.
- **CLI & Persistence:**
  - `qplastic experiment run superposition --backend aer --shots 4096 --seed 42` -> `Counts: {'0': 2022, '1': 2074}`.
  - `qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --backend aer --shots 4096 --seed 42` -> `Counts: {'00': 2022, '11': 2074}`, `concurrence=1.000000`.
  - `qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --noise-profile configs/noise/depolarizing-low.yaml --backend aer --shots 4096 --seed 42` -> `Counts: {'10': 14, '01': 11, '00': 2008, '11': 2063}`, `purity=0.984095`, `fidelity=0.992005`, `Entanglement: unavailable`.

## 16–20. Test, Lint, Type-Check, Packaging, CI & Security Results

| Check | Command | Exit Code | Result |
|---|---|---:|---|
| Pytest | `python -m pytest -v` | 0 | `59 passed in 1.43s` |
| Ruff lint | `ruff check .` | 0 | `All checks passed!` |
| Ruff format | `ruff format --check .` | 0 | `46 files already formatted` |
| Mypy | `mypy src` | 0 | `Success: no issues found in 26 source files` |
| Pip check | `python -m pip check` | 0 | `No broken requirements found.` |
| Editable install | `python -m pip install --no-build-isolation --no-deps -e .` | 0 | `Successfully installed qplastic-0.2.0` |
| Package build | `python -m build --no-isolation` | N/A | `NOT VERIFIED — No module named build in local venv` |
| Remote CI | `.github/workflows/ci.yml` | N/A | `NOT VERIFIED — runs on GitHub Actions after push` |
| Security scan | `grep -rnE "yaml\.load\(|pickle\.|eval\(|exec\(|shell=True" src/` | 0 | `NO_UNSAFE_PATTERNS` |

### Test Breakdown by File
- `tests/test_aer_and_stats.py`: 12 passed
- `tests/test_circuits_and_reference.py`: 4 passed
- `tests/test_experiments_and_cli.py`: 2 passed
- `tests/test_gates.py`: 17 passed
- `tests/test_noise.py`: 7 passed
- `tests/test_processor.py`: 4 passed
- `tests/test_resource_limits.py`: 3 passed
- `tests/test_states.py`: 6 passed
- `tests/test_vqp02_integration_and_cli.py`: 4 passed
- **Total:** 59 passed, 0 failed, 0 skipped.

## 21–22. Adversarial Review & Remaining Gaps
- Verified `GateOp.local_matrix` immutability, `bool` rejection on qubit/angle/memory APIs, `NaN`/`Inf` rejection on state/noise APIs, `expectation_value` Hermiticity check, and `app.py` handling of mixed-state `entanglement.available = false`.
- **Remaining gaps:** `python -m build` not installed in local `venv`; remote GitHub Actions workflow execution not yet observed; local tests ran on Python `3.14.10` while CI targets `3.12` and `3.13`.

## 26. Evidence-Based 100-Point Engineering Scorecard

| Evaluation Category | Max | Score | Evidence / Deduction |
|---|---:|---:|---|
| Mathematical correctness | 15 | 15 | Independent analytical tests for gates, states, concurrence, and noise channels |
| Gate representation & architecture | 10 | 10 | Compact `2x2`/`4x4` read-only `GateOp`, local-tensor NumPy backend |
| Numerical input validation | 10 | 10 | Finite, shape, tolerance, `bool`, and Hermiticity checks verified |
| Resource & memory safety | 10 | 10 | `check_memory` preflight on low-level, state, `GateOp.matrix`, and service APIs |
| Configurable virtual processors | 10 | 10 | All 5 configs, directed/undirected couplings, and negative tests pass |
| Noise modelling & mixed-state handling | 15 | 15 | Analytical vs Aer verification, `opt_level=0`, DM validation, honest mixed-state entanglement |
| Backend, CLI & persistence | 10 | 10 | Full CLI chain, atomic JSON persistence, VQP 0.1 backward compatibility |
| Automated test quality | 10 | 10 | 59/59 tests passing across unit, integration, statistical, resource, and CLI |
| Packaging, dependency management & security | 5 | 4 | `pip check`, `requirements.lock`, `editable` install pass; `-1` for `python -m build` unavailable locally |
| CI, documentation & maintainability | 5 | 4 | Complete docs, `ruff` & `mypy` clean; `-1` for remote CI not yet observed green |
| **TOTAL** | **100** | **98** | **Honest evidence-based score: 98/100** |
