# Q-Plastic Baseline Audit (Phase Zero)

> Historical audit record. Its findings, scores, and command results describe the dated baseline below; they are not a current assessment of `main`.

**Audit Date:** 2026-12-02  
**Workspace:** `/home/aryan/ml_workspace/Q-Plastic`  
**Starting Commit:** `95c117db39a508c4fcdbbcbc1a8d6054a3255128` (`feat: implement Q-Plastic VQP 0.1 two-qubit virtual quantum processor`)  
**Starting Branch:** `main` (branched to `feat/vqp-0.2-processor-noise` preserving all local work)  
**Remote URL:** `https://github.com/AryanXCode646/Q-Plastic.git` (verified via `git remote -v` and `git ls-remote origin`)

---

## 1. Environment & Baseline Verification

| Check | Command | Exit Code | Observed Result |
|---|---|---:|---|
| Python version | `python --version` | 0 | `Python 3.14.10` (`venv/bin/python`) |
| Dependency consistency | `python -m pip check` | 0 | `No broken requirements found.` |
| Package import | `python -c "import qplastic"` | 0 | Imported from `src/qplastic/__init__.py` (`0.2.0`) |
| Test suite | `python -m pytest -q` | 0 | `55 passed` |
| Ruff lint | `ruff check .` | 1 | 5 errors (4x `F401`, 1x `I001`) |
| Ruff format | `ruff format --check .` | 0 | `38 files already formatted` |
| Mypy type check | `mypy src` | 1 | 3 errors in 3 files (`noise/config.py`, `processor/service.py`, `experiments/runner.py`) |
| CLI help | `qplastic --help` | 0 | Displayed VQP 0.2 help (`doctor`, `experiment`, `processor`) |
| CLI doctor | `qplastic doctor` | 0 | `Available RAM: 3618.1 MiB`; `2-qubit Bell-state self-check (Aer vs NumPy): PASS` |

### Initial Working-Tree Status
At audit start, `main` had uncommitted VQP 0.2 changes:
- Modified (8 files): `pyproject.toml`, `src/qplastic/backends/aer_backend.py`, `src/qplastic/backends/reference_backend.py`, `src/qplastic/cli/app.py`, `src/qplastic/core/resource_limits.py`, `src/qplastic/experiments/definitions.py`, `src/qplastic/experiments/runner.py`, `src/qplastic/quantum/circuits.py`
- Untracked: `.github/`, `configs/`, `src/qplastic/noise/`, `src/qplastic/processor/`, `tests/test_noise.py`, `tests/test_processor.py`, `tests/test_vqp02_integration_and_cli.py`

---

## 2. Categorized Baseline Findings

### CONFIRMED DEFECT
1. **Lint & Type-Check Failures:**
   - `ruff check .` fails with 5 errors (`aer_backend.py:12`, `noise/models.py:6`, `processor/topology.py:8,12`, `tests/test_vqp02_integration_and_cli.py:6`).
   - `mypy src` fails with 3 errors (`noise/config.py:122`, `processor/service.py:75`, `experiments/runner.py:236`).
2. **Mutable Gate Arrays & Missing Gate Parameter Validation (`src/qplastic/quantum/gates.py`, `circuits.py`):**
   - Module-level gate arrays (`I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `CNOT`, `CZ`, `SWAP`) are writable; `circuits.py` stores references to them in `GateOp.local_matrix`.
   - `rotation_x`, `rotation_y`, `rotation_z`, and `build_circuit` do not reject `NaN`/`Inf` parameters.
   - `_validate_qubit` and `build_circuit` accept `bool` (`True`/`False`) as `int`.
3. **Unchecked Dense Allocation in `GateOp.matrix` (`src/qplastic/quantum/circuits.py:85-93`):**
   - `GateOp.matrix` constructs full `2^n x 2^n` dense matrices without any memory preflight check.
4. **Numerical Validation Gaps (`src/qplastic/quantum/states.py`):**
   - `normalize`, `is_normalized`, `state_equal`, `probability_distribution`, `expectation_value`, `purity` do not reject `NaN`/`Inf` inputs or invalid negative tolerances.
   - `expectation_value` does not verify Hermiticity of `operator` and silently discards imaginary components.
   - `zero_state` and `basis_state` lack `check_memory` preflight and `bool` rejection.
5. **Missing Memory Preflight on Low-Level Backend APIs (`src/qplastic/backends/aer_backend.py`):**
   - `execute_circuit` and `execute_noisy_circuit` do not call `check_memory` before invoking `AerSimulator`.
6. **Missing Required Processor Configs:**
   - `configs/processors/` contains `ideal-2q.yaml`, `linear-3q.yaml`, `ring-4q.yaml`, but is missing `fully-connected-4q.yaml` and `custom-processor.yaml`.
7. **Incomplete Experiment Record Metadata (`src/qplastic/experiments/runner.py`):**
   - Persisted JSON records omit `circuit_specification` (exact gates, targets, params), `density_validation` from `NoisyExecutionResult`, and explicit mixed-state entanglement availability status.
8. **Missing Documentation Files:**
   - Only `README.md`, `docs/architecture.md`, and `docs/mathematical_conventions.md` exist; 8 required VQP 0.2 docs and `docs/review/final-engineering-audit.md` are missing.

### ARCHITECTURAL RISK
1. **Unused Runtime Dependency (`pyproject.toml:22`):** `matplotlib>=3.8` is listed in runtime `dependencies`; usage in `src/` must be audited.
2. **CI Python Matrix (`.github/workflows/ci.yml`):** Lists Python `3.12` and `3.13`, whereas local verification runs on `3.14.10`; no lock file exists.

### ALREADY CORRECT
1. **Compact `GateOp` Local Matrices (`src/qplastic/quantum/circuits.py`):** `GateOp` already stores `2x2` / `4x4` `local_matrix` and avoids allocating `2^n x 2^n` matrices during `build_circuit`.
2. **Local NumPy Statevector Evolution (`src/qplastic/backends/reference_backend.py`):** Uses `np.tensordot` + `np.moveaxis` directly on `(2,)*n` tensors.
3. **Aer Noise & Density-Matrix Execution (`src/qplastic/backends/aer_backend.py`, `src/qplastic/noise/`):** Uses `AerSimulator(method="density_matrix")`, `transpile(..., optimization_level=0)`, and `validate_density_matrix`.
4. **Processor Config & Validation (`src/qplastic/processor/`):** Uses `yaml.safe_load`, Pydantic `extra="forbid"`, directed/undirected coupling checks, and `ProcessorService`.
5. **Atomic JSON Persistence (`src/qplastic/experiments/runner.py`):** Uses `tempfile.mkstemp` + `os.replace` and preserves VQP 0.1 compatibility.
