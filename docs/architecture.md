# Q-Plastic Architecture (VQP 0.2.2 baseline plus VQP 0.3 development)

## Overview

Q-Plastic is organized as a Python `src/`-layout package (`src/qplastic/`) with clear separation between quantum primitives, virtual processor configuration/validation, noise modelling, simulation backends, experiment orchestration, and CLI presentation.

## Package Structure

- `src/qplastic/quantum/`:
  - `gates.py`: Immutable (`write=False`) single-qubit (`2x2`) and two-qubit (`4x4`) gate matrices and validated rotation constructors (`rotation_x`, `rotation_y`, `rotation_z`).
  - `circuits.py`: `GateOp` compact gate representation (`local_matrix`, `targets`, `params`, `n_qubits`) and `build_circuit`. Full `2^n x 2^n` matrices are only computed on demand via `GateOp.matrix` after a `check_memory(..., method="density")` preflight.
  - `states.py`: Pure-state utilities (`zero_state`, `basis_state`, `tensor_product`, `normalize`, `is_normalized`, `state_equal`, `probability_distribution`, `probability_dict`, `expectation_value`, `reduced_density_matrix_two_qubit`, `purity`, `concurrence_two_qubit`) with finite-value, shape, and Hermiticity checks.
- `src/qplastic/core/`:
  - `config.py`: Workspace root resolution.
  - `resource_limits.py`: Memory estimators (`estimate_memory`, `estimate_total_footprint`), Linux cgroup v2/v1-aware memory detection, validated conservative fallback policy (`QPLASTIC_FALLBACK_MEMORY_MB`, default 512 MiB), preflight guards (`check_memory`, `check_array_allocation`), `get_memory_diagnostics()`, and process RSS inspection (`get_process_rss_bytes`).
- `src/qplastic/processor/`:
  - `config.py`: Pydantic v2 schema (`ProcessorConfig`) with sparse heterogeneous device properties, per-gate calibration overrides, quantitative provenance, `yaml.safe_load`, `extra="forbid"`, and SHA-256 config hashing.
  - `topology.py`: `line`, `ring`, `fully_connected`, and `custom` coupling generators (`apply_topology`).
  - `validation.py`: Circuit gate-set, qubit-count, and directed/undirected coupling validation (`validate_circuit`, `validate_execution_limits`).
  - `compiler.py`: SWAP routing, final layout reporting, declared-duration ASAP scheduling over qubit, coupler, and optional shared control-group resources, and exhaustive small-system basis-state equivalence verification.
  - `calibration.py`: versioned calibration JSON/YAML validation, explicitly mapped CSV import with declared unit conversion, and completeness/provenance summaries.
  - `design_space.py`: single-device assessment, common-circuit candidate comparison, and explicit one-parameter sensitivity sweeps with independent ideal simulation, device-derived noisy Aer simulation, logical measurement remapping, and schema-versioned reports.
  - `service.py`: `ProcessorService` orchestrating configuration, topology, circuit validation, memory preflight, and backend execution.
- `src/qplastic/noise/`:
  - `config.py`: Pydantic v2 schema (`NoiseConfig`) with provenance labels and parameter bounds.
  - `models.py`: Analytical 1-qubit channel references (`analytical_depolarizing_1q`, `analytical_amplitude_damping_1q`, `analytical_phase_damping_1q`), `readout_assignment_matrix`, and `density_matrix_summary`.
  - `validation.py`: `validate_noise_config` and `validate_density_matrix` (trace, Hermiticity, PSD).
  - `aer_adapter.py`: `build_aer_noise_model` translating `NoiseConfig` into a Qiskit Aer `NoiseModel` in `composition_order`.
  - `aer_adapter.py`: also builds per-qubit/per-edge/per-gate channels from explicit device-model characteristics; missing quantities are reported, not imputed.
- `src/qplastic/backends/`:
  - `reference_backend.py`: Pure NumPy local-tensor contraction simulator (`np.tensordot` + `np.moveaxis`, capped at `MAX_REFERENCE_QUBITS = 8`).
  - `aer_backend.py`: Qiskit Aer `statevector` (`execute_circuit`) and `density_matrix` (`execute_noisy_circuit`, `execute_noisy_circuit_state`) executors with big-endian bit-order conversion and `check_memory` preflight.
- `src/qplastic/experiments/`:
  - `definitions.py`: Predefined circuits (`superposition`, `bell-state`, `excited-state`, `ground-state`, `ghz-3q`) and analytical expectations.
  - `runner.py`: `run_experiment`, `list_experiments`, `show_experiment` with atomic JSON persistence (`tempfile.mkstemp` + `os.replace`).
  - `qaoa.py` and `vqe.py`: reproducible small-system optimization workloads with exact classical references.
- `src/qplastic/cli/`:
  - `app.py`: Typer commands: `doctor`; `processor validate|characterize|compare-calibration|inspect`; `circuit validate|compile|assess|run`; `experiment run|list|show|replay`; and `workload qaoa-maxcut|vqe-ising|compare-circuit|sensitivity`.
