# Q-Plastic VQP 0.1 Architecture

## Implemented Modules

- `src/qplastic/core/config.py`: Project root path resolution and optional JSON config loading.
- `src/qplastic/core/resource_limits.py`: Pre-execution RAM availability check (`psutil` with `/proc/meminfo` fallback) and memory estimation for `statevector` (`16 * 2^n` bytes) and `density` (`16 * 4^n` bytes).
- `src/qplastic/quantum/gates.py`: Explicit NumPy `complex128` matrices for `I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX`, `RY`, `RZ`, `CNOT`, `CZ`, `SWAP`.
- `src/qplastic/quantum/states.py`: Statevector construction (`zero_state`, `basis_state`), `tensor_product`, `normalize`, `is_normalized`, `state_equal` (global-phase-aware), `probability_distribution`, `probability_dict`, `expectation_value`, `reduced_density_matrix_two_qubit`, `purity`, and `concurrence_two_qubit`.
- `src/qplastic/quantum/circuits.py`: Declarative circuit builder (`build_circuit`) producing validated `GateOp` objects with full-space NumPy operators.
- `src/qplastic/backends/reference_backend.py`: Pure NumPy sequential matrix-vector evaluator (`execute_reference`, capped at `8` qubits) for independent verification.
- `src/qplastic/backends/aer_backend.py`: Local Qiskit Aer (`AerSimulator(method="statevector")`) adapter (`execute_circuit`), converting Qiskit little-endian bitstrings and statevectors into Q-Plastic's canonical big-endian logical qubit ordering.
- `src/qplastic/experiments/definitions.py`: Circuit definitions and analytical expectations for `superposition` and `bell-state`.
- `src/qplastic/experiments/runner.py`: Experiment execution, NumPy vs Aer cross-validation, entanglement/observable analysis, and atomic JSON persistence under `results/`.
- `src/qplastic/cli/app.py`: Typer CLI exposing `doctor` and `experiment {run,list,show}`.
