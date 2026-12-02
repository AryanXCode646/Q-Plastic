# Simulation Backends

Q-Plastic provides two local CPU-based simulation backends:

## 1. NumPy Reference Backend (`reference`)

- Implemented in `src/qplastic/backends/reference_backend.py`.
- Ideal pure-state simulation only (rejects noisy execution).
- Applies compact `2x2` and `4x4` `GateOp.local_matrix` operators directly to a `(2,)*n` state tensor via `np.tensordot` and `np.moveaxis`.
- Capped at `MAX_REFERENCE_QUBITS = 8` for fast small-system verification.

## 2. Qiskit Aer Backend (`aer`)

- Implemented in `src/qplastic/backends/aer_backend.py`.
- **Ideal execution (`execute_circuit`):** Uses `AerSimulator(method="statevector")`, saves the pre-measurement statevector, measures all qubits, and converts bitstrings, statevectors, and counts to Q-Plastic's canonical big-endian order.
- **Noisy execution (`execute_noisy_circuit`):** Uses `AerSimulator(method="density_matrix", noise_model=...)`, transpiles with `optimization_level=0`, records `transpiled_gate_counts`, saves and validates the pre-measurement density matrix (`validate_density_matrix`), and samples measurement counts.
- Both entry points enforce `check_memory` before allocating simulator state.
