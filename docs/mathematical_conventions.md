# Mathematical Conventions (VQP 0.1)

## Qubit and Bitstring Ordering

Q-Plastic uses **canonical big-endian logical qubit ordering**:

- A multi-qubit basis state is ordered as `|q_0 q_1 ... q_{n-1}>`, where `q_0` is the most significant bit (leftmost Kronecker factor in `np.kron`).
- In a 2-qubit system:
  - `|00>` = index `0` (`[1, 0, 0, 0]`)
  - `|01>` = index `1` (`[0, 1, 0, 0]`, `q_0 = 0, q_1 = 1`)
  - `|10>` = index `2` (`[0, 0, 1, 0]`, `q_0 = 1, q_1 = 0`)
  - `|11>` = index `3` (`[0, 0, 0, 1]`)

### Qiskit Aer Adapter Conversion

Qiskit uses little-endian ordering `|q_{n-1} ... q_1 q_0>`. At the `aer_backend.py` boundary:
- Measurement bitstring keys returned by Qiskit (`c_{n-1}...c_0`) are reversed (`bitstr[::-1]`) so index `0` of the string corresponds to logical qubit `q_0`.
- Statevector amplitudes returned by Qiskit are bit-reversed across `n_qubits` bits so index `i` matches `|q_0 ... q_{n-1}>`.

## State Comparison and Entanglement

- **Global-phase equality:** Two pure states `|psi>` and `|phi>` are equal if `|psi> = e^{i\theta} |phi>` within tolerance (`atol = 1e-9`).
- **Entanglement (2-qubit pure states):** Verified using Wootters concurrence `C = 2 |a_{00}a_{11} - a_{01}a_{10}|` and reduced-state purity `Tr(rho_0^2)`, never inferred from classical measurement correlations alone.
- **ZZ Correlation:** `C_ZZ = E[Z_0 Z_1] - E[Z_0] E[Z_1]`, where `Z|0> = +|0>` and `Z|1> = -|1>`.
