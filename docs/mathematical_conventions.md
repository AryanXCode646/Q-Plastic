# Mathematical Conventions

## Qubit Ordering

Q-Plastic uses **canonical big-endian logical qubit ordering**:

$$|q_0 q_1 \ldots q_{n-1}\rangle$$

where `q0` is the most significant qubit (leftmost Kronecker factor).

- Bitstring `"10"` denotes $q_0 = 1, q_1 = 0$ (index `2` in a 4-element statevector).
- Qiskit Aer returns little-endian statevectors, density matrices, and count bitstrings (`|q_{n-1}...q_0>`). `aer_backend.py` explicitly reverses bitstrings (`bitstr[::-1]`) and bit-permutes statevectors and density matrices into canonical big-endian order.

## Gate Definitions

All single-qubit gates (`I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX(theta)`, `RY(theta)`, `RZ(theta)`) are $2 \times 2$ unitary matrices in `src/qplastic/quantum/gates.py`.

Two-qubit gates (`CNOT`, `CZ`, `SWAP`) are $4 \times 4$ matrices in local subsystem order `(q_first, q_second)`:

- `CNOT(control=a, target=b)`: `targets = (a, b)`, where `a` is control and `b` is target.
- `CZ(a, b)`: symmetric controlled-Z.
- `SWAP(a, b)`: symmetric swap of qubits `a` and `b`.

## Expectation Values & Density Matrices

- `expectation_value(state, operator, atol=1e-9)` computes $\langle\psi|O|\psi\rangle$ and requires a normalized 1D `state`, finite arrays, and a Hermitian `operator` ($\|O - O^\dagger\|_\infty \le \text{atol}$).
- `validate_density_matrix(rho, tol=1e-8)` verifies:
  1. Shape $(2^n, 2^n)$ with finite entries.
  2. Trace normalization: $|\operatorname{Tr}(\rho) - 1| \le \text{tol}$.
  3. Hermiticity: $\max |\rho - \rho^\dagger| \le \text{tol}$.
  4. Positive semidefiniteness: $\lambda_{\min}((\rho + \rho^\dagger)/2) \ge -\text{tol}$.

## Entanglement

- For **pure 2-qubit states**, `concurrence_two_qubit` computes Wootters' pure-state concurrence $C(\psi) = 2|a_{00}a_{11} - a_{01}a_{10}| \in [0, 1]$ and `reduced_density_matrix_two_qubit` computes the partial trace.
- For **mixed states** produced by noisy simulations, pure-state concurrence is **not** valid and is explicitly reported as unavailable (`entanglement.available = false`).
