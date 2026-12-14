# VQE transverse-field Ising workload

Example:

```sh
qplastic workload vqe-ising --qubits 2 --edge 0,1 --coupling 1 --field 1 --layers 2 --seed 19
```

This is a fully specified synthetic Hamiltonian $H=-J\sum_{(i,j)} Z_iZ_j-h\sum_i X_i$, not a molecular model or measured device workload. The variational ansatz uses repeated per-qubit `RY` and `RZ` rotations followed by a nearest-neighbor `CNOT` chain. COBYLA minimizes the statevector expectation. The exact reference is the lowest eigenvalue from dense diagonalization of the full $2^n\times2^n$ Hermitian Hamiltonian; the maximum supported size is 8 qubits. Ground-subspace fidelity projects onto all eigenvectors within $10^{-9}$ of the exact minimum, so degeneracy is handled explicitly.

The JSON record includes the Hamiltonian parameters, ansatz, seed, optimizer status, energy error, ground-subspace fidelity, and exact solver. VQE optimization is nonconvex and finite-iteration results can remain above the exact ground energy. This classical workload does not establish quantum advantage.

Finite-shot Pauli-term estimation is opt-in with `--shots 4096`. Each Hamiltonian Pauli term is sampled independently with that many shots during every optimizer objective evaluation and again for the final energy. `variational_energy` is the sampled final energy and `energy_standard_error` is propagated from the independent term variances; `exact_statevector_energy_at_parameters` and `exact_statevector_energy_error` retain the exact expectation and its error at the selected parameters. The reported `energy_error` is based on the sampled estimate in shot mode, so it can be negative by statistical fluctuation even though the exact statevector value obeys the variational bound. This option models measurement shot noise only, without processor noise; omit `--shots` for exact statevector objective evaluation.
