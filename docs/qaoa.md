# QAOA MaxCut workload

Run a small unweighted graph workload with, for example:

```sh
qplastic workload qaoa-maxcut --qubits 3 --edge 0,1 --edge 1,2 --edge 0,2 --depth 1 --seed 12
```

The implementation prepares $|+\rangle^{\otimes n}$, applies $p$ cost and mixer layers, and optimizes the expected unweighted cut value with SciPy COBYLA. For every edge $(i,j)$ the cost term is $C_{ij}=(I-Z_iZ_j)/2$; its unitary is implemented up to a global phase by `CNOT(i,j) RZ(-gamma) CNOT(i,j)`. The mixer is $\prod_i RX_i(2\beta)$. A seeded NumPy generator initializes angles. The CLI and reference simulator support up to 8 qubits. Although exact classical enumeration itself is feasible up to 12, the workload uses the same 8-qubit cap as its simulator.

The saved JSON contains graph, depth, optimizer settings and status, optimized angles, expected cut, exact classical maximum, and the best cut among basis outcomes with probability greater than the recorded `1e-12` reporting threshold. Approximation ratio is the expected cut divided by the exact maximum; finite-shot sampling can make it exceed one. This is a small classical simulation workload; it is not evidence of quantum advantage. Optimizer success is recorded separately from the result and must be inspected.

Finite-shot objective evaluation is optional: add `--shots 4096` to sample each objective value from its exact statevector distribution. The same seeded generator controls initialization, optimizer objective samples, and the final estimate. `expected_cut` and `expected_cut_standard_error` then describe the final shot estimate; `exact_statevector_expected_cut_at_parameters` and `exact_statevector_approximation_ratio` record exact metrics at the selected parameters. Exact objective evaluation remains the default when `--shots` is omitted. This sampling model includes measurement shot noise only, without device noise.
