# QAOA MaxCut workload

Run a small unweighted graph workload with, for example:

```sh
qplastic workload qaoa-maxcut --qubits 3 --edge 0,1 --edge 1,2 --edge 0,2 --depth 1 --seed 12
```

The implementation prepares $|+\rangle^{\otimes n}$, applies $p$ cost and mixer layers, and optimizes the expected unweighted cut value with SciPy COBYLA. For every edge $(i,j)$ the cost term is $C_{ij}=(I-Z_iZ_j)/2$; its unitary is implemented up to a global phase by `CNOT(i,j) RZ(-gamma) CNOT(i,j)`. The mixer is $\prod_i RX_i(2\beta)$. A seeded NumPy generator initializes angles. The CLI currently supports up to 12 qubits because the run also enumerates every bit assignment for an exact classical optimum.

The saved JSON contains graph, depth, optimizer settings and status, optimized angles, expected cut, exact classical maximum, best nonzero-probability cut, approximation ratio, and backend description. This is a small classical simulation workload; it is not evidence of quantum advantage. Optimizer success is recorded separately from the result and must be inspected.

Finite-shot objective evaluation is optional: add `--shots 4096` to sample each objective value from its exact statevector distribution. The same seeded generator controls initialization, optimizer objective samples, and the final estimate. `expected_cut` and `expected_cut_standard_error` then describe the final shot estimate; `exact_statevector_expected_cut_at_parameters` and `exact_statevector_approximation_ratio` record exact metrics at the selected parameters. Exact objective evaluation remains the default when `--shots` is omitted. This sampling model includes measurement shot noise only, without device noise.
