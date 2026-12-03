# Scientific & Engineering Limitations (VQP 0.2.1)

1. **Classical Simulation Only:** Q-Plastic VQP 0.2.1 runs on conventional CPUs. It is not physical quantum hardware and does not demonstrate quantum advantage.
2. **Numerical Precision:** VQP 0.2.1 supports `complex128` end-to-end; `complex64` is rejected at processor configuration validation until single-precision kernels are implemented end-to-end.
3. **Not a Calibrated Physical Twin:** Included noise profiles (`configs/noise/*.yaml`) carry provenance `ASSUMED` for demonstration and validation. They are not calibrated measurements of any physical quantum processor.
4. **No Automatic Routing or Transpilation:** Circuits that violate processor topology (e.g., wrong CNOT direction or uncoupled qubits) are rejected with `ValueError` rather than silently routed with SWAPs.
5. **Mixed-State Entanglement:** Wootters concurrence in `states.py` applies only to 2-qubit pure states. For noisy mixed states, entanglement concurrence is explicitly reported as unavailable (`entanglement.available = false`).
6. **Memory Scaling:** Statevector simulation scales as $O(2^n)$ and density-matrix simulation scales as $O(4^n)$, limiting practical local CPU runs to small-to-moderate qubit counts.
7. **Out of Scope for VQP 0.2.1:** Transmon Hamiltonian physics, chip layout, electromagnetic field modelling, and quantum-neuromorphic learning are not part of this milestone.
