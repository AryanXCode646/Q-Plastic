# Development Roadmap

## Completed

- **VQP 0.1:** Ideal 1- and 2-qubit simulation, Qiskit Aer & NumPy reference backends, pure-state utilities, CLI, and JSON persistence.
- **VQP 0.2 (Current):**
  - Compact `2x2` / `4x4` `GateOp` architecture and local-tensor NumPy evolution.
  - Strict numerical input validation and memory preflight guards across public APIs.
  - Configurable YAML virtual processors (`line`, `ring`, `fully_connected`, `custom`) with directed/undirected coupling enforcement.
  - Quantum noise engine (depolarizing, amplitude damping, phase damping, asymmetric readout, optional thermal relaxation) and Aer `density_matrix` execution with physicality validation.
  - Extended experiment persistence, CLI integration, and GitHub Actions CI.

## Future Milestones (Planned)

- **VQP 0.3+:** Verified mixed-state entanglement measures (e.g., 2-qubit Wootters mixed-state concurrence / negativity), custom user-defined circuit YAML/JSON input, and optional explicit routing/transpilation passes.
- **Research Extensions (Out of VQP 0.2 Scope):** Physical device calibration ingestion, pulse/Hamiltonian-level modelling, and hardware-aware co-design.
