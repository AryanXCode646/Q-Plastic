# Q-Plastic VQP 0.1

**Quantum Plasticity — Virtual Quantum Processor (VQP 0.1)**

Q-Plastic VQP 0.1 is a local, CPU-based **ideal digital quantum simulator** implemented in Python using Qiskit Aer and an independent NumPy small-system reference calculator.

> **Scientific Scope Notice:** Q-Plastic VQP 0.1 performs classical numerical simulation of ideal (noiseless) 1- and 2-qubit quantum circuits on a conventional CPU. It is **not** a physical quantum computer, **not** a noisy hardware model, and **not** a calibrated digital twin of physical superconducting hardware.

## Current Development Status

- **Milestone:** VQP 0.1 (Ideal 1- and 2-Qubit Quantum Computation Engine + CLI + Reproducible Persistence)
- **Implemented:**
  - Quantum gates (`I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX`, `RY`, `RZ`, `CNOT`/`CX`, `CZ`, `SWAP`)
  - Pure-state representation, normalization, tensor products, global-phase-aware comparison, expectation values, reduced density matrix, purity, and Wootters concurrence
  - Qiskit Aer local `statevector` backend with explicit bit-order conversion to canonical big-endian logical order
  - Independent NumPy matrix reference backend (limited to `<= 8` qubits)
  - Memory resource estimator and guard (`16 * 2^n` bytes for statevector, `16 * 4^n` bytes for density matrix)
  - Predefined experiments: `superposition` and `bell-state`
  - Atomic JSON experiment persistence under `results/`
  - Working Typer CLI (`qplastic doctor`, `qplastic experiment run`, `list`, `show`)
- **Not Yet Implemented (Deferred to Future Milestones):**
  - Configurable noise models, virtual processor YAML topologies, transmon Hamiltonian modelling, chip layout/EM co-design, adaptive learning, and PySide6 desktop UI.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Quick Start (CLI)

```bash
qplastic --help
qplastic doctor
qplastic experiment run superposition --backend aer --shots 4096 --seed 42
qplastic experiment run bell-state --backend aer --shots 4096 --seed 42
qplastic experiment list
qplastic experiment show <experiment-id>
```

## Documentation

- [Architecture](docs/architecture.md)
- [Mathematical Conventions](docs/mathematical_conventions.md)

## Known Limitations

- Ideal noiseless statevector simulation only; no gate/readout noise or decoherence channels are active in VQP 0.1.
- Dense operator matrices in `reference_backend` scale as `4^n` and are capped at `8` qubits.
- Only `superposition` and `bell-state` predefined experiments are exposed in VQP 0.1.
