# Q-Plastic VQP 0.2

**Quantum Plasticity — Configurable Virtual Quantum Processor (VQP 0.2)**

Q-Plastic VQP 0.2 is a local, CPU-based **ideal and noisy virtual quantum processor platform** implemented in Python using Qiskit Aer (`statevector` and `density_matrix` methods) and an independent NumPy local-gate reference backend.

> **Scientific Scope Notice:** Q-Plastic VQP 0.2 performs classical numerical simulation of ideal quantum mechanics and explicitly configured error channels on a conventional CPU. It is **not** physical quantum hardware, **not** a calibrated digital twin of physical superconducting hardware, and **not** a claim of quantum advantage or fabrication readiness.

## Implemented Capabilities (VQP 0.2)

- **Compact Gate Representation:** `GateOp` stores `2x2` (1Q) and `4x4` (2Q) read-only `local_matrix` operators (`I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX`, `RY`, `RZ`, `CNOT`/`CX`, `CZ`, `SWAP`) without allocating `2^n x 2^n` dense matrices during circuit construction.
- **Configurable Virtual Processors:** Versioned YAML schema (`schema_version: 1`) with strict validation (`extra="forbid"`), `line`, `ring`, `fully_connected`, and `custom` topologies, directed/undirected couplings, gate-set enforcement, and `ProcessorService`.
- **Quantum Noise Engine & Mixed-State Simulation:** Depolarizing (1Q/2Q), amplitude damping, phase damping, asymmetric readout errors, and optional thermal relaxation (`T2 <= 2*T1`) executed via `AerSimulator(method="density_matrix")` with `transpile(..., optimization_level=0)` and density-matrix physicality validation (trace, Hermiticity, PSD).
- **Numerical & Resource Safety:** Finite/shape/Hermiticity validation on public quantum state APIs, and memory preflight checks (`check_memory`) on low-level and service APIs before large allocations.
- **Reproducible Experiment Persistence & CLI:** Atomic JSON persistence under `results/` with `circuit_specification`, processor/noise config hashes, provenance labels, process RSS, and Typer CLI (`doctor`, `processor validate`, `experiment run|list|show`).

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

To regenerate the pinned dependency lock file:

```bash
python -m pip freeze --exclude-editable > requirements.lock
```

## Quick Start (CLI)

```bash
qplastic --help
qplastic doctor
qplastic processor validate configs/processors/ideal-2q.yaml
qplastic experiment run superposition --backend aer --shots 4096 --seed 42
qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --backend aer --shots 4096 --seed 42
qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --noise-profile configs/noise/depolarizing-low.yaml --backend aer --shots 4096 --seed 42
qplastic experiment list
qplastic experiment show <experiment-id>
```

## Documentation

- [Architecture](docs/architecture.md)
- [Mathematical Conventions](docs/mathematical_conventions.md)
- [Processor Configuration](docs/processor_configuration.md)
- [Noise Models](docs/noise_models.md)
- [Backends](docs/backends.md)
- [Resource Limits](docs/resource_limits.md)
- [Experiments](docs/experiments.md)
- [Limitations](docs/limitations.md)
- [Development Roadmap](docs/development_roadmap.md)
