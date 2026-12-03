# Q-Plastic VQP 0.2.1

**Quantum Plasticity — Configurable Virtual Quantum Processor (VQP 0.2.1)**

Q-Plastic VQP 0.2.1 is a local, CPU-based **ideal and noisy virtual quantum processor platform** implemented in Python using Qiskit Aer (`statevector` and `density_matrix` methods) and an independent NumPy local-gate reference backend.

> **Scientific Scope Notice:** Q-Plastic VQP 0.2.1 performs classical numerical simulation of ideal quantum mechanics and explicitly configured error channels on a conventional CPU. It is **not** physical quantum hardware, **not** a calibrated digital twin of physical superconducting hardware, and **not** a claim of quantum advantage or fabrication readiness.

## Implemented Capabilities (VQP 0.2.1)

- **Immutable Compact Gate Representation:** `GateOp` is a frozen, self-validating dataclass storing `2x2` (1Q) and `4x4` (2Q) bytes-backed immutable `local_matrix` operators (`I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX`, `RY`, `RZ`, `CNOT`/`CX`, `CZ`, `SWAP`) without allocating `2^n x 2^n` dense matrices during circuit construction.
- **Configurable Virtual Processors:** Versioned YAML schema (`schema_version: 1`) with strict validation (`extra="forbid"`), non-mutating `resolve_topology` for `line`, `ring`, `fully_connected`, and `custom` topologies, directed/undirected couplings, strict capacity/width enforcement ($1 \le n_{\text{circuit}} \le n_{\text{processor}}$), and `ProcessorService`.
- **Quantum Noise Engine & Mixed-State Simulation:** Depolarizing (1Q/2Q), amplitude damping, phase damping, asymmetric readout errors, and thermal relaxation (`T2 <= 2*T1`) with frozen `NoiseConfig` immutability, strict model/channel/target-gate validation, canonical `composition_order`, unified circuit-level noise provenance (`evaluate_circuit_noise_provenance` shared by `ProcessorService` and `runner`), `AerSimulator(method="density_matrix")` (`optimization_level=0`), and physical density-matrix validation.
- **Numerical & Resource Safety:** Finite/shape/Hermiticity/trace/PSD validation on density-matrix and fidelity APIs, `complex128` end-to-end precision, Linux cgroup v2/v1-aware memory detection, validated conservative fallback budget (`QPLASTIC_FALLBACK_MEMORY_MB`, default 512 MiB) when RAM cannot be measured, and preflight-before-conversion guards in `tensor_product` and `validate_density_matrix`.
- **Reproducible Experiment Persistence, Replay & CLI:** Atomic JSON persistence under `results/` with `circuit_specification`, processor/noise config hashes, noise provenance, process RSS status, and Typer CLI (`doctor`, `processor validate`, `circuit validate|run`, `experiment run|list|show|replay`).

## Installation

Reproducible installation uses `uv` and the committed `uv.lock` (excluding optional `viz` dependencies by default):

```bash
uv sync --frozen --extra dev
```

To verify lock consistency and dependency compatibility:

```bash
uv lock --check
uv pip check
```

To regenerate `uv.lock` after updating `pyproject.toml`:

```bash
uv lock
```

## Quick Start (CLI)

```bash
qplastic --help
qplastic doctor
qplastic processor validate configs/processors/ideal-2q.yaml
qplastic circuit validate configs/circuits/example.json --processor configs/processors/ideal-2q.yaml
qplastic circuit run configs/circuits/example.json --processor configs/processors/ideal-2q.yaml --backend aer --shots 4096 --seed 42
qplastic experiment run superposition --backend aer --shots 4096 --seed 42
qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --backend aer --shots 4096 --seed 42
qplastic experiment run bell-state --processor configs/processors/ideal-2q.yaml --noise-profile configs/noise/depolarizing-low.yaml --backend aer --shots 4096 --seed 42
qplastic experiment list
qplastic experiment show <experiment-id>
qplastic experiment replay <experiment-id>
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
