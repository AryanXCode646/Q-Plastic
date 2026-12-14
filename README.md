# Q-Plastic — Virtual Quantum Processor Research Platform

Q-Plastic is a local CPU-based classical simulation and virtual processor architecture research environment. The current package baseline is **0.2.2**; heterogeneous processor modeling, compilation, calibration, workload, and comparison features on this branch are development capabilities toward VQP 0.3 and are not represented as a completed release.

> **Scientific scope:** Q-Plastic does not execute on quantum hardware, demonstrate quantum advantage, provide a calibrated physical twin, or establish fabrication readiness. User-supplied and synthetic parameters retain provenance and uncertainty when supplied. Simulation results are conditional on the declared model.

## Current capabilities

- **Quantum simulation:** immutable compact gate operations, big-endian logical ordering, an independent NumPy local-gate backend, and Qiskit Aer statevector and density-matrix execution.
- **Virtual processor model:** versioned YAML configurations with topology and gate-set validation, sparse heterogeneous qubit and coupler properties, SI units, explicit provenance, and T2 ≤ 2 T1 validation.
- **Circuit compilation:** topology-aware SWAP routing, final logical-to-physical layout, declared-duration ASAP scheduling over qubits, couplers, and optional shared control groups, makespan reporting, and exhaustive computational-basis equivalence verification for small circuits.
- **Noise:** configured depolarizing, amplitude damping, phase damping, thermal relaxation, and readout channels; device-derived per-qubit, per-edge, and optional per-gate Aer channels preserve heterogeneous values and report missing inputs.
- **Calibration analysis:** validate JSON/YAML calibration exports and explicitly mapped CSV with unit conversion; preserve parameter-level source/acquisition/import details, compare timestamp-aware snapshots, and report completeness without imputing unknown values.
- **Research workloads:** seeded QAOA MaxCut with exact classical enumeration for graphs up to 12 qubits, and VQE for a transverse-field Ising Hamiltonian with exact diagonalization up to 8 qubits.
- **Architecture comparison:** compile, schedule, ideal-simulate, compare logical output distributions, run explicit parameter sensitivity sweeps, and export candidate processor reports for a common JSON circuit. Declared absolute gate-error bounds are propagated into conservative union-bound intervals; noisy state simulations use nominal values.
- **Reproducibility:** configuration hashes, provenance-bearing JSON results, experiment replay, and resource preflight for existing execution paths.

These development capabilities are small-system research workflows. See [limitations](docs/limitations.md) and [roadmap](docs/development_roadmap.md) for their boundaries.

## Install

The project supports Python 3.12–3.14 in CI. Install from the locked environment with:

```sh
uv sync --frozen --extra dev
```

Then check the environment:

```sh
uv lock --check
uv pip check
uv run qplastic doctor
```

## Quick workflows

### Inspect and characterize a processor

```sh
uv run qplastic processor validate configs/processors/research-line-3q.yaml
uv run qplastic processor inspect configs/processors/research-line-3q.yaml
uv run qplastic processor characterize path/to/calibration.yaml
```

Calibration input schema and provenance rules are described in [calibration data docs](docs/calibration_data.md). Example research processor values are explicitly synthetic.

Compare two calibration snapshots with `uv run qplastic processor compare-calibration older.yaml newer.yaml --output /tmp/calibration-comparison.json`; the report preserves missing values and flags incompatible processor schemas or acquisition chronology.

### Compile and schedule a circuit

```sh
uv run qplastic circuit compile examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --output /tmp/compiled.json
```

The command writes physical operations, SWAP overhead, final layout, schedule, makespan, and its equivalence-check result. Durations must be declared; absent timing values are errors. Equivalence verification is limited to 8 physical qubits due to exponential cost.

### Simulate with a device-derived noise model

```sh
uv run qplastic experiment run bell-state \
  --processor configs/processors/research-line-3q.yaml --device-noise --seed 42
```

For custom circuits, use `qplastic circuit run FILE.json --processor FILE.yaml --device-noise`. Device-derived models use explicitly declared per-qubit/per-edge values and optional gate-specific overrides. `single_qubit_error`, `gate_error`, and per-gate `error_probability` are interpreted as depolarizing parameters; relaxation requires T1, T2, and the operation duration. Unknown values are reported, not filled in.

### Assess one processor end to end

```sh
uv run qplastic circuit assess examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --shots 4096 --seed 42 --output /tmp/processor-assessment.json
```

This workflow compiles and verifies the circuit, schedules its physical operations using qubit, coupler, and declared shared control-group resources, runs ideal and declared device-derived noisy simulation, remaps measurements to logical order, and exports one schema-validated analysis report.

### Run algorithm workloads

```sh
uv run qplastic workload qaoa-maxcut --qubits 3 \
  --edge 0,1 --edge 1,2 --edge 0,2 --depth 1 --seed 12

uv run qplastic workload vqe-ising --qubits 2 --edge 0,1 \
  --coupling 1 --field 1 --layers 2 --seed 19
```

QAOA compares its expected cut with exhaustive classical MaxCut. VQE compares variational energy with exact diagonalization of the stated Ising Hamiltonian. Optimizer status is recorded and must be checked; a finite result does not imply convergence.

### Compare processor candidates

```sh
uv run qplastic workload compare-circuit examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --processor configs/processors/research-mesh-3q.yaml \
  --output /tmp/design-comparison.json
```

The report includes routing, timing, ideal logical probabilities, candidate-specific device-derived noisy samples, density-matrix checks, and an optional capped sum of declared gate-error probabilities. Set `--shots 4096 --seed 42` to use a reproducible shared sampling setup across candidates. The error sum is a union-bound proxy, not output fidelity.

### Run a parameter sensitivity sweep

Create a JSON map from device parameters to explicit candidate values:

```json
{
  "coupler[0,1].gate_error": [0.005, 0.02, 0.05],
  "qubit[0].t1_s": [0.00005, 0.0001, 0.0002]
}
```

```sh
uv run qplastic workload sensitivity examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --sweeps /tmp/device-sweeps.json --shots 4096 --seed 42 \
  --output /tmp/sensitivity.json
```

Each one-parameter case is recompiled and simulated. The report ranks observed changes in total variation from ideal and density-matrix ideal-state fidelity, and records per-outcome shot standard errors for sampled probabilities. Total variation is sample-based; the impact ranking is descriptive and does not provide a confidence interval. Results apply only to the supplied parameter values and workload. Supported sweeps include qubit coherence, readout and generic gate parameters; coupler error/duration; and per-gate error/duration. Connectivity and workload-depth sweeps are not implemented in this command. A report is limited to 100 cases.

### Existing experiment and circuit APIs

```sh
uv run qplastic circuit validate configs/circuits/example.json
uv run qplastic circuit run configs/circuits/example.json --backend aer --shots 4096 --seed 42
uv run qplastic experiment run bell-state --noise-profile configs/noise/depolarizing-low.yaml --seed 42
uv run qplastic experiment list
uv run qplastic experiment replay EXPERIMENT_ID
```

## Documentation

- [Architecture](docs/architecture.md)
- [Mathematical conventions](docs/mathematical_conventions.md)
- [Processor configuration, routing, and scheduling](docs/processor_configuration.md)
- [Calibration import](docs/calibration_data.md)
- [Noise models](docs/noise_models.md)
- [QAOA methodology](docs/qaoa.md)
- [VQE methodology](docs/vqe.md)
- [Architecture comparison](docs/design_space.md)
- [Backends](docs/backends.md)
- [Resource limits](docs/resource_limits.md)
- [Experiments](docs/experiments.md)
- [Limitations](docs/limitations.md)
- [Development roadmap](docs/development_roadmap.md)

## Development checks

```sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests
uv run pytest -v
```

CI additionally runs `pip-audit`, records coverage reports, checks the lockfile, builds the package, and smoke-tests a clean wheel installation on Python 3.12, 3.13, and 3.14.
