# Experiments & Reproducibility

## Predefined Experiments (`src/qplastic/experiments/definitions.py`)

| Name | Qubits | Circuit | Ideal Outcome |
|---|---:|---|---|
| `superposition` | 1 | `H(0)` | $P(0)=0.5, P(1)=0.5$ |
| `bell-state` | 2 | `H(0), CNOT(0,1)` | $P(00)=0.5, P(11)=0.5$ |
| `excited-state` | 1 | `X(0)` | $P(1)=1.0$ |
| `ground-state` | 1 | `I(0)` | $P(0)=1.0$ |
| `ghz-3q` | 3 | `H(0), CNOT(0,1), CNOT(1,2)` | $P(000)=0.5, P(111)=0.5$ |

## Persistence (`src/qplastic/experiments/runner.py`)

Each run atomically writes (`tempfile.mkstemp` + `os.replace`) a JSON record to `results/<timestamp>_<experiment>_<uuid>.json` containing:
- `metadata`: `experiment_id`, `experiment`, `qplastic_version`, `git_commit_sha`, `processor_name`, `processor_config`, `processor_config_hash`, `connectivity`, `circuit_specification`, `backend`, `simulator_method`, `n_qubits`, `shots`, `seed`, `noise_enabled`, `noise_config`, `noise_config_hash`, `noise_provenance`, `timestamp`, `duration_seconds`, `process_rss_bytes`, `dependency_versions`, `status`.
- `result`: `counts`, `measured_probabilities`, `theoretical_probabilities`, `reference_probabilities`, `reference_statevector`, plus either `aer_statevector` + pure-state `entanglement` (ideal) or `noisy_density_matrix` + `density_summary` + `density_validation` + `transpiled_gate_counts` + `entanglement.available=false` (noisy).

Existing VQP 0.1 records remain readable via `qplastic experiment list` and `qplastic experiment show <id>`.
