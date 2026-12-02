# Virtual Processor Configuration

Q-Plastic virtual processors are defined by versioned YAML files (`schema_version: 1`) parsed with `yaml.safe_load` and validated by `ProcessorConfig` (`src/qplastic/processor/config.py`) using Pydantic v2 with `extra="forbid"`.

## Schema Fields

- `schema_version`: Must be `1`.
- `processor.name`: Non-empty processor identifier.
- `processor.model_type`: Descriptive model type (e.g., `ideal_logical`, `constrained_logical`).
- `processor.qubits`: Integer $\ge 1$.
- `processor.qubit_ids` *(optional)*: List of unique non-empty strings of length `qubits`.
- `processor.topology`:
  - `type`: `line`, `ring`, `fully_connected`, or `custom`.
  - `couplings`: Required for `custom` (forbidden for generated topologies). Each coupling has `qubits: [a, b]` (distinct, in range), `directed: bool`, and `gates: [...]` (subset of `gate_set.two_qubit`). Duplicate couplings and self-connections are rejected.
- `processor.gate_set`:
  - `single_qubit`: Non-empty subset of `{I, X, Y, Z, H, S, T, RX, RY, RZ}` (`id` aliased to `I`).
  - `two_qubit`: Subset of `{CNOT, CZ, SWAP}` (`cx` aliased to `CNOT`).
- `processor.simulation`:
  - `default_backend`: `aer` or `reference`.
  - `max_shots` *(optional)*: Positive integer.
  - `max_qubits` *(optional)*: Positive integer ($\ge \text{qubits}$).
  - `precision`: `complex64` or `complex128`.

## Topologies & Connectivity

- `line`: Undirected edges $(i, i+1)$ for $i = 0 \dots n-2$.
- `ring`: `line` plus wrap-around edge $(n-1, 0)$ for $n > 1$.
- `fully_connected`: Undirected edges $(i, j)$ for all $0 \le i < j < n$.
- `custom`: Explicit directed or undirected edges with per-edge gate lists.

Circuits are validated without silent gate reversal or automatic SWAP routing: a directed `CNOT` on `[0, 1]` rejects `CNOT(1, 0)`.

## Example Configurations (`configs/processors/`)

- `ideal-2q.yaml`
- `linear-3q.yaml`
- `ring-4q.yaml`
- `fully-connected-4q.yaml`
- `custom-processor.yaml`
