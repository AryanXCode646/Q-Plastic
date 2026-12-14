# Virtual Processor Configuration

Q-Plastic virtual processors are defined by versioned YAML files (`schema_version: 1`) parsed with `yaml.safe_load` and validated by `ProcessorConfig` (`src/qplastic/processor/config.py`) using Pydantic v2 with `extra="forbid"`.

## Schema Fields

- `schema_version`: Must be `1`.
- `processor.name`: Non-empty processor identifier.
- `processor.model_type`: Supported processor model type (`ideal_logical`, `constrained_logical`, or `noisy_logical`).
- `processor.qubits`: Strict integer $\ge 1$ (booleans rejected).
- `processor.qubit_ids` *(optional)*: List of unique non-empty strings of length `qubits`.
- `processor.qubit_properties` *(optional)*: Sparse per-qubit records keyed by integer `qubit`. A nonempty `available_gates` list restricts single-qubit gates on that physical qubit; a missing record or empty list uses the processor-wide single-qubit gate set. `t1_s`, `t2_s`, and `single_qubit_duration_s` use seconds; `frequency_hz` uses hertz. Readout values are assignment errors (`p01` means reporting 1 for prepared 0; `p10` means reporting 0 for prepared 1). Missing values stay unknown. `t2_s` must not exceed `2 * t1_s` when both are present.
- Qubits and couplers may declare `gate_calibrations` records with a canonical `gate`, optional `error_probability`, optional `duration_s`, and optional `control_group`. Errors are depolarizing parameters; durations are seconds. A gate-specific value overrides its generic per-qubit or per-coupler counterpart, while an omitted gate-specific value falls back to the generic value. Every supplied quantitative calibration value requires provenance. Calibrated gates must be in the relevant qubit or coupling gate set.
- A gate calibration may also name `control_group`. Operations assigned the same group are serialized by the ASAP scheduler even when their qubits and couplers are disjoint. Group names are user-declared abstract resources, not claims about specific control electronics.
- Qubit and coupler provenance can be `ASSUMED`, `SYNTHETIC`, `IMPORTED_CALIBRATION`, or `MEASURED`. A shared `provenance` applies to all values in a record; optional `provenance_by_parameter` overrides it for named fields. `MEASURED` requires a traceable `source` and timezone-aware ISO-8601 `acquired_at`; a label alone cannot establish measurement evidence. `uncertainty` and `uncertainty_by_parameter` are non-negative **absolute bounds in the converted value's units**, not standard deviations or confidence intervals. `original_unit`, `converted_unit`, `imported_at`, `validation_status`, and `notes` preserve context when available.
- `processor.topology`:
  - `type`: `line`, `ring`, `fully_connected`, or `custom`.
  - `couplings`: Required for `custom` (forbidden for generated topologies). Each coupling has `qubits: [a, b]` (distinct, in range), `directed: bool`, and `gates: [...]` (unique subset of `gate_set.two_qubit`). Duplicate couplings and self-connections are rejected.
  - Runtime topology derivation (`resolve_topology`) is non-mutating, so `ProcessorConfig.hash()` and `ProcessorConfig.to_dict()` remain invariant and round-trip valid across `ProcessorService` instantiation.
- `processor.gate_set`:
  - `single_qubit`: Non-empty unique subset of `{I, X, Y, Z, H, S, T, RX, RY, RZ}` (`id` aliased to `I`).
  - `two_qubit`: Unique subset of `{CNOT, CZ, SWAP}` (`cx` aliased to `CNOT`).
- `processor.simulation`:
  - `default_backend`: `aer` or `reference`.
  - `max_shots` *(optional)*: Positive strict integer.
  - `max_qubits` *(optional)*: Positive strict integer ($\ge \text{qubits}$).
  - `precision`: `complex128` (only `complex128` is supported end-to-end in VQP 0.2.2).

## Topologies & Connectivity

- `line`: Undirected edges $(i, i+1)$ for $i = 0 \dots n-2$.
- `ring`: `line` for $n=1$ (0 edges) or $n=2$ (1 undirected edge $(0, 1)$), plus wrap-around edge $(n-1, 0)$ for $n \ge 3$.
- `fully_connected`: Undirected edges $(i, j)$ for all $0 \le i < j < n$.
- `custom`: Explicit directed or undirected edges with per-edge gate lists.
- A coupling's optional `properties` carries gate error and duration in SI seconds. Connectivity alone does not imply calibrated quality; omitted edge properties remain unknown.
- `properties.gate_calibrations` can override generic edge values independently for `CNOT`, `CZ`, or `SWAP`. Characterization reports include effective per-operation error/duration completeness and explicit per-gate record counts.

Example sparse characterization fields:

```yaml
processor:
  qubit_properties:
    - qubit: 0
      t1_s: 0.00003
      t2_s: 0.00002
      readout_p01: 0.02
      provenance: {kind: ASSUMED, notes: illustrative values}
  topology:
    type: custom
    couplings:
      - qubits: [0, 1]
        directed: false
        gates: [cx]
        properties:
          gate_error: 0.01
          duration_s: 0.0000002
          provenance: {kind: SYNTHETIC}
```

These fields describe a virtual device configuration. They do not claim physical measurements unless backed by traceable measurement provenance.

## Experimental routing and scheduling API

`qplastic.processor.compile_and_schedule(operations, config, n_qubits=...)` accepts logical `GateOp` operations and emits a physical operation sequence, final logical-to-physical layout, gate counts, depth, SWAP overhead, routing strategy, and schedule. Routing searches SWAP-capable links and respects directed gate support at the final interaction. Durations must be declared for every emitted gate (single-qubit duration on the target qubit; two-qubit duration on the edge); missing duration is an error rather than an invented estimate. The schedule is a deterministic ASAP list schedule with qubits and couplers as exclusive resources plus optional shared `control_group` resources; each schedule row records the assigned group. Results are simulation planning artifacts, not pulse schedules or hardware instructions.

Direct processor execution validates circuits against $1 \le n_{\text{circuit}} \le n_{\text{processor}}$ and $0 \le q < n_{\text{circuit}}$ and rejects topology violations; it does not silently route or reverse CNOT gates. Explicit compilation is available through `qplastic circuit compile` and `compile_and_schedule`. It inserts only native SWAP operations along SWAP-capable links, returns the final logical-to-physical mapping, and requires declared durations to produce a schedule. Directed CNOT reversal remains unsupported and is rejected.

CSV calibration imports support per-gate metric values in the `parameter` column as `gate_error_probability:<gate>` or `gate_duration_s:<gate>`. For example, `gate_error_probability:h` on a qubit row or `gate_duration_s:cx` on a coupler row. The gate must already be supported by the base processor; values use the same explicit probability and time units as generic calibration fields.

## Example Configurations (`configs/processors/`)

- `ideal-2q.yaml`
- `linear-3q.yaml`
- `ring-4q.yaml`
- `fully-connected-4q.yaml`
- `custom-processor.yaml`
- `research-line-3q.yaml` and `research-mesh-3q.yaml` (heterogeneous synthetic co-design candidates; illustrative values)
