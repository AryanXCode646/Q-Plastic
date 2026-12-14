# Calibration data import

`qplastic processor characterize FILE.yaml` validates a version-1 YAML calibration document and prints a JSON completeness report. The same schema is accepted as JSON when the filename ends in `.json`. The command does not connect to a device or service; the user supplies the export file.

CSV calibration rows can be imported against a base processor configuration:

```sh
qplastic processor characterize calibration.csv \
  --processor-base configs/processors/research-line-3q.yaml \
  --dataset-id export-2026-04 \
  --field-map '{"entity":"kind","identifier":"qubit_or_pair","parameter":"metric","value":"reading","unit":"units","source":"source_file","acquired_at":"timestamp","provenance":"evidence"}'
```

The field map names CSV columns for the canonical row fields `entity`, `identifier`, `parameter`, `value`, `unit`, `source`, and `acquired_at`; `provenance` and `uncertainty` are optional. Rows use entity `qubit` or `coupler`; qubit identifiers may be processor IDs or indices, and couplers use `index,index`. Generic parameter names are device schema field names. Per-gate values use `gate_error_probability:<gate>` or `gate_duration_s:<gate>` (for example `gate_error_probability:h` on a qubit or `gate_duration_s:cx` on a coupler). Supported conversion units are seconds (`s`, `ms`, `us`, `µs`, `ns`), frequency (`Hz`, `kHz`, `MHz`, `GHz`), and probabilities (`1`, `probability`, `%`). Values are converted to SI/dimensionless form and source, timestamp, uncertainty, and original/converted units remain attached to each parameter. CSV `uncertainty` is an absolute bound in the same source unit as `value`; it is converted with the same scale and is not interpreted as a standard deviation. CSV values replace matching base values while untouched base values retain their existing provenance. Duplicate rows, unknown qubits/edges, unsupported units, malformed timestamps, and invalid provenance fail import.

The document shape is:

```yaml
schema_version: 1
dataset_id: lab-export-2026-04
processor:
  name: example-device
  model_type: noisy_logical
  qubits: 2
  qubit_properties:
    - qubit: 0
      t1_s: 0.00003
      t2_s: 0.00002
      provenance:
        kind: IMPORTED_CALIBRATION
        source: vendor-export.csv
        acquired_at: "2026-04-03T12:00:00Z"
        original_unit: "us"
  topology:
    type: custom
    couplings:
      - qubits: [0, 1]
        directed: false
        gates: [cx]
        properties:
          gate_error: 0.01
          duration_s: 0.0000002
          provenance:
            kind: IMPORTED_CALIBRATION
            source: vendor-export.csv
            acquired_at: "2026-04-03T12:00:00Z"
  gate_set:
    single_qubit: [h, x]
    two_qubit: [cx]
  simulation:
    default_backend: aer
```

All imported times must already be converted to SI units (`*_s`); `frequency_hz` is in hertz. `original_unit` records the source representation but is not used to infer or convert values. Numeric parameter records require `IMPORTED_CALIBRATION` provenance with a source, or `MEASURED` provenance with source and acquisition time. The loader records its import timestamp and prefixes imported source identifiers with `dataset_id`. This does not authenticate the source file or make assumed/synthetic values into measurements.

The report includes known and unknown qubit fields, per-operation error/duration completeness and explicit gate-calibration count, T1/T2/readout and duration distributions when values exist, weakest T1 qubits and highest-error couplers, graph degree, provenance completeness, and the processor configuration hash. Distribution mean and population standard deviation use the available values only; min/max are over those same values. A qubit readout summary uses `(p01 + p10) / 2` only when both assignment errors are present. Per-edge error/duration distributions include each known supported gate value, so an edge with multiple gates may contribute multiple observations. Missing values are excluded from summaries and never filled with zero. Completeness is a schema coverage fraction, not a device quality score.

## Compare two snapshots

Use the same processor name and physical qubit/gate schema for a direct comparison:

```sh
qplastic processor compare-calibration older.yaml newer.yaml \
  --output results/calibration-comparison.json
```

Each input may be a regular processor configuration or a versioned calibration document. The report compares only parameters present in each snapshot, lists newly available and missing-in-newer parameters, and gives signed, magnitude, and relative differences for changed numeric values. A relative difference is `null` when the older value is zero. Lower error/readout probabilities and higher T1/T2 are labeled as quality improvements or regressions; duration/frequency changes are labeled neutral trade-offs because their system-level value depends on the workload. Added, removed, or modified couplers are reported separately and make the comparison partial. Different processor names, model types, physical qubit identities/counts, or gate sets are marked incomparable.

Acquisition time is derived from each parameter's provenance. The report gives the acquisition window for each snapshot and identifies ordered, overlapping, predating, or unavailable timestamps. Imported-at timestamps are not treated as measurement acquisition times. When chronology is missing or overlapping, numeric changes remain available but the report does not claim a time-ordered calibration trend. The command compares supplied files; it does not authenticate their source.
