# Calibration data import

`qplastic processor characterize FILE.yaml` validates a version-1 calibration document and prints a JSON completeness report. The command does not connect to a device or service; the user supplies the export file.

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

The report includes known and unknown qubit fields, edge error completeness, provenance counts, and the processor configuration hash. It never fills missing parameters. Completeness is a schema coverage fraction, not a device quality score.
