# Processor design comparison

Compare one versioned JSON circuit against multiple processor YAML files:

```sh
qplastic workload compare-circuit examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --processor configs/processors/research-mesh-3q.yaml \
  --output results/design-comparison.json
```

The workflow compiles and schedules each feasible candidate, runs the routed circuit through an independent ideal reference simulator and a candidate-specific Aer device-noise model, maps sampled measurements back to logical bit order, and exports a schema-validated version-1 JSON report. Per-candidate fields include processor hash, physical gate and SWAP counts, final layout, makespan, full ideal logical probabilities, ideal probabilities for the selected measurement order, sampled noisy counts and probabilities, per-outcome binomial standard errors, density-matrix validation, state fidelity, active device-noise channels, and missing device parameters. `--shots` and `--seed` are shared across candidates. Candidates that cannot run are reported as infeasible with the validation error.

For one candidate, `qplastic processor inspect configs/processors/research-line-3q.yaml` reports device parameter completeness, and `qplastic circuit compile examples/circuits/remote-cnot.json --processor configs/processors/research-line-3q.yaml --output results/compiled.json` exports the routed operations, schedule, layout, and an exhaustive computational-basis equivalence result. This verifier is intentionally limited to at most 8 physical qubits due to exponential cost.

For a complete single-device workflow, `qplastic circuit assess examples/circuits/remote-cnot.json --processor configs/processors/research-line-3q.yaml --shots 4096 --seed 42 --output results/assessment.json` performs that compile and equivalence check, schedule, ideal/noisy simulation, logical measurement remapping, analysis, and schema-validated report export in one command. It includes compiled operations and their actual schedule, not only summary counts.

When every physical gate has a declared error probability, the report also gives the sum of per-operation error probabilities capped at one. This is a union bound on the probability of at least one gate failure if the supplied values are probabilities of failure events; it is not an estimate of output fidelity. Missing error values result in a null budget and an explicit unknown-term count. Timing uses only declared durations. Device-derived Aer channels apply gate depolarization, per-qubit thermal relaxation and readout errors where those data are available; crosstalk, correlated faults, and scheduler-derived idle-time relaxation remain unmodeled. No channel is invented for missing values.
