# Processor design comparison

Compare one versioned JSON circuit against multiple processor YAML files:

```sh
qplastic workload compare-circuit examples/circuits/remote-cnot.json \
  --processor configs/processors/research-line-3q.yaml \
  --processor configs/processors/research-mesh-3q.yaml \
  --output results/design-comparison.json
```

The workflow compiles and schedules each feasible candidate, ideal-simulates its routed circuit, maps output probabilities back to logical bit order, and exports a JSON report. Per-candidate fields include processor hash, physical gate and SWAP counts, final layout, makespan, and exact ideal probabilities. Candidates that cannot run are reported as infeasible with the validation error.

For one candidate, `qplastic processor inspect configs/processors/research-line-3q.yaml` reports device parameter completeness, and `qplastic circuit compile examples/circuits/remote-cnot.json --processor configs/processors/research-line-3q.yaml --output results/compiled.json` exports the routed operations, schedule, layout, and an exhaustive computational-basis equivalence result. This verifier is intentionally limited to at most 8 physical qubits due to exponential cost.

When every physical gate has a declared error probability, the report also gives the sum of per-operation error probabilities capped at one. This is a union bound on the probability of at least one gate failure if the supplied values are probabilities of failure events; it is not a noisy-circuit simulation or an estimate of output fidelity. Missing error values result in a null budget and an explicit unknown-term count. Timing uses only declared durations. This workflow does not yet model crosstalk, qubit idling, readout error, or correlated faults.
