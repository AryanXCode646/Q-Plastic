# Development roadmap

## Released baseline

- **VQP 0.1:** small ideal statevector simulator, NumPy reference backend, CLI, and JSON persistence.
- **VQP 0.2.2 package baseline:** compact validated gates; Aer ideal and noisy execution; configurable logical topologies; explicit noise profiles; resource checks; processor/circuit validation; reproducible experiment records and replay. Historical audits under `docs/review/` document earlier release checks and are not evidence for this development branch.

## VQP 0.3 development capabilities on this branch

- Sparse heterogeneous qubit and coupler characteristics with SI units, provenance requirements, T1/T2 consistency, and per-operation error/duration calibration overrides.
- User calibration JSON/YAML validation and explicitly mapped CSV import with unit conversion, per-gate fields, parameter-level provenance timestamping, and completeness reports.
- Calibration snapshot comparison with parameter-level signed/absolute/relative changes, missingness, qubit/coupler changes, quality directions, and acquisition-window chronology.
- SWAP routing over native links, reported final layouts, declared-duration ASAP schedules with qubit, coupler, and shared control-group resources, and exhaustive small-circuit basis-state equivalence verification.
- Aer device-derived gate, relaxation, and readout channels with per-qubit/per-edge/per-gate values and missing-parameter reporting.
- QAOA MaxCut and transverse-field Ising VQE workloads, each with a small exact classical reference and optional reproducible finite-shot objective estimates with standard errors.
- Candidate processor comparison for a common circuit, with independent ideal and device-derived noisy simulation, logical measurement remapping, reproducible shared shots/seeds, density-matrix checks, routing/timing trade-offs, and an explicitly limited error-budget proxy.
- Explicit one-parameter-at-a-time sensitivity sweeps that recompile and simulate caller-supplied device parameter values, then rank workload-specific changes in distribution TV distance and density-matrix ideal-state fidelity.
- Absolute calibration uncertainty bounds are preserved in device-noise metadata and propagated into gate-error union-bound intervals. Noisy state outputs still use nominal device parameters; output-metric uncertainty propagation remains future work.
- CLI entry points for processor inspection, compilation, single-processor assessment, workload execution, and comparison.

These capabilities are not a completed VQP 0.3 release. The package version is 0.2.2 until the remaining validation and integration work is independently reviewed.

## Remaining VQP 0.3 work

- Propagate calibration uncertainty into noisy output metrics and workload comparisons; current gate-error bounds affect union-bound intervals, while Aer state metrics remain nominal.
- Extend scheduling with classical dependencies, crosstalk exclusion groups, overlap constraints, and idle-time effects; current shared control groups are explicit serialization resources only.
- Add vendor-specific calibration adapters, uncertainty propagation into noise/architecture results, and independent fixtures from real user-provided schemas; JSON/YAML values must already use SI units.
- Extend shot-noise uncertainty through processor-derived simulation and design comparison; add optimizer robustness checks and independently derived analytic cases.
- Expand topology and gate-equivalence tests, uncertainty propagation into analysis, resource guards on all research paths, and full single-processor acceptance workflow tests.
- Complete independent review, clean build/install checks, security scan, actual CI matrix evidence, and a reviewable pull request.

## Longer-term research directions

- Mixed-state entanglement measures and richer characterization statistics.
- Pulse/Hamiltonian-level simulation and crosstalk or correlated-noise models, only with clearly specified physical assumptions.
- Larger-scale design-space search with resource-aware parallel execution, topology and workload-depth sweeps, confidence intervals for sensitivity rankings, and calibration-uncertainty propagation.
- Calibration ingestion adapters for specific, documented vendor data schemas.
