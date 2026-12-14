# Development roadmap

## Released baseline

- **VQP 0.1:** small ideal statevector simulator, NumPy reference backend, CLI, and JSON persistence.
- **VQP 0.2.2 package baseline:** compact validated gates; Aer ideal and noisy execution; configurable logical topologies; explicit noise profiles; resource checks; processor/circuit validation; reproducible experiment records and replay. Historical audits under `docs/review/` document earlier release checks and are not evidence for this development branch.

## VQP 0.3 development capabilities on this branch

- Sparse heterogeneous qubit and coupler characteristics with SI units, provenance requirements for quantitative values, and T1/T2 consistency validation.
- User calibration JSON/YAML validation and explicitly mapped CSV import with unit conversion, parameter-level provenance timestamping, and completeness reports.
- SWAP routing over native links, reported final layouts, declared-duration ASAP schedules, and exhaustive small-circuit basis-state equivalence verification.
- Aer device-derived gate, relaxation, and readout channels with per-qubit/per-edge values and missing-parameter reporting.
- QAOA MaxCut and transverse-field Ising VQE workloads, each with a small exact classical reference.
- Candidate processor comparison for a common circuit, with independent ideal and device-derived noisy simulation, logical measurement remapping, reproducible shared shots/seeds, density-matrix checks, routing/timing trade-offs, and an explicitly limited error-budget proxy.
- CLI entry points for processor inspection, compilation, workload execution, and comparison.

These capabilities are not a completed VQP 0.3 release. The package version is 0.2.2 until the remaining validation and integration work is independently reviewed.

## Remaining VQP 0.3 work

- Support heterogeneous per-gate durations/errors rather than one generic single-qubit duration and one edge duration.
- Validate scheduling against explicit shared hardware resources, classical dependencies, and idling intervals; current scheduling is qubit-exclusive ASAP.
- Make the compile→schedule→noisy-simulate path available for one processor as a single first-class command; candidate comparison already uses this integrated internal path, while standalone compile and standard experiment execution remain separate workflows.
- Add vendor-specific calibration adapters, uncertainty propagation into noise/architecture results, and independent fixtures from real user-provided schemas; JSON/YAML values must already use SI units.
- Add statistical shot-based QAOA/VQE metrics, uncertainty estimates, more optimizer robustness checks, and additional independently derived analytic cases.
- Expand topology and gate-equivalence tests, uncertainty propagation into analysis, resource guards on all research paths, and full single-processor acceptance workflow tests.
- Complete independent review, clean build/install checks, security scan, actual CI matrix evidence, and a reviewable pull request.

## Longer-term research directions

- Mixed-state entanglement measures and richer characterization statistics.
- Pulse/Hamiltonian-level simulation and crosstalk or correlated-noise models, only with clearly specified physical assumptions.
- Larger-scale design-space search with resource-aware parallel execution and sensitivity analysis.
- Calibration ingestion adapters for specific, documented vendor data schemas.
