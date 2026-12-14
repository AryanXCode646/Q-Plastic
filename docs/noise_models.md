# Quantum Noise Models

Noise profiles are configured via YAML (`schema_version: 1`) and validated by `NoiseConfig` (`src/qplastic/noise/config.py`).

## Channels & Conventions

1. **Depolarizing (`depolarizing`):**
   - Single-qubit analytical form: $\mathcal{E}(\rho) = (1 - p)\rho + p \frac{I}{2}$ for $p \in [0, 1]$.
   - Mapped to Qiskit Aer `depolarizing_error(p, 1)` (1Q) and `depolarizing_error(p, 2)` (2Q).
2. **Amplitude Damping (`amplitude_damping`):**
   - Zero-temperature Kraus operators for $\gamma \in [0, 1]$:
     $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - \gamma} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & \sqrt{\gamma} \\ 0 & 0 \end{pmatrix}$$
   - For $|1\rangle$, $P(0) = \gamma$ and $P(1) = 1 - \gamma$.
3. **Phase Damping (`phase_damping`):**
   - Pure dephasing with $\lambda \in [0, 1]$:
     $$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1 - \lambda} \end{pmatrix}, \quad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{\lambda} \end{pmatrix}$$
   - Preserves computational-basis populations and scales off-diagonal coherences by $\sqrt{1 - \lambda}$.
4. **Asymmetric Readout Error (`readout`):**
   - Assignment matrix $[[1 - P(1|0), P(1|0)], [P(0|1), 1 - P(0|1)]]$ applied at measurement via `ReadoutError`.
5. **Thermal Relaxation (`thermal_relaxation`):**
   - Requires explicit `t1 > 0`, `t2 > 0`, gate durations (`single_qubit_gate_time >= 0`, `two_qubit_gate_time >= 0`), and `time_unit` (`ns`, `us`, `ms`, `s`), enforcing $T_2 \le 2 T_1$.
   - One-qubit (`thermal_relaxation_1q`) and two-qubit (`thermal_relaxation_2q`) channels are evaluated and registered independently: a zero-duration group (`0.0`) is **not** registered as an identity channel in Aer and is recorded in `skipped_channels` with reason `zero_gate_time`.

## Composition, Zero-Parameter Channels & Circuit-Specific Provenance

- Single-channel `model` values (`depolarizing`, `amplitude_damping`, `phase_damping`, `readout`, `thermal_relaxation`) strictly forbid unrelated channel fields.
- Quantum gate channels are composed per gate in `composition_order`. When omitted, `composition_order` is canonically derived from the active quantum channels; when supplied, it must contain each active quantum channel exactly once with no duplicates or missing/inactive entries.
- `target_gates` fields validate instruction names, 1Q/2Q arity, and uniqueness; an explicitly empty `target_gates: []` is rejected rather than silently defaulted.
- Zero-probability channels (`probability: 0.0`, `gamma: 0.0`, `lam: 0.0`, or `p1_given_0 == p0_given_1 == 0.0`) and zero-duration thermal channels are never registered as effective channels in Aer; they are tracked in `skipped_channels` (`zero_probability` / `zero_gate_time`).
- `evaluate_circuit_noise_provenance` is the single authoritative provenance evaluator shared by both `ProcessorService.execute()` and `runner.py`. It inspects the actual transpiled circuit instructions (`tqc.count_ops()`), selected measurement qubits, and Aer `noise_model.noise_instructions` after execution. `ProcessorExecutionResult.noise_enabled`, `CircuitNoiseProvenance.noise_applied_to_circuit`, and experiment `metadata["noise_enabled"]` are `true` **only** when at least one nonzero configured channel actually matched an instruction executed in the transpiled circuit (or `measure` on selected qubits for readout noise). Unmatched profiles report `noise_applied_to_circuit: false` and `noise_skipped_reason: "no_matching_circuit_instructions"`.
- `NoiseConfig` and all nested channel schemas are frozen (`frozen=True`, tuple-backed gate/order sequences) so validated configurations and their SHA-256 hashes cannot drift after construction. `NoiseBuildDetails` and `CircuitNoiseProvenance` store immutable internal snapshots and return defensive copies from properties and `to_metadata()`.

## Provenance Labels

Noise profile provenance values are validated by the noise schema; all included demo profiles (`configs/noise/*.yaml`) are labeled `ASSUMED`. Processor device-property provenance uses `ASSUMED`, `SYNTHETIC`, `IMPORTED_CALIBRATION`, or `MEASURED`. A `MEASURED` label requires source and acquisition metadata but is not independently authenticated by Q-Plastic.

## Heterogeneous device-derived noise

The Python API `build_device_noise_model(processor_config)` derives Aer channels per physical operation. `ProcessorService.execute(..., device_noise=True)` uses this model with the density-matrix backend, and experiment/circuit CLI commands expose `--device-noise` when a processor is supplied. Generic qubit/edge error and duration values apply as fallbacks; operation-specific `gate_calibrations` override the corresponding value. Error values are interpreted as depolarizing parameters. T1/T2 relaxation is applied only when T1, T2, and the selected operation duration are all declared. Readout errors are applied per qubit only when both assignment probabilities are known. Missing properties are listed in `device_noise_details.missing_parameters`; unknown values are never replaced with defaults.

The report retains the processor configuration hash and parameter provenance. For an undirected heterogeneous edge, separate operand-order channels are constructed so endpoint-specific relaxation follows the physical qubit operands. The model is an explicitly parameterized channel construction, not a claim that the supplied values are measured or that the channel captures all hardware effects. Correlated noise, crosstalk, idle-time relaxation, leakage, and pulse-level effects are not included in this adapter. The architecture comparison workflow applies this model to each routed candidate and remaps sampled measurements through the final layout.

## Channel interpretation and source

The configured gate-error value is used as Aer’s depolarizing parameter $\lambda$ in $\mathcal{E}(\rho)=(1-\lambda)\rho+\lambda I/2^n$. It is an explicit channel parameter, not automatically a measured average gate infidelity; conversions between reported fidelities and $\lambda$ depend on the fidelity convention and noise assumptions. See the [Aer depolarizing channel definition](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html).

For thermal relaxation over duration $t$, the zero-temperature population relaxation follows $P_1(t)=P_1(0)e^{-t/T_1}$ and coherence decays as $e^{-t/T_2}$. The compatible pure-dephasing rate is $1/T_\phi=1/T_2-1/(2T_1)$, so complete positivity requires $T_2\leq 2T_1$. Q-Plastic delegates the combined channel construction to Aer’s `thermal_relaxation_error(T1, T2, t)`; Aer documents these inputs and constraint in its [API reference](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.thermal_relaxation_error.html) and [noise-model tutorial](https://qiskit.github.io/qiskit-aer/tutorials/3_building_noise_models.html). The implementation assumes equilibrium excited-state population zero because no temperature or thermal population is currently represented in the processor schema.
