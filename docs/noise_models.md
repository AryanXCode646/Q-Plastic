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
   - Requires explicit `t1 > 0`, `t2 > 0`, gate durations, and `time_unit` (`ns`, `us`, `ms`, `s`), enforcing $T_2 \le 2 T_1$.

## Composition & Placement

- Single-channel `model` values (`depolarizing`, `amplitude_damping`, `phase_damping`, `readout`, `thermal_relaxation`) strictly forbid unrelated channel fields.
- Quantum gate channels are composed per gate in `composition_order`. When omitted, `composition_order` is canonically derived from the active quantum channels; when supplied, it must contain each active quantum channel exactly once with no duplicates or missing/inactive entries.
- `target_gates` fields validate instruction names, 1Q/2Q arity, and uniqueness; an explicitly empty `target_gates: []` is rejected rather than silently defaulted.
- `execute_noisy_circuit` transpiles with `optimization_level=0` so intended gates receive their configured errors without silent gate elimination.
- `build_aer_noise_details` records `effective_channels`, `target_instructions`, `effective_noise_applied`, and `zero_parameter_only`, distinguishing disabled noise (`enabled: false`) from explicit zero-probability noise (`probability: 0.0`).

## Provenance Labels

Every noise profile carries a provenance tag (`ASSUMED`, `ANALYTICAL`, `SIMULATED`, `LITERATURE-SOURCED`, `MEASURED`). All included demo profiles (`configs/noise/*.yaml`) are labeled `ASSUMED`.
