# Resource & Memory Limits

Q-Plastic is designed for conventional CPU environments with finite RAM and container memory limits.

## Memory Detection & Conservative Fallback Policy (`src/qplastic/core/resource_limits.py`)

- **Host & Linux cgroup-aware detection:** `_available_ram_bytes()` inspects host available RAM (`psutil.virtual_memory().available` or `/proc/meminfo` `MemAvailable`) and Linux cgroup v2 (`/sys/fs/cgroup/memory.max`, `memory.current`) or cgroup v1 (`/sys/fs/cgroup/memory/memory.limit_in_bytes`, `memory.usage_in_bytes`). When a finite cgroup limit is active, effective available memory is `min(host_available, cgroup_remaining)`. Unlimited cgroup values (`"max"` in v2, `>= 2^60` in v1) and unreadable/malformed files are never misinterpreted as zero memory.
- **No fail-open when memory is unavailable:** When neither host RAM nor a finite cgroup limit can be measured (`_available_ram_bytes() is None`), `check_memory()` and `check_array_allocation()` enforce a validated conservative fallback policy budget instead of skipping protection.
  - Default fallback budget: `512 MiB` (`DEFAULT_FALLBACK_MEMORY_MB = 512`), sufficient for small/medium local CPU simulations while rejecting multi-gigabyte allocations.
  - Configurable via `QPLASTIC_FALLBACK_MEMORY_MB` (validated as a finite positive number of MiB).
  - The fallback budget is a **policy limit**, not actual measured free RAM.
- **Diagnostics:** `get_memory_diagnostics()` reports `measurement_status`, `fallback_active`, `fallback_budget_bytes`, `fallback_policy_note`, `cgroup_version`, `cgroup_limit_bytes`, `cgroup_available_bytes`, `process_rss_bytes`, and `rss_measurement_status`.

## Memory Quantity Distinctions

- **Raw state storage:** Exact byte size of the primary `complex128` statevector ($16 \cdot 2^n$) or density matrix ($16 \cdot 4^n$).
- **Temporary workspace estimate:** Conservative heuristic preflight estimate covering intermediate buffers (e.g., `2.5x` for simulation/Kronecker workspace, or `estimate_density_validation_bytes` for Hermiticity/symmetrization/`eigvalsh`/purity). This is a preflight guard, **not** a guarantee of exact peak RSS.
- **Current process RSS:** Resident set size from `psutil` or `/proc/self/status` (`VmRSS`).
- **Measured peak RSS:** OS-level high-water mark (not predicted by preflight).
- **Available memory:** Effective measured host/cgroup memory, or the fallback policy budget when unavailable.

## Protected APIs

Memory preflight runs **before** expensive dtype conversions or large allocations in:
- `ProcessorService.validate` / `ProcessorService.execute`
- `execute_circuit` and `execute_noisy_circuit` (`aer_backend.py`)
- `zero_state`, `basis_state`, and `tensor_product` (`states.py`, inspecting shapes/dtypes before `complex128` conversion)
- `validate_density_matrix` (`noise/validation.py`, inspecting shape/dtype and estimating conversion + Hermiticity + `eigvalsh` + purity workspace before conversion)
- `GateOp.matrix` (`circuits.py`, guarded as `density` since it allocates $2^n \times 2^n$)
- `run_experiment` and `run_circuit_spec` (`runner.py`)

Public state utilities (`normalize`, `is_normalized`, `state_equal`, `probability_distribution`, and `expectation_value`) inspect array shape/dtype and preflight complex-conversion and derived workspaces before converting non-`complex128` NumPy arrays. `purity` delegates the raw input to density-matrix validation so conversion remains behind its preflight. The estimates include workspace heuristics and do not predict exact peak RSS. If a finite cgroup memory cap is present but its current usage cannot be read, resource checks fail closed rather than treating the full cap as free memory. Dimension requests whose byte count exceeds the platform addressable-size limit are rejected before exponentiation or allocation.
