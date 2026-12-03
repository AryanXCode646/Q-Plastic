# Resource & Memory Limits

Q-Plastic is designed for conventional CPU environments with finite RAM.

## Memory Estimators (`src/qplastic/core/resource_limits.py`)

- `estimate_memory(n_qubits, method, precision)`:
  - `statevector`: $b \cdot 2^n$ bytes ($b = 16$ for `complex128`; $b = 8$ for `complex64` estimation).
  - `density`: $b \cdot 4^n$ bytes.
- `check_array_allocation(n_bytes, ...)`:
  - Preflight guard for general array allocations such as `tensor_product`.
- `estimate_total_footprint(..., workspace_multiplier=2.5)`:
  - Multiplies raw state memory by `2.5` to account conservatively for temporary buffers and simulator workspace.
- `check_memory(..., safety_factor=0.8)`:
  - Queries available RAM via `psutil.virtual_memory().available` (falling back to `/proc/meminfo` `MemAvailable`, or `0` if unavailable).
  - Raises `MemoryError` if `estimated_total_footprint > safety_factor * available_ram`.
  - Unknown available RAM (`0`) is treated conservatively (never as unlimited).

## Protected APIs

Memory preflight is enforced in:
- `ProcessorService.validate` / `ProcessorService.execute`
- `execute_circuit` and `execute_noisy_circuit` (`aer_backend.py`)
- `zero_state`, `basis_state`, and `tensor_product` (`states.py`)
- `GateOp.matrix` (`circuits.py`, guarded as `density` since it allocates $2^n \times 2^n$)
- `run_experiment` and `run_circuit_spec` (`runner.py`)

Process resident set size (RSS) is recorded per experiment via `get_process_rss_bytes()` (which returns `None` and sets `memory_measurement_status: "unavailable"` when RSS cannot be measured).
