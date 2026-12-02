# Resource & Memory Limits

Q-Plastic is designed for conventional CPU environments with finite RAM.

## Memory Estimators (`src/qplastic/core/resource_limits.py`)

- `estimate_memory(n_qubits, method, precision)`:
  - `statevector`: $b \cdot 2^n$ bytes ($b = 8$ for `complex64`, $b = 16$ for `complex128`).
  - `density`: $b \cdot 4^n$ bytes.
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
- `zero_state` and `basis_state` (`states.py`)
- `GateOp.matrix` (`circuits.py`, guarded as `density` since it allocates $2^n \times 2^n$)
- `run_experiment` (`runner.py`)

Process resident set size (RSS) is recorded per experiment via `get_process_rss_bytes()`.
