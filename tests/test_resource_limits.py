"""Category I: Resource-limit and memory-guard tests."""

import pytest
from qiskit_aer.noise import NoiseModel

from qplastic.backends.aer_backend import execute_circuit, execute_noisy_circuit
from qplastic.core import resource_limits
from qplastic.core.resource_limits import check_memory, estimate_memory
from qplastic.quantum.circuits import build_circuit
from qplastic.quantum.states import basis_state, zero_state


def test_estimate_memory_formulas() -> None:
    assert estimate_memory(2, "statevector") == 16 * 4
    assert estimate_memory(2, "density") == 16 * 16
    with pytest.raises(ValueError):
        estimate_memory(2, "invalid")  # type: ignore[arg-type]


def test_check_memory_allows_small_and_rejects_oversized() -> None:
    check_memory(2, method="statevector")
    # 40 qubits statevector requires 16 * 2^40 bytes = 16 TiB -> must be rejected
    with pytest.raises(MemoryError):
        check_memory(40, method="statevector")
    # 25 qubits density matrix requires 16 * 4^25 bytes -> must be rejected
    with pytest.raises(MemoryError):
        check_memory(25, method="density")


def test_extreme_dimensions_are_rejected_without_huge_integer_exponents() -> None:
    with pytest.raises(MemoryError, match="addressable-size limit"):
        estimate_memory(10**100, method="statevector")
    with pytest.raises(MemoryError, match="addressable-size limit"):
        resource_limits.check_array_allocation(10**1000, label="malformed huge request")


def test_finite_cgroup_limit_with_unreadable_usage_fails_closed(tmp_path, monkeypatch) -> None:
    (tmp_path / "memory.max").write_text("1048576", encoding="utf-8")
    version, limit, usage, available = resource_limits._cgroup_memory_info(
        cgroup_v2_dir=tmp_path,
        cgroup_v1_dir=tmp_path / "missing-v1",
    )
    assert (version, limit, usage, available) == ("v2", 1048576, None, None)
    monkeypatch.setattr(resource_limits, "_host_available_ram_bytes", lambda: 10**9)
    monkeypatch.setattr(
        resource_limits,
        "_cgroup_memory_info",
        lambda **kwargs: ("v2", 1048576, None, None),
    )
    assert resource_limits._available_ram_bytes() == 0
    with pytest.raises(MemoryError):
        check_memory(1, method="statevector")


def test_low_level_apis_enforce_memory_preflight() -> None:
    with pytest.raises(MemoryError):
        zero_state(40)
    with pytest.raises(MemoryError):
        basis_state("0" * 40)
    ops = build_circuit([("H", (0,), ())], n_qubits=25)
    with pytest.raises(MemoryError):
        _ = ops[0].matrix
    with pytest.raises(MemoryError):
        execute_circuit([], 40, shots=10)
    with pytest.raises(MemoryError):
        execute_noisy_circuit([], 25, noise_model=NoiseModel(), shots=10)
