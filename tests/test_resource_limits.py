"""Category I: Resource-limit and memory-guard tests."""

import pytest

from qplastic.core.resource_limits import check_memory, estimate_memory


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
