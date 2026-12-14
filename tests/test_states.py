"""Categories B & C: Quantum state, tensor product, and entanglement tests."""

import math

import numpy as np
import pytest

from qplastic.quantum.gates import Z
from qplastic.quantum.states import (
    basis_state,
    concurrence_two_qubit,
    expectation_value,
    is_normalized,
    normalize,
    probability_dict,
    probability_distribution,
    purity,
    reduced_density_matrix_two_qubit,
    state_equal,
    tensor_product,
    zero_state,
)


def test_zero_and_basis_states() -> None:
    s0 = zero_state(2)
    assert np.allclose(s0, np.array([1, 0, 0, 0], dtype=np.complex128))
    assert np.allclose(basis_state("01"), np.array([0, 1, 0, 0], dtype=np.complex128))
    assert np.allclose(basis_state("10"), np.array([0, 0, 1, 0], dtype=np.complex128))
    with pytest.raises(ValueError):
        zero_state(0)
    with pytest.raises(ValueError):
        basis_state("02")


def test_tensor_product_ordering() -> None:
    ket0 = basis_state("0")
    ket1 = basis_state("1")
    # Big-endian: |q0=1, q1=0> == |10>
    prod = tensor_product(ket1, ket0)
    assert np.allclose(prod, basis_state("10"))
    with pytest.raises(ValueError):
        tensor_product()


def test_normalization_and_global_phase_equality() -> None:
    raw = np.array([3.0, 4.0], dtype=np.complex128)
    assert not is_normalized(raw)
    normed = normalize(raw)
    assert is_normalized(normed)
    assert np.isclose(np.linalg.norm(normed), 1.0)

    phased = np.exp(1j * 0.75) * normed
    assert state_equal(normed, phased)
    assert not state_equal(normed, basis_state("0"))

    with pytest.raises(ValueError):
        normalize(np.zeros(2, dtype=np.complex128))


def test_probabilities_and_expectation_values() -> None:
    plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    probs = probability_distribution(plus)
    assert np.allclose(probs, [0.5, 0.5])
    pdict = probability_dict(plus, n_qubits=1)
    assert np.isclose(pdict["0"], 0.5) and np.isclose(pdict["1"], 0.5)
    assert np.isclose(expectation_value(basis_state("0"), Z), 1.0)
    assert np.isclose(expectation_value(basis_state("1"), Z), -1.0)
    assert np.isclose(expectation_value(plus, Z), 0.0)


def test_normalization_and_probabilities_are_stable_for_large_finite_amplitudes() -> None:
    large = np.array([1e308, 1e308], dtype=np.complex128)
    normalized = normalize(large)
    assert np.allclose(normalized, [1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert np.allclose(probability_distribution(large), [0.5, 0.5])


def test_entanglement_concurrence_and_reduced_purity() -> None:
    # Product state |00> -> concurrence = 0, reduced purity = 1
    prod = basis_state("00")
    assert np.isclose(concurrence_two_qubit(prod), 0.0)
    assert np.isclose(purity(reduced_density_matrix_two_qubit(prod, 0)), 1.0)

    # Bell state (|00> + |11>)/sqrt(2) -> concurrence = 1, reduced purity = 0.5
    bell = (basis_state("00") + basis_state("11")) / math.sqrt(2.0)
    assert np.isclose(concurrence_two_qubit(bell), 1.0)
    assert np.isclose(purity(reduced_density_matrix_two_qubit(bell, 0)), 0.5)
    assert np.isclose(purity(reduced_density_matrix_two_qubit(bell, 1)), 0.5)


def test_numerical_validation_rejects_malformed_inputs() -> None:
    nan_state = np.array([float("nan"), 0.0], dtype=np.complex128)
    inf_state = np.array([float("inf"), 0.0], dtype=np.complex128)
    for bad in (nan_state, inf_state):
        with pytest.raises(ValueError):
            normalize(bad)
        with pytest.raises(ValueError):
            is_normalized(bad)
        with pytest.raises(ValueError):
            probability_distribution(bad)
        with pytest.raises(ValueError):
            expectation_value(bad, Z)

    # Non-Hermitian operator must be rejected
    non_hermitian = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="Hermitian"):
        expectation_value(basis_state("0"), non_hermitian)

    # Unnormalized state must be rejected by expectation_value
    with pytest.raises(ValueError, match="normalized"):
        expectation_value(np.array([2.0, 0.0], dtype=np.complex128), Z)

    # Negative tolerance must be rejected
    with pytest.raises(ValueError):
        is_normalized(basis_state("0"), atol=-1e-5)
    with pytest.raises(ValueError):
        state_equal(basis_state("0"), basis_state("0"), atol=-1e-5)
