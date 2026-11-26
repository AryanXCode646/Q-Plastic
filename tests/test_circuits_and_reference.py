"""Categories D & E: Circuit construction and NumPy reference backend tests."""

import math

import numpy as np
import pytest

from qplastic.backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from qplastic.quantum.circuits import build_circuit
from qplastic.quantum.states import basis_state, is_normalized, probability_dict, state_equal


def test_circuit_validation_errors() -> None:
    with pytest.raises(ValueError):
        build_circuit([("H", (0,), ())], n_qubits=0)
    with pytest.raises(ValueError):
        build_circuit([("H", (2,), ())], n_qubits=2)
    with pytest.raises(ValueError):
        build_circuit([("CNOT", (0, 0), ())], n_qubits=2)
    with pytest.raises(ValueError):
        build_circuit([("RX", (0,), ())], n_qubits=1)
    with pytest.raises(ValueError):
        build_circuit([("UNKNOWN", (0,), ())], n_qubits=1)


def test_reference_superposition_and_bell_state() -> None:
    ops_sup = build_circuit([("H", (0,), ())], 1)
    sv_sup = execute_reference(ops_sup, 1)
    assert is_normalized(sv_sup)
    expected_sup = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    assert state_equal(sv_sup, expected_sup)

    ops_bell = build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2)
    sv_bell = execute_reference(ops_bell, 2)
    assert is_normalized(sv_bell)
    expected_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    assert state_equal(sv_bell, expected_bell)
    probs = probability_dict(sv_bell, 2)
    assert np.isclose(probs["00"], 0.5)
    assert np.isclose(probs["11"], 0.5)
    assert np.isclose(probs["01"], 0.0)
    assert np.isclose(probs["10"], 0.0)


def test_reference_asymmetric_qubit_ordering() -> None:
    # X on q0 in 2-qubit system -> |10>
    sv_x0 = execute_reference(build_circuit([("X", (0,), ())], 2), 2)
    assert state_equal(sv_x0, basis_state("10"))

    # X on q1 in 2-qubit system -> |01>
    sv_x1 = execute_reference(build_circuit([("X", (1,), ())], 2), 2)
    assert state_equal(sv_x1, basis_state("01"))

    # X(1) followed by CNOT(control=1, target=0) -> |11>
    sv_cnot_rev = execute_reference(build_circuit([("X", (1,), ()), ("CNOT", (1, 0), ())], 2), 2)
    assert state_equal(sv_cnot_rev, basis_state("11"))

    # X(0) followed by SWAP(0, 1) -> |01>
    sv_swap = execute_reference(build_circuit([("X", (0,), ()), ("SWAP", (0, 1), ())], 2), 2)
    assert state_equal(sv_swap, basis_state("01"))


def test_reference_qubit_limit() -> None:
    with pytest.raises(ValueError):
        execute_reference([], MAX_REFERENCE_QUBITS + 1)
