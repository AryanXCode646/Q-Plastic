"""Categories F, G, & H: Aer backend, measurement parsing, and statistical tests."""

import math
import random

import pytest

from qplastic.backends.aer_backend import execute_circuit
from qplastic.backends.reference_backend import execute_reference
from qplastic.quantum.circuits import build_circuit
from qplastic.quantum.states import state_equal


@pytest.mark.parametrize(
    "n_qubits,seq",
    [
        (1, [("H", (0,), ())]),
        (1, [("RX", (0,), (0.7,)), ("RY", (0,), (1.1,)), ("RZ", (0,), (0.4,))]),
        (1, [("Y", (0,), ())]),
        (1, [("Z", (0,), ())]),
        (1, [("S", (0,), ())]),
        (1, [("T", (0,), ())]),
        (1, [("X", (0,), ()), ("H", (0,), ()), ("RY", (0,), (0.37,))]),
        (2, [("X", (0,), ())]),
        (2, [("X", (1,), ())]),
        (2, [("H", (0,), ()), ("CNOT", (0, 1), ())]),
        (2, [("X", (1,), ()), ("CNOT", (1, 0), ())]),
        (2, [("H", (0,), ()), ("S", (0,), ()), ("CZ", (0, 1), ()), ("SWAP", (0, 1), ())]),
        (2, [("X", (0,), ()), ("H", (1,), ()), ("CZ", (1, 0), ()), ("SWAP", (1, 0), ())]),
        (2, [("RY", (0,), (1.2,)), ("T", (1,), ()), ("CNOT", (0, 1), ())]),
    ],
)
def test_aer_matches_numpy_reference_statevector(n_qubits: int, seq: list) -> None:
    ops = build_circuit(seq, n_qubits)
    ref_sv = execute_reference(ops, n_qubits)
    counts, aer_sv = execute_circuit(ops, n_qubits, shots=256, seed=42)
    assert sum(counts.values()) == 256
    assert state_equal(aer_sv, ref_sv, atol=1e-8)


def test_aer_asymmetric_measurement_bitstring_mapping() -> None:
    # X on q0 in a 2-qubit circuit must yield '10' (q0=1, q1=0)
    ops = build_circuit([("X", (0,), ())], 2)
    counts, _ = execute_circuit(ops, 2, shots=100, seed=7)
    assert counts == {"10": 100}

    # X on q1 must yield '01' (q0=0, q1=1)
    ops1 = build_circuit([("X", (1,), ())], 2)
    counts1, _ = execute_circuit(ops1, 2, shots=100, seed=7)
    assert counts1 == {"01": 100}


def test_aer_selected_measurements_preserve_requested_order() -> None:
    ops = build_circuit([("X", (0,), ())], 2)
    counts, _ = execute_circuit(ops, 2, shots=32, seed=3, measurements=[1, 0])
    assert counts == {"01": 32}


def test_seeded_randomized_three_qubit_circuits_match_reference_backend() -> None:
    rng = random.Random(81723)
    single_gates = ["H", "X", "Y", "Z", "S", "T", "RX", "RY", "RZ"]
    two_qubit_gates = ["CNOT", "CZ", "SWAP"]
    for _ in range(8):
        sequence: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
        for _ in range(10):
            if rng.random() < 0.72:
                gate = rng.choice(single_gates)
                target = rng.randrange(3)
                params = (rng.uniform(-math.pi, math.pi),) if gate in {"RX", "RY", "RZ"} else ()
                sequence.append((gate, (target,), params))
            else:
                gate = rng.choice(two_qubit_gates)
                a, b = rng.sample(range(3), 2)
                sequence.append((gate, (a, b), ()))
        operations = build_circuit(sequence, 3)
        reference = execute_reference(operations, 3)
        _, aer_state = execute_circuit(operations, 3, shots=8, seed=192)
        assert state_equal(reference, aer_state, atol=1e-9)


def test_aer_seed_reproducibility() -> None:
    ops = build_circuit([("H", (0,), ())], 1)
    c1, _ = execute_circuit(ops, 1, shots=1024, seed=42)
    c2, _ = execute_circuit(ops, 1, shots=1024, seed=42)
    assert c1 == c2


def test_statistical_superposition_and_bell_state() -> None:
    shots = 4096
    # Standard error for p=0.5 is sqrt(0.25 / 4096) ~= 0.0078125; 5-sigma bound ~= 0.039
    tol = 5.0 * math.sqrt(0.25 / shots)

    sup_ops = build_circuit([("H", (0,), ())], 1)
    sup_counts, _ = execute_circuit(sup_ops, 1, shots=shots, seed=42)
    assert sum(sup_counts.values()) == shots
    assert abs(sup_counts.get("0", 0) / shots - 0.5) <= tol
    assert abs(sup_counts.get("1", 0) / shots - 0.5) <= tol

    bell_ops = build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2)
    bell_counts, _ = execute_circuit(bell_ops, 2, shots=shots, seed=42)
    assert sum(bell_counts.values()) == shots
    assert bell_counts.get("01", 0) == 0
    assert bell_counts.get("10", 0) == 0
    assert abs(bell_counts.get("00", 0) / shots - 0.5) <= tol
    assert abs(bell_counts.get("11", 0) / shots - 0.5) <= tol


def test_aer_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        execute_circuit([], 0, shots=10)
    with pytest.raises(ValueError):
        execute_circuit([], 1, shots=0)
