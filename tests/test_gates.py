"""Category A: Gate matrix, unitarity, and algebraic identity tests."""

import numpy as np
import pytest

from qplastic.quantum.gates import (
    CNOT,
    CZ,
    SWAP,
    H,
    I,
    S,
    T,
    X,
    Y,
    Z,
    rotation_x,
    rotation_y,
    rotation_z,
)


def is_unitary(matrix: np.ndarray) -> bool:
    eye = np.eye(matrix.shape[0], dtype=np.complex128)
    return bool(
        np.allclose(matrix.conj().T @ matrix, eye, atol=1e-10)
        and np.allclose(matrix @ matrix.conj().T, eye, atol=1e-10)
    )


@pytest.mark.parametrize("gate", [I, X, Y, Z, H, S, T])
def test_single_qubit_gate_unitary(gate: np.ndarray) -> None:
    assert gate.shape == (2, 2)
    assert is_unitary(gate)


@pytest.mark.parametrize("theta", [0.0, np.pi / 4, np.pi / 2, np.pi, -1.23])
def test_rotation_gates_unitary(theta: float) -> None:
    for fn in (rotation_x, rotation_y, rotation_z):
        mat = fn(theta)
        assert mat.shape == (2, 2)
        assert is_unitary(mat)


@pytest.mark.parametrize("gate", [CNOT, CZ, SWAP])
def test_two_qubit_gate_unitary(gate: np.ndarray) -> None:
    assert gate.shape == (4, 4)
    assert is_unitary(gate)


def test_gate_identities_and_transformations() -> None:
    assert np.allclose(X @ X, I)
    assert np.allclose(Y @ Y, I)
    assert np.allclose(Z @ Z, I)
    assert np.allclose(H @ H, I)
    assert np.allclose(H @ X @ H, Z)
    assert np.allclose(S @ S, Z)
    assert np.allclose(T @ T, S)
    assert np.allclose(rotation_x(np.pi), -1j * X)
    assert np.allclose(rotation_y(np.pi), -1j * Y)
    assert np.allclose(rotation_z(np.pi), -1j * Z)
    assert np.allclose(CNOT @ CNOT, np.eye(4))
    assert np.allclose(CZ @ CZ, np.eye(4))
    assert np.allclose(SWAP @ SWAP, np.eye(4))


def test_gate_arrays_immutable_and_angle_validation() -> None:
    with pytest.raises(ValueError):
        X[0, 0] = 99.0 + 0.0j
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            rotation_x(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rotation_y(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rotation_z(bad)  # type: ignore[arg-type]
