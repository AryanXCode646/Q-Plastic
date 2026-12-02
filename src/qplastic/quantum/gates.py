import math

import numpy as np

# Define basic single-qubit gate matrices (read-only numpy arrays)
I = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)


def _validate_angle(theta: float) -> float:
    if isinstance(theta, bool):
        raise ValueError(f"Rotation angle cannot be a boolean, got {theta!r}")
    val = float(theta)
    if not math.isfinite(val):
        raise ValueError(f"Rotation angle must be finite, got {theta!r}")
    return val


def rotation_x(theta: float) -> np.ndarray:
    """Return RX(theta) matrix."""
    t = _validate_angle(theta)
    return np.cos(t / 2) * I - 1j * np.sin(t / 2) * X


def rotation_y(theta: float) -> np.ndarray:
    """Return RY(theta) matrix."""
    t = _validate_angle(theta)
    return np.cos(t / 2) * I - 1j * np.sin(t / 2) * Y


def rotation_z(theta: float) -> np.ndarray:
    """Return RZ(theta) matrix."""
    t = _validate_angle(theta)
    return np.cos(t / 2) * I - 1j * np.sin(t / 2) * Z


# Two-qubit gates as 4x4 matrices
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)

CZ = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=np.complex128)

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)

for _mat in (I, X, Y, Z, H, S, T, CNOT, CZ, SWAP):
    _mat.setflags(write=False)

__all__ = [
    "I",
    "X",
    "Y",
    "Z",
    "H",
    "S",
    "T",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "CNOT",
    "CZ",
    "SWAP",
]
