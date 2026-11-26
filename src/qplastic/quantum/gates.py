import numpy as np

# Define basic single-qubit gate matrices (numpy arrays)
I = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def rotation_x(theta: float) -> np.ndarray:
    """Return RX(theta) matrix."""
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * X


def rotation_y(theta: float) -> np.ndarray:
    """Return RY(theta) matrix."""
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * Y


def rotation_z(theta: float) -> np.ndarray:
    """Return RZ(theta) matrix."""
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * Z


# Two-qubit gates as 4x4 matrices
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

CZ = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=complex)

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)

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
