import math
from typing import Dict, Sequence, Set, Tuple

import numpy as np


def _immutable_array(data: object) -> np.ndarray:
    """Create a bytes-backed read-only complex128 NumPy array.

    Backing the array with an immutable ``bytes`` buffer prevents callers from
    re-enabling ``WRITEABLE`` via ``arr.setflags(write=True)``.
    """
    arr = np.asarray(data, dtype=np.complex128)
    view = np.frombuffer(arr.tobytes(), dtype=np.complex128).reshape(arr.shape)
    return view


# Define basic single-qubit gate matrices (bytes-backed immutable numpy arrays)
I = _immutable_array([[1, 0], [0, 1]])
X = _immutable_array([[0, 1], [1, 0]])
Y = _immutable_array([[0, -1j], [1j, 0]])
Z = _immutable_array([[1, 0], [0, -1]])
H = _immutable_array((1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128))
S = _immutable_array([[1, 0], [0, 1j]])
T = _immutable_array([[1, 0], [0, np.exp(1j * np.pi / 4)]])


def _validate_angle(theta: float) -> float:
    if isinstance(theta, bool):
        raise ValueError(f"Rotation angle cannot be a boolean, got {theta!r}")
    val = float(theta)
    if not math.isfinite(val):
        raise ValueError(f"Rotation angle must be finite, got {theta!r}")
    return val


def rotation_x(theta: float) -> np.ndarray:
    """Return immutable RX(theta) matrix."""
    t = _validate_angle(theta)
    return _immutable_array(np.cos(t / 2) * I - 1j * np.sin(t / 2) * X)


def rotation_y(theta: float) -> np.ndarray:
    """Return immutable RY(theta) matrix."""
    t = _validate_angle(theta)
    return _immutable_array(np.cos(t / 2) * I - 1j * np.sin(t / 2) * Y)


def rotation_z(theta: float) -> np.ndarray:
    """Return immutable RZ(theta) matrix."""
    t = _validate_angle(theta)
    return _immutable_array(np.cos(t / 2) * I - 1j * np.sin(t / 2) * Z)


# Two-qubit gates as immutable 4x4 matrices
CNOT = _immutable_array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
CZ = _immutable_array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]])
SWAP = _immutable_array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

GATE_ALIASES: Dict[str, str] = {"ID": "I", "CX": "CNOT"}
SINGLE_QUBIT_FIXED_GATES: Set[str] = {"I", "X", "Y", "Z", "H", "S", "T"}
PARAM_SINGLE_QUBIT_GATES: Set[str] = {"RX", "RY", "RZ"}
TWO_QUBIT_GATES: Set[str] = {"CNOT", "CZ", "SWAP"}

_FIXED_SINGLE_MAP: Dict[str, np.ndarray] = {
    "I": I,
    "X": X,
    "Y": Y,
    "Z": Z,
    "H": H,
    "S": S,
    "T": T,
}
_TWO_MAP: Dict[str, np.ndarray] = {
    "CNOT": CNOT,
    "CZ": CZ,
    "SWAP": SWAP,
}


def canonical_gate_spec(
    name: str, params: Sequence[float] = ()
) -> Tuple[str, int, np.ndarray, Tuple[float, ...]]:
    """Validate and resolve a gate name and parameters to canonical form.

    Returns ``(canonical_name, arity, immutable_local_matrix, validated_params)``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Gate name must be a non-empty string, got {name!r}")
    canon = GATE_ALIASES.get(name.strip().upper(), name.strip().upper())

    if isinstance(params, (str, bytes)):
        raise ValueError(f"Gate parameters must be a sequence of numbers, got {params!r}")
    norm_params: list[float] = []
    for p in params:
        if isinstance(p, bool) or not isinstance(p, (int, float, np.integer, np.floating)):
            raise ValueError(f"Gate '{canon}' parameter must be a real number, got {p!r}")
        fp = float(p)
        if not math.isfinite(fp):
            raise ValueError(f"Gate '{canon}' parameter must be finite, got {p!r}")
        norm_params.append(fp)

    if canon in SINGLE_QUBIT_FIXED_GATES:
        if len(norm_params) != 0:
            raise ValueError(f"Gate '{canon}' takes no parameters, got {tuple(norm_params)}")
        return canon, 1, _FIXED_SINGLE_MAP[canon], ()

    if canon in PARAM_SINGLE_QUBIT_GATES:
        if len(norm_params) != 1:
            raise ValueError(
                f"Gate '{canon}' requires exactly 1 parameter, got {tuple(norm_params)}"
            )
        theta = norm_params[0]
        rot_fn = {"RX": rotation_x, "RY": rotation_y, "RZ": rotation_z}[canon]
        return canon, 1, rot_fn(theta), (theta,)

    if canon in TWO_QUBIT_GATES:
        if len(norm_params) != 0:
            raise ValueError(f"Gate '{canon}' takes no parameters, got {tuple(norm_params)}")
        return canon, 2, _TWO_MAP[canon], ()

    raise ValueError(f"Unsupported gate '{name}'")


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
    "GATE_ALIASES",
    "SINGLE_QUBIT_FIXED_GATES",
    "PARAM_SINGLE_QUBIT_GATES",
    "TWO_QUBIT_GATES",
    "canonical_gate_spec",
]
