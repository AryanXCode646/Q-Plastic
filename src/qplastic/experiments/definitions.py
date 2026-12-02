"""Experiment definitions and analytical reference expectations for VQP 0.1 & 0.2."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from ..quantum.circuits import GateOp, build_circuit

EXPERIMENT_ALIASES = {
    "superposition": "superposition",
    "bell-state": "bell_state",
    "bell_state": "bell_state",
    "excited-state": "excited_state",
    "excited_state": "excited_state",
    "ground-state": "ground_state",
    "ground_state": "ground_state",
    "ghz-3q": "ghz_3q",
    "ghz_3q": "ghz_3q",
}


def canonical_experiment_name(name: str) -> str:
    """Normalize experiment name (accepts hyphenated or underscored names)."""
    key = name.strip().lower()
    if key not in EXPERIMENT_ALIASES:
        raise ValueError(
            f"Unknown experiment {name!r}. Available experiments: "
            "superposition, bell-state, excited-state, ground-state, ghz-3q"
        )
    return EXPERIMENT_ALIASES[key]


def superposition_circuit(n_qubits: int = 1) -> List[GateOp]:
    """Prepare |0>, apply Hadamard on qubit 0."""
    return build_circuit([("H", (0,), ())], n_qubits)


def bell_state_circuit() -> List[GateOp]:
    """Prepare |00> -> H(0) -> CNOT(0, 1) -> (|00> + |11>) / sqrt(2)."""
    return build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ())], 2)


def excited_state_circuit() -> List[GateOp]:
    """Prepare |0> -> X(0) -> |1>."""
    return build_circuit([("X", (0,), ())], 1)


def ground_state_circuit() -> List[GateOp]:
    """Prepare |0> -> I(0) -> |0>."""
    return build_circuit([("I", (0,), ())], 1)


def ghz_3q_circuit() -> List[GateOp]:
    """Prepare 3-qubit GHZ state on linear connectivity: H(0), CNOT(0,1), CNOT(1,2)."""
    return build_circuit([("H", (0,), ()), ("CNOT", (0, 1), ()), ("CNOT", (1, 2), ())], 3)


def theoretical_probabilities(name: str) -> Dict[str, float]:
    """Return analytical ideal computational-basis probabilities for an experiment."""
    canon = canonical_experiment_name(name)
    if canon == "superposition":
        return {"0": 0.5, "1": 0.5}
    if canon == "bell_state":
        return {"00": 0.5, "01": 0.0, "10": 0.0, "11": 0.5}
    if canon == "excited_state":
        return {"0": 0.0, "1": 1.0}
    if canon == "ground_state":
        return {"0": 1.0, "1": 0.0}
    if canon == "ghz_3q":
        probs = {f"{i:03b}": 0.0 for i in range(8)}
        probs["000"] = 0.5
        probs["111"] = 0.5
        return probs
    raise ValueError(f"Unsupported experiment {name!r}")


def theoretical_statevector(name: str) -> np.ndarray:
    """Return analytical ideal statevector in canonical big-endian order."""
    canon = canonical_experiment_name(name)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if canon == "superposition":
        return np.array([inv_sqrt2, inv_sqrt2], dtype=np.complex128)
    if canon == "bell_state":
        return np.array([inv_sqrt2, 0.0, 0.0, inv_sqrt2], dtype=np.complex128)
    if canon == "excited_state":
        return np.array([0.0, 1.0], dtype=np.complex128)
    if canon == "ground_state":
        return np.array([1.0, 0.0], dtype=np.complex128)
    if canon == "ghz_3q":
        sv = np.zeros(8, dtype=np.complex128)
        sv[0] = inv_sqrt2
        sv[7] = inv_sqrt2
        return sv
    raise ValueError(f"Unsupported experiment {name!r}")


__all__ = [
    "canonical_experiment_name",
    "superposition_circuit",
    "bell_state_circuit",
    "excited_state_circuit",
    "ground_state_circuit",
    "ghz_3q_circuit",
    "theoretical_probabilities",
    "theoretical_statevector",
]
