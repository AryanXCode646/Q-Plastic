# -*- coding: utf-8 -*-
"""Adapter translating :class:`NoiseConfig` into a Qiskit Aer ``NoiseModel``."""

from __future__ import annotations

from typing import Dict, List, Optional

from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    ReadoutError,
    amplitude_damping_error,
    depolarizing_error,
    phase_damping_error,
    thermal_relaxation_error,
)

from .config import NoiseConfig
from .models import readout_assignment_matrix

DEFAULT_1Q_GATES: List[str] = ["id", "x", "y", "z", "h", "s", "t", "rx", "ry", "rz"]
DEFAULT_2Q_GATES: List[str] = ["cx", "cz", "swap"]

_TIME_UNIT_SCALE_SECONDS: Dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}


def _compose_error(existing: Optional[QuantumError], nxt: QuantumError) -> QuantumError:
    """Compose ``nxt`` after ``existing`` (``existing`` applied first, then ``nxt``)."""
    if existing is None:
        return nxt
    return existing.compose(nxt)


def build_aer_noise_model(cfg: NoiseConfig) -> Optional[NoiseModel]:
    """Build a Qiskit Aer ``NoiseModel`` from ``cfg``.

    Returns ``None`` if ``cfg.enabled`` is ``False``.
    Channels are composed onto target gate instructions in ``cfg.noise.composition_order``.
    """
    if not cfg.enabled:
        return None

    nb = cfg.noise
    noise_model = NoiseModel()

    err_1q_by_gate: Dict[str, QuantumError] = {}
    err_2q_by_gate: Dict[str, QuantumError] = {}

    def _add_1q(gates: List[str], err: QuantumError) -> None:
        for g in gates:
            err_1q_by_gate[g] = _compose_error(err_1q_by_gate.get(g), err)

    def _add_2q(gates: List[str], err: QuantumError) -> None:
        for g in gates:
            err_2q_by_gate[g] = _compose_error(err_2q_by_gate.get(g), err)

    for channel_name in nb.composition_order:
        if channel_name == "depolarizing":
            if nb.single_qubit is not None:
                gates = nb.single_qubit.target_gates or DEFAULT_1Q_GATES
                _add_1q(gates, depolarizing_error(nb.single_qubit.probability, 1))
            if nb.two_qubit is not None:
                gates = nb.two_qubit.target_gates or DEFAULT_2Q_GATES
                _add_2q(gates, depolarizing_error(nb.two_qubit.probability, 2))

        elif channel_name == "amplitude_damping" and nb.amplitude_damping is not None:
            ad = nb.amplitude_damping
            gates = ad.target_gates or DEFAULT_1Q_GATES
            _add_1q(
                gates,
                amplitude_damping_error(
                    ad.gamma, excited_state_population=ad.excited_state_population
                ),
            )

        elif channel_name == "phase_damping" and nb.phase_damping is not None:
            pd = nb.phase_damping
            gates = pd.target_gates or DEFAULT_1Q_GATES
            _add_1q(gates, phase_damping_error(pd.lam))

        elif channel_name == "thermal_relaxation" and nb.thermal_relaxation is not None:
            tr = nb.thermal_relaxation
            scale = _TIME_UNIT_SCALE_SECONDS[tr.time_unit]
            t1_s = tr.t1 * scale
            t2_s = tr.t2 * scale
            dt1_s = tr.single_qubit_gate_time * scale
            dt2_s = tr.two_qubit_gate_time * scale
            err1 = thermal_relaxation_error(
                t1_s, t2_s, dt1_s, excited_state_population=tr.excited_state_population
            )
            _add_1q(tr.single_qubit_gates or DEFAULT_1Q_GATES, err1)
            err2_single = thermal_relaxation_error(
                t1_s, t2_s, dt2_s, excited_state_population=tr.excited_state_population
            )
            err2 = err2_single.tensor(err2_single)
            _add_2q(tr.two_qubit_gates or DEFAULT_2Q_GATES, err2)

    for gate, err in err_1q_by_gate.items():
        noise_model.add_all_qubit_quantum_error(err, [gate])
    for gate, err in err_2q_by_gate.items():
        noise_model.add_all_qubit_quantum_error(err, [gate])

    if nb.readout is not None:
        assign = readout_assignment_matrix(nb.readout.p1_given_0, nb.readout.p0_given_1)
        noise_model.add_all_qubit_readout_error(ReadoutError(assign))

    return noise_model


__all__ = ["build_aer_noise_model", "DEFAULT_1Q_GATES", "DEFAULT_2Q_GATES"]
