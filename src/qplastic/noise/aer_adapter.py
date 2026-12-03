# -*- coding: utf-8 -*-
"""Adapter translating :class:`NoiseConfig` into a Qiskit Aer ``NoiseModel``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    ReadoutError,
    amplitude_damping_error,
    depolarizing_error,
    phase_damping_error,
    thermal_relaxation_error,
)

from .config import AER_1Q_INSTRUCTIONS, AER_2Q_INSTRUCTIONS, NoiseConfig
from .models import readout_assignment_matrix

DEFAULT_1Q_GATES: List[str] = list(AER_1Q_INSTRUCTIONS)
DEFAULT_2Q_GATES: List[str] = list(AER_2Q_INSTRUCTIONS)

_TIME_UNIT_SCALE_SECONDS: Dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}


@dataclass(frozen=True)
class NoiseBuildDetails:
    """Detailed build record for an Aer ``NoiseModel`` and its effective metadata."""

    noise_model: Optional[NoiseModel]
    configured_model: str
    active_channels: List[str]
    effective_channels: List[str]
    target_instructions: Dict[str, List[str]]
    channel_parameters: Dict[str, Any]
    composition_order: List[str]
    provenance: str
    effective_noise_applied: bool
    zero_parameter_only: bool
    skipped_channels: Dict[str, str] = field(default_factory=dict)

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary for experiment provenance."""
        return {
            "configured_model": self.configured_model,
            "active_channels": list(self.active_channels),
            "effective_channels": list(self.effective_channels),
            "target_instructions": {k: list(v) for k, v in self.target_instructions.items()},
            "channel_parameters": dict(self.channel_parameters),
            "composition_order": list(self.composition_order),
            "provenance": self.provenance,
            "effective_noise_applied": self.effective_noise_applied,
            "zero_parameter_only": self.zero_parameter_only,
            "skipped_channels": dict(self.skipped_channels),
        }


@dataclass(frozen=True)
class CircuitNoiseProvenance:
    """Circuit-specific noise provenance evaluated against actual executed operations."""

    noise_requested: bool
    noise_profile_enabled: bool
    noise_configured_nonzero: bool
    noise_model_constructed: bool
    configured_target_instructions: Dict[str, List[str]]
    transpiled_instructions: Dict[str, int]
    aer_noise_instructions: List[str]
    matched_target_instructions: Dict[str, List[str]]
    unmatched_target_instructions: Dict[str, List[str]]
    effective_channels: List[str]
    skipped_channels: Dict[str, str]
    noise_applied_to_circuit: bool
    noise_skipped_reason: Optional[str]
    readout_noise_applied: bool
    readout_measured_qubits: List[int]

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of circuit-level noise provenance."""
        return {
            "noise_requested": self.noise_requested,
            "noise_profile_enabled": self.noise_profile_enabled,
            "noise_configured_nonzero": self.noise_configured_nonzero,
            "noise_model_constructed": self.noise_model_constructed,
            "configured_target_instructions": {
                k: list(v) for k, v in self.configured_target_instructions.items()
            },
            "transpiled_instructions": dict(self.transpiled_instructions),
            "aer_noise_instructions": list(self.aer_noise_instructions),
            "matched_target_instructions": {
                k: list(v) for k, v in self.matched_target_instructions.items()
            },
            "unmatched_target_instructions": {
                k: list(v) for k, v in self.unmatched_target_instructions.items()
            },
            "effective_channels": list(self.effective_channels),
            "skipped_channels": dict(self.skipped_channels),
            "noise_applied_to_circuit": self.noise_applied_to_circuit,
            "noise_skipped_reason": self.noise_skipped_reason,
            "readout_noise_applied": self.readout_noise_applied,
            "readout_measured_qubits": list(self.readout_measured_qubits),
        }


def _compose_error(existing: Optional[QuantumError], nxt: QuantumError) -> QuantumError:
    """Compose ``nxt`` after ``existing`` (``existing`` applied first, then ``nxt``)."""
    if existing is None:
        return nxt
    return existing.compose(nxt)


def build_aer_noise_details(cfg: NoiseConfig) -> NoiseBuildDetails:
    """Build a Qiskit Aer ``NoiseModel`` and full effective-channel metadata from ``cfg``."""
    if not cfg.enabled:
        return NoiseBuildDetails(
            noise_model=None,
            configured_model=cfg.model,
            active_channels=[],
            effective_channels=[],
            target_instructions={},
            channel_parameters={},
            composition_order=[],
            provenance=cfg.provenance,
            effective_noise_applied=False,
            zero_parameter_only=False,
        )

    nb = cfg.noise
    noise_model = NoiseModel()

    err_1q_by_gate: Dict[str, QuantumError] = {}
    err_2q_by_gate: Dict[str, QuantumError] = {}
    active_channels: List[str] = []
    effective_channels: List[str] = []
    target_instructions: Dict[str, List[str]] = {}
    channel_parameters: Dict[str, Any] = {}
    skipped_channels: Dict[str, str] = {}
    nonzero_param_seen = False

    def _add_1q(gates: List[str], err: QuantumError) -> None:
        for g in gates:
            err_1q_by_gate[g] = _compose_error(err_1q_by_gate.get(g), err)

    def _add_2q(gates: List[str], err: QuantumError) -> None:
        for g in gates:
            err_2q_by_gate[g] = _compose_error(err_2q_by_gate.get(g), err)

    order: List[str] = [str(c) for c in (nb.composition_order or [])]
    for channel_name in order:
        if channel_name == "depolarizing":
            if nb.single_qubit is not None:
                gates = (
                    list(nb.single_qubit.target_gates)
                    if nb.single_qubit.target_gates is not None
                    else list(DEFAULT_1Q_GATES)
                )
                active_channels.append("depolarizing_1q")
                target_instructions["depolarizing_1q"] = gates
                channel_parameters["depolarizing_1q"] = {"probability": nb.single_qubit.probability}
                if nb.single_qubit.probability > 0.0:
                    _add_1q(gates, depolarizing_error(nb.single_qubit.probability, 1))
                    effective_channels.append("depolarizing_1q")
                    nonzero_param_seen = True
                else:
                    skipped_channels["depolarizing_1q"] = "zero_probability"
            if nb.two_qubit is not None:
                gates = (
                    list(nb.two_qubit.target_gates)
                    if nb.two_qubit.target_gates is not None
                    else list(DEFAULT_2Q_GATES)
                )
                active_channels.append("depolarizing_2q")
                target_instructions["depolarizing_2q"] = gates
                channel_parameters["depolarizing_2q"] = {"probability": nb.two_qubit.probability}
                if nb.two_qubit.probability > 0.0:
                    _add_2q(gates, depolarizing_error(nb.two_qubit.probability, 2))
                    effective_channels.append("depolarizing_2q")
                    nonzero_param_seen = True
                else:
                    skipped_channels["depolarizing_2q"] = "zero_probability"

        elif channel_name == "amplitude_damping" and nb.amplitude_damping is not None:
            ad = nb.amplitude_damping
            gates = list(ad.target_gates) if ad.target_gates is not None else list(DEFAULT_1Q_GATES)
            active_channels.append("amplitude_damping")
            target_instructions["amplitude_damping"] = gates
            channel_parameters["amplitude_damping"] = {
                "gamma": ad.gamma,
                "excited_state_population": ad.excited_state_population,
            }
            if ad.gamma > 0.0:
                _add_1q(
                    gates,
                    amplitude_damping_error(
                        ad.gamma, excited_state_population=ad.excited_state_population
                    ),
                )
                effective_channels.append("amplitude_damping")
                nonzero_param_seen = True
            else:
                skipped_channels["amplitude_damping"] = "zero_probability"

        elif channel_name == "phase_damping" and nb.phase_damping is not None:
            pd = nb.phase_damping
            gates = list(pd.target_gates) if pd.target_gates is not None else list(DEFAULT_1Q_GATES)
            active_channels.append("phase_damping")
            target_instructions["phase_damping"] = gates
            channel_parameters["phase_damping"] = {"lam": pd.lam}
            if pd.lam > 0.0:
                _add_1q(gates, phase_damping_error(pd.lam))
                effective_channels.append("phase_damping")
                nonzero_param_seen = True
            else:
                skipped_channels["phase_damping"] = "zero_probability"

        elif channel_name == "thermal_relaxation" and nb.thermal_relaxation is not None:
            tr = nb.thermal_relaxation
            scale = _TIME_UNIT_SCALE_SECONDS[tr.time_unit]
            t1_s = tr.t1 * scale
            t2_s = tr.t2 * scale
            dt1_s = tr.single_qubit_gate_time * scale
            dt2_s = tr.two_qubit_gate_time * scale
            gates_1q = (
                list(tr.single_qubit_gates)
                if tr.single_qubit_gates is not None
                else list(DEFAULT_1Q_GATES)
            )
            gates_2q = (
                list(tr.two_qubit_gates)
                if tr.two_qubit_gates is not None
                else list(DEFAULT_2Q_GATES)
            )
            active_channels.extend(["thermal_relaxation_1q", "thermal_relaxation_2q"])
            target_instructions["thermal_relaxation_1q"] = gates_1q
            target_instructions["thermal_relaxation_2q"] = gates_2q
            channel_parameters["thermal_relaxation"] = {
                "t1": tr.t1,
                "t2": tr.t2,
                "single_qubit_gate_time": tr.single_qubit_gate_time,
                "two_qubit_gate_time": tr.two_qubit_gate_time,
                "time_unit": tr.time_unit,
                "excited_state_population": tr.excited_state_population,
            }
            if dt1_s > 0.0:
                err1 = thermal_relaxation_error(
                    t1_s, t2_s, dt1_s, excited_state_population=tr.excited_state_population
                )
                _add_1q(gates_1q, err1)
                effective_channels.append("thermal_relaxation_1q")
                nonzero_param_seen = True
            else:
                skipped_channels["thermal_relaxation_1q"] = "zero_gate_time"

            if dt2_s > 0.0:
                err2_single = thermal_relaxation_error(
                    t1_s, t2_s, dt2_s, excited_state_population=tr.excited_state_population
                )
                err2 = err2_single.tensor(err2_single)
                _add_2q(gates_2q, err2)
                effective_channels.append("thermal_relaxation_2q")
                nonzero_param_seen = True
            else:
                skipped_channels["thermal_relaxation_2q"] = "zero_gate_time"

    for gate, err in err_1q_by_gate.items():
        noise_model.add_all_qubit_quantum_error(err, [gate])
    for gate, err in err_2q_by_gate.items():
        noise_model.add_all_qubit_quantum_error(err, [gate])

    if nb.readout is not None:
        active_channels.append("readout")
        target_instructions["readout"] = ["measure"]
        channel_parameters["readout"] = {
            "p1_given_0": nb.readout.p1_given_0,
            "p0_given_1": nb.readout.p0_given_1,
        }
        if nb.readout.p1_given_0 > 0.0 or nb.readout.p0_given_1 > 0.0:
            assign = readout_assignment_matrix(nb.readout.p1_given_0, nb.readout.p0_given_1)
            noise_model.add_all_qubit_readout_error(ReadoutError(assign))
            effective_channels.append("readout")
            nonzero_param_seen = True
        else:
            skipped_channels["readout"] = "zero_probability"

    zero_parameter_only = not nonzero_param_seen
    if zero_parameter_only:
        return NoiseBuildDetails(
            noise_model=None,
            configured_model=cfg.model,
            active_channels=active_channels,
            effective_channels=[],
            target_instructions=target_instructions,
            channel_parameters=channel_parameters,
            composition_order=order,
            provenance=cfg.provenance,
            effective_noise_applied=False,
            zero_parameter_only=True,
            skipped_channels=skipped_channels,
        )

    if not effective_channels or not noise_model.noise_instructions:
        raise ValueError("Enabled noise configuration produced no effective Aer noise instructions")

    return NoiseBuildDetails(
        noise_model=noise_model,
        configured_model=cfg.model,
        active_channels=active_channels,
        effective_channels=effective_channels,
        target_instructions=target_instructions,
        channel_parameters=channel_parameters,
        composition_order=order,
        provenance=cfg.provenance,
        effective_noise_applied=True,
        zero_parameter_only=False,
        skipped_channels=skipped_channels,
    )


def evaluate_circuit_noise_provenance(
    noise_cfg: Optional[NoiseConfig],
    noise_details: Optional[NoiseBuildDetails],
    transpiled_gate_counts: Optional[Dict[str, int]],
    measurements: Optional[Sequence[int]] = None,
) -> CircuitNoiseProvenance:
    """Evaluate circuit-specific noise provenance from actual executed instructions."""
    executed_counts: Dict[str, int] = (
        {str(k): int(v) for k, v in transpiled_gate_counts.items() if int(v) > 0}
        if transpiled_gate_counts is not None
        else {}
    )
    meas_list = list(measurements) if measurements is not None else []
    if meas_list and "measure" not in executed_counts:
        executed_counts["measure"] = len(meas_list)

    if noise_cfg is None:
        return CircuitNoiseProvenance(
            noise_requested=False,
            noise_profile_enabled=False,
            noise_configured_nonzero=False,
            noise_model_constructed=False,
            configured_target_instructions={},
            transpiled_instructions=executed_counts,
            aer_noise_instructions=[],
            matched_target_instructions={},
            unmatched_target_instructions={},
            effective_channels=[],
            skipped_channels={},
            noise_applied_to_circuit=False,
            noise_skipped_reason="no_noise_profile_requested",
            readout_noise_applied=False,
            readout_measured_qubits=[],
        )

    if not noise_cfg.enabled:
        return CircuitNoiseProvenance(
            noise_requested=True,
            noise_profile_enabled=False,
            noise_configured_nonzero=False,
            noise_model_constructed=False,
            configured_target_instructions={},
            transpiled_instructions=executed_counts,
            aer_noise_instructions=[],
            matched_target_instructions={},
            unmatched_target_instructions={},
            effective_channels=[],
            skipped_channels={},
            noise_applied_to_circuit=False,
            noise_skipped_reason="noise_profile_disabled",
            readout_noise_applied=False,
            readout_measured_qubits=[],
        )

    if noise_details is None:
        raise ValueError("noise_details must be provided when noise_cfg is enabled")

    if noise_details.zero_parameter_only or noise_details.noise_model is None:
        return CircuitNoiseProvenance(
            noise_requested=True,
            noise_profile_enabled=True,
            noise_configured_nonzero=False,
            noise_model_constructed=False,
            configured_target_instructions={
                k: list(v) for k, v in noise_details.target_instructions.items()
            },
            transpiled_instructions=executed_counts,
            aer_noise_instructions=[],
            matched_target_instructions={},
            unmatched_target_instructions={},
            effective_channels=[],
            skipped_channels=dict(noise_details.skipped_channels),
            noise_applied_to_circuit=False,
            noise_skipped_reason="zero_parameter_only",
            readout_noise_applied=False,
            readout_measured_qubits=[],
        )

    aer_insts = sorted(str(x) for x in noise_details.noise_model.noise_instructions)
    aer_inst_set = set(aer_insts)
    executed_inst_set = set(executed_counts.keys())

    matched_targets: Dict[str, List[str]] = {}
    unmatched_targets: Dict[str, List[str]] = {}
    effective_channels: List[str] = []
    skipped_channels = dict(noise_details.skipped_channels)
    configured_targets: Dict[str, List[str]] = {}

    for ch in noise_details.effective_channels:
        targets = list(noise_details.target_instructions.get(ch, []))
        configured_targets[ch] = targets
        if ch == "readout":
            if meas_list and "measure" in executed_inst_set and "measure" in aer_inst_set:
                matched_targets[ch] = ["measure"]
                unmatched_targets[ch] = []
                effective_channels.append(ch)
            else:
                matched_targets[ch] = []
                unmatched_targets[ch] = ["measure"]
                skipped_channels[ch] = "no_measurements"
            continue

        matched = [g for g in targets if g in executed_inst_set and g in aer_inst_set]
        unmatched = [g for g in targets if g not in matched]
        matched_targets[ch] = matched
        unmatched_targets[ch] = unmatched
        if matched:
            effective_channels.append(ch)
        else:
            skipped_channels[ch] = "no_matching_circuit_instructions"

    readout_applied = "readout" in effective_channels
    noise_applied = len(effective_channels) > 0
    skipped_reason = None if noise_applied else "no_matching_circuit_instructions"

    return CircuitNoiseProvenance(
        noise_requested=True,
        noise_profile_enabled=True,
        noise_configured_nonzero=True,
        noise_model_constructed=True,
        configured_target_instructions=configured_targets,
        transpiled_instructions=executed_counts,
        aer_noise_instructions=aer_insts,
        matched_target_instructions=matched_targets,
        unmatched_target_instructions=unmatched_targets,
        effective_channels=effective_channels,
        skipped_channels=skipped_channels,
        noise_applied_to_circuit=noise_applied,
        noise_skipped_reason=skipped_reason,
        readout_noise_applied=readout_applied,
        readout_measured_qubits=meas_list if readout_applied else [],
    )


def build_aer_noise_model(cfg: NoiseConfig) -> Optional[NoiseModel]:
    """Build a Qiskit Aer ``NoiseModel`` from ``cfg``.

    Returns ``None`` if ``cfg.enabled`` is ``False``.
    Channels are composed onto target gate instructions in ``cfg.noise.composition_order``.
    """
    return build_aer_noise_details(cfg).noise_model


__all__ = [
    "CircuitNoiseProvenance",
    "NoiseBuildDetails",
    "build_aer_noise_details",
    "build_aer_noise_model",
    "evaluate_circuit_noise_provenance",
    "DEFAULT_1Q_GATES",
    "DEFAULT_2Q_GATES",
]
