# -*- coding: utf-8 -*-
"""Adapter translating :class:`NoiseConfig` into a Qiskit Aer ``NoiseModel``."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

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

if TYPE_CHECKING:
    from ..processor.config import ProcessorConfig

DEFAULT_1Q_GATES: List[str] = list(AER_1Q_INSTRUCTIONS)
DEFAULT_2Q_GATES: List[str] = list(AER_2Q_INSTRUCTIONS)

_TIME_UNIT_SCALE_SECONDS: Dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}


def _freeze_str_list_dict(mapping: Dict[str, List[str]]) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    return tuple((str(k), tuple(str(x) for x in v)) for k, v in mapping.items())


def _thaw_str_list_dict(frozen: Tuple[Tuple[str, Tuple[str, ...]], ...]) -> Dict[str, List[str]]:
    return {k: list(v) for k, v in frozen}


@dataclass(frozen=True, init=False)
class NoiseBuildDetails:
    """Detailed build record for an Aer ``NoiseModel`` and its effective metadata.

    All internal collections are stored as immutable snapshots; property
    accessors and :meth:`to_metadata` return fresh defensive copies so caller
    mutations cannot alter internal state.
    """

    noise_model: Optional[NoiseModel]
    configured_model: str
    provenance: str
    effective_noise_applied: bool
    zero_parameter_only: bool
    _active_channels: Tuple[str, ...]
    _effective_channels: Tuple[str, ...]
    _target_instructions: Tuple[Tuple[str, Tuple[str, ...]], ...]
    _channel_parameters: Dict[str, Any]
    _composition_order: Tuple[str, ...]
    _skipped_channels: Tuple[Tuple[str, str], ...]

    def __init__(
        self,
        *,
        noise_model: Optional[NoiseModel],
        configured_model: str,
        active_channels: Sequence[str],
        effective_channels: Sequence[str],
        target_instructions: Dict[str, List[str]],
        channel_parameters: Dict[str, Any],
        composition_order: Sequence[str],
        provenance: str,
        effective_noise_applied: bool,
        zero_parameter_only: bool,
        skipped_channels: Optional[Dict[str, str]] = None,
    ) -> None:
        object.__setattr__(self, "noise_model", noise_model)
        object.__setattr__(self, "configured_model", str(configured_model))
        object.__setattr__(self, "provenance", str(provenance))
        object.__setattr__(self, "effective_noise_applied", bool(effective_noise_applied))
        object.__setattr__(self, "zero_parameter_only", bool(zero_parameter_only))
        object.__setattr__(self, "_active_channels", tuple(str(x) for x in active_channels))
        object.__setattr__(self, "_effective_channels", tuple(str(x) for x in effective_channels))
        object.__setattr__(self, "_target_instructions", _freeze_str_list_dict(target_instructions))
        object.__setattr__(self, "_channel_parameters", copy.deepcopy(dict(channel_parameters)))
        object.__setattr__(self, "_composition_order", tuple(str(x) for x in composition_order))
        object.__setattr__(
            self,
            "_skipped_channels",
            tuple((str(k), str(v)) for k, v in (skipped_channels or {}).items()),
        )

    @property
    def active_channels(self) -> List[str]:
        return list(self._active_channels)

    @property
    def effective_channels(self) -> List[str]:
        return list(self._effective_channels)

    @property
    def target_instructions(self) -> Dict[str, List[str]]:
        return _thaw_str_list_dict(self._target_instructions)

    @property
    def channel_parameters(self) -> Dict[str, Any]:
        return copy.deepcopy(self._channel_parameters)

    @property
    def composition_order(self) -> List[str]:
        return list(self._composition_order)

    @property
    def skipped_channels(self) -> Dict[str, str]:
        return dict(self._skipped_channels)

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary for experiment provenance."""
        return {
            "configured_model": self.configured_model,
            "active_channels": self.active_channels,
            "effective_channels": self.effective_channels,
            "target_instructions": self.target_instructions,
            "channel_parameters": self.channel_parameters,
            "composition_order": self.composition_order,
            "provenance": self.provenance,
            "effective_noise_applied": self.effective_noise_applied,
            "zero_parameter_only": self.zero_parameter_only,
            "skipped_channels": self.skipped_channels,
        }


@dataclass(frozen=True, init=False)
class CircuitNoiseProvenance:
    """Circuit-specific noise provenance evaluated against actual executed operations.

    All internal collections are stored as immutable snapshots; property
    accessors and :meth:`to_metadata` return fresh defensive copies.
    """

    noise_requested: bool
    noise_profile_enabled: bool
    noise_configured_nonzero: bool
    noise_model_constructed: bool
    noise_applied_to_circuit: Optional[bool]
    noise_skipped_reason: Optional[str]
    readout_noise_applied: Optional[bool]
    physical_operand_matching_reliable: Optional[bool]
    readout_matching_reliable: Optional[bool]
    _configured_target_instructions: Tuple[Tuple[str, Tuple[str, ...]], ...]
    _transpiled_instructions: Tuple[Tuple[str, int], ...]
    _aer_noise_instructions: Tuple[str, ...]
    _matched_target_instructions: Tuple[Tuple[str, Tuple[str, ...]], ...]
    _unmatched_target_instructions: Tuple[Tuple[str, Tuple[str, ...]], ...]
    _effective_channels: Tuple[str, ...]
    _skipped_channels: Tuple[Tuple[str, str], ...]
    _readout_measured_qubits: Tuple[int, ...]
    _executed_physical_operations: Tuple[Tuple[str, Tuple[int, ...]], ...]
    _matched_channel_targets: Tuple[Tuple[str, str, Tuple[int, ...], str], ...]
    _unmatched_channel_targets: Tuple[Tuple[str, str, Tuple[int, ...], str], ...]
    _actual_measured_physical_qubits: Optional[Tuple[int, ...]]
    _matched_readout_qubits: Tuple[int, ...]
    _unmatched_readout_qubits: Tuple[int, ...]

    def __init__(
        self,
        *,
        noise_requested: bool,
        noise_profile_enabled: bool,
        noise_configured_nonzero: bool,
        noise_model_constructed: bool,
        configured_target_instructions: Dict[str, List[str]],
        transpiled_instructions: Dict[str, int],
        aer_noise_instructions: Sequence[str],
        matched_target_instructions: Dict[str, List[str]],
        unmatched_target_instructions: Dict[str, List[str]],
        effective_channels: Sequence[str],
        skipped_channels: Dict[str, str],
        noise_applied_to_circuit: Optional[bool],
        noise_skipped_reason: Optional[str],
        readout_noise_applied: Optional[bool],
        readout_measured_qubits: Sequence[int],
        physical_operand_matching_reliable: Optional[bool] = None,
        readout_matching_reliable: Optional[bool] = None,
        executed_physical_operations: Sequence[Tuple[str, Sequence[int]]] = (),
        matched_channel_targets: Sequence[Tuple[str, str, Sequence[int], str]] = (),
        unmatched_channel_targets: Sequence[Tuple[str, str, Sequence[int], str]] = (),
        actual_measured_physical_qubits: Optional[Sequence[int]] = None,
        matched_readout_qubits: Sequence[int] = (),
        unmatched_readout_qubits: Sequence[int] = (),
    ) -> None:
        object.__setattr__(self, "noise_requested", bool(noise_requested))
        object.__setattr__(self, "noise_profile_enabled", bool(noise_profile_enabled))
        object.__setattr__(self, "noise_configured_nonzero", bool(noise_configured_nonzero))
        object.__setattr__(self, "noise_model_constructed", bool(noise_model_constructed))
        object.__setattr__(
            self,
            "noise_applied_to_circuit",
            None if noise_applied_to_circuit is None else bool(noise_applied_to_circuit),
        )
        object.__setattr__(self, "noise_skipped_reason", noise_skipped_reason)
        object.__setattr__(
            self,
            "readout_noise_applied",
            None if readout_noise_applied is None else bool(readout_noise_applied),
        )
        object.__setattr__(
            self,
            "physical_operand_matching_reliable",
            physical_operand_matching_reliable,
        )
        object.__setattr__(self, "readout_matching_reliable", readout_matching_reliable)
        object.__setattr__(
            self,
            "_configured_target_instructions",
            _freeze_str_list_dict(configured_target_instructions),
        )
        object.__setattr__(
            self,
            "_transpiled_instructions",
            tuple((str(k), int(v)) for k, v in transpiled_instructions.items()),
        )
        object.__setattr__(
            self,
            "_aer_noise_instructions",
            tuple(str(x) for x in aer_noise_instructions),
        )
        object.__setattr__(
            self,
            "_matched_target_instructions",
            _freeze_str_list_dict(matched_target_instructions),
        )
        object.__setattr__(
            self,
            "_unmatched_target_instructions",
            _freeze_str_list_dict(unmatched_target_instructions),
        )
        object.__setattr__(self, "_effective_channels", tuple(str(x) for x in effective_channels))
        object.__setattr__(
            self,
            "_skipped_channels",
            tuple((str(k), str(v)) for k, v in skipped_channels.items()),
        )
        object.__setattr__(
            self, "_readout_measured_qubits", tuple(int(q) for q in readout_measured_qubits)
        )
        object.__setattr__(
            self,
            "_executed_physical_operations",
            tuple(
                (str(name), tuple(int(q) for q in qubits))
                for name, qubits in executed_physical_operations
            ),
        )
        for field_name, records in (
            ("_matched_channel_targets", matched_channel_targets),
            ("_unmatched_channel_targets", unmatched_channel_targets),
        ):
            object.__setattr__(
                self,
                field_name,
                tuple(
                    (str(channel), str(instruction), tuple(int(q) for q in qubits), str(kind))
                    for channel, instruction, qubits, kind in records
                ),
            )
        object.__setattr__(
            self,
            "_actual_measured_physical_qubits",
            None
            if actual_measured_physical_qubits is None
            else tuple(int(q) for q in actual_measured_physical_qubits),
        )
        object.__setattr__(
            self, "_matched_readout_qubits", tuple(int(q) for q in matched_readout_qubits)
        )
        object.__setattr__(
            self, "_unmatched_readout_qubits", tuple(int(q) for q in unmatched_readout_qubits)
        )

    @property
    def configured_target_instructions(self) -> Dict[str, List[str]]:
        return _thaw_str_list_dict(self._configured_target_instructions)

    @property
    def transpiled_instructions(self) -> Dict[str, int]:
        return dict(self._transpiled_instructions)

    @property
    def aer_noise_instructions(self) -> List[str]:
        return list(self._aer_noise_instructions)

    @property
    def matched_target_instructions(self) -> Dict[str, List[str]]:
        return _thaw_str_list_dict(self._matched_target_instructions)

    @property
    def unmatched_target_instructions(self) -> Dict[str, List[str]]:
        return _thaw_str_list_dict(self._unmatched_target_instructions)

    @property
    def effective_channels(self) -> List[str]:
        return list(self._effective_channels)

    @property
    def skipped_channels(self) -> Dict[str, str]:
        return dict(self._skipped_channels)

    @property
    def readout_measured_qubits(self) -> List[int]:
        return list(self._readout_measured_qubits)

    @property
    def executed_physical_operations(self) -> List[Dict[str, Any]]:
        return [
            {"instruction": instruction, "qubits": list(qubits)}
            for instruction, qubits in self._executed_physical_operations
        ]

    @property
    def matched_channel_targets(self) -> List[Dict[str, Any]]:
        return [
            {"channel": ch, "instruction": inst, "qubits": list(qubits), "error_type": kind}
            for ch, inst, qubits, kind in self._matched_channel_targets
        ]

    @property
    def unmatched_channel_targets(self) -> List[Dict[str, Any]]:
        return [
            {"channel": ch, "instruction": inst, "qubits": list(qubits), "error_type": kind}
            for ch, inst, qubits, kind in self._unmatched_channel_targets
        ]

    @property
    def actual_measured_physical_qubits(self) -> Optional[List[int]]:
        return (
            None
            if self._actual_measured_physical_qubits is None
            else list(self._actual_measured_physical_qubits)
        )

    @property
    def matched_readout_qubits(self) -> List[int]:
        return list(self._matched_readout_qubits)

    @property
    def unmatched_readout_qubits(self) -> List[int]:
        return list(self._unmatched_readout_qubits)

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of circuit-level noise provenance."""
        return {
            "noise_requested": self.noise_requested,
            "noise_profile_enabled": self.noise_profile_enabled,
            "noise_configured_nonzero": self.noise_configured_nonzero,
            "noise_model_constructed": self.noise_model_constructed,
            "configured_target_instructions": self.configured_target_instructions,
            "transpiled_instructions": self.transpiled_instructions,
            "aer_noise_instructions": self.aer_noise_instructions,
            "matched_target_instructions": self.matched_target_instructions,
            "unmatched_target_instructions": self.unmatched_target_instructions,
            "effective_channels": self.effective_channels,
            "skipped_channels": self.skipped_channels,
            "noise_applied_to_circuit": self.noise_applied_to_circuit,
            "noise_skipped_reason": self.noise_skipped_reason,
            "readout_noise_applied": self.readout_noise_applied,
            "readout_measured_qubits": self.readout_measured_qubits,
            "physical_operand_matching_reliable": self.physical_operand_matching_reliable,
            "readout_matching_reliable": self.readout_matching_reliable,
            "executed_physical_operations": self.executed_physical_operations,
            "matched_channel_targets": self.matched_channel_targets,
            "unmatched_channel_targets": self.unmatched_channel_targets,
            "actual_measured_physical_qubits": self.actual_measured_physical_qubits,
            "matched_readout_qubits": self.matched_readout_qubits,
            "unmatched_readout_qubits": self.unmatched_readout_qubits,
        }


def _compose_error(existing: Optional[QuantumError], nxt: QuantumError) -> QuantumError:
    """Compose ``nxt`` after ``existing`` (``existing`` applied first, then ``nxt``)."""
    if existing is None:
        return nxt
    return existing.compose(nxt)


def build_aer_noise_details(cfg: NoiseConfig) -> NoiseBuildDetails:
    """Build a Qiskit Aer ``NoiseModel`` and full effective-channel metadata from ``cfg``."""
    cfg_snap = cfg.model_copy(deep=True)
    if not cfg_snap.enabled:
        return NoiseBuildDetails(
            noise_model=None,
            configured_model=cfg_snap.model,
            active_channels=[],
            effective_channels=[],
            target_instructions={},
            channel_parameters={},
            composition_order=[],
            provenance=cfg_snap.provenance,
            effective_noise_applied=False,
            zero_parameter_only=False,
        )

    nb = cfg_snap.noise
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

    order: List[str] = [str(c) for c in (nb.composition_order or ())]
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
            configured_model=cfg_snap.model,
            active_channels=active_channels,
            effective_channels=[],
            target_instructions=target_instructions,
            channel_parameters=channel_parameters,
            composition_order=order,
            provenance=cfg_snap.provenance,
            effective_noise_applied=False,
            zero_parameter_only=True,
            skipped_channels=skipped_channels,
        )

    if not effective_channels or not noise_model.noise_instructions:
        raise ValueError("Enabled noise configuration produced no effective Aer noise instructions")

    return NoiseBuildDetails(
        noise_model=noise_model,
        configured_model=cfg_snap.model,
        active_channels=active_channels,
        effective_channels=effective_channels,
        target_instructions=target_instructions,
        channel_parameters=channel_parameters,
        composition_order=order,
        provenance=cfg_snap.provenance,
        effective_noise_applied=True,
        zero_parameter_only=False,
        skipped_channels=skipped_channels,
    )


@dataclass(frozen=True)
class DeviceNoiseBuild:
    """Aer model and provenance summary derived from heterogeneous device fields."""

    noise_model: Optional[NoiseModel]
    effective: bool
    metadata: Dict[str, Any]


def build_device_noise_model(config: ProcessorConfig) -> DeviceNoiseBuild:
    """Build qubit/edge-specific Aer channels from declared device properties.

    Gate error values are interpreted as depolarizing probabilities. Thermal
    relaxation is added only when T1, T2, and the relevant duration are all
    explicitly declared. Unknown values are omitted and listed in metadata.
    """
    from ..processor.topology import resolve_topology

    model = NoiseModel()
    missing: List[str] = []
    applied: List[Dict[str, Any]] = []
    qubits = {item.qubit: item for item in config.processor.qubit_properties}
    for q in range(config.qubits):
        props = qubits.get(q)
        if props is None:
            missing.append(f"qubit[{q}]")
            continue
        gates_1q = props.available_gates or config.gate_set.single_qubit
        for gate_name in gates_1q:
            gate = gate_name.lower()
            gate_error = props.error_for(gate_name)
            gate_duration = props.duration_for(gate_name)
            error: Optional[QuantumError] = None
            if gate_error is None:
                missing.append(f"qubit[{q}].{gate_name}.error_probability")
            if gate_error is not None and gate_error > 0:
                error = depolarizing_error(gate_error, 1)
            if props.t1_s is not None and props.t2_s is not None:
                if gate_duration is None:
                    missing.append(f"qubit[{q}].{gate_name}.duration_s")
                elif gate_duration > 0:
                    thermal = thermal_relaxation_error(props.t1_s, props.t2_s, gate_duration)
                    error = _compose_error(error, thermal)
            else:
                if props.t1_s is None:
                    missing.append(f"qubit[{q}].t1_s")
                if props.t2_s is None:
                    missing.append(f"qubit[{q}].t2_s")
            if error is not None:
                model.add_quantum_error(error, [gate], [q])
                applied.append(
                    {
                        "qubits": [q],
                        "instruction": gate,
                        "error_probability": gate_error,
                        "duration_s": gate_duration,
                        "channels": _channel_tags(props, gate_name),
                    }
                )
        if props.readout_p01 is not None and props.readout_p10 is not None:
            p01 = props.readout_p01
            p10 = props.readout_p10
            if p01 > 0 or p10 > 0:
                model.add_readout_error(ReadoutError(readout_assignment_matrix(p01, p10)), [q])
                applied.append({"qubits": [q], "instruction": "measure", "channels": ["readout"]})
        else:
            missing.append(f"qubit[{q}].readout_p01/readout_p10 (both required)")

    for edge in resolve_topology(config):
        edge_props = edge.properties
        endpoints = edge.qubits
        if edge_props is None:
            missing.append(f"coupler{endpoints}.properties")
            continue
        gates_2q = [gate.lower() for gate in edge.gates]
        for gate_name, gate in zip(edge.gates, gates_2q):
            gate_error = edge_props.error_for(gate_name)
            gate_duration = edge_props.duration_for(gate_name)
            depolarizing = (
                depolarizing_error(gate_error, 2)
                if gate_error is not None and gate_error > 0
                else None
            )
            q0, q1 = endpoints
            qarg_orders = [endpoints]
            if not edge.directed:
                qarg_orders.append((endpoints[1], endpoints[0]))
            for qargs in qarg_orders:
                error = depolarizing
                qfirst, qsecond = (qubits.get(q) for q in qargs)
                relaxation_known = all(
                    item is not None and item.t1_s is not None and item.t2_s is not None
                    for item in (qfirst, qsecond)
                )
                if relaxation_known:
                    if gate_duration is None:
                        missing.append(f"coupler{endpoints}.{gate_name}.duration_s")
                    elif gate_duration > 0:
                        assert qfirst is not None and qsecond is not None
                        # Qiskit tensor order follows local qarg order, least-significant first.
                        relax_first = thermal_relaxation_error(
                            qfirst.t1_s, qfirst.t2_s, gate_duration
                        )
                        relax_second = thermal_relaxation_error(
                            qsecond.t1_s, qsecond.t2_s, gate_duration
                        )
                        error = _compose_error(error, relax_second.tensor(relax_first))
                else:
                    for q, item in zip(qargs, (qfirst, qsecond)):
                        if item is None or item.t1_s is None:
                            missing.append(f"qubit[{q}].t1_s")
                        if item is None or item.t2_s is None:
                            missing.append(f"qubit[{q}].t2_s")
                if error is not None:
                    model.add_quantum_error(error, [gate], list(qargs))
                    applied.append(
                        {
                            "qubits": list(qargs),
                            "instruction": gate,
                            "error_probability": gate_error,
                            "duration_s": gate_duration,
                            "channels": _edge_channel_tags(edge_props, qfirst, qsecond, gate_name),
                        }
                    )
        if any(edge_props.error_for(gate) is None for gate in edge.gates):
            missing.append(f"coupler{endpoints}.gate_error")

    effective = bool(model.noise_instructions)
    provenance = {}
    for item in config.processor.qubit_properties:
        for parameter in (
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
            "frequency_hz",
        ):
            if getattr(item, parameter) is not None:
                source = item.provenance_by_parameter.get(parameter, item.provenance)
                if source is not None:
                    provenance[f"qubit[{item.qubit}].{parameter}"] = source.model_dump(mode="json")
        for calibration in item.gate_calibrations:
            for parameter in ("error_probability", "duration_s"):
                if getattr(calibration, parameter) is not None:
                    source = calibration.provenance_by_parameter.get(
                        parameter, calibration.provenance
                    )
                    if source is not None:
                        provenance[f"qubit[{item.qubit}].{calibration.gate}.{parameter}"] = (
                            source.model_dump(mode="json")
                        )
    for edge in resolve_topology(config):
        if edge.properties:
            for parameter in ("gate_error", "duration_s"):
                if getattr(edge.properties, parameter) is not None:
                    source = edge.properties.provenance_by_parameter.get(
                        parameter, edge.properties.provenance
                    )
                    if source is not None:
                        provenance[f"coupler{edge.qubits}.{parameter}"] = source.model_dump(
                            mode="json"
                        )
            for calibration in edge.properties.gate_calibrations:
                for parameter in ("error_probability", "duration_s"):
                    if getattr(calibration, parameter) is not None:
                        source = calibration.provenance_by_parameter.get(
                            parameter, calibration.provenance
                        )
                        if source is not None:
                            provenance[f"coupler{edge.qubits}.{calibration.gate}.{parameter}"] = (
                                source.model_dump(mode="json")
                            )
    metadata = {
        "source": "processor_device_model",
        "processor_name": config.name,
        "processor_config_hash": config.hash(),
        "provenance": provenance,
        "applied_channels": applied,
        "missing_parameters": sorted(set(missing)),
        "interpretation": (
            "generic and per-gate error values are depolarizing parameters; "
            "thermal channels use declared T1/T2 and gate durations"
        ),
        "effective_noise_applied": effective,
    }
    return DeviceNoiseBuild(model if effective else None, effective, metadata)


def _channel_tags(props: Any, gate: str) -> List[str]:
    tags = []
    error = props.error_for(gate)
    duration = props.duration_for(gate)
    if error is not None and error > 0:
        tags.append("depolarizing")
    if props.t1_s is not None and props.t2_s is not None and duration:
        tags.append("thermal_relaxation")
    return tags


def _edge_channel_tags(props: Any, q0: Any, q1: Any, gate: str) -> List[str]:
    tags = []
    error = props.error_for(gate)
    duration = props.duration_for(gate)
    if error is not None and error > 0:
        tags.append("depolarizing")
    if (
        q0 is not None
        and q1 is not None
        and q0.t1_s is not None
        and q0.t2_s is not None
        and q1.t1_s is not None
        and q1.t2_s is not None
        and duration
    ):
        tags.append("thermal_relaxation")
    return tags


def evaluate_circuit_noise_provenance(
    noise_cfg: Optional[NoiseConfig],
    noise_details: Optional[NoiseBuildDetails],
    transpiled_gate_counts: Optional[Dict[str, int]],
    measurements: Optional[Sequence[int]] = None,
    *,
    raw_noise_model: Optional[NoiseModel] = None,
    transpiled_operations: Optional[Sequence[Tuple[str, Sequence[int]]]] = None,
    device_noise_metadata: Optional[Dict[str, Any]] = None,
) -> CircuitNoiseProvenance:
    """Match configured Aer errors against transpiled physical qargs and measurements.

    Qiskit Aer exposes each error's instruction and optional target qargs through
    the public ``NoiseModel.to_dict()`` representation. Exact matching also
    requires the post-transpile operation trace. If either source is unavailable,
    the affected status is reported as unknown rather than inferred from counts.
    """
    executed_counts: Dict[str, int] = (
        {str(k): int(v) for k, v in transpiled_gate_counts.items() if int(v) > 0}
        if transpiled_gate_counts is not None
        else {}
    )
    meas_list = list(measurements) if measurements is not None else None
    if meas_list and "measure" not in executed_counts:
        executed_counts["measure"] = len(meas_list)

    if noise_cfg is not None and not noise_cfg.enabled:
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
            physical_operand_matching_reliable=True,
            readout_matching_reliable=True,
            executed_physical_operations=transpiled_operations or (),
            actual_measured_physical_qubits=meas_list,
        )
    if noise_cfg is not None and noise_details is None:
        raise ValueError("noise_details must be provided when noise_cfg is enabled")

    model = (
        raw_noise_model
        if noise_cfg is None
        else (noise_details.noise_model if noise_details is not None else None)
    )
    requested = noise_cfg is not None or raw_noise_model is not None
    profile_enabled = noise_cfg.enabled if noise_cfg is not None else requested
    if model is None:
        if noise_details is not None and noise_details.zero_parameter_only:
            reason = "zero_parameter_only"
            configured_targets = noise_details.target_instructions
            skipped = noise_details.skipped_channels
            requested = True
            profile_enabled = True
        elif requested:
            reason = "noise_model_not_constructed"
            configured_targets = {}
            skipped = {}
        else:
            reason = "no_noise_profile_requested"
            configured_targets = {}
            skipped = {}
        return CircuitNoiseProvenance(
            noise_requested=requested,
            noise_profile_enabled=profile_enabled,
            noise_configured_nonzero=False,
            noise_model_constructed=False,
            configured_target_instructions=configured_targets,
            transpiled_instructions=executed_counts,
            aer_noise_instructions=[],
            matched_target_instructions={},
            unmatched_target_instructions={},
            effective_channels=[],
            skipped_channels=skipped,
            noise_applied_to_circuit=False,
            noise_skipped_reason=reason,
            readout_noise_applied=False,
            readout_measured_qubits=[],
            physical_operand_matching_reliable=True,
            readout_matching_reliable=True if measurements is not None else None,
            executed_physical_operations=transpiled_operations or (),
            actual_measured_physical_qubits=meas_list,
        )

    aer_insts = sorted(str(x) for x in model.noise_instructions)
    configured_targets = noise_details.target_instructions if noise_details is not None else {}
    device_targets = (device_noise_metadata or {}).get("applied_channels", [])
    parsed_errors: List[Dict[str, Any]] = []
    introspection_reliable = True
    try:
        model_errors = model.to_dict().get("errors", [])
        if not isinstance(model_errors, list):
            raise TypeError("NoiseModel.to_dict()['errors'] is not a list")
        for index, error in enumerate(model_errors):
            if not isinstance(error, dict) or not isinstance(error.get("operations"), list):
                raise TypeError("NoiseModel.to_dict() returned an unsupported error record")
            error_type = str(error.get("type", "unknown"))
            raw_qargs = error.get("gate_qubits")
            targets: List[Optional[Tuple[int, ...]]]
            if raw_qargs is None:
                targets = [None]
            else:
                targets = []
                for qargs in raw_qargs:
                    if not isinstance(qargs, (list, tuple)) or any(
                        isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in qargs
                    ):
                        raise TypeError("NoiseModel.to_dict() returned invalid gate_qubits")
                    targets.append(tuple(qargs))
            for operation in error["operations"]:
                instruction = str(operation).lower()
                for target in targets:
                    if instruction == "measure":
                        channel = "readout"
                    elif device_targets:
                        labels = sorted(
                            {
                                str(label)
                                for row in device_targets
                                if str(row.get("instruction", "")).lower() == instruction
                                and (target is None or tuple(row.get("qubits", ())) == target)
                                for label in row.get("channels", ())
                            }
                        )
                        channel = "+".join(labels) if labels else "device_quantum"
                    elif configured_targets:
                        labels = sorted(
                            ch
                            for ch, instructions in configured_targets.items()
                            if instruction in {str(item).lower() for item in instructions}
                        )
                        channel = "+".join(labels) if labels else "profile_quantum"
                    else:
                        channel = "raw_quantum"
                    parsed_errors.append(
                        {
                            "index": index,
                            "kind": error_type,
                            "instruction": instruction,
                            "target": target,
                            "channel": channel,
                        }
                    )
    except (AttributeError, TypeError, ValueError):
        introspection_reliable = False
        parsed_errors = []

    trace_available = transpiled_operations is not None
    executed_ops: List[Tuple[str, Tuple[int, ...]]] = []
    if trace_available:
        for instruction, qargs in transpiled_operations or ():
            if any(isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in qargs):
                trace_available = False
                executed_ops = []
                break
            executed_ops.append((str(instruction).lower(), tuple(qargs)))

    quantum_errors = [row for row in parsed_errors if row["instruction"] != "measure"]
    readout_errors = [row for row in parsed_errors if row["instruction"] == "measure"]
    quantum_matching_reliable = introspection_reliable and (
        trace_available or not any(row["target"] is not None for row in quantum_errors)
    )
    readout_matching_reliable = introspection_reliable and (
        measurements is not None or not readout_errors
    )

    matched_channel_targets: List[Tuple[str, str, Tuple[int, ...], str]] = []
    unmatched_channel_targets: List[Tuple[str, str, Tuple[int, ...], str]] = []
    matched_targets: Dict[str, List[str]] = {}
    unmatched_targets: Dict[str, List[str]] = {}
    for channel, instructions in configured_targets.items():
        matched_targets[str(channel)] = []
        unmatched_targets[str(channel)] = []
    skipped = noise_details.skipped_channels.copy() if noise_details is not None else {}
    effective_channels: set[str] = set()

    for row in quantum_errors:
        target = row["target"]
        matched_qargs: Tuple[int, ...]
        if not trace_available:
            if target is None and int(executed_counts.get(row["instruction"], 0)) > 0:
                matched = True
                matched_qargs = ()
            else:
                matched = False
                matched_qargs = ()
        else:
            matches = [
                qargs
                for instruction, qargs in executed_ops
                if instruction == row["instruction"] and (target is None or qargs == target)
            ]
            matched = bool(matches)
            matched_qargs = matches[0] if matches else (target or ())
        record: Tuple[str, str, Tuple[int, ...], str] = (
            row["channel"],
            row["instruction"],
            tuple(matched_qargs),
            row["kind"],
        )
        if matched:
            matched_channel_targets.append(record)
            effective_channels.add(row["channel"])
            matched_targets.setdefault(row["channel"], []).append(row["instruction"])
        else:
            unmatched_channel_targets.append(record)
            unmatched_targets.setdefault(row["channel"], []).append(row["instruction"])

    measured = set(meas_list or ())
    matched_readout_qubits: set[int] = set()
    unmatched_readout_qubits: set[int] = set()
    for row in readout_errors:
        target = row["target"]
        if meas_list is None:
            if target is not None:
                unmatched_readout_qubits.update(target)
            continue
        if target is None:
            matched_readout_qubits.update(measured)
        elif set(target).issubset(measured):
            matched_readout_qubits.update(target)
        else:
            unmatched_readout_qubits.update(set(target) - measured)

    readout_applied: Optional[bool]
    if readout_errors and readout_matching_reliable:
        readout_applied = bool(matched_readout_qubits)
        for row in readout_errors:
            target = row["target"]
            target_qubits = tuple(sorted(measured)) if target is None else target
            if target is None and measured or target is not None and set(target).issubset(measured):
                matched_channel_targets.append(
                    (row["channel"], "measure", target_qubits, row["kind"])
                )
                effective_channels.add(row["channel"])
                matched_targets.setdefault(row["channel"], []).append("measure")
            else:
                unmatched_channel_targets.append(
                    (row["channel"], "measure", tuple(target or ()), row["kind"])
                )
                unmatched_targets.setdefault(row["channel"], []).append("measure")
    elif readout_errors:
        readout_applied = None
        for row in readout_errors:
            unmatched_channel_targets.append(
                (row["channel"], "measure", tuple(row["target"] or ()), row["kind"])
            )
            unmatched_targets.setdefault(row["channel"], []).append("measure")
    else:
        readout_applied = False

    for channel, instructions in unmatched_targets.items():
        if channel not in effective_channels:
            skipped[channel] = (
                "no_measurements"
                if channel == "readout" and measurements is not None and len(measurements) == 0
                else "physical_operand_matching_unavailable"
                if (channel == "readout" and not readout_matching_reliable)
                or (channel != "readout" and not quantum_matching_reliable)
                else (
                    "no_matching_circuit_instructions"
                    if not any(
                        executed_counts.get(instruction, 0) > 0
                        for instruction in unmatched_targets[channel]
                    )
                    else "no_matching_physical_operations"
                )
            )
    for channel, instructions in matched_targets.items():
        if instructions and channel in unmatched_targets and unmatched_targets[channel]:
            skipped[channel] = "partial_physical_operand_match"

    noise_applied: Optional[bool]
    if effective_channels:
        noise_applied = True
    elif quantum_matching_reliable and readout_matching_reliable:
        noise_applied = False
    else:
        noise_applied = None

    if noise_applied is True:
        skipped_reason = None
    elif noise_applied is False:
        reasons = set(skipped.values())
        skipped_reason = (
            "no_matching_circuit_instructions"
            if reasons == {"no_matching_circuit_instructions"}
            else "no_measurements"
            if reasons == {"no_measurements"}
            else "no_matching_physical_operations"
        )
    else:
        skipped_reason = "physical_operand_matching_unavailable"

    if noise_cfg is None:
        configured_targets = {"raw_aer_instructions": aer_insts}
    else:
        configured_targets = noise_details.target_instructions if noise_details else {}
    return CircuitNoiseProvenance(
        noise_requested=requested,
        noise_profile_enabled=profile_enabled,
        noise_configured_nonzero=bool(parsed_errors) or bool(aer_insts),
        noise_model_constructed=bool(aer_insts),
        configured_target_instructions=configured_targets,
        transpiled_instructions=executed_counts,
        aer_noise_instructions=aer_insts,
        matched_target_instructions={
            key: sorted(set(value)) for key, value in matched_targets.items()
        },
        unmatched_target_instructions={
            key: sorted(set(value)) for key, value in unmatched_targets.items()
        },
        effective_channels=sorted(effective_channels),
        skipped_channels=skipped,
        noise_applied_to_circuit=noise_applied,
        noise_skipped_reason=skipped_reason,
        readout_noise_applied=readout_applied,
        readout_measured_qubits=sorted(matched_readout_qubits),
        physical_operand_matching_reliable=quantum_matching_reliable,
        readout_matching_reliable=readout_matching_reliable,
        executed_physical_operations=executed_ops,
        matched_channel_targets=matched_channel_targets,
        unmatched_channel_targets=unmatched_channel_targets,
        actual_measured_physical_qubits=meas_list,
        matched_readout_qubits=sorted(matched_readout_qubits),
        unmatched_readout_qubits=sorted(unmatched_readout_qubits),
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
