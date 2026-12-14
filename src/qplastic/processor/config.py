# -*- coding: utf-8 -*-
"""Processor configuration schema and loader (Pydantic v2).

The configuration is a YAML file defining a logical quantum processor:
number of qubits, optional qubit identifiers, topology, allowed gates,
simulation limits, and an optional noise-enabled flag.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import pathlib
from typing import Dict, List, Literal, Optional, Set, Tuple

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

SUPPORTED_MODEL_TYPES: Tuple[str, ...] = (
    "ideal_logical",
    "constrained_logical",
    "noisy_logical",
)
ProcessorModelType = Literal["ideal_logical", "constrained_logical", "noisy_logical"]
ProvenanceKind = Literal["ASSUMED", "SYNTHETIC", "IMPORTED_CALIBRATION", "MEASURED"]


def _reject_boolean_numeric(value: object, label: str) -> object:
    """Reject booleans before Pydantic coerces them to numeric values."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not bool")
    return value


class ParameterProvenance(BaseModel):
    """Traceable source and optional absolute uncertainty bounds for a device parameter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ProvenanceKind
    source: Optional[str] = None
    acquired_at: Optional[str] = None
    imported_at: Optional[str] = None
    original_unit: Optional[str] = None
    converted_unit: Optional[str] = None
    uncertainty: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    original_units: Dict[str, str] = Field(default_factory=dict)
    converted_units: Dict[str, str] = Field(default_factory=dict)
    uncertainty_by_parameter: Dict[str, float] = Field(default_factory=dict)
    notes: Optional[str] = None
    validation_status: Optional[str] = None

    @field_validator("uncertainty", mode="before")
    @classmethod
    def uncertainty_is_not_boolean(cls, value: object) -> object:
        return _reject_boolean_numeric(value, "uncertainty")

    @field_validator("uncertainty_by_parameter", mode="before")
    @classmethod
    def mapped_uncertainties_are_not_boolean(cls, value: object) -> object:
        if isinstance(value, dict) and any(isinstance(item, bool) for item in value.values()):
            raise ValueError("uncertainty_by_parameter values must be numeric, not bool")
        return value

    @model_validator(mode="after")
    def measured_requires_source(self) -> "ParameterProvenance":
        for label, value in (("acquired_at", self.acquired_at), ("imported_at", self.imported_at)):
            if value is not None:
                try:
                    timestamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise ValueError(f"{label} must be an ISO-8601 timestamp") from exc
                if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                    raise ValueError(f"{label} must include an explicit UTC offset")
        if self.kind == "MEASURED" and not (self.source and self.acquired_at):
            raise ValueError("MEASURED provenance requires source and acquired_at")
        if any(
            not key or not unit
            for key, unit in (*self.original_units.items(), *self.converted_units.items())
        ):
            raise ValueError(
                "Per-parameter unit mappings require non-empty parameter names and units"
            )
        if any(
            value < 0 or not math.isfinite(value)
            for value in self.uncertainty_by_parameter.values()
        ):
            raise ValueError("Per-parameter uncertainties must be finite and non-negative")
        return self

    def uncertainty_bound(self, parameter: str) -> Optional[float]:
        """Return a parameter-specific or shared absolute bound in the value's units."""
        return self.uncertainty_by_parameter.get(parameter, self.uncertainty)


class GateCalibration(BaseModel):
    """Per-operation calibration; duration is SI seconds and error is a probability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate: str
    error_probability: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    duration_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    control_group: Optional[str] = None
    provenance: Optional[ParameterProvenance] = None
    provenance_by_parameter: Dict[str, ParameterProvenance] = Field(default_factory=dict)

    @field_validator("error_probability", "duration_s", mode="before")
    @classmethod
    def numeric_calibrations_are_not_boolean(cls, value: object) -> object:
        return _reject_boolean_numeric(value, "Gate calibration value")

    @field_validator("gate")
    @classmethod
    def canonical_gate(cls, value: str) -> str:
        gate = value.strip().upper()
        gate = {"ID": "I", "CX": "CNOT"}.get(gate, gate)
        if gate not in VALID_SINGLE_QUBIT_GATES | VALID_TWO_QUBIT_GATES:
            raise ValueError(f"Unsupported calibrated gate {value!r}")
        return gate

    @field_validator("control_group")
    @classmethod
    def nonempty_control_group(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("control_group must be a non-empty string when supplied")
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def calibrated_values_have_provenance(self) -> "GateCalibration":
        if (
            self.error_probability is None
            and self.duration_s is None
            and self.control_group is None
        ):
            raise ValueError("A gate calibration must declare an error, duration, or control_group")
        for field_name in ("error_probability", "duration_s"):
            if (
                getattr(self, field_name) is not None
                and self.provenance is None
                and field_name not in self.provenance_by_parameter
            ):
                raise ValueError(f"Gate calibration requires provenance for {field_name}")
        if set(self.provenance_by_parameter) - {"error_probability", "duration_s"}:
            raise ValueError("Unknown gate-calibration provenance parameter")
        if any(getattr(self, key) is None for key in self.provenance_by_parameter):
            raise ValueError("Gate-calibration provenance cannot refer to an unknown value")
        return self


class QubitProperties(BaseModel):
    """Optional heterogeneous qubit characteristics; times are SI seconds, frequency Hz."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    qubit: StrictInt = Field(ge=0)
    t1_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    t2_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    readout_p01: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    readout_p10: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    single_qubit_error: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    single_qubit_duration_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    frequency_hz: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    available_gates: Tuple[str, ...] = ()
    gate_calibrations: Tuple[GateCalibration, ...] = ()
    provenance: Optional[ParameterProvenance] = None
    provenance_by_parameter: Dict[str, ParameterProvenance] = Field(default_factory=dict)
    metadata: Dict[str, str] = Field(default_factory=dict)

    @field_validator(
        "t1_s",
        "t2_s",
        "readout_p01",
        "readout_p10",
        "single_qubit_error",
        "single_qubit_duration_s",
        "frequency_hz",
        mode="before",
    )
    @classmethod
    def numeric_qubit_values_are_not_boolean(cls, value: object) -> object:
        return _reject_boolean_numeric(value, "Qubit parameter")

    @field_validator("available_gates")
    @classmethod
    def validate_available_gates(cls, gates: Tuple[str, ...]) -> Tuple[str, ...]:
        result = tuple(_canon_single(g) for g in gates)
        if len(result) != len(set(result)):
            raise ValueError("available_gates cannot contain duplicates")
        return result

    @field_validator("gate_calibrations")
    @classmethod
    def unique_gate_calibrations(
        cls, calibrations: Tuple[GateCalibration, ...]
    ) -> Tuple[GateCalibration, ...]:
        gates = [item.gate for item in calibrations]
        if len(gates) != len(set(gates)):
            raise ValueError("gate_calibrations cannot contain duplicate gates")
        return calibrations

    def calibration_for(self, gate: str) -> Optional[GateCalibration]:
        canonical = _canon_single(gate)
        return next((item for item in self.gate_calibrations if item.gate == canonical), None)

    def error_for(self, gate: str) -> Optional[float]:
        calibration = self.calibration_for(gate)
        return (
            calibration.error_probability
            if calibration is not None and calibration.error_probability is not None
            else self.single_qubit_error
        )

    def duration_for(self, gate: str) -> Optional[float]:
        calibration = self.calibration_for(gate)
        return (
            calibration.duration_s
            if calibration is not None and calibration.duration_s is not None
            else self.single_qubit_duration_s
        )

    @model_validator(mode="after")
    def physical_coherence_bound(self) -> "QubitProperties":
        if self.t1_s is not None and self.t2_s is not None and self.t2_s > 2 * self.t1_s:
            raise ValueError("T2 must satisfy T2 <= 2 * T1")
        quantitative = (
            self.t1_s,
            self.t2_s,
            self.readout_p01,
            self.readout_p10,
            self.single_qubit_error,
            self.single_qubit_duration_s,
            self.frequency_hz,
        )
        fields = (
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
            "frequency_hz",
        )
        for field_name, value in zip(fields, quantitative):
            if (
                value is not None
                and self.provenance is None
                and field_name not in self.provenance_by_parameter
            ):
                raise ValueError(
                    f"Quantitative qubit properties require provenance for {field_name}"
                )
        if set(self.provenance_by_parameter) - set(fields):
            raise ValueError("Unknown qubit parameter in provenance_by_parameter")
        if any(getattr(self, key) is None for key in self.provenance_by_parameter):
            raise ValueError("Parameter provenance cannot be supplied for an unknown qubit value")
        return self


class CouplerProperties(BaseModel):
    """Optional edge calibration distinct from mere graph connectivity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate_error: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    duration_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    gate_calibrations: Tuple[GateCalibration, ...] = ()
    provenance: Optional[ParameterProvenance] = None
    provenance_by_parameter: Dict[str, ParameterProvenance] = Field(default_factory=dict)
    metadata: Dict[str, str] = Field(default_factory=dict)

    @field_validator("gate_error", "duration_s", mode="before")
    @classmethod
    def numeric_coupler_values_are_not_boolean(cls, value: object) -> object:
        return _reject_boolean_numeric(value, "Coupler parameter")

    @model_validator(mode="after")
    def quantitative_values_require_provenance(self) -> "CouplerProperties":
        for field_name in ("gate_error", "duration_s"):
            value = getattr(self, field_name)
            if (
                value is not None
                and self.provenance is None
                and field_name not in self.provenance_by_parameter
            ):
                raise ValueError(
                    f"Quantitative coupler properties require provenance for {field_name}"
                )
        if set(self.provenance_by_parameter) - {"gate_error", "duration_s"}:
            raise ValueError("Unknown coupler parameter in provenance_by_parameter")
        if any(getattr(self, key) is None for key in self.provenance_by_parameter):
            raise ValueError("Parameter provenance cannot be supplied for an unknown coupler value")
        gates = [item.gate for item in self.gate_calibrations]
        if len(gates) != len(set(gates)):
            raise ValueError("gate_calibrations cannot contain duplicate gates")
        return self

    def calibration_for(self, gate: str) -> Optional[GateCalibration]:
        canonical = _canon_two(gate)
        return next((item for item in self.gate_calibrations if item.gate == canonical), None)

    def error_for(self, gate: str) -> Optional[float]:
        calibration = self.calibration_for(gate)
        return (
            calibration.error_probability
            if calibration is not None and calibration.error_probability is not None
            else self.gate_error
        )

    def duration_for(self, gate: str) -> Optional[float]:
        calibration = self.calibration_for(gate)
        return (
            calibration.duration_s
            if calibration is not None and calibration.duration_s is not None
            else self.duration_s
        )


VALID_SINGLE_QUBIT_GATES: Set[str] = {"I", "X", "Y", "Z", "H", "S", "T", "RX", "RY", "RZ"}
VALID_TWO_QUBIT_GATES: Set[str] = {"CNOT", "CZ", "SWAP"}

_SINGLE_ALIASES: Dict[str, str] = {"ID": "I"}
_TWO_ALIASES: Dict[str, str] = {"CX": "CNOT"}


def _canon_single(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Gate name must be a non-empty string")
    up = name.strip().upper()
    up = _SINGLE_ALIASES.get(up, up)
    if up not in VALID_SINGLE_QUBIT_GATES:
        raise ValueError(
            f"Unsupported single-qubit gate {name!r}; allowed: {sorted(VALID_SINGLE_QUBIT_GATES)}"
        )
    return up


def _canon_two(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Gate name must be a non-empty string")
    up = name.strip().upper()
    up = _TWO_ALIASES.get(up, up)
    if up not in VALID_TWO_QUBIT_GATES:
        raise ValueError(
            f"Unsupported two-qubit gate {name!r}; allowed: {sorted(VALID_TWO_QUBIT_GATES)}"
        )
    return up


class Coupling(BaseModel):
    """A coupling (edge) between two qubits.

    ``qubits`` is a two-element tuple ``(a, b)``.
    ``directed`` indicates whether the edge is directed (``a -> b``) or undirected.
    ``gates`` lists two-qubit gate names permitted on this coupling.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    qubits: Tuple[StrictInt, StrictInt]
    directed: StrictBool = False
    gates: Tuple[str, ...] = ()
    properties: Optional[CouplerProperties] = None

    @field_validator("qubits", mode="before")
    @classmethod
    def check_qubits_length(cls, v: object) -> object:
        if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"Coupling qubits must be a 2-element sequence, got {v!r}")
        return tuple(v)

    @field_validator("qubits")
    @classmethod
    def distinct_non_negative_qubits(cls, v: Tuple[int, int]) -> Tuple[int, int]:
        if any(q < 0 for q in v):
            raise ValueError(f"Coupling qubit indices must be >= 0, got {list(v)}")
        if v[0] == v[1]:
            raise ValueError(f"Coupling cannot connect a qubit to itself: {list(v)}")
        return v

    @field_validator("gates")
    @classmethod
    def valid_two_qubit_gates(cls, v: Tuple[str, ...]) -> Tuple[str, ...]:
        canon = tuple(_canon_two(g) for g in v)
        if len(set(canon)) != len(canon):
            raise ValueError(f"Duplicate two-qubit gates in coupling: {list(v)}")
        return canon


class Topology(BaseModel):
    """Processor topology definition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["line", "ring", "fully_connected", "custom"]
    couplings: Optional[Tuple[Coupling, ...]] = None

    @model_validator(mode="after")
    def validate_couplings_presence(self) -> "Topology":
        if self.type != "custom" and self.couplings is not None:
            raise ValueError("Couplings should only be specified for 'custom' topology")
        if self.type == "custom" and not self.couplings:
            raise ValueError("Custom topology must provide at least one coupling")
        return self


class GateSet(BaseModel):
    """Allowed gate names for the processor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    single_qubit: Tuple[str, ...] = Field(..., min_length=1)
    two_qubit: Tuple[str, ...] = ()

    @field_validator("single_qubit")
    @classmethod
    def validate_single_gates(cls, v: Tuple[str, ...]) -> Tuple[str, ...]:
        canon = tuple(_canon_single(g) for g in v)
        if len(set(canon)) != len(canon):
            raise ValueError(f"Duplicate single-qubit gates in gate_set: {list(v)}")
        return canon

    @field_validator("two_qubit")
    @classmethod
    def validate_two_gates(cls, v: Tuple[str, ...]) -> Tuple[str, ...]:
        canon = tuple(_canon_two(g) for g in v)
        if len(set(canon)) != len(canon):
            raise ValueError(f"Duplicate two-qubit gates in gate_set: {list(v)}")
        return canon


class SimulationConfig(BaseModel):
    """Simulation-related defaults and resource limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_backend: Literal["aer", "reference"] = "aer"
    max_shots: Optional[StrictInt] = None
    max_qubits: Optional[StrictInt] = None
    precision: Literal["complex128"] = "complex128"

    @field_validator("max_shots", "max_qubits")
    @classmethod
    def positive_int(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError("Simulation limit must be a positive integer")
        return v


class ProcessorNoiseFlag(BaseModel):
    """Optional noise flag inside processor configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: StrictBool = False


class ProcessorBody(BaseModel):
    """Core processor specification under the ``processor`` key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(..., min_length=1)
    model_type: ProcessorModelType
    qubits: StrictInt = Field(..., ge=1)
    qubit_ids: Optional[Tuple[str, ...]] = None
    qubit_properties: Tuple[QubitProperties, ...] = ()
    topology: Topology
    gate_set: GateSet
    simulation: SimulationConfig
    noise: Optional[ProcessorNoiseFlag] = None

    @model_validator(mode="after")
    def validate_processor_consistency(self) -> "ProcessorBody":
        if self.simulation.max_qubits is not None and self.qubits > self.simulation.max_qubits:
            raise ValueError(
                f"Processor declares {self.qubits} qubits, exceeding simulation.max_qubits "
                f"({self.simulation.max_qubits})"
            )

        if self.qubit_ids is not None:
            if len(self.qubit_ids) != self.qubits:
                raise ValueError(
                    f"qubit_ids length ({len(self.qubit_ids)}) must equal qubits ({self.qubits})"
                )
            if len(set(self.qubit_ids)) != len(self.qubit_ids) or any(
                not qid.strip() for qid in self.qubit_ids
            ):
                raise ValueError("qubit_ids must be unique non-empty strings")

        property_ids = [item.qubit for item in self.qubit_properties]
        if len(property_ids) != len(set(property_ids)):
            raise ValueError("qubit_properties must contain at most one entry per qubit")
        if any(q >= self.qubits for q in property_ids):
            raise ValueError("qubit_properties contains an out-of-range qubit identifier")
        available_single = set(self.gate_set.single_qubit)
        for item in self.qubit_properties:
            unsupported = set(item.available_gates) - available_single
            if unsupported:
                raise ValueError(
                    f"Qubit {item.qubit} lists gates outside gate_set.single_qubit: "
                    f"{sorted(unsupported)}"
                )
            unsupported_calibrations = {x.gate for x in item.gate_calibrations} - (
                set(item.available_gates) if item.available_gates else available_single
            )
            if unsupported_calibrations:
                raise ValueError(
                    f"Qubit {item.qubit} calibrates unsupported gates: "
                    f"{sorted(unsupported_calibrations)}"
                )

        if self.topology.couplings is not None:
            allowed_two = set(self.gate_set.two_qubit)
            seen_directed: Set[Tuple[int, int]] = set()
            seen_undirected: Set[Tuple[int, int]] = set()
            for c in self.topology.couplings:
                a, b = c.qubits
                if a >= self.qubits or b >= self.qubits:
                    raise ValueError(
                        f"Coupling qubits {c.qubits} out of range for {self.qubits}-qubit processor"
                    )
                pair_undir = (min(a, b), max(a, b))
                if c.directed:
                    if (a, b) in seen_directed or pair_undir in seen_undirected:
                        raise ValueError(f"Duplicate coupling for qubits {c.qubits}")
                    seen_directed.add((a, b))
                else:
                    if (
                        pair_undir in seen_undirected
                        or (a, b) in seen_directed
                        or (b, a) in seen_directed
                    ):
                        raise ValueError(f"Duplicate coupling for qubits {c.qubits}")
                    seen_undirected.add(pair_undir)

                for g in c.gates:
                    if g not in allowed_two:
                        raise ValueError(
                            f"Coupling {c.qubits} permits gate '{g}' which is not in "
                            f"gate_set.two_qubit ({sorted(allowed_two)})"
                        )
                if c.properties is not None:
                    unsupported_calibrations = {
                        x.gate for x in c.properties.gate_calibrations
                    } - set(c.gates)
                    if unsupported_calibrations:
                        raise ValueError(
                            f"Coupling {c.qubits} calibrates gates it does not support: "
                            f"{sorted(unsupported_calibrations)}"
                        )
        return self


class ProcessorConfig(BaseModel):
    """Top-level processor configuration model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    processor: ProcessorBody

    @field_validator("schema_version", mode="before")
    @classmethod
    def reject_bool_schema_version(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("schema_version must be integer 1, not bool")
        return v

    @property
    def name(self) -> str:
        return self.processor.name

    @property
    def model_type(self) -> str:
        return self.processor.model_type

    @property
    def qubits(self) -> int:
        return self.processor.qubits

    @property
    def qubit_ids(self) -> List[str]:
        if self.processor.qubit_ids is not None:
            return list(self.processor.qubit_ids)
        return [f"q{i}" for i in range(self.processor.qubits)]

    @property
    def topology(self) -> Topology:
        return self.processor.topology

    @property
    def gate_set(self) -> GateSet:
        return self.processor.gate_set

    @property
    def simulation(self) -> SimulationConfig:
        return self.processor.simulation

    @property
    def noise_enabled(self) -> bool:
        return bool(self.processor.noise.enabled) if self.processor.noise is not None else False

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ProcessorConfig":
        """Load a YAML file and return a validated ``ProcessorConfig``."""
        p = pathlib.Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Processor configuration file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(
                f"Processor configuration must be a YAML mapping, got {type(data).__name__}"
            )
        return cls.model_validate(data)

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON/YAML-serializable dictionary representation."""
        data = self.model_dump(mode="json")
        processor = data["processor"]
        assert isinstance(processor, dict)
        for qubit in processor["qubit_properties"]:
            if not qubit["gate_calibrations"]:
                qubit.pop("gate_calibrations")
        topology = processor["topology"]
        if isinstance(topology, dict):
            for coupling in topology.get("couplings") or ():
                properties = coupling.get("properties")
                if properties is not None and not properties["gate_calibrations"]:
                    properties.pop("gate_calibrations")
        return data

    def hash(self) -> str:
        """Deterministic SHA-256 hash of the canonical YAML representation."""
        canonical = yaml.safe_dump(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = [
    "ProcessorConfig",
    "ProcessorBody",
    "GateCalibration",
    "ProcessorNoiseFlag",
    "Coupling",
    "Topology",
    "GateSet",
    "SimulationConfig",
    "VALID_SINGLE_QUBIT_GATES",
    "VALID_TWO_QUBIT_GATES",
]
