# -*- coding: utf-8 -*-
"""Noise configuration schema and loader (Pydantic v2).

All configuration models are frozen (immutable) and use tuple-backed sequence
fields so validated configurations and their SHA-256 hashes cannot drift after
construction.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

ProvenanceLabel = Literal["ASSUMED", "ANALYTICAL", "SIMULATED", "LITERATURE-SOURCED", "MEASURED"]
NoiseModelKind = Literal[
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "readout",
    "thermal_relaxation",
    "composite",
]

AER_1Q_INSTRUCTIONS: Tuple[str, ...] = ("id", "x", "y", "z", "h", "s", "t", "rx", "ry", "rz")
AER_2Q_INSTRUCTIONS: Tuple[str, ...] = ("cx", "cz", "swap")
_GATE_1Q_ALIASES: Dict[str, str] = {"i": "id"}
_GATE_2Q_ALIASES: Dict[str, str] = {"cnot": "cx"}


def _reject_bool_float(v: object, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a real number (not bool), got {v!r}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return fv


def _normalize_target_gates(
    v: Optional[Sequence[str]],
    *,
    allowed: Tuple[str, ...],
    aliases: Dict[str, str],
    label: str,
) -> Optional[Tuple[str, ...]]:
    if v is None:
        return None
    if isinstance(v, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of gate names, got {v!r}")
    if len(v) == 0:
        raise ValueError(
            f"{label} cannot be an empty list; omit the field to use default instructions"
        )
    out = []
    for raw in v:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{label} entries must be non-empty strings, got {raw!r}")
        norm = raw.strip().lower()
        norm = aliases.get(norm, norm)
        if norm not in allowed:
            raise ValueError(f"Unsupported {label} instruction {raw!r}; allowed: {list(allowed)}")
        out.append(norm)
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate entries in {label}: {list(v)}")
    return tuple(out)


class DepolarizingChannelSpec(BaseModel):
    """Depolarizing error specification for 1-qubit or 2-qubit gates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    probability: float = Field(..., ge=0.0, le=1.0)
    target_gates: Optional[Tuple[str, ...]] = None

    @field_validator("probability", mode="before")
    @classmethod
    def check_prob_not_bool(cls, v: object) -> float:
        return _reject_bool_float(v, "probability")

    @field_validator("target_gates", mode="before")
    @classmethod
    def reject_str_target_gates(cls, v: object) -> object:
        if isinstance(v, (str, bytes)):
            raise ValueError(f"target_gates must be a sequence of gate names, got {v!r}")
        return v

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError(
                "target_gates cannot be an empty list; omit the field to use default instructions"
            )
        out = []
        for raw in v:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"target_gates entries must be non-empty strings, got {raw!r}")
            out.append(raw.strip().lower())
        if len(set(out)) != len(out):
            raise ValueError(f"Duplicate entries in target_gates: {list(v)}")
        return tuple(out)


class AmplitudeDampingSpec(BaseModel):
    """Zero-temperature (or excited-population) amplitude-damping specification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gamma: float = Field(..., ge=0.0, le=1.0)
    excited_state_population: float = Field(0.0, ge=0.0, le=1.0)
    target_gates: Optional[Tuple[str, ...]] = None

    @field_validator("gamma", "excited_state_population", mode="before")
    @classmethod
    def check_float_not_bool(cls, v: object) -> float:
        return _reject_bool_float(v, "amplitude_damping parameter")

    @field_validator("target_gates", mode="before")
    @classmethod
    def reject_str_target_gates(cls, v: object) -> object:
        if isinstance(v, (str, bytes)):
            raise ValueError(f"1Q target_gates must be a sequence of gate names, got {v!r}")
        return v

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
        return _normalize_target_gates(
            v, allowed=AER_1Q_INSTRUCTIONS, aliases=_GATE_1Q_ALIASES, label="1Q target_gates"
        )


class PhaseDampingSpec(BaseModel):
    """Pure phase-damping / dephasing channel specification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lam: float = Field(..., ge=0.0, le=1.0)
    target_gates: Optional[Tuple[str, ...]] = None

    @field_validator("lam", mode="before")
    @classmethod
    def check_float_not_bool(cls, v: object) -> float:
        return _reject_bool_float(v, "phase_damping lam")

    @field_validator("target_gates", mode="before")
    @classmethod
    def reject_str_target_gates(cls, v: object) -> object:
        if isinstance(v, (str, bytes)):
            raise ValueError(f"1Q target_gates must be a sequence of gate names, got {v!r}")
        return v

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
        return _normalize_target_gates(
            v, allowed=AER_1Q_INSTRUCTIONS, aliases=_GATE_1Q_ALIASES, label="1Q target_gates"
        )


class ReadoutNoiseSpec(BaseModel):
    """Asymmetric classical measurement readout error specification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    p1_given_0: float = Field(..., ge=0.0, le=1.0)
    p0_given_1: float = Field(..., ge=0.0, le=1.0)

    @field_validator("p1_given_0", "p0_given_1", mode="before")
    @classmethod
    def check_float_not_bool(cls, v: object) -> float:
        return _reject_bool_float(v, "readout probability")


class ThermalRelaxationSpec(BaseModel):
    """Thermal relaxation channel specification with explicit units and T2 <= 2*T1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    t1: float = Field(..., gt=0.0, allow_inf_nan=False)
    t2: float = Field(..., gt=0.0, allow_inf_nan=False)
    single_qubit_gate_time: float = Field(..., ge=0.0, allow_inf_nan=False)
    two_qubit_gate_time: float = Field(..., ge=0.0, allow_inf_nan=False)
    time_unit: Literal["ns", "us", "ms", "s"] = "ns"
    excited_state_population: float = Field(0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    single_qubit_gates: Optional[Tuple[str, ...]] = None
    two_qubit_gates: Optional[Tuple[str, ...]] = None

    @field_validator(
        "t1",
        "t2",
        "single_qubit_gate_time",
        "two_qubit_gate_time",
        "excited_state_population",
        mode="before",
    )
    @classmethod
    def check_float_not_bool(cls, v: object) -> float:
        return _reject_bool_float(v, "thermal_relaxation parameter")

    @field_validator("single_qubit_gates", "two_qubit_gates", mode="before")
    @classmethod
    def reject_str_gates(cls, v: object) -> object:
        if isinstance(v, (str, bytes)):
            raise ValueError(f"Gate list must be a sequence of gate names, got {v!r}")
        return v

    @field_validator("single_qubit_gates")
    @classmethod
    def validate_1q_gates(cls, v: Optional[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
        return _normalize_target_gates(
            v,
            allowed=AER_1Q_INSTRUCTIONS,
            aliases=_GATE_1Q_ALIASES,
            label="thermal_relaxation.single_qubit_gates",
        )

    @field_validator("two_qubit_gates")
    @classmethod
    def validate_2q_gates(cls, v: Optional[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
        return _normalize_target_gates(
            v,
            allowed=AER_2Q_INSTRUCTIONS,
            aliases=_GATE_2Q_ALIASES,
            label="thermal_relaxation.two_qubit_gates",
        )

    @model_validator(mode="after")
    def check_physical_relaxation_bound(self) -> "ThermalRelaxationSpec":
        if self.t2 > 2.0 * self.t1:
            raise ValueError(
                f"Unphysical thermal relaxation: T2 ({self.t2}) > 2 * T1 ({2.0 * self.t1})"
            )
        return self


NoiseChannelName = Literal[
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "thermal_relaxation",
]


_ALL_CHANNEL_FIELDS: Tuple[str, ...] = (
    "single_qubit",
    "two_qubit",
    "amplitude_damping",
    "phase_damping",
    "readout",
    "thermal_relaxation",
)
_MODEL_ALLOWED_FIELDS: Dict[str, Tuple[str, ...]] = {
    "depolarizing": ("single_qubit", "two_qubit"),
    "amplitude_damping": ("amplitude_damping",),
    "phase_damping": ("phase_damping",),
    "readout": ("readout",),
    "thermal_relaxation": ("thermal_relaxation",),
}


_CANONICAL_CHANNEL_ORDER: Tuple[NoiseChannelName, ...] = (
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "thermal_relaxation",
)


def _active_quantum_channels_from_mapping(data: Dict[str, Any]) -> Tuple[NoiseChannelName, ...]:
    return tuple(
        ch
        for ch in _CANONICAL_CHANNEL_ORDER
        if (
            (
                ch == "depolarizing"
                and (data.get("single_qubit") is not None or data.get("two_qubit") is not None)
            )
            or (ch == "amplitude_damping" and data.get("amplitude_damping") is not None)
            or (ch == "phase_damping" and data.get("phase_damping") is not None)
            or (ch == "thermal_relaxation" and data.get("thermal_relaxation") is not None)
        )
    )


def _normalize_depolarizing_entry(
    entry: object,
    *,
    allowed: Tuple[str, ...],
    aliases: Dict[str, str],
    label: str,
) -> object:
    if entry is None:
        return None
    if isinstance(entry, DepolarizingChannelSpec):
        if entry.target_gates is None:
            return entry
        norm_gates = _normalize_target_gates(
            entry.target_gates, allowed=allowed, aliases=aliases, label=label
        )
        return DepolarizingChannelSpec(probability=entry.probability, target_gates=norm_gates)
    if isinstance(entry, dict):
        copied = dict(entry)
        if copied.get("target_gates") is not None:
            copied["target_gates"] = _normalize_target_gates(
                copied["target_gates"], allowed=allowed, aliases=aliases, label=label
            )
        return copied
    return entry


class NoiseBody(BaseModel):
    """Core noise configuration under the ``noise`` key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: StrictBool = True
    provenance: ProvenanceLabel = "ASSUMED"
    model: NoiseModelKind
    single_qubit: Optional[DepolarizingChannelSpec] = None
    two_qubit: Optional[DepolarizingChannelSpec] = None
    amplitude_damping: Optional[AmplitudeDampingSpec] = None
    phase_damping: Optional[PhaseDampingSpec] = None
    readout: Optional[ReadoutNoiseSpec] = None
    thermal_relaxation: Optional[ThermalRelaxationSpec] = None
    composition_order: Optional[Tuple[NoiseChannelName, ...]] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_before_freeze(cls, data: object) -> object:
        """Normalize depolarizing target gates and default composition_order before freezing."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "single_qubit" in out:
            out["single_qubit"] = _normalize_depolarizing_entry(
                out["single_qubit"],
                allowed=AER_1Q_INSTRUCTIONS,
                aliases=_GATE_1Q_ALIASES,
                label="single_qubit.target_gates",
            )
        if "two_qubit" in out:
            out["two_qubit"] = _normalize_depolarizing_entry(
                out["two_qubit"],
                allowed=AER_2Q_INSTRUCTIONS,
                aliases=_GATE_2Q_ALIASES,
                label="two_qubit.target_gates",
            )
        if out.get("composition_order") is None:
            enabled = out.get("enabled", True)
            if enabled is False:
                out["composition_order"] = ()
            elif enabled is True:
                out["composition_order"] = _active_quantum_channels_from_mapping(out)
        return out

    @model_validator(mode="after")
    def validate_model_requirements(self) -> "NoiseBody":
        # Validate target_gates arity on depolarizing specs if constructed directly
        if self.single_qubit is not None and self.single_qubit.target_gates is not None:
            _normalize_target_gates(
                self.single_qubit.target_gates,
                allowed=AER_1Q_INSTRUCTIONS,
                aliases=_GATE_1Q_ALIASES,
                label="single_qubit.target_gates",
            )
        if self.two_qubit is not None and self.two_qubit.target_gates is not None:
            _normalize_target_gates(
                self.two_qubit.target_gates,
                allowed=AER_2Q_INSTRUCTIONS,
                aliases=_GATE_2Q_ALIASES,
                label="two_qubit.target_gates",
            )

        if not self.enabled:
            return self

        if self.model == "composite":
            if not any(getattr(self, f) is not None for f in _ALL_CHANNEL_FIELDS):
                raise ValueError("Composite noise model requires at least one noise channel")
        else:
            allowed = _MODEL_ALLOWED_FIELDS[self.model]
            if not any(getattr(self, f) is not None for f in allowed):
                raise ValueError(f"Model '{self.model}' requires at least one of {list(allowed)}")
            disallowed = [
                f for f in _ALL_CHANNEL_FIELDS if f not in allowed and getattr(self, f) is not None
            ]
            if disallowed:
                raise ValueError(
                    f"Model '{self.model}' does not permit unrelated channel(s): {disallowed}"
                )

        active_quantum: Tuple[NoiseChannelName, ...] = tuple(
            ch
            for ch in _CANONICAL_CHANNEL_ORDER
            if (
                (
                    ch == "depolarizing"
                    and (self.single_qubit is not None or self.two_qubit is not None)
                )
                or (ch == "amplitude_damping" and self.amplitude_damping is not None)
                or (ch == "phase_damping" and self.phase_damping is not None)
                or (ch == "thermal_relaxation" and self.thermal_relaxation is not None)
            )
        )

        order = self.composition_order or ()
        if len(set(order)) != len(order):
            raise ValueError(f"Duplicate entries in composition_order: {list(order)}")
        if active_quantum and len(order) == 0:
            raise ValueError(
                "composition_order cannot be empty when active quantum channels are configured"
            )
        if set(order) != set(active_quantum):
            missing = [c for c in active_quantum if c not in order]
            extra = [c for c in order if c not in active_quantum]
            raise ValueError(
                f"composition_order must match active quantum channels {list(active_quantum)}; "
                f"missing={missing}, inactive={extra}"
            )
        return self


class NoiseConfig(BaseModel):
    """Top-level immutable noise profile configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    noise: NoiseBody

    @field_validator("schema_version", mode="before")
    @classmethod
    def reject_bool_schema_version(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("schema_version must be integer 1, not bool")
        return v

    @property
    def enabled(self) -> bool:
        return self.noise.enabled

    @property
    def provenance(self) -> str:
        return self.noise.provenance

    @property
    def model(self) -> str:
        return self.noise.model

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "NoiseConfig":
        p = pathlib.Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Noise configuration file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(
                f"Noise configuration must be a YAML mapping, got {type(data).__name__}"
            )
        return cls.model_validate(data)

    def to_dict(self) -> Dict[str, object]:
        return self.model_dump(mode="json")

    def hash(self) -> str:
        canonical = yaml.safe_dump(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = [
    "NoiseConfig",
    "NoiseBody",
    "DepolarizingChannelSpec",
    "AmplitudeDampingSpec",
    "PhaseDampingSpec",
    "ReadoutNoiseSpec",
    "ThermalRelaxationSpec",
]
