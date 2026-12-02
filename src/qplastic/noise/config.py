# -*- coding: utf-8 -*-
"""Noise configuration schema and loader (Pydantic v2)."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ProvenanceLabel = Literal["ASSUMED", "ANALYTICAL", "SIMULATED", "LITERATURE-SOURCED", "MEASURED"]
NoiseModelKind = Literal[
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "readout",
    "thermal_relaxation",
    "composite",
]


class DepolarizingChannelSpec(BaseModel):
    """Depolarizing error specification for 1-qubit or 2-qubit gates."""

    model_config = ConfigDict(extra="forbid")

    probability: float = Field(..., ge=0.0, le=1.0)
    target_gates: Optional[List[str]] = None

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        return [g.strip().lower() for g in v if g.strip()]


class AmplitudeDampingSpec(BaseModel):
    """Zero-temperature (or excited-population) amplitude-damping specification."""

    model_config = ConfigDict(extra="forbid")

    gamma: float = Field(..., ge=0.0, le=1.0)
    excited_state_population: float = Field(0.0, ge=0.0, le=1.0)
    target_gates: Optional[List[str]] = None

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        return [g.strip().lower() for g in v if g.strip()]


class PhaseDampingSpec(BaseModel):
    """Pure phase-damping / dephasing channel specification."""

    model_config = ConfigDict(extra="forbid")

    lam: float = Field(..., ge=0.0, le=1.0)
    target_gates: Optional[List[str]] = None

    @field_validator("target_gates")
    @classmethod
    def normalize_gates(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        return [g.strip().lower() for g in v if g.strip()]


class ReadoutNoiseSpec(BaseModel):
    """Asymmetric classical measurement readout error specification."""

    model_config = ConfigDict(extra="forbid")

    p1_given_0: float = Field(..., ge=0.0, le=1.0)
    p0_given_1: float = Field(..., ge=0.0, le=1.0)


class ThermalRelaxationSpec(BaseModel):
    """Thermal relaxation channel specification with explicit units and T2 <= 2*T1."""

    model_config = ConfigDict(extra="forbid")

    t1: float = Field(..., gt=0.0, allow_inf_nan=False)
    t2: float = Field(..., gt=0.0, allow_inf_nan=False)
    single_qubit_gate_time: float = Field(..., ge=0.0, allow_inf_nan=False)
    two_qubit_gate_time: float = Field(..., ge=0.0, allow_inf_nan=False)
    time_unit: Literal["ns", "us", "ms", "s"] = "ns"
    excited_state_population: float = Field(0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    single_qubit_gates: Optional[List[str]] = None
    two_qubit_gates: Optional[List[str]] = None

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


def _default_composition_order() -> List[NoiseChannelName]:
    return [
        "depolarizing",
        "amplitude_damping",
        "phase_damping",
        "thermal_relaxation",
    ]


class NoiseBody(BaseModel):
    """Core noise configuration under the ``noise`` key."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    provenance: ProvenanceLabel = "ASSUMED"
    model: NoiseModelKind
    single_qubit: Optional[DepolarizingChannelSpec] = None
    two_qubit: Optional[DepolarizingChannelSpec] = None
    amplitude_damping: Optional[AmplitudeDampingSpec] = None
    phase_damping: Optional[PhaseDampingSpec] = None
    readout: Optional[ReadoutNoiseSpec] = None
    thermal_relaxation: Optional[ThermalRelaxationSpec] = None
    composition_order: List[NoiseChannelName] = Field(default_factory=_default_composition_order)

    @model_validator(mode="after")
    def validate_model_requirements(self) -> "NoiseBody":
        if not self.enabled:
            return self
        if self.model == "depolarizing":
            if self.single_qubit is None and self.two_qubit is None:
                raise ValueError(
                    "Depolarizing model requires 'single_qubit' and/or 'two_qubit' specification"
                )
        elif self.model == "amplitude_damping":
            if self.amplitude_damping is None:
                raise ValueError(
                    "Amplitude damping model requires 'amplitude_damping' specification"
                )
        elif self.model == "phase_damping":
            if self.phase_damping is None:
                raise ValueError("Phase damping model requires 'phase_damping' specification")
        elif self.model == "readout":
            if self.readout is None:
                raise ValueError("Readout noise model requires 'readout' specification")
        elif self.model == "thermal_relaxation":
            if self.thermal_relaxation is None:
                raise ValueError(
                    "Thermal relaxation model requires 'thermal_relaxation' specification"
                )
        elif self.model == "composite":
            if not any(
                [
                    self.single_qubit,
                    self.two_qubit,
                    self.amplitude_damping,
                    self.phase_damping,
                    self.readout,
                    self.thermal_relaxation,
                ]
            ):
                raise ValueError("Composite noise model requires at least one noise channel")
        return self


class NoiseConfig(BaseModel):
    """Top-level noise profile configuration."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    noise: NoiseBody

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
