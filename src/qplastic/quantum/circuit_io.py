# -*- coding: utf-8 -*-
"""Versioned JSON circuit specification loader and validator."""

from __future__ import annotations

import json
import math
import pathlib
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from .circuits import GateOp, build_circuit


class CircuitOpSpec(BaseModel):
    """A single gate operation in a JSON circuit specification."""

    model_config = ConfigDict(extra="forbid")

    gate: str = Field(..., min_length=1)
    targets: List[StrictInt] = Field(..., min_length=1, max_length=2)
    params: List[float] = Field(default_factory=list)

    @field_validator("params", mode="before")
    @classmethod
    def check_params_not_bool_and_finite(cls, v: object) -> List[float]:
        if not isinstance(v, list):
            raise ValueError(f"params must be a list of numbers, got {type(v).__name__}")
        out: List[float] = []
        for item in v:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"Gate parameter must be a real number (not bool), got {item!r}")
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError(f"Gate parameter must be finite, got {item!r}")
            out.append(fv)
        return out


class CircuitSpec(BaseModel):
    """Top-level versioned JSON circuit specification."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    name: str = Field("custom-circuit", min_length=1)
    n_qubits: StrictInt = Field(..., ge=1)
    operations: List[CircuitOpSpec]
    measurements: Optional[List[StrictInt]] = None

    @field_validator("schema_version", mode="before")
    @classmethod
    def reject_bool_schema_version(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("schema_version must be integer 1, not bool")
        return v

    @model_validator(mode="after")
    def validate_measurements_and_ops(self) -> "CircuitSpec":
        if self.measurements is not None:
            if len(self.measurements) == 0:
                raise ValueError(
                    "measurements cannot be an empty list; omit the field to measure all qubits"
                )
            for q in self.measurements:
                if q < 0 or q >= self.n_qubits:
                    raise ValueError(
                        f"Measurement qubit {q} out of range for {self.n_qubits}-qubit circuit"
                    )
            if len(set(self.measurements)) != len(self.measurements):
                raise ValueError(f"Duplicate qubits in measurements: {self.measurements}")
        # Validate every operation against canonical gate definitions and n_qubits
        circuit_spec_to_gate_ops(self)
        return self


def circuit_spec_to_gate_ops(spec: CircuitSpec) -> List[GateOp]:
    """Convert a validated :class:`CircuitSpec` into immutable :class:`GateOp` objects."""
    seq = [(op.gate, tuple(op.targets), tuple(op.params)) for op in spec.operations]
    return build_circuit(seq, spec.n_qubits)


def load_circuit_spec(path: str | pathlib.Path) -> CircuitSpec:
    """Safely load and validate a JSON circuit specification from ``path``."""
    p = pathlib.Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Circuit specification file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Circuit specification must be a JSON object, got {type(data).__name__}")
    return CircuitSpec.model_validate(data)


__all__ = [
    "CircuitOpSpec",
    "CircuitSpec",
    "circuit_spec_to_gate_ops",
    "load_circuit_spec",
]
