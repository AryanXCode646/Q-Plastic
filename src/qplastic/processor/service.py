# -*- coding: utf-8 -*-
"""Processor execution service.

Coordinates loading and validating a :class:`ProcessorConfig`, validating a
quantum circuit and resource limits against it, and executing on the selected
backend.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from ..backends.aer_backend import execute_circuit, execute_noisy_circuit
from ..backends.reference_backend import execute_reference
from ..core.resource_limits import check_memory
from ..noise.aer_adapter import (
    CircuitNoiseProvenance,
    NoiseBuildDetails,
    build_aer_noise_details,
    build_device_noise_model,
    evaluate_circuit_noise_provenance,
)
from ..noise.config import NoiseConfig
from ..noise.validation import validate_noise_config
from ..quantum.circuits import GateOp
from .config import Coupling, ProcessorConfig
from .topology import resolve_topology
from .validation import validate_circuit, validate_execution_limits


@dataclass
class ProcessorExecutionResult:
    """Structured result returned by :class:`ProcessorService`."""

    processor_name: str
    processor_hash: str
    backend: str
    simulator_method: str
    n_qubits: int
    shots: Optional[int]
    counts: Optional[Dict[str, int]]
    statevector: Optional[np.ndarray]
    density_matrix: Optional[np.ndarray] = None
    noise_enabled: Optional[bool] = False
    transpiled_gate_counts: Optional[Dict[str, int]] = None
    density_validation: Optional[Dict[str, Any]] = None
    noise_provenance: Optional[CircuitNoiseProvenance] = None
    noise_config_hash: Optional[str] = None
    noise_details: Optional[NoiseBuildDetails] = None
    device_noise_metadata: Optional[Dict[str, Any]] = None


class ProcessorService:
    """Service that validates and executes circuits on a configured virtual processor."""

    def __init__(self, config: ProcessorConfig) -> None:
        self._config: ProcessorConfig = config.model_copy(deep=True)
        self._config_hash: str = self._config.hash()
        self._couplings: Tuple[Coupling, ...] = tuple(
            c.model_copy(deep=True) for c in resolve_topology(self._config)
        )

    @property
    def config(self) -> ProcessorConfig:
        """Return a defensive copy of the immutable processor configuration snapshot."""
        return self._config.model_copy(deep=True)

    @property
    def processor_hash(self) -> str:
        """Return the SHA-256 hash of the exact processor configuration snapshot."""
        return self._config_hash

    @property
    def couplings(self) -> List[Coupling]:
        """Return defensive copies of the resolved runtime couplings."""
        return [c.model_copy(deep=True) for c in self._couplings]

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path) -> "ProcessorService":
        cfg = ProcessorConfig.load(path)
        return cls(cfg)

    def validate(
        self,
        gate_ops: List[GateOp],
        *,
        n_qubits: Optional[int] = None,
        shots: Optional[int] = None,
        method: str = "statevector",
    ) -> int:
        """Validate circuit width, operations, shot/qubit limits, and memory footprint."""
        eff_qubits = validate_circuit(gate_ops, self._config, n_qubits=n_qubits)
        validate_execution_limits(self._config, shots=shots, n_qubits=eff_qubits)
        mem_method: Literal["statevector", "density"] = (
            "density" if method == "density_matrix" else "statevector"
        )
        check_memory(
            eff_qubits,
            method=mem_method,
            precision=self._config.simulation.precision,
        )
        return eff_qubits

    def execute(
        self,
        gate_ops: List[GateOp],
        *,
        n_qubits: Optional[int] = None,
        backend: Optional[str] = None,
        shots: int = 1024,
        seed: Optional[int] = None,
        noise_model: Any = None,
        noise_profile: str | pathlib.Path | NoiseConfig | None = None,
        device_noise: bool = False,
        measurements: Optional[Sequence[int]] = None,
    ) -> ProcessorExecutionResult:
        """Validate and execute ``gate_ops`` on the configured processor."""
        if sum((noise_model is not None, noise_profile is not None, device_noise)) > 1:
            raise ValueError("Provide only one of noise_profile, noise_model, or device_noise.")

        chosen_backend = (backend or self._config.simulation.default_backend).strip().lower()

        noise_cfg: Optional[NoiseConfig] = None
        noise_details: Optional[NoiseBuildDetails] = None
        noise_cfg_hash: Optional[str] = None
        device_noise_metadata: Optional[Dict[str, Any]] = None
        aer_noise_model = noise_model
        if device_noise:
            device_build = build_device_noise_model(self._config)
            aer_noise_model = device_build.noise_model
            device_noise_metadata = device_build.metadata
        if noise_profile is not None:
            loaded_cfg = (
                noise_profile
                if isinstance(noise_profile, NoiseConfig)
                else NoiseConfig.load(noise_profile)
            )
            noise_cfg = loaded_cfg.model_copy(deep=True)
            validate_noise_config(noise_cfg)
            noise_cfg_hash = noise_cfg.hash()
            noise_details = build_aer_noise_details(noise_cfg)
            aer_noise_model = noise_details.noise_model

        sim_method = "density_matrix" if aer_noise_model is not None else "statevector"
        eff_qubits = self.validate(
            gate_ops,
            n_qubits=n_qubits,
            shots=shots if chosen_backend == "aer" else None,
            method=sim_method if chosen_backend == "aer" else "statevector",
        )
        meas_list = list(measurements) if measurements is not None else list(range(eff_qubits))

        if chosen_backend == "aer":
            if aer_noise_model is not None:
                noisy_res = execute_noisy_circuit(
                    gate_ops,
                    eff_qubits,
                    noise_model=aer_noise_model,
                    shots=shots,
                    seed=seed,
                    measurements=measurements,
                )
                prov = evaluate_circuit_noise_provenance(
                    noise_cfg,
                    noise_details,
                    noisy_res.transpiled_gate_counts,
                    meas_list,
                    raw_noise_model=aer_noise_model if noise_cfg is None else None,
                    transpiled_operations=noisy_res.transpiled_operations,
                    device_noise_metadata=device_noise_metadata,
                )
                return ProcessorExecutionResult(
                    processor_name=self._config.name,
                    processor_hash=self._config_hash,
                    backend="aer",
                    simulator_method=noisy_res.simulator_method,
                    n_qubits=eff_qubits,
                    shots=shots,
                    counts=noisy_res.counts,
                    statevector=None,
                    density_matrix=noisy_res.density_matrix,
                    noise_enabled=prov.noise_applied_to_circuit,
                    transpiled_gate_counts=noisy_res.transpiled_gate_counts,
                    density_validation=noisy_res.density_validation,
                    noise_provenance=prov,
                    noise_config_hash=noise_cfg_hash,
                    noise_details=noise_details,
                    device_noise_metadata=device_noise_metadata,
                )
            counts, sv = execute_circuit(
                gate_ops, eff_qubits, shots=shots, seed=seed, measurements=measurements
            )
            prov = evaluate_circuit_noise_provenance(
                noise_cfg,
                noise_details,
                None,
                meas_list,
                raw_noise_model=aer_noise_model if noise_cfg is None else None,
                device_noise_metadata=device_noise_metadata,
            )
            return ProcessorExecutionResult(
                processor_name=self._config.name,
                processor_hash=self._config_hash,
                backend="aer",
                simulator_method="statevector",
                n_qubits=eff_qubits,
                shots=shots,
                counts=counts,
                statevector=sv,
                noise_enabled=prov.noise_applied_to_circuit,
                noise_provenance=prov,
                noise_config_hash=noise_cfg_hash,
                noise_details=noise_details,
                device_noise_metadata=device_noise_metadata,
            )

        if chosen_backend == "reference":
            if aer_noise_model is not None:
                raise ValueError(
                    "Reference NumPy backend only supports ideal pure-state simulation"
                )
            sv = execute_reference(gate_ops, eff_qubits)
            prov = evaluate_circuit_noise_provenance(
                noise_cfg,
                noise_details,
                None,
                meas_list,
                raw_noise_model=aer_noise_model if noise_cfg is None else None,
                device_noise_metadata=device_noise_metadata,
            )
            return ProcessorExecutionResult(
                processor_name=self._config.name,
                processor_hash=self._config_hash,
                backend="reference",
                simulator_method="numpy_local_reference",
                n_qubits=eff_qubits,
                shots=None,
                counts=None,
                statevector=sv,
                noise_enabled=prov.noise_applied_to_circuit,
                noise_provenance=prov,
                noise_config_hash=noise_cfg_hash,
                noise_details=noise_details,
                device_noise_metadata=device_noise_metadata,
            )

        raise ValueError(f"Unsupported backend {chosen_backend!r}. Expected 'aer' or 'reference'.")


__all__ = ["ProcessorService", "ProcessorExecutionResult"]
