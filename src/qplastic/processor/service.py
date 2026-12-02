# -*- coding: utf-8 -*-
"""Processor execution service.

Coordinates loading and validating a :class:`ProcessorConfig`, validating a
quantum circuit and resource limits against it, and executing on the selected
backend.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np

from ..backends.aer_backend import execute_circuit
from ..backends.reference_backend import execute_reference
from ..core.resource_limits import check_memory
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
    noise_enabled: bool = False
    transpiled_gate_counts: Optional[Dict[str, int]] = None
    density_validation: Optional[Dict[str, Any]] = None


class ProcessorService:
    """Service that validates and executes circuits on a configured virtual processor."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config
        self._couplings: List[Coupling] = resolve_topology(self.config)

    @property
    def couplings(self) -> List[Coupling]:
        """Return the resolved runtime couplings without mutating ``self.config``."""
        return list(self._couplings)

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
        eff_qubits = validate_circuit(gate_ops, self.config, n_qubits=n_qubits)
        validate_execution_limits(self.config, shots=shots, n_qubits=eff_qubits)
        mem_method: Literal["statevector", "density"] = (
            "density" if method == "density_matrix" else "statevector"
        )
        check_memory(
            eff_qubits,
            method=mem_method,
            precision=self.config.simulation.precision,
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
        measurements: Optional[Sequence[int]] = None,
    ) -> ProcessorExecutionResult:
        """Validate and execute ``gate_ops`` on the configured processor."""
        chosen_backend = (backend or self.config.simulation.default_backend).strip().lower()
        sim_method = "density_matrix" if noise_model is not None else "statevector"
        eff_qubits = self.validate(
            gate_ops,
            n_qubits=n_qubits,
            shots=shots if chosen_backend == "aer" else None,
            method=sim_method if chosen_backend == "aer" else "statevector",
        )

        if chosen_backend == "aer":
            if noise_model is not None:
                from ..backends.aer_backend import execute_noisy_circuit

                noisy_res = execute_noisy_circuit(
                    gate_ops,
                    eff_qubits,
                    noise_model=noise_model,
                    shots=shots,
                    seed=seed,
                    measurements=measurements,
                )
                return ProcessorExecutionResult(
                    processor_name=self.config.name,
                    processor_hash=self.config.hash(),
                    backend="aer",
                    simulator_method=noisy_res.simulator_method,
                    n_qubits=eff_qubits,
                    shots=shots,
                    counts=noisy_res.counts,
                    statevector=None,
                    density_matrix=noisy_res.density_matrix,
                    noise_enabled=True,
                    transpiled_gate_counts=noisy_res.transpiled_gate_counts,
                    density_validation=noisy_res.density_validation,
                )
            counts, sv = execute_circuit(
                gate_ops, eff_qubits, shots=shots, seed=seed, measurements=measurements
            )
            return ProcessorExecutionResult(
                processor_name=self.config.name,
                processor_hash=self.config.hash(),
                backend="aer",
                simulator_method="statevector",
                n_qubits=eff_qubits,
                shots=shots,
                counts=counts,
                statevector=sv,
                noise_enabled=False,
            )

        if chosen_backend == "reference":
            if noise_model is not None:
                raise ValueError(
                    "Reference NumPy backend only supports ideal pure-state simulation"
                )
            sv = execute_reference(gate_ops, eff_qubits)
            return ProcessorExecutionResult(
                processor_name=self.config.name,
                processor_hash=self.config.hash(),
                backend="reference",
                simulator_method="numpy_local_reference",
                n_qubits=eff_qubits,
                shots=None,
                counts=None,
                statevector=sv,
                noise_enabled=False,
            )

        raise ValueError(f"Unsupported backend {chosen_backend!r}. Expected 'aer' or 'reference'.")


__all__ = ["ProcessorService", "ProcessorExecutionResult"]
