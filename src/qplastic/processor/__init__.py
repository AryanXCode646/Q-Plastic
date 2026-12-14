# -*- coding: utf-8 -*-
"""Processor package initializer.

Exports the main API for loading, validating, applying topology, and executing
circuits on configured virtual processors.
"""

from .calibration import (
    characterize_processor,
    compare_calibration_snapshots,
    load_calibration,
    load_calibration_snapshot,
)
from .compiler import (
    CompilationResult,
    ScheduledOperation,
    compile_and_schedule,
    verify_compilation_equivalence,
)
from .config import GateCalibration, ProcessorConfig
from .design_space import (
    analyze_processor_sensitivity,
    assess_processor_design,
    compare_processor_designs,
)
from .service import ProcessorExecutionResult, ProcessorService
from .topology import (
    apply_topology,
    generate_fully_connected,
    generate_line,
    generate_ring,
    resolve_topology,
)
from .validation import validate_circuit, validate_execution_limits

__all__ = [
    "ProcessorConfig",
    "GateCalibration",
    "ProcessorService",
    "ProcessorExecutionResult",
    "CompilationResult",
    "ScheduledOperation",
    "compile_and_schedule",
    "verify_compilation_equivalence",
    "load_calibration",
    "load_calibration_snapshot",
    "characterize_processor",
    "compare_calibration_snapshots",
    "compare_processor_designs",
    "analyze_processor_sensitivity",
    "assess_processor_design",
    "validate_circuit",
    "validate_execution_limits",
    "apply_topology",
    "resolve_topology",
    "generate_line",
    "generate_ring",
    "generate_fully_connected",
]
