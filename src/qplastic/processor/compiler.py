"""Topology-aware routing and resource-constrained list scheduling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..backends.reference_backend import MAX_REFERENCE_QUBITS, _apply_local_gate
from ..quantum.circuits import GateOp, build_circuit
from ..quantum.gates import canonical_gate_spec
from .config import Coupling, ProcessorConfig, Topology
from .topology import resolve_topology
from .validation import validate_circuit


@dataclass(frozen=True)
class ScheduledOperation:
    """One physical operation and its half-open execution interval in seconds."""

    operation: GateOp
    start_s: float
    end_s: float
    control_group: str | None = None


@dataclass(frozen=True)
class CompilationResult:
    """Routed circuit, final logical-to-physical layout, and executable schedule."""

    operations: Tuple[GateOp, ...]
    logical_to_physical: Tuple[int, ...]
    initial_layout: Tuple[int, ...]
    swap_count: int
    schedule: Tuple[ScheduledOperation, ...]
    makespan_s: float
    original_gate_count: int
    compiled_gate_count: int
    original_depth: int
    compiled_depth: int
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    added_gate_overhead: int
    routing_strategy: str


def _circuit_depth(operations: Sequence[GateOp]) -> int:
    ready: Dict[int, int] = {}
    for op in operations:
        start = max((ready.get(q, 0) for q in op.targets), default=0)
        for q in op.targets:
            ready[q] = start + 1
    return max(ready.values(), default=0)


def verify_compilation_equivalence(
    logical_operations: Sequence[GateOp],
    result: CompilationResult,
    *,
    n_qubits: int,
    atol: float = 1e-9,
) -> bool:
    """Exhaustively verify basis-state behavior, including the returned layout.

    This checks all computational basis inputs and rejects leakage into unused
    physical qubits. The work is exponential in ``n_qubits`` and is capped by
    the reference simulator's supported width.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    if n_qubits > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Equivalence verification is limited to {MAX_REFERENCE_QUBITS} logical qubits"
        )
    if isinstance(atol, bool) or not isinstance(atol, (int, float)):
        raise ValueError("atol must be a finite non-negative number")
    atol = float(atol)
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be a finite non-negative number")
    if len(result.initial_layout) != n_qubits or len(result.logical_to_physical) != n_qubits:
        raise ValueError("Compilation layouts must have one entry per logical qubit")
    if (
        any(
            isinstance(q, bool) or not isinstance(q, int) or q < 0
            for q in (*result.initial_layout, *result.logical_to_physical)
        )
        or len(set(result.initial_layout)) != n_qubits
        or len(set(result.logical_to_physical)) != n_qubits
    ):
        raise ValueError("Compilation layouts must be injective non-negative physical mappings")

    def validate_operations(operations: Sequence[GateOp], width: int, label: str) -> int:
        declared_width = width
        for op in operations:
            if not isinstance(op, GateOp):
                raise ValueError(f"{label} contains a non-GateOp operation")
            _, arity, expected_matrix, _ = canonical_gate_spec(op.name, op.params)
            if len(op.targets) != arity:
                raise ValueError(f"{label} gate {op.name} has invalid target arity")
            if any(
                isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in op.targets
            ) or len(set(op.targets)) != len(op.targets):
                raise ValueError(f"{label} gate {op.name} has invalid targets {op.targets}")
            if max(op.targets) >= width:
                raise ValueError(f"{label} gate target {max(op.targets)} is outside width {width}")
            if op.n_qubits is not None:
                if (
                    isinstance(op.n_qubits, bool)
                    or not isinstance(op.n_qubits, int)
                    or op.n_qubits < 1
                    or op.n_qubits > MAX_REFERENCE_QUBITS
                    or (label == "Logical circuit" and op.n_qubits > width)
                    or max(op.targets) >= op.n_qubits
                ):
                    raise ValueError(f"{label} gate {op.name} has an invalid declared width")
                declared_width = max(declared_width, op.n_qubits)
            matrix = np.asarray(op.local_matrix, dtype=np.complex128)
            if (
                matrix.shape != expected_matrix.shape
                or not np.all(np.isfinite(matrix))
                or not np.allclose(matrix, expected_matrix, atol=1e-12, rtol=0.0)
            ):
                raise ValueError(f"{label} gate {op.name} has an invalid local matrix")
        return declared_width

    validate_operations(logical_operations, n_qubits, "Logical circuit")
    compiled_target_width = max(
        (max(op.targets) + 1 for op in result.operations if op.targets), default=1
    )
    declared_physical_width = validate_operations(
        result.operations, compiled_target_width, "Compiled circuit"
    )
    physical_width = max(
        max((*result.initial_layout, *result.logical_to_physical)) + 1,
        declared_physical_width,
    )
    if physical_width > MAX_REFERENCE_QUBITS:
        raise ValueError(
            f"Equivalence verification is limited to {MAX_REFERENCE_QUBITS} physical qubits"
        )
    if any(q >= physical_width for q in (*result.initial_layout, *result.logical_to_physical)):
        raise ValueError("Compilation layouts contain a qubit outside the physical circuit width")
    unused = set(range(physical_width)) - set(result.logical_to_physical)

    shared_phase: complex | None = None

    for basis in range(1 << n_qubits):
        logical_bits = [(basis >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        initial_physical = [0] * physical_width
        for logical, physical in enumerate(result.initial_layout):
            initial_physical[physical] = logical_bits[logical]
        initial_index = 0
        for bit in initial_physical:
            initial_index = (initial_index << 1) | bit
        state = np.zeros(1 << physical_width, dtype=np.complex128)
        state[initial_index] = 1.0
        physical_out = state
        for op in result.operations:
            physical_out = _apply_local_gate(
                physical_out.reshape((2,) * physical_width), op
            ).reshape(-1)
        logical_out = np.zeros(1 << n_qubits, dtype=np.complex128)
        for physical_index, amplitude in enumerate(physical_out):
            bits = [(physical_index >> (physical_width - 1 - q)) & 1 for q in range(physical_width)]
            logical_bits_out = [bits[result.logical_to_physical[q]] for q in range(n_qubits)]
            if any(bits[q] for q in unused):
                if abs(amplitude) > atol:
                    return False
                continue
            index = 0
            for bit in logical_bits_out:
                index = (index << 1) | bit
            logical_out[index] = amplitude

        ref = np.zeros(1 << n_qubits, dtype=np.complex128)
        ref[basis] = 1.0
        for op in logical_operations:
            ref = _apply_local_gate(ref.reshape((2,) * n_qubits), op).reshape(-1)
        overlap = np.vdot(ref, logical_out)
        if abs(overlap) < atol:
            return False
        basis_phase = complex(overlap / abs(overlap))
        if shared_phase is None:
            shared_phase = basis_phase
        elif not np.isclose(basis_phase, shared_phase, atol=atol, rtol=0.0):
            return False
        if not np.allclose(logical_out, shared_phase * ref, atol=atol, rtol=0.0):
            return False
    return True


def _edge_for(a: int, b: int, gate: str, edges: Sequence[Coupling]) -> Coupling | None:
    for edge in edges:
        x, y = edge.qubits
        if gate not in edge.gates:
            continue
        if edge.directed and (a, b) == (x, y):
            return edge
        if not edge.directed and {a, b} == {x, y}:
            return edge
    return None


def _neighbors(q: int, edges: Sequence[Coupling]) -> List[int]:
    result: set[int] = set()
    for edge in edges:
        a, b = edge.qubits
        if "SWAP" not in edge.gates:
            continue
        if q == a:
            result.add(b)
        elif q == b:
            result.add(a)
    return sorted(result)


def _shortest_path(start: int, goal: int, edges: Sequence[Coupling]) -> List[int]:
    queue = deque([start])
    previous: Dict[int, int | None] = {start: None}
    while queue:
        here = queue.popleft()
        if here == goal:
            break
        for nxt in _neighbors(here, edges):
            if nxt not in previous:
                previous[nxt] = here
                queue.append(nxt)
    if goal not in previous:
        raise ValueError(f"No undirected routing path between physical qubits {start} and {goal}")
    path: List[int] = []
    node: int | None = goal
    while node is not None:
        path.append(node)
        node = previous[node]
    return list(reversed(path))


def compile_and_schedule(
    operations: Sequence[GateOp],
    cfg: ProcessorConfig,
    *,
    n_qubits: int,
    initial_layout: Sequence[int] | None = None,
) -> CompilationResult:
    """Route a logical circuit using native SWAP edges and schedule its operations.

    The returned layout maps each original logical qubit to its final physical
    location. Measurement consumers must use this layout to interpret results.
    SWAPs are emitted as real native operations and are never silently assumed.
    """
    # Validate operation integrity, width and gate sets before routing, while
    # intentionally deferring source topology checks to the routing pass.
    logical_cfg = cfg.model_copy(
        update={
            "processor": cfg.processor.model_copy(
                update={"topology": Topology(type="fully_connected")}
            )
        }
    )
    validate_circuit(
        operations,
        logical_cfg,
        n_qubits=n_qubits,
        physical_layout=initial_layout,
    )
    if n_qubits > cfg.qubits:
        raise ValueError(
            f"Circuit has {n_qubits} logical qubits but processor has {cfg.qubits} physical qubits"
        )
    layout = list(initial_layout if initial_layout is not None else range(n_qubits))
    if len(layout) != n_qubits or len(set(layout)) != n_qubits:
        raise ValueError("initial_layout must map each logical qubit to a unique physical qubit")
    if any(
        isinstance(p, bool) or not isinstance(p, int) or p < 0 or p >= cfg.qubits for p in layout
    ):
        raise ValueError("initial_layout contains an invalid physical qubit")

    edges = resolve_topology(cfg)
    physical: List[GateOp] = []
    swap_count = 0
    for op in operations:
        if len(op.targets) == 1:
            physical_qubit = layout[op.targets[0]]
            properties = next(
                (item for item in cfg.processor.qubit_properties if item.qubit == physical_qubit),
                None,
            )
            gate_name = op.name.upper()
            gate_name = {"ID": "I", "CX": "CNOT"}.get(gate_name, gate_name)
            if (
                properties
                and properties.available_gates
                and gate_name not in properties.available_gates
            ):
                raise ValueError(
                    f"Single-qubit gate '{gate_name}' is not available on physical qubit "
                    f"{physical_qubit} of processor '{cfg.name}'"
                )
            physical.append(build_circuit([(op.name, (physical_qubit,), op.params)], cfg.qubits)[0])
            continue
        logical_a, logical_b = op.targets
        a, b = layout[logical_a], layout[logical_b]
        if _edge_for(a, b, op.name, edges) is None:
            if "SWAP" not in cfg.gate_set.two_qubit:
                raise ValueError("Routing requires SWAP in processor.gate_set.two_qubit")
            path = _shortest_path(a, b, edges)
            move_first = list(zip(path[:-2], path[1:-1]))
            move_second = [(path[i - 1], path[i]) for i in range(len(path) - 1, 1, -1)]
            candidates = []
            for moves in (move_first, move_second):
                candidate_layout = layout.copy()
                for left, right in moves:
                    i, j = candidate_layout.index(left), candidate_layout.index(right)
                    candidate_layout[i], candidate_layout[j] = right, left
                if (
                    _edge_for(
                        candidate_layout[logical_a], candidate_layout[logical_b], op.name, edges
                    )
                    is not None
                ):
                    candidates.append((len(moves), tuple(moves)))
            if not candidates:
                raise ValueError(
                    f"No SWAP routing direction yields a supported {op.name} edge for {(a, b)}"
                )
            chosen_moves = min(candidates)[1]
            for left, right in chosen_moves:
                swap_edge = next(
                    (
                        edge
                        for edge in edges
                        if "SWAP" in edge.gates and set(edge.qubits) == {left, right}
                    ),
                    None,
                )
                if swap_edge is None:
                    raise ValueError(f"Routing path edge {(left, right)} does not support SWAP")
                physical.append(build_circuit([("SWAP", swap_edge.qubits, ())], cfg.qubits)[0])
                logical_left = layout.index(left)
                logical_right = layout.index(right)
                layout[logical_left], layout[logical_right] = right, left
                swap_count += 1
            a, b = layout[logical_a], layout[logical_b]
        if _edge_for(a, b, op.name, edges) is None:
            raise ValueError(
                f"No supported directed edge for {op.name} on physical qubits {(a, b)}"
            )
        physical.append(build_circuit([(op.name, (a, b), op.params)], cfg.qubits)[0])

    qubit_ready = [0.0] * cfg.qubits
    coupler_ready: Dict[Tuple[int, int], float] = {}
    control_ready: Dict[str, float] = {}
    schedule: List[ScheduledOperation] = []
    for op in physical:
        control_group = None
        if len(op.targets) == 1:
            props = next(
                (p for p in cfg.processor.qubit_properties if p.qubit == op.targets[0]), None
            )
            duration = props.duration_for(op.name) if props else None
            calibration = props.calibration_for(op.name) if props else None
        else:
            edge = _edge_for(op.targets[0], op.targets[1], op.name, edges)
            duration = edge.properties.duration_for(op.name) if edge and edge.properties else None
            calibration = (
                edge.properties.calibration_for(op.name) if edge and edge.properties else None
            )
        if calibration is not None:
            control_group = calibration.control_group
        if duration is None:
            raise ValueError(f"Missing declared duration for {op.name} on {op.targets}")
        start = max(qubit_ready[q] for q in op.targets)
        if len(op.targets) == 2:
            coupler = (min(op.targets), max(op.targets))
            start = max(start, coupler_ready.get(coupler, 0.0))
        else:
            coupler = None
        if control_group is not None:
            start = max(start, control_ready.get(control_group, 0.0))
        end = start + duration
        for q in op.targets:
            qubit_ready[q] = end
        if coupler is not None:
            coupler_ready[coupler] = end
        if control_group is not None:
            control_ready[control_group] = end
        schedule.append(ScheduledOperation(op, start, end, control_group))
    return CompilationResult(
        tuple(physical),
        tuple(layout),
        tuple(initial_layout or range(n_qubits)),
        swap_count,
        tuple(schedule),
        max(qubit_ready, default=0.0),
        len(operations),
        len(physical),
        _circuit_depth(operations),
        _circuit_depth(physical),
        sum(len(op.targets) == 1 for op in physical),
        sum(len(op.targets) == 2 for op in physical),
        len(physical) - len(operations),
        "shortest SWAP path with deterministic endpoint choice",
    )


__all__ = [
    "CompilationResult",
    "ScheduledOperation",
    "compile_and_schedule",
    "verify_compilation_equivalence",
]
