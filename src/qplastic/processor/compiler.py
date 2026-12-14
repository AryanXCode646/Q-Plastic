"""Topology-aware routing and resource-constrained list scheduling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..quantum.circuits import GateOp, build_circuit
from .config import Coupling, ProcessorConfig, Topology
from .topology import resolve_topology
from .validation import validate_circuit


@dataclass(frozen=True)
class ScheduledOperation:
    """One physical operation and its half-open execution interval in seconds."""

    operation: GateOp
    start_s: float
    end_s: float


@dataclass(frozen=True)
class CompilationResult:
    """Routed circuit, final logical-to-physical layout, and executable schedule."""

    operations: Tuple[GateOp, ...]
    logical_to_physical: Tuple[int, ...]
    initial_layout: Tuple[int, ...]
    swap_count: int
    schedule: Tuple[ScheduledOperation, ...]
    makespan_s: float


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
        if not edge.directed:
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
    validate_circuit(operations, logical_cfg, n_qubits=n_qubits)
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
            physical.append(
                build_circuit([(op.name, (layout[op.targets[0]],), op.params)], cfg.qubits)[0]
            )
            continue
        logical_a, logical_b = op.targets
        a, b = layout[logical_a], layout[logical_b]
        if _edge_for(a, b, op.name, edges) is None:
            if "SWAP" not in cfg.gate_set.two_qubit:
                raise ValueError("Routing requires SWAP in processor.gate_set.two_qubit")
            path = _shortest_path(a, b, edges)
            for left, right in zip(path[:-2], path[1:-1]):
                if _edge_for(left, right, "SWAP", edges) is None:
                    raise ValueError(f"Routing path edge {(left, right)} does not support SWAP")
                physical.append(build_circuit([("SWAP", (left, right), ())], cfg.qubits)[0])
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
    schedule: List[ScheduledOperation] = []
    for op in physical:
        if len(op.targets) == 1:
            props = next(
                (p for p in cfg.processor.qubit_properties if p.qubit == op.targets[0]), None
            )
            duration = props.single_qubit_duration_s if props else None
        else:
            edge = _edge_for(op.targets[0], op.targets[1], op.name, edges)
            duration = edge.properties.duration_s if edge and edge.properties else None
        if duration is None:
            raise ValueError(f"Missing declared duration for {op.name} on {op.targets}")
        start = max(qubit_ready[q] for q in op.targets)
        end = start + duration
        for q in op.targets:
            qubit_ready[q] = end
        schedule.append(ScheduledOperation(op, start, end))
    return CompilationResult(
        tuple(physical),
        tuple(layout),
        tuple(initial_layout or range(n_qubits)),
        swap_count,
        tuple(schedule),
        max(qubit_ready, default=0.0),
    )


__all__ = ["CompilationResult", "ScheduledOperation", "compile_and_schedule"]
