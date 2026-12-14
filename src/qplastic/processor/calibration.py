"""Calibration-file validation and device characterization summaries."""

from __future__ import annotations

import datetime as dt
import pathlib
from typing import Any, Dict, List

import yaml

from .config import ProcessorConfig
from .topology import resolve_topology


def load_calibration(path: str | pathlib.Path) -> ProcessorConfig:
    """Load a version-1 calibration YAML document into the processor model.

    Numeric characteristics must carry explicit `IMPORTED_CALIBRATION` or
    traceable `MEASURED` provenance. The imported timestamp is recorded in the
    returned configuration, which therefore receives a distinct config hash.
    """
    source = pathlib.Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Calibration file not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Calibration document must be a YAML mapping")
    if set(raw) - {"schema_version", "dataset_id", "processor"}:
        raise ValueError("Calibration document contains unsupported top-level fields")
    if raw.get("schema_version") != 1:
        raise ValueError("Calibration schema_version must be 1")
    dataset_id = raw.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Calibration dataset_id must be a non-empty string")
    processor = raw.get("processor")
    if not isinstance(processor, dict):
        raise ValueError("Calibration document requires a processor mapping")
    config = ProcessorConfig.model_validate({"schema_version": 1, "processor": processor})
    allowed = {"IMPORTED_CALIBRATION", "MEASURED"}

    def check_provenance(provenance: Any, label: str) -> None:
        if provenance is None or provenance["kind"] not in allowed:
            raise ValueError(f"{label} must declare IMPORTED_CALIBRATION or MEASURED provenance")
        if provenance["kind"] == "IMPORTED_CALIBRATION" and not provenance["source"]:
            raise ValueError(f"{label} imported-calibration provenance requires source")

    imported_at = dt.datetime.now(dt.timezone.utc).isoformat()
    body = config.processor.model_dump(mode="python")
    qubits = []
    for item in body["qubit_properties"]:
        if any(
            item[field] is not None
            for field in (
                "t1_s",
                "t2_s",
                "readout_p01",
                "readout_p10",
                "single_qubit_error",
                "single_qubit_duration_s",
                "frequency_hz",
            )
        ):
            check_provenance(item["provenance"], f"qubit {item['qubit']}")
            item["provenance"]["imported_at"] = imported_at
            if item["provenance"]["kind"] == "IMPORTED_CALIBRATION":
                item["provenance"]["source"] = f"{dataset_id}:{item['provenance']['source']}"
        qubits.append(item)
    body["qubit_properties"] = qubits
    couplings = body["topology"].get("couplings")
    if couplings:
        for edge in couplings:
            properties = edge["properties"]
            if properties and (
                properties["gate_error"] is not None or properties["duration_s"] is not None
            ):
                check_provenance(properties["provenance"], f"coupler {edge['qubits']}")
                properties["provenance"]["imported_at"] = imported_at
                if properties["provenance"]["kind"] == "IMPORTED_CALIBRATION":
                    properties["provenance"]["source"] = (
                        f"{dataset_id}:{properties['provenance']['source']}"
                    )
    return ProcessorConfig.model_validate({"schema_version": 1, "processor": body})


def characterize_processor(config: ProcessorConfig) -> Dict[str, object]:
    """Return completeness and topology metrics without imputing unknown data."""
    qubit_fields = (
        "t1_s",
        "t2_s",
        "readout_p01",
        "readout_p10",
        "single_qubit_error",
        "single_qubit_duration_s",
        "frequency_hz",
    )
    qubit_map = {item.qubit: item for item in config.processor.qubit_properties}
    missing: List[str] = []
    known = 0
    for q in range(config.qubits):
        item = qubit_map.get(q)
        for field in qubit_fields:
            if item is not None and getattr(item, field) is not None:
                known += 1
            else:
                missing.append(f"qubit[{q}].{field}")
    edges = resolve_topology(config)
    calibrated_edges = 0
    for index, edge in enumerate(edges):
        if edge.properties is not None and edge.properties.gate_error is not None:
            calibrated_edges += 1
        else:
            missing.append(f"coupler[{index}].gate_error")
    total = config.qubits * len(qubit_fields) + len(edges)
    return {
        "processor": config.name,
        "config_hash": config.hash(),
        "qubits": config.qubits,
        "couplings": len(edges),
        "known_qubit_parameters": known,
        "total_qubit_parameters": config.qubits * len(qubit_fields),
        "calibrated_edges": calibrated_edges,
        "total_parameters_including_edge_errors": total,
        "completeness": (known + calibrated_edges) / total if total else 1.0,
        "unknown_parameters": missing,
        "provenance_counts": _provenance_counts(config),
    }


def _provenance_counts(config: ProcessorConfig) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    entries = [item.provenance for item in config.processor.qubit_properties]
    entries.extend(
        edge.properties.provenance
        for edge in resolve_topology(config)
        if edge.properties is not None
    )
    for provenance in entries:
        if provenance is not None:
            counts[provenance.kind] = counts.get(provenance.kind, 0) + 1
    return counts


__all__ = ["load_calibration", "characterize_processor"]
