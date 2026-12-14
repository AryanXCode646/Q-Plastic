"""Calibration-file validation and device characterization summaries."""

from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
import statistics
from typing import Any, Dict, List, Mapping, Tuple

import yaml

from .config import VALID_SINGLE_QUBIT_GATES, VALID_TWO_QUBIT_GATES, ProcessorConfig
from .topology import resolve_topology


def load_calibration(
    path: str | pathlib.Path,
    *,
    processor_base: ProcessorConfig | str | pathlib.Path | None = None,
    dataset_id: str | None = None,
    field_map: Mapping[str, str] | None = None,
) -> ProcessorConfig:
    """Load version-1 JSON/YAML calibration or explicitly mapped CSV data.

    Numeric characteristics must carry explicit `IMPORTED_CALIBRATION` or
    traceable `MEASURED` provenance. The imported timestamp is recorded in the
    returned configuration, which therefore receives a distinct config hash.
    """
    source = pathlib.Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Calibration file not found: {source}")
    if source.suffix.lower() == ".csv":
        if processor_base is None or not dataset_id:
            raise ValueError("CSV import requires processor_base and a non-empty dataset_id")
        base = (
            processor_base
            if isinstance(processor_base, ProcessorConfig)
            else ProcessorConfig.load(processor_base)
        )
        return _load_csv_calibration(source, base, dataset_id, field_map)
    if source.suffix.lower() not in {".yaml", ".yml", ".json"}:
        raise ValueError("Calibration file must use .yaml, .yml, .json, or .csv")
    with source.open("r", encoding="utf-8") as handle:
        raw = json.load(handle) if source.suffix.lower() == ".json" else yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Calibration document must be a JSON/YAML mapping")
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
    return _stamp_import(config, dataset_id)


def check_provenance(provenance: Any, label: str) -> None:
    allowed = {"IMPORTED_CALIBRATION", "MEASURED"}
    if provenance is None or provenance["kind"] not in allowed:
        raise ValueError(f"{label} must declare IMPORTED_CALIBRATION or MEASURED provenance")
    if provenance["kind"] == "IMPORTED_CALIBRATION" and not provenance["source"]:
        raise ValueError(f"{label} imported-calibration provenance requires source")


def _stamp_import(
    config: ProcessorConfig,
    dataset_id: str,
    *,
    stamp_global: bool = True,
    stamp_parameters: bool = True,
) -> ProcessorConfig:
    imported_at = dt.datetime.now(dt.timezone.utc).isoformat()
    body = config.processor.model_dump(mode="python")
    stamped_ids: set[int] = set()

    def stamp(provenance: Any, label: str) -> None:
        if id(provenance) in stamped_ids:
            return
        check_provenance(provenance, label)
        provenance["imported_at"] = imported_at
        provenance["source"] = f"{dataset_id}:{provenance['source']}"
        stamped_ids.add(id(provenance))

    qubits = []
    for item in body["qubit_properties"]:
        has_generic_quantitative = any(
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
        )
        has_gate_quantitative = any(
            calibration["error_probability"] is not None or calibration["duration_s"] is not None
            for calibration in item["gate_calibrations"]
        )
        if has_generic_quantitative or item["gate_calibrations"]:
            if (
                stamp_global
                and item["provenance"] is not None
                and (has_generic_quantitative or has_gate_quantitative)
            ):
                stamp(item["provenance"], f"qubit {item['qubit']}")
            if stamp_parameters:
                for parameter, provenance in item["provenance_by_parameter"].items():
                    stamp(provenance, f"qubit {item['qubit']} {parameter}")
                for calibration in item["gate_calibrations"]:
                    if calibration["provenance"] is not None and (
                        calibration["error_probability"] is not None
                        or calibration["duration_s"] is not None
                    ):
                        stamp(
                            calibration["provenance"],
                            f"qubit {item['qubit']} {calibration['gate']}",
                        )
                    for parameter, provenance in calibration["provenance_by_parameter"].items():
                        stamp(
                            provenance, f"qubit {item['qubit']} {calibration['gate']} {parameter}"
                        )
        qubits.append(item)
    body["qubit_properties"] = qubits
    couplings = body["topology"].get("couplings")
    if couplings:
        for edge in couplings:
            properties = edge["properties"]
            has_gate_quantitative = bool(
                properties
                and any(
                    item["error_probability"] is not None or item["duration_s"] is not None
                    for item in properties["gate_calibrations"]
                )
            )
            if properties and (
                properties["gate_error"] is not None
                or properties["duration_s"] is not None
                or properties["gate_calibrations"]
            ):
                if (
                    stamp_global
                    and properties["provenance"] is not None
                    and (
                        properties["gate_error"] is not None
                        or properties["duration_s"] is not None
                        or has_gate_quantitative
                    )
                ):
                    stamp(properties["provenance"], f"coupler {edge['qubits']}")
                if stamp_parameters:
                    for parameter, provenance in properties["provenance_by_parameter"].items():
                        stamp(provenance, f"coupler {edge['qubits']} {parameter}")
                    for calibration in properties["gate_calibrations"]:
                        if calibration["provenance"] is not None and (
                            calibration["error_probability"] is not None
                            or calibration["duration_s"] is not None
                        ):
                            stamp(
                                calibration["provenance"],
                                f"coupler {edge['qubits']} {calibration['gate']}",
                            )
                        for parameter, provenance in calibration["provenance_by_parameter"].items():
                            stamp(
                                provenance,
                                f"coupler {edge['qubits']} {calibration['gate']} {parameter}",
                            )
    return ProcessorConfig.model_validate({"schema_version": 1, "processor": body})


_CSV_REQUIRED_FIELDS = {
    "entity",
    "identifier",
    "parameter",
    "value",
    "unit",
    "source",
    "acquired_at",
}
_CSV_UNIT_SCALES = {
    "t1_s": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9},
    "t2_s": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9},
    "single_qubit_duration_s": {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "µs": 1e-6,
        "ns": 1e-9,
    },
    "duration_s": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9},
    "frequency_hz": {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9},
    "readout_p01": {"1": 1.0, "probability": 1.0, "%": 0.01},
    "readout_p10": {"1": 1.0, "probability": 1.0, "%": 0.01},
    "single_qubit_error": {"1": 1.0, "probability": 1.0, "%": 0.01},
    "gate_error": {"1": 1.0, "probability": 1.0, "%": 0.01},
}


def _load_csv_calibration(
    path: pathlib.Path,
    base: ProcessorConfig,
    dataset_id: str,
    field_map: Mapping[str, str] | None,
) -> ProcessorConfig:
    mapping = (
        dict(field_map) if field_map is not None else {key: key for key in _CSV_REQUIRED_FIELDS}
    )
    if any(
        not isinstance(key, str) or not isinstance(column, str) for key, column in mapping.items()
    ):
        raise ValueError("CSV field_map keys and column names must be strings")
    if set(mapping) - (_CSV_REQUIRED_FIELDS | {"provenance", "uncertainty"}):
        raise ValueError("CSV field_map contains unsupported semantic fields")
    missing_mapping = _CSV_REQUIRED_FIELDS - set(mapping)
    if missing_mapping:
        raise ValueError(f"CSV field_map is missing required fields: {sorted(missing_mapping)}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Calibration CSV must have a header row")
        missing_columns = set(mapping.values()) - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(f"CSV is missing mapped columns: {sorted(missing_columns)}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError("Calibration CSV contains rows with more fields than the header")
    if not rows:
        raise ValueError("Calibration CSV must contain at least one data row")

    body = base.processor.model_dump(mode="python")
    edges = resolve_topology(base)
    body["topology"] = {
        "type": "custom",
        "couplings": [edge.model_dump(mode="python") for edge in edges],
    }
    qubit_records = {item["qubit"]: item for item in body["qubit_properties"]}
    edge_records = {tuple(sorted(edge["qubits"])): edge for edge in body["topology"]["couplings"]}
    qubit_ids = {name: index for index, name in enumerate(base.qubit_ids)}
    assigned: set[tuple[str, object, str]] = set()
    imported_at = dt.datetime.now(dt.timezone.utc).isoformat()

    for line_number, row in enumerate(rows, start=2):

        def value(field: str, *, required: bool = True) -> str:
            column = mapping.get(field)
            cell = row.get(column) if column is not None else None
            if cell is None:
                if not required:
                    return ""
                raise ValueError(f"CSV row {line_number}: missing value for {field}")
            if required and not cell.strip():
                raise ValueError(f"CSV row {line_number}: missing value for {field}")
            return cell.strip()

        entity = value("entity").lower()
        parameter = value("parameter")
        gate_parameter = None
        gate_name = None
        scale_parameter = parameter
        if parameter.startswith(("gate_error_probability:", "gate_duration_s:")):
            try:
                prefix, gate_name = parameter.split(":", 1)
            except ValueError as exc:
                raise ValueError(
                    f"CSV row {line_number}: gate parameter must include a gate"
                ) from exc
            aliases = {"ID": "I", "CX": "CNOT"}
            gate_name = aliases.get(gate_name.strip().upper(), gate_name.strip().upper())
            allowed_gates = VALID_SINGLE_QUBIT_GATES if entity == "qubit" else VALID_TWO_QUBIT_GATES
            if entity not in {"qubit", "coupler"} or gate_name not in allowed_gates:
                raise ValueError(
                    f"CSV row {line_number}: unsupported calibrated gate {gate_name!r} "
                    f"for entity {entity!r}"
                )
            gate_parameter = (
                "error_probability" if prefix == "gate_error_probability" else "duration_s"
            )
            scale_parameter = (
                "single_qubit_error"
                if gate_parameter == "error_probability" and entity == "qubit"
                else (
                    "gate_error"
                    if gate_parameter == "error_probability"
                    else ("single_qubit_duration_s" if entity == "qubit" else "duration_s")
                )
            )
        unit = value("unit")
        try:
            numeric_value = float(value("value"))
        except ValueError as exc:
            raise ValueError(f"CSV row {line_number}: value must be numeric") from exc
        scale_map = _CSV_UNIT_SCALES.get(scale_parameter)
        if scale_map is None or unit not in scale_map:
            raise ValueError(
                f"CSV row {line_number}: unsupported unit {unit!r} for parameter {parameter!r}"
            )
        converted = numeric_value * scale_map[unit]
        source = value("source")
        acquired_at = value("acquired_at")
        kind = value("provenance", required=False).upper() or "IMPORTED_CALIBRATION"
        try:
            uncertainty_text = value("uncertainty", required=False)
            uncertainty = float(uncertainty_text) * scale_map[unit] if uncertainty_text else None
        except ValueError as exc:
            raise ValueError(f"CSV row {line_number}: uncertainty must be numeric") from exc
        provenance = {
            "kind": kind,
            "source": f"{dataset_id}:{source}",
            "acquired_at": acquired_at,
            "imported_at": imported_at,
            "original_unit": unit,
            "converted_unit": "Hz"
            if scale_parameter == "frequency_hz"
            else ("s" if scale_parameter.endswith("_s") else "1"),
            "uncertainty": uncertainty,
            "validation_status": "validated_by_qplastic_schema",
            "original_units": {parameter: unit},
            "converted_units": {
                parameter: "Hz"
                if scale_parameter == "frequency_hz"
                else ("s" if scale_parameter.endswith("_s") else "1")
            },
            "uncertainty_by_parameter": {parameter: uncertainty} if uncertainty is not None else {},
        }
        check_provenance(provenance, f"CSV row {line_number}")

        if entity == "qubit":
            identifier = value("identifier")
            try:
                qubit = qubit_ids[identifier] if identifier in qubit_ids else int(identifier)
            except ValueError as exc:
                raise ValueError(f"CSV row {line_number}: unknown qubit {identifier!r}") from exc
            if not 0 <= qubit < base.qubits:
                raise ValueError(
                    f"CSV row {line_number}: qubit {qubit} is outside the base processor"
                )
            if gate_parameter is None and parameter not in {
                "t1_s",
                "t2_s",
                "readout_p01",
                "readout_p10",
                "single_qubit_error",
                "single_qubit_duration_s",
                "frequency_hz",
            }:
                raise ValueError(
                    f"CSV row {line_number}: unsupported qubit parameter {parameter!r}"
                )
            record = qubit_records.setdefault(qubit, {"qubit": qubit})
            key: tuple[str, object, str] = (
                entity,
                qubit,
                f"{gate_parameter}:{gate_name}" if gate_parameter else parameter,
            )
        elif entity == "coupler":
            pair_text = value("identifier")
            parts = pair_text.split(",")
            if len(parts) != 2:
                raise ValueError(f"CSV row {line_number}: coupler identifier must be 'q0,q1'")
            try:
                pair = tuple(sorted(int(part.strip()) for part in parts))
            except ValueError as exc:
                raise ValueError(
                    f"CSV row {line_number}: coupler identifiers must be integer indices"
                ) from exc
            if pair not in edge_records:
                raise ValueError(f"CSV row {line_number}: unknown coupler {pair}")
            if gate_parameter is None and parameter not in {"gate_error", "duration_s"}:
                raise ValueError(
                    f"CSV row {line_number}: unsupported coupler parameter {parameter!r}"
                )
            edge_record = edge_records[pair]
            edge_record["properties"] = edge_record["properties"] or {}
            record = edge_record["properties"]
            key = (
                entity,
                pair,
                f"{gate_parameter}:{gate_name}" if gate_parameter else parameter,
            )
        else:
            raise ValueError(f"CSV row {line_number}: entity must be 'qubit' or 'coupler'")

        if key in assigned:
            raise ValueError(f"CSV row {line_number}: conflicting duplicate value for {key}")
        if gate_parameter is not None and gate_name is not None:
            calibrations = list(record.get("gate_calibrations", ()))
            record["gate_calibrations"] = calibrations
            calibration = next((item for item in calibrations if item["gate"] == gate_name), None)
            if calibration is None:
                calibration = {"gate": gate_name, "provenance_by_parameter": {}}
                calibrations.append(calibration)
            calibration.setdefault("provenance_by_parameter", {})[gate_parameter] = provenance
            calibration[gate_parameter] = converted
        else:
            record.setdefault("provenance_by_parameter", {})[parameter] = provenance
            record[parameter] = converted
        assigned.add(key)

    body["qubit_properties"] = list(qubit_records.values())
    config = ProcessorConfig.model_validate({"schema_version": 1, "processor": body})
    return _stamp_import(config, dataset_id, stamp_global=False, stamp_parameters=False)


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
        if edge.properties is not None and any(
            edge.properties.error_for(gate) is not None for gate in edge.gates
        ):
            calibrated_edges += 1
        else:
            missing.append(f"coupler[{index}].gate_error")
    total = config.qubits * len(qubit_fields) + len(edges)
    t1_values = [item.t1_s for item in qubit_map.values() if item.t1_s is not None]
    t2_values = [item.t2_s for item in qubit_map.values() if item.t2_s is not None]
    readout_values = [
        (item.readout_p01 + item.readout_p10) / 2
        for item in qubit_map.values()
        if item.readout_p01 is not None and item.readout_p10 is not None
    ]
    single_durations = [
        item.single_qubit_duration_s
        for item in qubit_map.values()
        if item.single_qubit_duration_s is not None
    ]
    edge_errors = [
        value
        for edge in edges
        if edge.properties
        for gate in edge.gates
        if (value := edge.properties.error_for(gate)) is not None
    ]
    edge_durations = [
        value
        for edge in edges
        if edge.properties
        for gate in edge.gates
        if (value := edge.properties.duration_for(gate)) is not None
    ]
    degree = [0] * config.qubits
    for edge in edges:
        degree[edge.qubits[0]] += 1
        degree[edge.qubits[1]] += 1
    weak_qubits: List[Dict[str, int | float]] = []
    for q, item in qubit_map.items():
        if item.t1_s is not None:
            weak_qubits.append({"qubit": q, "t1_s": item.t1_s})
    weak_qubits.sort(key=lambda row: float(row["t1_s"]))
    weak_couplers: List[Tuple[Tuple[int, int], float]] = []
    for edge in edges:
        errors = (
            [edge.properties.error_for(gate) for gate in edge.gates]
            if edge.properties is not None
            else []
        )
        known_errors = [value for value in errors if value is not None]
        if known_errors:
            weak_couplers.append((edge.qubits, max(known_errors)))
    weak_couplers.sort(key=lambda row: row[1], reverse=True)
    provenance_covered = 0
    quantitative_records = 0
    for item in config.processor.qubit_properties:
        for field in qubit_fields:
            if getattr(item, field) is not None:
                quantitative_records += 1
                if item.provenance is not None or field in item.provenance_by_parameter:
                    provenance_covered += 1
        for calibration in item.gate_calibrations:
            for field in ("error_probability", "duration_s"):
                if getattr(calibration, field) is not None:
                    quantitative_records += 1
                    if (
                        calibration.provenance is not None
                        or field in calibration.provenance_by_parameter
                    ):
                        provenance_covered += 1
    for edge in edges:
        if edge.properties is not None:
            for field in ("gate_error", "duration_s"):
                if getattr(edge.properties, field) is not None:
                    quantitative_records += 1
                    if (
                        edge.properties.provenance is not None
                        or field in edge.properties.provenance_by_parameter
                    ):
                        provenance_covered += 1
            for calibration in edge.properties.gate_calibrations:
                for field in ("error_probability", "duration_s"):
                    if getattr(calibration, field) is not None:
                        quantitative_records += 1
                        if (
                            calibration.provenance is not None
                            or field in calibration.provenance_by_parameter
                        ):
                            provenance_covered += 1
    known_gate_parameters = 0
    total_gate_parameters = 0
    explicit_gate_records = 0
    unknown_gate_parameters: List[str] = []
    for qubit in range(config.qubits):
        props = qubit_map.get(qubit)
        gates = (
            props.available_gates
            if props is not None and props.available_gates
            else config.gate_set.single_qubit
        )
        for gate in gates:
            explicit_gate_records += int(bool(props and props.calibration_for(gate)))
            values = (
                ("error_probability", props.error_for(gate) if props else None),
                ("duration_s", props.duration_for(gate) if props else None),
            )
            for parameter, value in values:
                total_gate_parameters += 1
                if value is None:
                    unknown_gate_parameters.append(f"qubit[{qubit}].{gate}.{parameter}")
                else:
                    known_gate_parameters += 1
    for edge in edges:
        edge_props = edge.properties
        for gate in edge.gates:
            explicit_gate_records += int(bool(edge_props and edge_props.calibration_for(gate)))
            values = (
                ("error_probability", edge_props.error_for(gate) if edge_props else None),
                ("duration_s", edge_props.duration_for(gate) if edge_props else None),
            )
            for parameter, value in values:
                total_gate_parameters += 1
                if value is None:
                    unknown_gate_parameters.append(f"coupler{edge.qubits}.{gate}.{parameter}")
                else:
                    known_gate_parameters += 1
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
        "provenance_completeness": (
            provenance_covered / quantitative_records if quantitative_records else 1.0
        ),
        "gate_characteristics": {
            "known_operation_parameters": known_gate_parameters,
            "total_operation_parameters": total_gate_parameters,
            "completeness": (
                known_gate_parameters / total_gate_parameters if total_gate_parameters else 1.0
            ),
            "explicit_gate_calibration_records": explicit_gate_records,
            "unknown_operation_parameters": unknown_gate_parameters,
        },
        "t1_s": _distribution(t1_values),
        "t2_s": _distribution(t2_values),
        "readout_error_probability": _distribution(readout_values),
        "single_qubit_duration_s": _distribution(single_durations),
        "coupler_gate_error_probability": _distribution(edge_errors),
        "coupler_duration_s": _distribution(edge_durations),
        "weakest_qubits_by_t1": weak_qubits[:3],
        "weakest_couplers_by_gate_error": [
            {"qubits": list(pair), "gate_error": error} for pair, error in weak_couplers[:3]
        ],
        "connectivity": {
            "degree_by_qubit": degree,
            "minimum_degree": min(degree, default=0),
            "maximum_degree": max(degree, default=0),
        },
    }


def _distribution(values: List[float]) -> Dict[str, float | int] | None:
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std_population": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _provenance_counts(config: ProcessorConfig) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    entries = []
    for item in config.processor.qubit_properties:
        for parameter in (
            "t1_s",
            "t2_s",
            "readout_p01",
            "readout_p10",
            "single_qubit_error",
            "single_qubit_duration_s",
            "frequency_hz",
        ):
            if getattr(item, parameter) is not None:
                entries.append(item.provenance_by_parameter.get(parameter, item.provenance))
        for calibration in item.gate_calibrations:
            for parameter in ("error_probability", "duration_s"):
                if getattr(calibration, parameter) is not None:
                    entries.append(
                        calibration.provenance_by_parameter.get(parameter, calibration.provenance)
                    )
    for edge in resolve_topology(config):
        if edge.properties is not None:
            for parameter in ("gate_error", "duration_s"):
                if getattr(edge.properties, parameter) is not None:
                    entries.append(
                        edge.properties.provenance_by_parameter.get(
                            parameter, edge.properties.provenance
                        )
                    )
            for calibration in edge.properties.gate_calibrations:
                for parameter in ("error_probability", "duration_s"):
                    if getattr(calibration, parameter) is not None:
                        entries.append(
                            calibration.provenance_by_parameter.get(
                                parameter, calibration.provenance
                            )
                        )
    for provenance in entries:
        if provenance is not None:
            counts[provenance.kind] = counts.get(provenance.kind, 0) + 1
    return counts


__all__ = ["load_calibration", "characterize_processor"]
