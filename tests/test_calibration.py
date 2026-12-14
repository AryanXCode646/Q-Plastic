import json
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from qplastic.processor import (
    ProcessorConfig,
    characterize_processor,
    compare_calibration_snapshots,
    load_calibration,
)


def _document(provenance: dict[str, str]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "dataset_id": "lab-export-2026-04",
        "processor": {
            "name": "calibrated-line",
            "model_type": "noisy_logical",
            "qubits": 2,
            "qubit_properties": [
                {
                    "qubit": 0,
                    "t1_s": 30e-6,
                    "t2_s": 20e-6,
                    "provenance": provenance,
                    "gate_calibrations": [
                        {
                            "gate": "h",
                            "error_probability": 0.001,
                            "duration_s": 20e-9,
                            "provenance": provenance,
                        }
                    ],
                }
            ],
            "topology": {
                "type": "custom",
                "couplings": [
                    {
                        "qubits": [0, 1],
                        "directed": False,
                        "gates": ["cx"],
                        "properties": {
                            "gate_error": 0.02,
                            "duration_s": 200e-9,
                            "provenance": provenance,
                            "gate_calibrations": [
                                {
                                    "gate": "cx",
                                    "error_probability": 0.03,
                                    "duration_s": 250e-9,
                                    "provenance": provenance,
                                }
                            ],
                        },
                    }
                ],
            },
            "gate_set": {"single_qubit": ["h"], "two_qubit": ["cx"]},
            "simulation": {"default_backend": "reference"},
        },
    }


def _snapshot(*, acquired_at: str, t1_s: float, gate_error: float, duration_s: float | None):
    properties: dict[str, Any] = {
        "gate_error": gate_error,
        "provenance_by_parameter": {
            "gate_error": {
                "kind": "MEASURED",
                "source": "lab-device-1",
                "acquired_at": acquired_at,
            }
        },
    }
    if duration_s is not None:
        properties["duration_s"] = duration_s
        properties["provenance_by_parameter"]["duration_s"] = {
            "kind": "MEASURED",
            "source": "lab-device-1",
            "acquired_at": acquired_at,
        }
    return ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "lab-device-1",
                "model_type": "noisy_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": 0,
                        "t1_s": t1_s,
                        "provenance_by_parameter": {
                            "t1_s": {
                                "kind": "MEASURED",
                                "source": "lab-device-1",
                                "acquired_at": acquired_at,
                            }
                        },
                    }
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "gates": ["cx"],
                            "properties": properties,
                        }
                    ],
                },
                "gate_set": {"single_qubit": ["x"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "reference"},
            },
        }
    )


def test_calibration_import_tracks_provenance_and_reports_unknowns(tmp_path) -> None:
    path = tmp_path / "calibration.yaml"
    path.write_text(
        yaml.safe_dump(_document({"kind": "IMPORTED_CALIBRATION", "source": "device-api"})),
        encoding="utf-8",
    )
    config = load_calibration(path)
    provenance = config.processor.qubit_properties[0].provenance
    assert provenance is not None
    imported_at = provenance.imported_at
    assert imported_at is not None
    assert provenance.source == "lab-export-2026-04:device-api"
    gate_provenance = config.processor.qubit_properties[0].gate_calibrations[0].provenance
    assert gate_provenance is not None
    assert gate_provenance.imported_at is not None
    assert gate_provenance.source == "lab-export-2026-04:device-api"
    report = cast(Any, characterize_processor(config))
    assert report["known_qubit_parameters"] == 2
    assert report["calibrated_edges"] == 1
    assert "qubit[1].t1_s" in report["unknown_parameters"]
    assert report["provenance_counts"]["IMPORTED_CALIBRATION"] == 8
    assert report["gate_characteristics"]["explicit_gate_calibration_records"] == 2
    assert report["gate_characteristics"]["completeness"] == pytest.approx(2 / 3)
    assert report["t1_s"]["mean"] == pytest.approx(30e-6)
    assert report["coupler_gate_error_probability"]["max"] == pytest.approx(0.03)


def test_calibration_import_rejects_assumed_measurements(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(_document({"kind": "ASSUMED"})), encoding="utf-8")
    with pytest.raises(ValueError, match="must declare IMPORTED_CALIBRATION or MEASURED"):
        load_calibration(path)


def test_calibration_json_is_supported(tmp_path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            _document({"kind": "MEASURED", "source": "lab", "acquired_at": "2026-04-03T12:00:00Z"})
        ),
        encoding="utf-8",
    )
    config = load_calibration(path)
    assert config.name == "calibrated-line"


def test_control_group_calibration_import_does_not_require_measurement_provenance(tmp_path) -> None:
    document = {
        "schema_version": 1,
        "dataset_id": "resource-metadata",
        "processor": {
            "name": "resource-only",
            "model_type": "constrained_logical",
            "qubits": 1,
            "qubit_properties": [
                {
                    "qubit": 0,
                    "gate_calibrations": [
                        {
                            "gate": "h",
                            "control_group": "drive-a",
                            "provenance": {"kind": "ASSUMED", "notes": "control metadata"},
                        }
                    ],
                }
            ],
            "topology": {"type": "line"},
            "gate_set": {"single_qubit": ["h"], "two_qubit": []},
            "simulation": {"default_backend": "reference"},
        },
    }
    path = tmp_path / "resource.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    config = load_calibration(path)
    calibration = config.processor.qubit_properties[0].gate_calibrations[0]
    assert calibration.control_group == "drive-a"
    assert calibration.provenance is not None
    assert calibration.provenance.kind == "ASSUMED"


def test_calibration_snapshot_comparison_reports_deltas_missingness_and_chronology(
    tmp_path,
) -> None:
    older = _snapshot(
        acquired_at="2026-01-01T12:00:00Z", t1_s=10e-6, gate_error=0.02, duration_s=200e-9
    )
    newer = _snapshot(
        acquired_at="2026-01-02T12:00:00Z", t1_s=20e-6, gate_error=0.01, duration_s=None
    )
    output = tmp_path / "snapshot-comparison.json"
    report = compare_calibration_snapshots(older, newer, output_path=output)
    changes = {item["parameter"]: item for item in report["parameter_changes"]}
    assert report["comparability"] == "comparable"
    assert report["chronology"] == "newer_snapshot_acquired_after_older"
    assert changes["qubit[0].t1_s"]["quality_change"] == "improvement"
    assert changes["qubit[0].t1_s"]["absolute_difference"] == pytest.approx(10e-6)
    assert changes["coupler[0,1].gate_error"]["relative_difference"] == pytest.approx(-0.5)
    assert changes["coupler[0,1].duration_s"]["status"] == "missing_in_newer"
    assert report["quality_improvements"] == [
        "coupler[0,1].gate_error",
        "qubit[0].t1_s",
    ]
    assert report["changed_qubits"] == [0]
    assert report["changed_couplers"] == ["0,1"]
    assert json.loads(output.read_text(encoding="utf-8"))["report_type"] == (
        "calibration_snapshot_comparison"
    )


def test_calibration_snapshot_comparison_marks_processor_mismatch_incomparable() -> None:
    older = _snapshot(
        acquired_at="2026-01-01T12:00:00Z", t1_s=10e-6, gate_error=0.02, duration_s=200e-9
    )
    different_processor_data = older.model_dump(mode="python")
    different_processor_data["processor"]["name"] = "other-device"
    newer = ProcessorConfig.model_validate(different_processor_data)
    report = compare_calibration_snapshots(older, newer)
    assert report["comparability"] == "incomparable"
    assert "processor names differ" in report["structural_differences"]


def test_calibration_snapshot_comparison_flags_reversed_timestamps_and_topology_changes() -> None:
    older = _snapshot(
        acquired_at="2026-01-02T12:00:00Z", t1_s=10e-6, gate_error=0.02, duration_s=200e-9
    )
    predating = _snapshot(
        acquired_at="2026-01-01T12:00:00Z", t1_s=9e-6, gate_error=0.03, duration_s=200e-9
    )
    reversed_report = compare_calibration_snapshots(older, predating)
    assert reversed_report["comparability"] == "chronology_conflict"
    assert reversed_report["chronology"] == "newer_snapshot_predates_older"
    changed = next(
        item
        for item in reversed_report["parameter_changes"]
        if item["parameter"] == "qubit[0].t1_s"
    )
    assert changed["quality_change"] == "chronology_conflict"

    topology_data = older.model_dump(mode="python")
    topology_data["processor"]["topology"]["couplings"][0]["directed"] = True
    topology_change = ProcessorConfig.model_validate(topology_data)
    topology_report = compare_calibration_snapshots(older, topology_change)
    assert topology_report["comparability"] == "partially_comparable_topology_changed"
    assert topology_report["topology_changes"]["modified_couplers"][0]["qubits"] == [0, 1]


def test_csv_calibration_uses_explicit_column_mapping_and_converts_units(tmp_path) -> None:
    base = ProcessorConfig.model_validate(
        {
            "schema_version": 1,
            "processor": {
                "name": "csv-device",
                "model_type": "noisy_logical",
                "qubits": 2,
                "qubit_properties": [
                    {
                        "qubit": 0,
                        "t1_s": 40e-6,
                        "frequency_hz": 5.0e9,
                        "provenance": {"kind": "SYNTHETIC", "source": "base-config"},
                        "provenance_by_parameter": {
                            "frequency_hz": {
                                "kind": "SYNTHETIC",
                                "source": "base-frequency-source",
                            }
                        },
                    }
                ],
                "topology": {
                    "type": "custom",
                    "couplings": [
                        {
                            "qubits": [0, 1],
                            "gates": ["cx"],
                            "properties": {
                                "gate_error": 0.05,
                                "duration_s": 300e-9,
                                "provenance": {"kind": "SYNTHETIC", "source": "base-config"},
                            },
                        }
                    ],
                },
                "gate_set": {"single_qubit": ["x"], "two_qubit": ["cx"]},
                "simulation": {"default_backend": "aer"},
            },
        }
    )
    csv_path = tmp_path / "calibration.csv"
    mapping = {
        "entity": "kind",
        "identifier": "key",
        "parameter": "metric",
        "value": "amount",
        "unit": "units",
        "source": "origin",
        "acquired_at": "collected",
        "provenance": "trust",
    }
    # CSV uses a comma-delimited pair encoded as `0,1`; quote the identifier cell.
    csv_path.write_text(
        "kind,key,metric,amount,units,origin,collected,trust\n"
        "qubit,q0,t1_s,30,us,station-A,2026-04-03T12:00:00Z,MEASURED\n"
        "qubit,q0,t2_s,20000,ns,station-B,2026-04-04T12:00:00Z,MEASURED\n"
        'coupler,"0,1",gate_error,2,%,station-A,2026-04-03T12:00:00Z,MEASURED\n'
        'coupler,"0,1",duration_s,220,ns,station-A,2026-04-03T12:00:00Z,MEASURED\n'
        "qubit,q0,gate_error_probability:x,0.4,%,station-C,2026-04-05T12:00:00Z,MEASURED\n"
        "qubit,q0,gate_duration_s:x,30,ns,station-C,2026-04-05T12:00:00Z,MEASURED\n"
        'coupler,"0,1",gate_error_probability:cx,3,%,station-D,2026-04-06T12:00:00Z,MEASURED\n'
        'coupler,"0,1",gate_duration_s:cx,250,ns,station-D,2026-04-06T12:00:00Z,MEASURED\n',
        encoding="utf-8",
    )
    config = load_calibration(
        csv_path, processor_base=base, dataset_id="csv-2026-04", field_map=mapping
    )
    qubit = config.processor.qubit_properties[0]
    assert qubit.t1_s == pytest.approx(30e-6)
    assert qubit.t2_s == pytest.approx(20e-6)
    assert qubit.provenance is not None
    assert qubit.provenance.source == "base-config"
    assert qubit.provenance_by_parameter["t1_s"].source == "csv-2026-04:station-A"
    assert qubit.provenance_by_parameter["t1_s"].original_unit == "us"
    assert qubit.provenance_by_parameter["t1_s"].imported_at is not None
    assert qubit.provenance_by_parameter["t2_s"].source == "csv-2026-04:station-B"
    assert qubit.provenance_by_parameter["t2_s"].original_unit == "ns"
    assert qubit.provenance_by_parameter["frequency_hz"].source == "base-frequency-source"
    assert qubit.error_for("x") == pytest.approx(0.004)
    assert qubit.duration_for("x") == pytest.approx(30e-9)
    assert qubit.gate_calibrations[0].provenance_by_parameter["duration_s"].imported_at is not None
    assert config.processor.topology.couplings is not None
    edge = config.processor.topology.couplings[0]
    assert edge.properties is not None
    assert edge.properties.gate_error == pytest.approx(0.02)
    assert edge.properties.duration_s == pytest.approx(220e-9)
    assert edge.properties.error_for("cx") == pytest.approx(0.03)
    assert edge.properties.duration_for("cx") == pytest.approx(250e-9)
    assert edge.properties.provenance is not None
    assert edge.properties.provenance.source == "base-config"
    assert edge.properties.provenance_by_parameter["gate_error"].original_unit == "%"
    characterization = characterize_processor(config)
    assert characterization["provenance_completeness"] == 1.0
    provenance_counts = characterization["provenance_counts"]
    assert isinstance(provenance_counts, dict)
    assert provenance_counts["MEASURED"] == 8
    assert provenance_counts["SYNTHETIC"] == 1


@pytest.mark.parametrize(
    ("entity", "identifier", "parameter", "value", "unit", "timestamp", "uncertainty"),
    [
        ("qubit", "q0", "t1_s", "30", "fortnight", "2026-04-03T12:00:00Z", ""),
        ("qubit", "q0", "t1_s", "nan", "us", "2026-04-03T12:00:00Z", ""),
        ("qubit", "q0", "t1_s", "30", "us", "2026-04-03T12:00:00Z", "-1"),
        ("qubit", "q0", "t1_s", "30", "us", "not-a-time", ""),
        ("qubit", "missing", "t1_s", "30", "us", "2026-04-03T12:00:00Z", ""),
        ("coupler", "0,2", "gate_error", "2", "%", "2026-04-03T12:00:00Z", ""),
    ],
)
def test_csv_calibration_rejects_malformed_measurements(
    tmp_path,
    entity: str,
    identifier: str,
    parameter: str,
    value: str,
    unit: str,
    timestamp: str,
    uncertainty: str,
) -> None:
    mapping = {
        "entity": "kind",
        "identifier": "key",
        "parameter": "metric",
        "value": "amount",
        "unit": "units",
        "source": "origin",
        "acquired_at": "collected",
        "provenance": "trust",
        "uncertainty": "bound",
    }
    header = "kind,key,metric,amount,units,origin,collected,trust,bound\n"
    row = (
        f"{entity},{identifier},{parameter},{value},{unit},lab,{timestamp},MEASURED,{uncertainty}\n"
    )
    csv_path = tmp_path / "invalid-calibration.csv"
    csv_path.write_text(header + row, encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration(
            csv_path,
            processor_base=Path(__file__).resolve().parents[1]
            / "configs/processors/research-line-3q.yaml",
            dataset_id="invalid-fixture",
            field_map=mapping,
        )


def test_csv_calibration_rejects_duplicate_measurement_rows(tmp_path) -> None:
    csv_path = tmp_path / "duplicate-calibration.csv"
    row = "qubit,q0,t1_s,30,us,lab,2026-04-03T12:00:00Z,MEASURED\n"
    csv_path.write_text(
        "kind,key,metric,amount,units,origin,collected,trust\n" + row + row,
        encoding="utf-8",
    )
    mapping = {
        "entity": "kind",
        "identifier": "key",
        "parameter": "metric",
        "value": "amount",
        "unit": "units",
        "source": "origin",
        "acquired_at": "collected",
        "provenance": "trust",
    }
    with pytest.raises(ValueError, match="conflicting duplicate"):
        load_calibration(
            csv_path,
            processor_base=Path(__file__).resolve().parents[1]
            / "configs/processors/research-line-3q.yaml",
            dataset_id="duplicate-fixture",
            field_map=mapping,
        )
