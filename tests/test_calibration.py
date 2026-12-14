import json
from typing import Any, cast

import pytest
import yaml

from qplastic.processor import ProcessorConfig, characterize_processor, load_calibration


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
