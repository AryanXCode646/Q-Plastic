import pytest
import yaml

from qplastic.processor import characterize_processor, load_calibration


def _document(provenance: dict[str, str]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "dataset_id": "lab-export-2026-04",
        "processor": {
            "name": "calibrated-line",
            "model_type": "noisy_logical",
            "qubits": 2,
            "qubit_properties": [
                {"qubit": 0, "t1_s": 30e-6, "t2_s": 20e-6, "provenance": provenance}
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
    imported_at = config.processor.qubit_properties[0].provenance.imported_at
    assert imported_at is not None
    assert config.processor.qubit_properties[0].provenance.source == "lab-export-2026-04:device-api"
    report = characterize_processor(config)
    assert report["known_qubit_parameters"] == 2
    assert report["calibrated_edges"] == 1
    assert "qubit[1].t1_s" in report["unknown_parameters"]
    assert report["provenance_counts"]["IMPORTED_CALIBRATION"] == 2


def test_calibration_import_rejects_assumed_measurements(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(_document({"kind": "ASSUMED"})), encoding="utf-8")
    with pytest.raises(ValueError, match="must declare IMPORTED_CALIBRATION or MEASURED"):
        load_calibration(path)
