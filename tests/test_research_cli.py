import json
from pathlib import Path

from typer.testing import CliRunner

from qplastic.cli.app import app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_processor_inspect_and_circuit_compile_export(tmp_path) -> None:
    processor = ROOT / "configs/processors/research-line-3q.yaml"
    circuit = ROOT / "examples/circuits/remote-cnot.json"
    inspected = runner.invoke(app, ["processor", "inspect", str(processor)])
    assert inspected.exit_code == 0, inspected.output
    inspection = json.loads(inspected.stdout)
    assert inspection["processor"] == "research-line-3q"
    assert inspection["unknown_parameters"]

    output = tmp_path / "compiled.json"
    result = runner.invoke(
        app,
        [
            "circuit",
            "compile",
            str(circuit),
            "--processor",
            str(processor),
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["equivalence_verified"] is True
    assert artifact["swap_count"] == 1
    assert artifact["makespan_s"] == 210e-9
