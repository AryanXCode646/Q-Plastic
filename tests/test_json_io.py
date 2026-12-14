import json

import pytest

from qplastic.core import json_io


def test_atomic_json_write_preserves_previous_file_on_serialization_failure(
    tmp_path, monkeypatch
) -> None:
    destination = tmp_path / "artifact.json"
    destination.write_text('{"valid": true}\n', encoding="utf-8")

    def partial_then_fail(payload, stream, **kwargs):
        stream.write('{"partial":')
        raise RuntimeError("injected serialization failure")

    monkeypatch.setattr(json, "dump", partial_then_fail)
    with pytest.raises(RuntimeError, match="injected"):
        json_io.atomic_write_json(destination, {"replacement": True})

    assert destination.read_text(encoding="utf-8") == '{"valid": true}\n'
    assert list(tmp_path.glob("*.tmp")) == []
