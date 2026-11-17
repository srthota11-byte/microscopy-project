from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from microscopy_benchmark import provenance


def test_capture_environment_records_required_versions() -> None:
    pytest.importorskip("tensorflow")
    result = provenance.capture_environment("cpu")

    assert result["schema_version"] == 1
    assert result["execution_mode"] == "cpu"
    assert result["command"]
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z", result["captured_at_utc"]
    )

    assert result["platform"]["system"]
    assert result["platform"]["release"]
    assert result["platform"]["machine"]
    assert result["wsl"]["kernel_release"]
    assert result["wsl"]["distribution"]
    assert result["hardware"]["cpu_model"]
    assert "gpu_devices" in result["hardware"]
    assert "nvidia_smi" in result["hardware"]
    assert "driver_version" in result["hardware"]["nvidia_smi"]
    assert "cuda_version" in result["hardware"]["nvidia_smi"]

    assert result["versions"]["python"].startswith("3.11.")
    assert result["versions"]["tensorflow"] == "2.21.0"
    assert result["versions"]["stardist"] == "0.9.2"
    assert result["model"]["identifier"] == "2D_versatile_fluo"
    assert result["model"]["archive_url"].endswith("python_2D_versatile_fluo.zip")
    assert len(result["model"]["sha256"]) == 64
    assert result["device_verification"]["command"]
    assert result["device_verification"]["output"]
    assert result["packages"]["tensorflow"] == "2.21.0"
    assert result["packages"]["stardist"] == "0.9.2"
    assert isinstance(result["tensorflow_devices"]["cpu"], list)
    assert isinstance(result["tensorflow_devices"]["gpu"], list)


def test_gpu_mode_requires_nonempty_tensorflow_gpu_list(monkeypatch: pytest.MonkeyPatch) -> None:
    tf = pytest.importorskip("tensorflow")
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda _: [])

    with pytest.raises(RuntimeError, match="TensorFlow did not detect a GPU"):
        provenance.capture_environment("gpu")


def test_write_json_atomic_writes_canonical_json(tmp_path: Path) -> None:
    destination = tmp_path / "environment.json"

    provenance.write_json_atomic(destination, {"z": 1, "a": [2, 3]})

    assert destination.read_text(encoding="utf-8") == (
        '{\n  "a": [\n    2,\n    3\n  ],\n  "z": 1\n}\n'
    )
    assert json.loads(destination.read_text(encoding="utf-8")) == {"a": [2, 3], "z": 1}


def test_write_json_atomic_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "failed.json"

    def fail_replace(_source: str | Path, _destination: str | Path) -> None:
        raise OSError("simulated atomic rename failure")

    monkeypatch.setattr(provenance.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated atomic rename failure"):
        provenance.write_json_atomic(destination, {"value": 39})

    assert not destination.exists()
    assert list(tmp_path.glob(".failed.json.*.tmp")) == []
