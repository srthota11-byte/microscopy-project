from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from microscopy_benchmark import pretrained
from microscopy_benchmark.config import StarDistConfig


class _FakeModel:
    def __init__(self, labels: np.ndarray | None = None, error: Exception | None = None) -> None:
        self.labels = labels
        self.error = error
        self.calls: list[tuple[np.ndarray, dict[str, float]]] = []

    def predict_instances(
        self, image: np.ndarray, **kwargs: float
    ) -> tuple[np.ndarray, dict[str, object]]:
        self.calls.append((image.copy(), kwargs))
        if self.error is not None:
            raise self.error
        assert self.labels is not None
        return self.labels.copy(), {}


def _config() -> StarDistConfig:
    return StarDistConfig(
        percentile_low=1.0,
        percentile_high=99.8,
        probability_threshold=0.479071,
        nms_threshold=0.3,
    )


def test_segment_stardist_normalizes_copy_and_passes_explicit_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.arange(16, dtype=np.uint16).reshape(4, 4)
    original = image.copy()
    normalized = np.full(image.shape, 0.25, dtype=np.float32)
    normalize_calls: list[tuple[np.ndarray, float, float, object]] = []

    def fake_normalize(
        value: np.ndarray, low: float, high: float, *, axis: object
    ) -> np.ndarray:
        normalize_calls.append((value.copy(), low, high, axis))
        return normalized

    utils = pytest.importorskip("csbdeep.utils")
    monkeypatch.setattr(utils, "normalize", fake_normalize)
    raw_labels = np.array(
        [[0, 4, 4, 0], [0, 4, 4, 0], [9, 9, 0, 0], [9, 9, 0, 0]],
        dtype=np.int64,
    )
    model = _FakeModel(raw_labels)

    labels = pretrained.segment_stardist(image, _config(), model)

    np.testing.assert_array_equal(image, original)
    assert image.dtype == np.uint16
    assert len(normalize_calls) == 1
    np.testing.assert_array_equal(normalize_calls[0][0], original.astype(np.float32))
    assert normalize_calls[0][1:] == (1.0, 99.8, None)
    np.testing.assert_array_equal(model.calls[0][0], normalized)
    assert model.calls[0][1] == {"prob_thresh": 0.479071, "nms_thresh": 0.3}
    assert labels.dtype == np.int32
    assert set(np.unique(labels)) == {0, 1, 2}


def test_segment_stardist_adds_context_to_model_errors() -> None:
    pytest.importorskip("csbdeep.utils")
    model = _FakeModel(error=ValueError("bad tensor"))

    with pytest.raises(RuntimeError, match="StarDist prediction failed.*bad tensor"):
        pretrained.segment_stardist(np.ones((8, 8), dtype=np.uint16), _config(), model)


def test_verify_tensorflow_device_records_cpu_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    tf = pytest.importorskip("tensorflow")
    monkeypatch.setattr(
        tf.config,
        "list_physical_devices",
        lambda kind: [SimpleNamespace(name=f"/{kind}:0")],
    )

    result = pretrained.verify_tensorflow_device("cpu")

    assert result["execution_mode"] == "cpu"
    assert result["physical_devices"] == {"cpu": ["/CPU:0"], "gpu": ["/GPU:0"]}
    assert result["versions"] == {"tensorflow": "2.21.0", "stardist": "0.9.2"}
    assert result["model"]["identifier"] == "2D_versatile_fluo"
    assert len(result["model"]["sha256"]) == 64
    assert result["verification"]["command"]
    assert "CPU" in result["verification"]["output"]


def test_verify_tensorflow_device_rejects_gpu_mode_without_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tf = pytest.importorskip("tensorflow")
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda _kind: [])

    with pytest.raises(RuntimeError, match="did not detect a GPU"):
        pretrained.verify_tensorflow_device("gpu")


def test_verify_tensorflow_device_accepts_gpu_mode_with_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def devices(kind: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="/physical_device:GPU:0")] if kind == "GPU" else []

    tf = pytest.importorskip("tensorflow")
    monkeypatch.setattr(tf.config, "list_physical_devices", devices)

    result = pretrained.verify_tensorflow_device("gpu")

    assert result["execution_mode"] == "gpu"
    assert result["physical_devices"]["gpu"] == ["/physical_device:GPU:0"]


def test_missing_stardist_has_install_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "stardist.models", None)
    with pytest.raises(RuntimeError, match="uv sync --locked --extra stardist"):
        pretrained.load_stardist_model()
