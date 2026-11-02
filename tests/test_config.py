from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from microscopy_benchmark.config import (
    BaselineConfig,
    StarDistConfig,
    canonical_config_hash,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _HashPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    values: dict[str, int]


def test_smoke_toml_round_trips_through_validated_model() -> None:
    raw = tomllib.loads((PROJECT_ROOT / "configs" / "smoke.toml").read_text("utf-8"))

    config = BaselineConfig.model_validate(raw["baseline"])

    assert BaselineConfig.model_validate(config.model_dump()) == config


def test_canonical_hash_is_independent_of_mapping_key_order() -> None:
    first = _HashPayload(name="example", values={"alpha": 1, "beta": 2})
    second = _HashPayload(name="example", values={"beta": 2, "alpha": 1})

    assert canonical_config_hash(first) == canonical_config_hash(second)
    assert len(canonical_config_hash(first)) == 64


def test_baseline_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BaselineConfig(
            threshold_method="global_otsu",
            min_object_size=16,
            marker_min_distance=3,
            undeclared=True,
        )


def test_baseline_grid_contains_only_the_approved_search_space() -> None:
    grid = tomllib.loads(
        (PROJECT_ROOT / "configs" / "baseline-grid.toml").read_text("utf-8")
    )["baseline_grid"]

    assert grid == {
        "threshold_methods": ["global_otsu", "local"],
        "min_object_sizes": [16, 32, 64],
        "marker_min_distances": [3, 5, 7],
        "intensity_percentiles": [1.0, 99.8],
        "local_block_size": 51,
        "local_offset": 0.0,
    }


def test_stardist_config_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValidationError):
        StarDistConfig(
            percentile_low=99.8,
            percentile_high=1.0,
            probability_threshold=1.1,
            nms_threshold=0.3,
        )


def test_stardist_grid_uses_only_predeclared_values() -> None:
    grid = tomllib.loads(
        (PROJECT_ROOT / "configs" / "stardist-grid.toml").read_text("utf-8")
    )["stardist_grid"]

    assert grid["percentile_pairs"] == [[1.0, 99.8], [0.5, 99.5], [2.0, 99.8]]
    default = grid["pretrained_probability_default"]
    assert grid["probability_thresholds"] == pytest.approx([
        max(0.0, default - 0.10),
        default,
        min(1.0, default + 0.10),
    ])
    assert grid["nms_threshold"] == grid["pretrained_nms_default"]


def test_smoke_config_records_observed_cpu_fallback() -> None:
    smoke = tomllib.loads((PROJECT_ROOT / "configs" / "smoke.toml").read_text("utf-8"))

    assert smoke["execution"]["mode"] == "cpu"
    assert smoke["execution"]["gpu_verified"] is False
    assert "TensorFlow 2.21.0 returned no physical GPU" in smoke["execution"]["reason"]

