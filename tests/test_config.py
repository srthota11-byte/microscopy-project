from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from microscopy_benchmark.config import BaselineConfig, canonical_config_hash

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

