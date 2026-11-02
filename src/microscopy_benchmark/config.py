"""Validated benchmark configuration and stable configuration identity."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BaselineConfig(BaseModel):
    """Configuration for the classical threshold-and-watershed baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    threshold_method: Literal["global_otsu", "local"]
    min_object_size: int = Field(gt=0)
    marker_min_distance: int = Field(gt=0)
    intensity_percentiles: tuple[float, float] = (1.0, 99.8)
    local_block_size: int = Field(default=51, gt=1)
    local_offset: float = 0.0

    @field_validator("intensity_percentiles")
    @classmethod
    def validate_percentiles(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if not 0.0 <= low < high <= 100.0:
            raise ValueError("intensity percentiles must satisfy 0 <= low < high <= 100")
        return value

    @field_validator("local_block_size")
    @classmethod
    def validate_odd_block_size(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("local_block_size must be odd")
        return value


def canonical_config_hash(config: BaseModel) -> str:
    """Return the SHA-256 of a model's canonical UTF-8 JSON representation."""
    payload = json.dumps(
        config.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

