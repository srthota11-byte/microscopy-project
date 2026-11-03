"""Validated, marker-independent exploratory panel definitions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from microscopy_benchmark.config import BaselineConfig


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class RectROI(StrictModel):
    """Half-open rectangle in native pixel coordinates."""

    x0: int = Field(ge=0)
    y0: int = Field(ge=0)
    x1: int = Field(gt=0)
    y1: int = Field(gt=0)

    @model_validator(mode="after")
    def positive_area(self):
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("ROI must have positive area")
        return self


class Marker(StrictModel):
    name: str = Field(min_length=1)
    channel: int | None = Field(default=None, ge=0)
    roles: tuple[Literal["nuclei", "cell_signal", "puncta", "regional", "intensity"], ...] = ()


class PanelConfig(StrictModel):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    mapping_confirmed: bool = False
    validation_status: Literal["experimental_unvalidated"] = "experimental_unvalidated"
    markers: tuple[Marker, ...]

    @model_validator(mode="after")
    def unique_mappings(self):
        names = [m.name for m in self.markers]
        channels = [m.channel for m in self.markers if m.channel is not None]
        if len(set(names)) != len(names) or len(set(channels)) != len(channels):
            raise ValueError("marker names and assigned channels must be unique")
        return self


class MarkerSettings(StrictModel):
    detection_method: Literal[
        "threshold", "process_hysteresis", "puncta_watershed", "regional_smooth"
    ] = "threshold"
    smoothing_sigma: float = Field(default=0.8, ge=0, le=20)
    background_sigma: float = Field(default=12, ge=0, le=100)
    low_threshold_ratio: float = Field(default=0.45, gt=0, le=1)
    marker_distance: int = Field(default=3, ge=1, le=100)
    threshold_method: Literal["otsu", "robust_otsu", "manual"] = "otsu"
    manual_threshold: float | None = None
    min_area: int = Field(default=16, ge=1)
    background: float = 0
    background_roi: RectROI | None = None

    @model_validator(mode="after")
    def explicit_manual(self):
        if self.threshold_method == "manual" and self.manual_threshold is None:
            raise ValueError("manual threshold requires native intensity value")
        return self


class AnalysisSettings(StrictModel):
    roi: RectROI | None = None
    marker_settings: dict[str, MarkerSettings] = Field(default_factory=dict)
    nuclei: BaselineConfig = Field(
        default_factory=lambda: BaselineConfig(
            threshold_method="global_otsu", min_object_size=32, marker_min_distance=5
        )
    )
    nuclei_method: Literal["baseline", "smoothed_baseline", "stardist"] = "baseline"
    compartment_marker: str | None = None


def load_panel(path: Path) -> PanelConfig:
    return PanelConfig.model_validate_json(Path(path).read_text("utf-8"))


def save_panel(panel: PanelConfig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(panel.model_dump_json(indent=2) + "\n")


def display_scale(array: np.ndarray, low: float = 1, high: float = 99.8) -> np.ndarray:
    if not 0 <= low < high <= 100:
        raise ValueError("display percentiles must satisfy 0 <= low < high <= 100")
    values = np.asarray(array, dtype=np.float32).copy()
    left, right = np.percentile(values, (low, high))
    return np.clip((values - left) / (right - left), 0, 1) if right > left else values * 0


def request_fingerprint(
    path: Path, selection: dict, panel: PanelConfig, settings: AnalysisSettings
) -> str:
    path = Path(path).resolve()
    stat = path.stat()
    payload = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "selection": selection,
        "panel": panel.model_dump(mode="json"),
        "settings": settings.model_dump(mode="json"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
