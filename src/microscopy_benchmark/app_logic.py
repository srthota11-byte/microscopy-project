"""Framework-independent exploratory inspection and read-only frozen results."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tifffile

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import BaselineConfig, StarDistConfig
from microscopy_benchmark.io import decode_bbbc039_mask, load_image, validate_image_mask_pair
from microscopy_benchmark.metrics import evaluate_image
from microscopy_benchmark.pretrained import segment_stardist


def export_label_mask(labels: np.ndarray) -> bytes:
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("export requires a 2D integer label mask")
    stream = io.BytesIO()
    tifffile.imwrite(stream, labels)
    return stream.getvalue()


def analyze_upload(
    path: Path,
    *,
    channel: int | None = None,
    reference_path: Path | None = None,
    baseline_config: BaselineConfig | None = None,
    stardist_config: StarDistConfig | None = None,
    model=None,
    output_directory: Path | None = None,
) -> dict:
    if output_directory is not None:
        parts = Path(output_directory).resolve().parts
        if "frozen" in parts or "exploratory" not in parts:
            raise ValueError(
                "frozen outputs are read-only; exports require an exploratory directory"
            )
    loaded = load_image(path, channel=channel)
    image = loaded.array
    reference = decode_bbbc039_mask(reference_path) if reference_path else None
    if reference is not None:
        validate_image_mask_pair(image, reference)
    baseline_config = baseline_config or BaselineConfig(
        threshold_method="global_otsu", min_object_size=32, marker_min_distance=5
    )
    results = {
        "image": image,
        "reference": reference,
        "metadata": dict(loaded.metadata),
        "status": "exploratory",
        "benchmark_eligible": not loaded.metadata["lossy"],
        "provenance_status": "exploratory upload; not a frozen benchmark",
    }
    predictions = {"baseline": (segment_baseline(image, baseline_config), baseline_config)}
    if stardist_config is not None:
        if model is None:
            raise ValueError("a loaded StarDist model is required")
        predictions["stardist"] = (segment_stardist(image, stardist_config, model), stardist_config)
    for method, (labels, config) in predictions.items():
        results[method] = {
            "labels": labels,
            "count": int(np.unique(labels[labels > 0]).size),
            "metrics": evaluate_image(reference, labels) if reference is not None else None,
            "config": config.model_dump(mode="json"),
            "mask_bytes": export_label_mask(labels),
        }
    if output_directory is not None:
        Path(output_directory).mkdir(parents=True, exist_ok=False)
        for method in predictions:
            (Path(output_directory) / f"{method}.tif").write_bytes(results[method]["mask_bytes"])
    return results
