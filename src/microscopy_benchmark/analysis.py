"""Validation-only selection and immutable configuration freezing."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import BaselineConfig, StarDistConfig, canonical_config_hash
from microscopy_benchmark.io import decode_bbbc039_mask, load_image
from microscopy_benchmark.metrics import aggregate_metrics, evaluate_image
from microscopy_benchmark.pretrained import load_stardist_model, segment_stardist
from microscopy_benchmark.provenance import capture_environment, write_json_atomic


def select_configuration(results: pd.DataFrame) -> dict[str, object]:
    """Select by macro F1 at IoU .50, then count MAE, then stable config hash."""
    if results.empty or not results["split"].eq("validation").all():
        raise ValueError("selection requires only nonempty validation results")
    if not np.isfinite(results[["macro_f1", "count_mae"]].to_numpy()).all():
        raise ValueError("candidate scores must be finite")
    ranked = results.sort_values(
        ["macro_f1", "count_mae", "config_hash"], ascending=[False, True, True]
    ).to_dict("records")
    return {
        "selected": ranked[0],
        "candidates": ranked,
        "selection_rule": "macro_f1@IoU0.50 descending; count_mae ascending; config_hash ascending",
    }


def freeze_configuration(selected: Mapping[str, object], destination: Path) -> Path:
    """Create an exclusive TOML snapshot, embedding canonical selection evidence."""
    if selected["execution_mode"] not in {"cpu", "gpu"}:
        raise ValueError("execution mode must be cpu or gpu")
    serialized = json.dumps(dict(selected), sort_keys=True, allow_nan=False)
    payload = {
        "schema_version": 1,
        "input_manifest_hash": selected["input_manifest_hash"],
        "execution_mode": selected["execution_mode"],
        "selection_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "selection_json": serialized,
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        for key, value in payload.items():
            handle.write(f"{key} = {json.dumps(value)}\n")
    return destination


def validate_frozen_configuration(path: Path, manifest_hash: str, mode: str) -> dict:
    frozen = tomllib.loads(Path(path).read_text("utf-8"))
    if frozen["input_manifest_hash"] != manifest_hash:
        raise ValueError("current manifest differs from frozen manifest")
    if frozen["execution_mode"] != mode:
        raise ValueError("current execution mode differs from frozen mode")
    serialized = frozen["selection_json"]
    if hashlib.sha256(serialized.encode()).hexdigest() != frozen["selection_sha256"]:
        raise ValueError("frozen selection integrity check failed")
    return json.loads(serialized)


def run_validation_search(
    manifest_path: Path,
    candidates: Mapping[str, list[BaselineConfig | StarDistConfig]],
    output: Path,
    *,
    execution_mode: str = "cpu",
    split: str = "validation",
    image_root: Path | None = None,
) -> Path:
    """Run exploratory predictions on validation (or one training smoke image)."""
    if split not in {"validation", "train"}:
        raise ValueError("search permits validation; smoke permits train only")
    output = Path(output).resolve()
    if "exploratory" not in output.parts or "frozen" in output.parts:
        raise ValueError("output must be under exploratory and outside frozen results")
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text("utf-8"))
    root = Path(image_root or manifest.get(
        "image_root", manifest_path.parents[2] / "prepared" / "BBBC039"
    )).resolve()
    rows = [row for row in manifest["images"] if row["official_split"] == split]
    rows.sort(key=lambda row: row["image_id"])
    if split == "train":
        rows = rows[:1]
    if not rows:
        raise ValueError(f"manifest has no {split} images")
    environment = capture_environment(execution_mode)
    output.mkdir(parents=True, exist_ok=False)
    model = load_stardist_model() if candidates.get("stardist") else None
    scores = []
    for method, configurations in candidates.items():
        for config in configurations:
            config_hash = canonical_config_hash(config)
            directory = output / method / config_hash
            directory.mkdir(parents=True)
            metrics = []
            for row in rows:
                paths = [(root / row[key]).resolve() for key in ("image_path", "mask_path")]
                if any(not path.is_relative_to(root) for path in paths):
                    raise ValueError("image or mask path escapes prepared root")
                image = load_image(paths[0], benchmark=True).array
                reference = decode_bbbc039_mask(paths[1])
                if method == "baseline" and isinstance(config, BaselineConfig):
                    prediction = segment_baseline(image, config)
                elif method == "stardist" and isinstance(config, StarDistConfig):
                    prediction = segment_stardist(image, config, model)
                else:
                    raise ValueError(f"unsupported adapter/configuration pair: {method}")
                identifier = Path(row["image_id"]).name
                tifffile.imwrite(directory / f"{identifier}.tif", prediction)
                metrics.append({"image_id": identifier, **evaluate_image(reference, prediction)})
            pd.DataFrame(metrics).to_csv(directory / "per-image.csv", index=False)
            scores.append({
                "method": method, "config_hash": config_hash,
                "config": config.model_dump(mode="json"), "split": split,
                **aggregate_metrics(metrics),
            })
    selections = {}
    if split == "validation":
        for method in candidates:
            subset = [score for score in scores if score["method"] == method]
            selections[method] = select_configuration(pd.DataFrame(subset))
    destination = output / "search.json"
    write_json_atomic(destination, {
        "candidates": scores, "selections": selections,
        "input_manifest_hash": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "execution_mode": execution_mode, "environment": environment,
    })
    return destination
