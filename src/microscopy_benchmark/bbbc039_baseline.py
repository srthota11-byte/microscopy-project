"""Score the fixed LabLens CPU baseline on the entire official BBBC039 test split."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from microscopy_benchmark.config import BaselineConfig
from microscopy_benchmark.io import decode_bbbc039_mask, load_image, validate_image_mask_pair
from microscopy_benchmark.matching import match_instances
from microscopy_benchmark.metrics import aggregate_metrics, evaluate_image
from microscopy_benchmark.multichannel import run_multichannel
from microscopy_benchmark.panels import AnalysisSettings, Marker, PanelConfig
from microscopy_benchmark.provenance import write_json_atomic
from microscopy_benchmark.visualization import classify_failure_candidates, render_overlay

EXAMPLE_TYPES = ("miss", "false_positive", "merge", "split")


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _test_rows(manifest, root):
    if manifest["dataset"] != "BBBC039v1":
        raise ValueError("Expected a BBBC039v1 manifest")
    official = [
        Path(line.strip()).stem
        for line in (root / "metadata/test.txt").read_text("utf-8-sig").splitlines()
        if line.strip()
    ]
    rows = sorted(
        (row for row in manifest["images"] if row["official_split"] == "test"),
        key=lambda row: row["image_id"],
    )
    if not official or len(set(official)) != len(official):
        raise ValueError("Official test list is empty or contains duplicates")
    if [row["image_id"] for row in rows] != sorted(official):
        raise ValueError("Manifest does not contain the entire official test split")
    for row in rows:
        for kind in ("image", "mask"):
            path = (root / row[f"{kind}_path"]).resolve()
            if not path.is_relative_to(root) or _sha256(path) != row[f"{kind}_sha256"]:
                raise ValueError(f"Invalid prepared {kind} for {row['image_id']}")
    return rows


def _example_flags(reference, prediction):
    match = match_instances(reference, prediction)
    for flag in classify_failure_candidates(match, reference, prediction):
        category = flag["category"]
        ref_ids = flag.get("reference_ids", [])
        pred_ids = flag.get("prediction_ids", [])
        if category == "miss" and prediction[reference == ref_ids[0]].any():
            continue
        if category == "false_positive_debris":
            if reference[prediction == pred_ids[0]].any():
                continue
            category = "false_positive"
        if category == "merge":
            predicted = prediction == pred_ids[0]
            if any(
                np.count_nonzero(predicted & (reference == label))
                < 0.1 * np.count_nonzero(reference == label)
                for label in ref_ids
            ):
                continue
        if category == "split":
            target = reference == ref_ids[0]
            if any(
                np.count_nonzero(target & (prediction == label)) < 0.1 * target.sum()
                for label in pred_ids
            ):
                continue
        yield category, ref_ids, pred_ids


def _save_overlay(path, image, reference, prediction, title, ref_ids=(), pred_ids=()):
    box = [0, 0, image.shape[1], image.shape[0]]
    if ref_ids or pred_ids:
        ys, xs = np.nonzero(np.isin(reference, ref_ids) | np.isin(prediction, pred_ids))
        box = [
            max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20),
            min(image.shape[1], int(xs.max()) + 21), min(image.shape[0], int(ys.max()) + 21),
        ]
    x0, y0, x1, y1 = box
    region = np.s_[y0:y1, x0:x1]
    figure = render_overlay(image[region], reference[region], prediction[region], title=title)
    try:
        figure.savefig(path, dpi=140)
    finally:
        plt.close(figure)
    return box


def run_bbbc039_baseline(data_directory: Path, output: Path, config: BaselineConfig) -> Path:
    root = (data_directory / "prepared/BBBC039").resolve()
    provenance = data_directory / "provenance/BBBC039"
    manifest_path = provenance / "manifest.json"
    rows = _test_rows(json.loads(manifest_path.read_text("utf-8")), root)
    archives = json.loads((provenance / "observed-downloads.json").read_text("utf-8"))["artifacts"]
    output.mkdir(parents=True, exist_ok=False)
    panel = PanelConfig(
        name="BBBC039 Hoechst", mapping_confirmed=True,
        markers=(Marker(name="Hoechst", channel=0, roles=("nuclei",)),),
    )
    run = run_multichannel(
        [root / row["image_path"] for row in rows],
        panel, AnalysisSettings(nuclei=config), output / "measurements", plane_policy="index",
    )
    status = json.loads((run / "status.json").read_text("utf-8"))
    if status["status"] != "complete":
        raise RuntimeError(
            f"Benchmark measurement export did not complete. See {run / 'status.json'}"
        )

    overlays = output / "overlays"
    overlays.mkdir()
    scores, examples = [], {}
    for row, item in zip(rows, status["items"], strict=True):
        identifier = row["image_id"]
        source = root / row["image_path"]
        if Path(item["source"]) != source:
            raise ValueError("Measurement export no longer matches the official test ordering")
        image = load_image(source, benchmark=True).array
        reference = decode_bbbc039_mask(root / row["mask_path"])
        prediction = tifffile.imread(run / item["directory"] / "marker-0-labels.tif")
        validate_image_mask_pair(image, reference)
        validate_image_mask_pair(image, prediction)
        result = evaluate_image(reference, prediction)
        scores.append({
            "image_id": identifier, "official_split": "test", "item_id": item["directory"],
            "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"],
            **result,
        })
        if len(examples) < len(EXAMPLE_TYPES):
            for category, ref_ids, pred_ids in _example_flags(reference, prediction):
                if category in examples:
                    continue
                name = f"{category}.png"
                box = _save_overlay(
                    overlays / name, image, reference, prediction,
                    f"{category.replace('_', ' ').title()} · {identifier.split('_w')[0]}",
                    ref_ids, pred_ids,
                )
                examples[category] = {
                    "image_id": identifier, "file": f"overlays/{name}", "crop_xyxy": box,
                    "reference_ids": ref_ids, "prediction_ids": pred_ids,
                }
                if len(examples) == len(EXAMPLE_TYPES):
                    break

    best = sorted(scores, key=lambda item: (-item["f1"], item["image_id"]))[0]
    row = next(row for row in rows if row["image_id"] == best["image_id"])
    _save_overlay(
        overlays / "highest_f1.png", load_image(root / row["image_path"], benchmark=True).array,
        decode_bbbc039_mask(root / row["mask_path"]),
        tifffile.imread(run / best["item_id"] / "marker-0-labels.tif"),
        f"Highest instance F1 · {row['image_id'].split('_w')[0]} · {best['f1']:.3f}",
    )
    examples["highest_f1"] = {"image_id": best["image_id"], "file": "overlays/highest_f1.png"}
    table = pd.DataFrame(scores)
    table.to_csv(output / "per-image.csv", index=False)
    module = Path(__file__).parent
    report = {
        "dataset": "BBBC039v1",
        "selection": "All official test IDs sorted by image ID",
        "annotation": "8-connected equal-valued regions in PNG channel 0; zero is background",
        "matching": "Maximum total one-to-one IoU assignment; accept pairs at IoU >= 0.50",
        "execution_mode": "cpu",
        "tuning": "none",
        "baseline_config": config.model_dump(mode="json"),
        "manifest_sha256": _sha256(manifest_path),
        "archives": archives,
        "python": platform.python_version(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-image", "tifffile", "pillow", "pandas")
        },
        "source_file_sha256": {
            name: _sha256(module / name) for name in (
                "baseline.py", "io.py", "matching.py", "metrics.py", "multichannel.py",
                "measurements.py", "bbbc039_baseline.py",
            )
        },
        "measurement_run": run.relative_to(output.resolve()).as_posix(),
        "aggregate": aggregate_metrics(scores),
        "per_image_description": table[
            ["precision", "recall", "f1", "absolute_count_error", "binary_dice", "binary_iou"]
        ].describe().to_dict(),
        "examples": examples,
        "unobserved_example_categories": sorted(set(EXAMPLE_TYPES) - examples.keys()),
        "limitations": [
            "Cultured human U2OS Hoechst fields do not measure mouse-brain DAPI accuracy.",
            "Metrics describe the published field set and the single fixed CPU configuration.",
            "Only recorded TIFF metadata is used for measurements; no calibration is assumed.",
            "Failure example categories are algorithmic descriptions relative to the references.",
        ],
    }
    write_json_atomic(output / "report.json", report)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = Path(__file__).resolve().parents[2] / "configs/smoke.toml"
    settings = tomllib.loads(config_path.read_text("utf-8"))
    config = BaselineConfig.model_validate(settings["baseline"])
    print(run_bbbc039_baseline(args.data_directory, args.output, config))


if __name__ == "__main__":
    main()
