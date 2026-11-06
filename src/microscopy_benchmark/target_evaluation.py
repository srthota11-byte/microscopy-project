"""Reference-type-safe evaluation for the reserved CSRefiner patches."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import tifffile

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.metrics import evaluate_image
from microscopy_benchmark.public_benchmark import BASELINE, STARDIST, _overlay, checked_prediction
from microscopy_benchmark.public_data import sha256
from microscopy_benchmark.target_data import read_target_sample

matplotlib.use("Agg")


def score_target(reference: np.ndarray, prediction: np.ndarray, reference_type: str) -> dict:
    prediction = checked_prediction(prediction, reference.shape)
    if reference_type == "instances":
        return evaluate_image(reference, prediction)
    if reference_type != "foreground":
        raise ValueError("requires author instance labels or binary foreground labels")
    if not set(np.unique(reference)).issubset({0, 1, 255}):
        raise ValueError("foreground reference must be binary")
    ref, pred = reference > 0, prediction > 0
    intersection = int(np.count_nonzero(ref & pred))
    total = int(ref.sum() + pred.sum())
    union = int(np.count_nonzero(ref | pred))
    return {"binary_dice": 2 * intersection / total if total else 1.,
            "binary_iou": intersection / union if union else 1.}


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dapi_figure(image: np.ndarray, reference: np.ndarray, masks: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    items = {"Raw DAPI": np.zeros(image.shape, "int32"),
             "Provided reference": reference, **masks}
    for ax, (name, labels) in zip(axes.flat, items.items(), strict=True):
        ax.imshow(_overlay(image, labels))
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("Reserved public DAPI patch — same source pixels and display contrast")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_dapi(root: Path, manifest_path: Path, run: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if not (run / "COMPLETE").is_file():
        raise ValueError("adaptation/inference has not completed")
    manifest = json.loads(manifest_path.read_text())
    experiment = json.loads((run / "experiment.json").read_text())
    if (experiment["manifest_sha256"] != sha256(manifest_path)
            or sha256(Path(experiment["model_path"])) != experiment["trained_weights_sha256"]):
        raise ValueError("training provenance hash mismatch")
    evaluation = [r for r in manifest["samples"] if r["split"] != "train"]
    output.mkdir(parents=True)
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    from microscopy_benchmark.pretrained import load_stardist_model, segment_stardist

    stardist = load_stardist_model()
    rows = []
    for row in evaluation:
        image, reference = read_target_sample(row, root)
        case = output / row["id"]
        case.mkdir()
        masks = {
            "watershed": segment_baseline(image, BASELINE),
            "stardist": segment_stardist(image, STARDIST, stardist),
            "pretrained": tifffile.imread(run / row["id"] / "pretrained.tif"),
            "adapted": tifffile.imread(run / row["id"] / "adapted.tif"),
        }
        for name, labels in masks.items():
            labels = checked_prediction(labels, image.shape)
            tifffile.imwrite(case / f"{name}.tif", labels)
            rows.append({"sample": row["id"], "split": row["split"], "model": name,
                         "reference_type": row["reference_type"],
                         "prediction_sha256": sha256(case / f"{name}.tif"),
                         "image_sha256": row["image_sha256"],
                         "reference_sha256": row["mask_sha256"],
                         **score_target(reference, labels, row["reference_type"])})
        dapi_figure(image, reference, masks, case / "comparison.png")
    groups = {}
    for split in ("validation", "test"):
        groups[split] = {}
        for name in ("watershed", "stardist", "pretrained", "adapted"):
            group = [r for r in rows if r["split"] == split and r["model"] == name]
            metrics = ("binary_dice", "binary_iou") if split == "test" else (
                "binary_dice", "binary_iou", "f1", "precision", "recall", "absolute_count_error")
            groups[split][name] = {"image_count": len(group), **{
                f"macro_{key}": float(np.mean([r[key] for r in group])) for key in metrics}}
    result = {
        "dataset": manifest["dataset"], "groups": groups, "experiment": experiment,
        "reference_policy": "instance scores on validation only; test foreground Dice/IoU only",
        "baseline_settings": BASELINE.model_dump(), "stardist_settings": STARDIST.model_dump(),
        "stardist_weights_sha256": sha256(Path(stardist.logdir) / "weights_best.h5"),
        "tensorflow_version": tf.__version__, "stardist_device": "CPU",
        "cellpose_inference": {"batch_size": 1, "channel_axis": None, "normalize": True,
                               "flow_threshold": .4, "cellprob_threshold": 0, "min_size": 15},
        "limitations": manifest["limitations"],
    }
    write_csv(output / "per-image.csv", rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(groups, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_dapi(args.root, args.manifest, args.run, args.output)
