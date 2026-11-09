"""Animal-separated Iba1 development, point supervision and reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from roifile import ImagejRoi
from scipy.ndimage import center_of_mass
from skimage.feature import peak_local_max

from microscopy_benchmark.point_metrics import evaluate_points
from microscopy_benchmark.public_benchmark import checked_prediction
from microscopy_benchmark.public_data import sha256
from microscopy_benchmark.target_evaluation import write_csv

GRID = [{"id": f"flow{flow:g}-prob{prob:g}", "flow_threshold": flow,
         "cellprob_threshold": prob} for flow in (.4, .8) for prob in (0., -1., -2.)]


def freeze_mouse_split(rows: list[dict]) -> list[dict]:
    grouped = []
    for row in rows:
        match = re.match(r"BKO-(\d+)-", row["id"])
        if not match:
            raise ValueError("cannot identify source mouse")
        grouped.append(dict(row, mouse=match[1]))
    mice = sorted({r["mouse"] for r in grouped}, key=lambda mouse:
                  hashlib.sha256(f"iba1-42:{mouse}".encode()).digest())
    if len(mice) < 6 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("requires at least six mice and unique field identities")
    assignments = {mouse: "train" if i < 3 else "development" if i == 3 else "evaluation"
                   for i, mouse in enumerate(mice)}
    return [dict(row, split=assignments[row["mouse"]]) for row in grouped]


def center_target(points_xy: np.ndarray, shape: tuple[int, int], sigma: float = 3) -> np.ndarray:
    points = np.asarray(points_xy, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or sigma <= 0):
        raise ValueError("requires finite Nx2 points and positive target sigma")
    result = np.zeros(shape, dtype=np.float32)
    radius = int(np.ceil(3 * sigma))
    if (np.any(points < 0) or np.any(points[:, 0] >= shape[1])
            or np.any(points[:, 1] >= shape[0])):
        raise ValueError("point outside image")
    rounded = np.minimum(np.rint(points).astype(int), [shape[1] - 1, shape[0] - 1])
    for x, y in rounded:
        y0, y1 = max(0, y - radius), min(shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(shape[1], x + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        values = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
        result[y0:y1, x0:x1] = np.maximum(result[y0:y1, x0:x1], values)
    return result


def heatmap_points(heatmap: np.ndarray, threshold: float, *, min_distance: int = 6) -> np.ndarray:
    heatmap = np.asarray(heatmap)
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all() or not 0 < threshold < 1:
        raise ValueError("requires finite 2D scores and threshold between zero and one")
    return peak_local_max(heatmap, min_distance=min_distance, threshold_abs=threshold,
                          exclude_border=False)[:, ::-1].astype(float)


def select_development(rows: list[dict]) -> dict:
    if not rows or any(row["split"] != "development" for row in rows):
        raise ValueError("selection may only use development rows")
    cohorts = [{r["sample"] for r in rows if r["config"] == config}
               for config in {r["config"] for r in rows}]
    if any(cohort != cohorts[0] for cohort in cohorts):
        raise ValueError("configurations must use identical development cohorts")
    if len({(r["sample"], r["config"]) for r in rows}) != len(rows):
        raise ValueError("duplicate development sample/configuration")
    table = []
    for config in sorted({r["config"] for r in rows}):
        group = [r for r in rows if r["config"] == config]
        table.append({"config": config, "macro_f1": float(np.mean([r["f1"] for r in group])),
                      "count_mae": float(np.mean([r["absolute_count_error"] for r in group]))})
    table.sort(key=lambda r: (-r["macro_f1"], r["count_mae"], r["config"]))
    return {"selected": table[0]["config"], "table": table,
            "criterion": "development macro point F1 at 16px, count MAE, then stable ID"}


def load_image(row: dict, root: Path) -> np.ndarray:
    for key in ("image", "roi"):
        path = (root / row[key]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != row[f"{key}_sha256"]:
            raise ValueError("source path/hash changed")
    image = iio.imread(root / row["image"])
    if list(image.shape) != row["shape"]:
        raise ValueError("source image shape changed")
    reference = np.asarray(ImagejRoi.fromfile(root / row["roi"]).coordinates(), dtype=float)
    if not np.array_equal(reference, row["points_xy"]):
        raise ValueError("human point manifest differs from source ROI")
    return image


def mask_centers(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    labels = checked_prediction(labels, shape)
    ids = np.unique(labels[labels > 0])
    return (np.asarray(center_of_mass(np.ones(shape), labels, ids))[:, ::-1]
            if len(ids) else np.empty((0, 2)))


def prepare(root: Path, manifest: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    rows = freeze_mouse_split(json.loads(manifest.read_text())["samples"])
    output.mkdir(parents=True)
    for row in rows:
        image = load_image(row, root)
        case = output / "cases" / row["id"]
        case.mkdir(parents=True)
        np.save(case / "input.npy", image)
        row["input_npy"] = str((case / "input.npy").resolve())
        row["input_sha256"] = sha256(case / "input.npy")
        if row["split"] == "train":
            np.save(case / "center-target.npy", center_target(np.asarray(row["points_xy"]),
                                                              image.shape))
    frozen = {
        "source_manifest_sha256": sha256(manifest), "samples": rows,
        "limitations": ["prior baseline results for all fields were already inspected",
                        "six source mice, same acquisition domain, no independent lab validation",
                        "human observers could consult additional planes; primary planes used here",
                        "point labels do not establish microglial boundary accuracy"],
    }
    (output / "frozen.json").write_text(json.dumps(frozen, indent=2))
    inference_rows = [{key: row[key] for key in ("id", "split", "input_npy", "input_sha256")}
                      for row in rows if row["split"] != "train"]
    (output / "cellpose-job.json").write_text(json.dumps({
        "samples": inference_rows, "grid": GRID}, indent=2))
    (output / "point-job.json").write_text(json.dumps({
        "train": [{key: row[key] for key in ("id", "split", "input_npy", "input_sha256")}
                  for row in rows if row["split"] == "train"],
        "inference": inference_rows,
        "target_policy": "Gaussian center supervision from human clicks, not cell boundaries",
    }, indent=2))
    print({split: [r["id"] for r in rows if r["split"] == split]
           for split in ("train", "development", "evaluation")})


def select(root: Path, output: Path, kind: str) -> None:
    target = output / f"{kind}-selection.json"
    if target.exists():
        raise FileExistsError(target)
    completion = (output / "cellpose" / "development" / "environment.json"
                  if kind == "cellpose" else output / "point-model" / "COMPLETE")
    if not completion.exists():
        raise ValueError("development inference has not completed")
    frozen = json.loads((output / "frozen.json").read_text())
    rows = []
    for row in frozen["samples"]:
        if row["split"] != "development":
            continue
        image = load_image(row, root)
        reference = np.asarray(row["points_xy"])
        if kind == "cellpose":
            configurations = {c["id"]: mask_centers(np.load(
                output / "cellpose" / "development" / row["id"] / f"{c['id']}.npy"), image.shape)
                for c in GRID}
        else:
            heatmap = np.load(output / "point-model" / "heatmaps" / f"{row['id']}.npy")
            configurations = {f"threshold{v:g}": heatmap_points(heatmap, v)
                              for v in (.1, .2, .3, .4, .5)}
        for config, points in configurations.items():
            rows.append({"sample": row["id"], "split": "development", "config": config,
                         **evaluate_points(reference, points, 16)})
    selection = select_development(rows)
    if kind == "cellpose":
        selection["settings"] = next(c for c in GRID if c["id"] == selection["selected"])
    else:
        selection["threshold"] = float(selection["selected"].removeprefix("threshold"))
    selection["frozen_sha256"] = sha256(output / "frozen.json")
    target.write_text(json.dumps(selection, indent=2))
    write_csv(output / f"{kind}-development.csv", rows)
    print(json.dumps(selection, indent=2))


def report(root: Path, output: Path) -> dict:
    destination = output / "report"
    if destination.exists():
        raise FileExistsError(destination)
    frozen_path = output / "frozen.json"
    frozen = json.loads(frozen_path.read_text())
    cp_selection = json.loads((output / "cellpose-selection.json").read_text())
    point_selection = json.loads((output / "points-selection.json").read_text())
    for selection in (cp_selection, point_selection):
        if selection["frozen_sha256"] != sha256(frozen_path):
            raise ValueError("frozen dataset differs from selected configuration")
    cp_environment = json.loads((output / "cellpose/evaluation/environment.json").read_text())
    point_config = json.loads((output / "point-model/experiment.json").read_text())
    if (not (output / "point-model/COMPLETE").exists()
            or sha256(output / "point-model/point-detector.pt") != point_config["weights_sha256"]
            or sha256(output / "point-job.json") != point_config["job_sha256"]):
        raise ValueError("point model checkpoint/job provenance mismatch")
    training_ids = {r["id"] for r in frozen["samples"] if r["split"] == "train"}
    if set(point_config["training_ids"]) != training_ids:
        raise ValueError("point model trained on an unexpected cohort")
    destination.mkdir()
    rows = []
    target_audit = []
    # Verify that derived training supervision still equals the actual human clicks.
    for row in frozen["samples"]:
        image = load_image(row, root)
        if row["split"] == "train":
            path = Path(row["input_npy"]).parent / "center-target.npy"
            actual = np.load(path, allow_pickle=False)
            expected = center_target(np.asarray(row["points_xy"]), image.shape)
            if not np.array_equal(actual, expected):
                raise ValueError("training supervision differs from source human clicks")
            target_audit.append({"id": row["id"], "target_sha256": sha256(path)})
            continue
        if row["split"] != "evaluation":
            continue
        if sha256(Path(row["input_npy"])) != row["input_sha256"]:
            raise ValueError("evaluation input changed")
        reference = np.asarray(row["points_xy"])
        heatmap = np.load(output / "point-model/heatmaps" / f"{row['id']}.npy")
        if heatmap.shape != image.shape:
            raise ValueError("evaluation heatmap shape mismatch")
        predictions = {
            "Cellpose default": mask_centers(np.load(
                output / "cellpose/evaluation" / row["id"] / "default.npy"), image.shape),
            "Cellpose tuned": mask_centers(np.load(
                output / "cellpose/evaluation" / row["id"] / "selected.npy"), image.shape),
            "Point detector": heatmap_points(heatmap, point_selection["threshold"]),
        }
        case = destination / row["id"]
        case.mkdir()
        (case / "predicted-points.json").write_text(json.dumps({
            name: points.tolist() for name, points in predictions.items()}, indent=2))
        _point_figure(image, reference, predictions, case / "comparison.png")
        for name, points in predictions.items():
            for radius in (8, 16, 24):
                rows.append({"sample": row["id"], "mouse": row["mouse"],
                             "split": "evaluation", "model": name,
                             **evaluate_points(reference, points, radius)})
    summaries = {}
    for name in sorted({r["model"] for r in rows}):
        group = [r for r in rows if r["model"] == name and r["matching_radius_pixels"] == 16]
        mice = sorted({r["mouse"] for r in group})
        summaries[name] = {
            "field_count": len(group), "mouse_count": len(mice),
            "human_count": sum(r["reference_count"] for r in group),
            "predicted_count": sum(r["predicted_count"] for r in group),
            "count_mae": float(np.mean([r["absolute_count_error"] for r in group])),
            "count_bias": float(np.mean([r["signed_count_error"] for r in group])),
            "macro_field_point_f1_at_16px": float(np.mean([r["f1"] for r in group])),
            "macro_field_precision_at_16px": float(np.mean([r["precision"] for r in group])),
            "macro_field_recall_at_16px": float(np.mean([r["recall"] for r in group])),
            "macro_mouse_point_f1_at_16px": float(np.mean([
                np.mean([r["f1"] for r in group if r["mouse"] == mouse]) for mouse in mice])),
        }
    result = {
        "models": summaries, "cellpose_selection": cp_selection,
        "point_threshold_selection": point_selection,
        "frozen_sha256": sha256(frozen_path), "point_training": point_config,
        "cellpose_environment": cp_environment, "training_target_audit": target_audit,
        "limitations": frozen["limitations"],
        "scope": "count/location only; evaluation choices frozen before scoring",
    }
    write_csv(destination / "per-field.csv", rows)
    (destination / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(summaries, indent=2))
    return result


def _point_figure(image, reference, predictions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    low, high = np.percentile(image, (1, 99.8))
    for ax, (name, points) in zip(axes.flat, {"Human points": reference, **predictions}.items(),
                                strict=True):
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], marker="+", s=12, color="#35e5ca")
        ax.set_title(f"{name}: {len(points)}")
        ax.axis("off")
    fig.suptitle("Animal-separated Iba1 evaluation — point labels, not cell boundaries")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "select-cellpose", "select-points", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/acct/manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.manifest, args.output)
    elif args.action == "report":
        report(args.root, args.output)
    else:
        select(args.root, args.output, "cellpose" if args.action == "select-cellpose" else "points")
