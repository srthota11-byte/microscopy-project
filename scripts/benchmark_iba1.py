"""Prepare/run a fixed point-based Iba1 benchmark; no morphology accuracy claims."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import numpy as np
from roifile import ImagejRoi
from scipy.ndimage import center_of_mass

from microscopy_benchmark.point_metrics import evaluate_points
from microscopy_benchmark.public_benchmark import checked_prediction
from microscopy_benchmark.public_data import sha256
from microscopy_benchmark.soma_detection import detect_soma_points
from microscopy_benchmark.target_evaluation import write_csv

matplotlib.use("Agg")


def load_sample(row, root):
    for key in ("image", "roi"):
        path = (root / row[key]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != row[f"{key}_sha256"]:
            raise ValueError("ACCT source path/hash mismatch")
    image = iio.imread(root / row["image"])
    reference = np.asarray(ImagejRoi.fromfile(root / row["roi"]).coordinates(), dtype=float)
    if list(image.shape) != row["shape"] or not np.array_equal(reference, row["points_xy"]):
        raise ValueError("ACCT shape/point manifest mismatch")
    return image, reference


def plot_points(image, reference, predictions, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = {"Human points": reference, **predictions}
    low, high = np.percentile(image, (1, 99.8))
    for ax, (name, points) in zip(axes, panels.items(), strict=True):
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], s=12, marker="+", color="#35e5ca")
        ax.set_title(f"{name}: {len(points)}")
        ax.axis("off")
    fig.suptitle("ACCT Iba1 primary plane — human field points, not boundary masks")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cellpose-python", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finish-prepared", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    output = args.output
    if args.finish_prepared:
        settings = json.loads((output / "settings.json").read_text())
        if (output / "summary.json").exists():
            raise FileExistsError(output / "summary.json")
        if settings["manifest_sha256"] != sha256(args.manifest):
            raise ValueError("manifest changed after preparation")
    else:
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        settings = {
            "manifest_sha256": sha256(args.manifest),
            "primary_matching_radius_pixels": 16,
            "sensitivity_radii_pixels": [8, 16, 24],
            "soma_baseline": {"smooth_sigma": 2, "background_sigma": 8,
                              "min_distance": 6, "threshold": "Otsu on positive DoG"},
            "model": "cpsam_v2 pretrained; not DAPI-adapted weights",
            "policy": "one exact ROI-named primary plane per field, no fit or tuning",
        }
        (output / "settings.json").write_text(json.dumps(settings, indent=2))
        for row in manifest["samples"]:
            image, _ = load_sample(row, args.root)
            case = output / row["id"]
            case.mkdir()
            np.save(case / "input.npy", image)
        (output / "cellpose-cases.json").write_text(json.dumps([
            str((output / row["id"]).resolve()) for row in manifest["samples"]]))
    if args.prepare_only:
        print("Prepared frozen Iba1 benchmark; inference has not run")
        return
    with (output / "cellpose.log").open("w") as log:
        subprocess.run([str(args.cellpose_python), "scripts/cellpose_worker.py",
                        str(output / "cellpose-cases.json")],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    for row in manifest["samples"]:
        image, reference = load_sample(row, args.root)
        case = output / row["id"]
        labels = checked_prediction(np.load(case / "cellpose.npy"), image.shape)
        ids = np.unique(labels[labels > 0])
        centers = (np.asarray(center_of_mass(np.ones(image.shape), labels, ids))[:, ::-1]
                   if len(ids) else np.empty((0, 2)))
        predictions = {"DoG soma peaks": detect_soma_points(image), "Cellpose": centers}
        for name, points in predictions.items():
            for radius in settings["sensitivity_radii_pixels"]:
                rows.append({"sample": row["id"], "model": name,
                             **evaluate_points(reference, points, radius)})
        plot_points(image, reference, predictions, case / "comparison.png")
        (case / "predicted-points.json").write_text(json.dumps(
            {name: points.tolist() for name, points in predictions.items()}, indent=2))
    summary = {}
    for name in ("DoG soma peaks", "Cellpose"):
        group = [r for r in rows if r["model"] == name and r["matching_radius_pixels"] == 16]
        summary[name] = {
            "field_count": len(group),
            "total_human_count": sum(r["reference_count"] for r in group),
            "total_predicted_count": sum(r["predicted_count"] for r in group),
            "count_mae": float(np.mean([r["absolute_count_error"] for r in group])),
            "count_bias": float(np.mean([r["signed_count_error"] for r in group])),
            "macro_point_f1_at_16px": float(np.mean([r["f1"] for r in group])),
        }
    result = {
        "dataset": manifest["dataset"], "models": summary, "settings": settings,
        "cellpose_environment": json.loads((output / "cellpose-environment.json").read_text()),
        "limitations": manifest["limitations"] + [
            "point matching tolerance is in pixels, not a validated physical distance",
            "no process/soma boundary truth; point scores do not measure morphology",
            "pretraining overlap unknown; not lab confocal validation"],
    }
    write_csv(output / "per-field.csv", rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
