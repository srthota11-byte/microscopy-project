"""Fixed-model public brain fluorescence comparison, separate from lab validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries, relabel_sequential

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import BaselineConfig, StarDistConfig
from microscopy_benchmark.metrics import aggregate_metrics, evaluate_image
from microscopy_benchmark.public_data import load_fnc_sample, sha256

matplotlib.use("Agg")

BASELINE = BaselineConfig(
    threshold_method="global_otsu", min_object_size=20, marker_min_distance=5
)
STARDIST = StarDistConfig(
    percentile_low=1, percentile_high=99.8, probability_threshold=.5, nms_threshold=.4
)


def select_samples(rows: list[dict], split: str, limit: int) -> list[dict]:
    """Fixed hash order, independent of labels, filenames' numeric order and scores."""
    if split not in {"trainval", "test"} or limit < 1:
        raise ValueError("requires a published split and positive sample limit")
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"no samples for split {split}")
    selected.sort(key=lambda row: hashlib.sha256(f"fnc-v1-seed42:{row['id']}".encode()).digest())
    return selected[:limit]


def checked_prediction(prediction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    labels = np.asarray(prediction)
    if labels.shape != shape or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("prediction must contain integer labels matching native image shape")
    if np.any(labels < 0):
        raise ValueError("prediction labels must be nonnegative")
    return relabel_sequential(labels)[0].astype(np.int32)


def score_prediction(reference: np.ndarray, binary: np.ndarray, prediction: np.ndarray) -> dict:
    scores = evaluate_image(reference, prediction)
    foreground = prediction > 0
    intersection = int(np.count_nonzero(binary & foreground))
    total = int(binary.sum() + foreground.sum())
    union = int(np.count_nonzero(binary | foreground))
    scores["author_binary_dice"] = 2 * intersection / total if total else 1.0
    scores["author_binary_iou"] = intersection / union if union else 1.0
    return scores


def _overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, (1, 99.8))
    gray = np.clip((image.astype(float) - low) / max(high - low, 1), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[find_boundaries(labels, mode="inner")] = [.1, 1, .75]
    return rgb


def _figure(image: np.ndarray, reference: np.ndarray, predictions: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    # Fixed central crop chosen without inspecting reference or predictions.
    h, w = image.shape
    y, x = max(0, h // 2 - 192), max(0, w // 2 - 192)
    cut = np.s_[y:min(y + 384, h), x:min(x + 384, w)]
    panels = {"Author polygon reference": reference, **predictions}
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4 * (len(panels) + 1), 4.6))
    axes[0].imshow(_overlay(image[cut], np.zeros(image[cut].shape, dtype="int32")))
    axes[0].set_title("Raw (fixed central crop)")
    for ax, (name, labels) in zip(axes[1:], panels.items(), strict=True):
        ax.imshow(_overlay(image[cut], labels[cut]))
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(path.stem + " | FNC green, not the lab antibody panel", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_public_benchmark(
    manifest: Path, root: Path, output: Path, split: str, limit: int,
    models: tuple[str, ...], cellpose_python: Path | None,
) -> dict:
    """Run fixed configurations once on a reproducibly selected public subset."""
    if output.exists():
        raise FileExistsError(output)
    if (not models or len(set(models)) != len(models)
            or set(models) - {"watershed", "stardist", "cellpose"}):
        raise ValueError("select unique registered model names")
    if "cellpose" in models and (cellpose_python is None or not cellpose_python.is_file()):
        raise ValueError("Cellpose requires an isolated environment Python executable")
    data = json.loads(manifest.read_text())
    selected = select_samples(data["samples"], split, limit)
    # Check every selected source before spending inference time.
    for row in selected:
        load_fnc_sample(row, root)
    output.mkdir(parents=True)
    (output / "selection.json").write_text(json.dumps(selected, indent=2))
    manifest_hash = sha256(manifest)
    sd_model = None
    sd_info = None
    if "stardist" in models:
        import tensorflow as tf

        # Preserve GPU memory for the separately isolated Cellpose worker.
        tf.config.set_visible_devices([], "GPU")
        from microscopy_benchmark.pretrained import load_stardist_model

        sd_model = load_stardist_model()
        sd_info = {
            "model": "2D_versatile_fluo", "device": "CPU",
            "tensorflow_version": tf.__version__,
            "weights_sha256": sha256(Path(sd_model.logdir) / "weights_best.h5"),
        }
    rows = []
    all_cases = []
    for row in selected:
        image, reference, binary = load_fnc_sample(row, root)
        case = output / row["id"]
        case.mkdir()
        tifffile.imwrite(case / "native.tif", image)
        tifffile.imwrite(case / "author-instances.tif", reference)
        iio.imwrite(case / "author-binary.png", binary.astype("uint8") * 255)
        np.save(case / "input.npy", image)
        all_cases.append(case)
    worker_info = None
    if "cellpose" in models:
        cases_file = output / "cellpose-cases.json"
        cases_file.write_text(json.dumps([str(case.resolve()) for case in all_cases]))
        worker = Path(__file__).resolve().parents[2] / "scripts" / "cellpose_worker.py"
        with (output / "cellpose.log").open("w") as log:
            subprocess.run(
                [str(cellpose_python), str(worker), str(cases_file)],
                check=True, stdout=log, stderr=subprocess.STDOUT,
            )
        worker_info = json.loads((output / "cellpose-environment.json").read_text())
    for row, case in zip(selected, all_cases, strict=True):
        image, reference, binary = load_fnc_sample(row, root)
        predictions = {}
        for name in models:
            start = time.perf_counter()
            if name == "watershed":
                prediction = segment_baseline(image, BASELINE)
            elif name == "stardist":
                from microscopy_benchmark.pretrained import segment_stardist

                prediction = segment_stardist(image, STARDIST, sd_model)
            else:
                prediction = np.load(case / "cellpose.npy", allow_pickle=False)
            prediction = checked_prediction(prediction, image.shape)
            elapsed = time.perf_counter() - start
            if name == "cellpose":
                elapsed = worker_info["seconds_by_case"][case.name]
            predictions[name] = prediction
            tifffile.imwrite(case / f"{name}-labels.tif", prediction)
            rows.append({"sample": row["id"], "split": split, "model": name,
                         "seconds": elapsed, **score_prediction(reference, binary, prediction)})
            print(f"{row['id']} {name}: F1={rows[-1]['f1']:.3f}", flush=True)
        _figure(image, reference, predictions, case / f"{row['id']}.png")
    summaries = {}
    for name in models:
        group = [row for row in rows if row["model"] == name]
        summaries[name] = {
            **aggregate_metrics(group),
            "macro_author_binary_dice": float(np.mean([
                r["author_binary_dice"] for r in group])),
            "macro_author_binary_iou": float(np.mean([
                r["author_binary_iou"] for r in group])),
        }
    versioned_packages = ["numpy", "scikit-image"]
    if sd_info is not None:
        versioned_packages.append("stardist")
    summary = {
        "dataset": data["dataset"], "split": split, "selected_count": len(selected),
        "manifest_sha256": manifest_hash,
        "selection_policy": "sha256(fnc-v1-seed42:sample_id)",
        "scope": "Fixed pretrained/default configurations; no fitting or parameter search.",
        "limitations": ["Pretraining overlap unverified: not independent generalization evidence.",
                        "Published image split is not certified animal-disjoint.",
                        "FNC green cFOS widefield images differ from the lab confocal panel.",
                        "Instance scores: author polygons; earlier polygon wins overlap.",
                        "binary_* uses polygon union; author_binary_* uses supplied binary mask.",
                        "Subset scores do not describe all FNC images or lab accuracy."],
        "configuration": {"watershed": BASELINE.model_dump(), "stardist": STARDIST.model_dump(),
                          "cellpose": worker_info},
        "stardist_environment": sd_info,
        "versions": {name: importlib.metadata.version(name) for name in versioned_packages},
        "models": summaries,
    }
    with (output / "per-image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("trainval", "test"), default="test")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--models", nargs="+", default=["watershed", "stardist", "cellpose"])
    parser.add_argument("--cellpose-python", type=Path)
    args = parser.parse_args()
    run_public_benchmark(args.manifest, args.root, args.output, args.split,
                         args.limit, tuple(args.models), args.cellpose_python)


if __name__ == "__main__":
    main()
