"""Prepare held-out AT8 inputs and compare model and threshold overlays."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from microscopy_benchmark.detection import detect_signal, validate_reference
from microscopy_benchmark.panels import MarkerSettings, display_scale


def prepare_test(root):
    patches = sorted((root / "test").glob("*.npz"))
    if not patches or {p.name.split("-")[0] for p in patches} != {"2399"}:
        raise ValueError("Expected only the reserved donor 2399")
    inputs = root / "inference-inputs"
    inputs.mkdir(exist_ok=True)
    for path in patches:
        with np.load(path, allow_pickle=False) as pair:
            np.save(inputs / f"human-{path.stem}.npy", pair["image"], allow_pickle=False)


def overlay(image, baseline, candidate, reference, identifier):
    gray = (display_scale(image, 1, 99.8) * 255).astype(np.uint8)
    panels = [("AT8 signal", None), ("App threshold", baseline), ("Trained AT8", candidate)]
    if reference is not None:
        panels.append(("Author mask", reference))
    height, width = image.shape
    scale = max(1, 150 // width)
    output = Image.new("RGB", (width * scale * len(panels), height * scale + 52), "#151922")
    draw = ImageDraw.Draw(output)
    draw.text((5, 5), identifier, fill="white")
    for index, (title, mask) in enumerate(panels):
        rgb = np.repeat(gray[..., None], 3, axis=2)
        if mask is not None:
            tint = np.array((255, 85, 200), dtype=np.uint8)
            rgb[mask] = 0.75 * rgb[mask] + 0.25 * tint
            rgb[find_boundaries(mask, mode="inner")] = tint
        panel = Image.fromarray(rgb).resize(
            (width * scale, height * scale), Image.Resampling.NEAREST
        )
        output.paste(panel, (index * width * scale, 52))
        draw.text((index * width * scale + 5, 28), title, fill="white")
    return output


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    inputs = sorted((root / "inference-inputs").glob("*.npy"))
    overlays = root / "overlays"
    overlays.mkdir(exist_ok=True)
    mouse, human = [], []
    for path in inputs:
        image = np.load(path, allow_pickle=False)
        trained = np.load(root / "predictions" / path.name, allow_pickle=False)
        if trained.dtype != bool or trained.shape != image.shape:
            raise ValueError(f"Invalid candidate mask for {path.name}")
        baseline = detect_signal(image, np.ones(image.shape, bool), MarkerSettings())[0] > 0
        row = {
            "image": path.stem,
            "pixels": image.size,
            "threshold_foreground_fraction": float(baseline.mean()),
            "trained_foreground_fraction": float(trained.mean()),
        }
        reference = None
        if path.stem.startswith("human-"):
            with np.load(root / "test" / f"{path.stem.removeprefix('human-')}.npz") as pair:
                reference = pair["mask"]
                if not np.array_equal(image, pair["image"]):
                    raise ValueError(f"Held-out input changed for {path.name}")
            row["reference_foreground_fraction"] = float(reference.mean())
            for name, mask in (("threshold", baseline), ("trained", trained)):
                metrics = validate_reference(reference, mask.astype(np.uint8), kind="foreground")
                row[f"{name}_dice"] = metrics["binary_dice"]
                row[f"{name}_iou"] = metrics["binary_iou"]
            human.append(row)
        elif path.stem.startswith("mouse-"):
            mouse.append(row)
        else:
            raise ValueError(f"Unexpected image source {path.name}")
        overlay(image, baseline, trained, reference, path.stem).save(overlays / f"{path.stem}.png")
    if len(mouse) != 26 or not human:
        raise ValueError("Expected all 26 mouse images and held-out human patches")
    write_table(root / "mouse-signal-fractions.csv", mouse)
    write_table(root / "human-holdout.csv", human)
    positive = [row for row in human if row["reference_foreground_fraction"] > 0]
    if not positive:
        raise ValueError("No foreground-positive held-out patches")
    summary = {
        "scope": "agreement with author-generated masks on one held-out human donor",
        "test_patches": len(human),
        "positive_test_patches": len(positive),
        "mouse_images": len(mouse),
        "mouse_reference_labels": False,
        "checkpoint_sha256": hashlib.sha256((root / "at8-pretrained.pt").read_bytes()).hexdigest(),
        "macro": {
            metric: float(np.mean([row[metric] for row in human]))
            for metric in ("threshold_dice", "trained_dice", "threshold_iou", "trained_iou")
        },
        "macro_positive_patches": {
            metric: float(np.mean([row[metric] for row in positive]))
            for metric in ("threshold_dice", "trained_dice", "threshold_iou", "trained_iou")
        },
    }
    (root / "comparison-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with ZipFile(root / "mouse-overlays.zip", "w", ZIP_DEFLATED) as archive:
        for row in mouse:
            file = overlays / f"{row['image']}.png"
            archive.write(file, file.name)
        file = root / "mouse-signal-fractions.csv"
        archive.write(file, file.name)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare-test", "report"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare-test":
        prepare_test(args.root)
    else:
        report(args.root)


if __name__ == "__main__":
    main()
