"""Public target-matched data preparation with explicit reference semantics."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import tifffile
from roifile import ImagejRoi

from microscopy_benchmark.public_data import sha256


def crop_bounds(name: str) -> list[int]:
    match = re.search(r"-x(\d+)_y(\d+)_w(\d+)_h(\d+)", name)
    if not match:
        raise ValueError(f"missing crop coordinates: {name}")
    result = list(map(int, match.groups()))
    if min(result[2:]) < 1:
        raise ValueError("empty crop")
    return result


def _overlap(a: dict, b: dict) -> bool:
    x, y, w, h = a["bounds"]
    xx, yy, ww, hh = b["bounds"]
    return x < xx + ww and xx < x + w and y < yy + hh and yy < y + h


def reserve_dapi_splits(rows: list[dict], validation_count: int = 4) -> tuple[list, list]:
    """Reserve by identity, removing train/test pixel and spatial overlap first."""
    if validation_count < 1 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("requires unique sample identities and positive validation size")
    test = [dict(row, split="test") for row in rows if row["original_split"] == "testset"]
    if any(row["original_split"] not in {"testset", "trainset"} for row in rows):
        raise ValueError("unknown published split")
    candidates = [row for row in rows if row["original_split"] == "trainset"]
    candidates.sort(key=lambda row: hashlib.sha256(f"csrefiner-42:{row['id']}".encode()).digest())
    eligible, excluded = [], []
    for row in candidates:
        reason = None
        if any(_overlap(row, other) for other in test):
            reason = "test_coordinate_overlap"
        elif any(row["pixel_sha256"] == other["pixel_sha256"] for other in test):
            reason = "test_pixel_duplicate"
        elif any(_overlap(row, other) or row["pixel_sha256"] == other["pixel_sha256"]
                 for other in eligible):
            reason = "duplicate_or_overlapping_training_crop"
        if reason:
            excluded.append({"id": row["id"], "reason": reason})
        else:
            eligible.append(row)
    if len(eligible) <= validation_count:
        raise ValueError("insufficient disjoint training data after evaluation exclusions")
    selected = [dict(row, split="validation" if i < validation_count else "train")
                for i, row in enumerate(eligible)]
    return selected + test, excluded


def prepare_csrefiner(root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for split in ("trainset", "testset"):
        images = sorted((root / "Z96512T5" / split / "image").glob("*-img.tif"))
        if not images:
            raise ValueError(f"missing images in {split}")
        for path in images:
            stem = path.name.removesuffix("-img.tif")
            kind = "instance_gt" if split == "trainset" else "semantic_gt"
            mask_path = path.parent.parent / kind / f"{stem}-mask.tif"
            image = tifffile.imread(path)
            mask = tifffile.imread(mask_path)
            if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all():
                raise ValueError(f"invalid image/reference shape or intensity: {path}")
            if not np.issubdtype(mask.dtype, np.integer) or np.any(mask < 0):
                raise ValueError(f"invalid labels: {mask_path}")
            bounds = crop_bounds(stem)
            if image.shape != (bounds[3], bounds[2]):
                raise ValueError(f"crop dimensions disagree with native image: {path}")
            if split == "testset" and not set(np.unique(mask)).issubset({0, 1, 255}):
                raise ValueError("official test references must be binary")
            pixel_hash = hashlib.sha256(
                f"{image.dtype}:{image.shape}:".encode() + image.tobytes()
            ).hexdigest()
            rows.append({
                "id": f"{split}-{stem}", "original_split": split, "bounds": bounds,
                "image": str(path.relative_to(root)), "mask": str(mask_path.relative_to(root)),
                "image_sha256": sha256(path), "mask_sha256": sha256(mask_path),
                "pixel_sha256": pixel_hash, "shape": list(image.shape),
                "reference_type": "instances" if split == "trainset" else "foreground",
                "reference_count": int(np.unique(mask[mask > 0]).size) if split == "trainset"
                else None,
            })
    selected, excluded = reserve_dapi_splits(rows)
    payload = {
        "dataset": "CSRefiner v2 Z96512T5", "source": "https://zenodo.org/records/17710903",
        "license": "CC0", "samples": selected, "excluded": excluded,
        "split_policy": "test first; exclude train overlaps/duplicates; 4 hash-selected validation",
        "limitations": ["single FFPE section; not independent animals or lab confocal validation",
                        "pretraining overlap unknown; test foreground labels only"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    return payload


def read_target_sample(row: dict, root: Path) -> tuple[np.ndarray, np.ndarray]:
    paths = []
    for key in ("image", "mask"):
        path = (root / row[key]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != row[f"{key}_sha256"]:
            raise ValueError("dataset source path/hash mismatch")
        paths.append(path)
    image, mask = (tifffile.imread(path) for path in paths)
    if list(image.shape) != row["shape"] or mask.shape != image.shape:
        raise ValueError("dataset shape mismatch")
    return image, mask


def prepare_acct(root: Path, output: Path) -> dict:
    """Pair each human multipoint ROI with its exact primary acquisition plane."""
    if output.exists():
        raise FileExistsError(output)
    samples = []
    seen_fields = set()
    for path in sorted((root / "Validation_Hand_Counts").glob("*.roi")):
        match = re.match(r"(BKO-\d+-S\d+-Iba-Syn-Cortex-10x-F\d+)[a-z]+_XY", path.stem)
        if not match or match[1] in seen_fields:
            raise ValueError("ambiguous or duplicate ACCT field identity")
        field = match[1]
        seen_fields.add(field)
        images = list((root / "Validation_data").glob(path.stem + ".*png"))
        if len(images) != 1:
            raise ValueError(f"requires one exact primary image for {path.name}")
        image_path = images[0]
        image = iio.imread(image_path)
        if image.ndim != 2:
            raise ValueError("ACCT primary plane must be grayscale")
        points = np.asarray(ImagejRoi.fromfile(path).coordinates(), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points[:, 0] >= image.shape[1])
                or np.any(points[:, 1] >= image.shape[0])):
            raise ValueError("human points are outside the cropped primary image")
        siblings = [p for p in (root / "Validation_data").glob(field + "*")
                    if p != image_path]
        samples.append({
            "id": field, "image": str(image_path.relative_to(root)),
            "roi": str(path.relative_to(root)), "points_xy": points.tolist(),
            "reference_count": len(points), "shape": list(image.shape),
            "image_sha256": sha256(image_path), "roi_sha256": sha256(path),
            "auxiliary_planes": [str(p.relative_to(root)) for p in sorted(siblings)],
        })
    if not samples:
        raise ValueError("no human point-labeled fields found")
    result = {
        "dataset": "ACCT mouse Iba1 human field counts", "samples": samples,
        "reference_type": "human points, not boundaries",
        "policy": "one exact ROI-named primary plane per field; no best-plane selection",
        "limitations": ["human observers could consult additional focal planes",
                        "10x processed fluorescence images, not lab confocal stacks"],
    }
    output.write_text(json.dumps(result, indent=2))
    return result
