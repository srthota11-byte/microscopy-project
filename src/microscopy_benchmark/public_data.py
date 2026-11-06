"""Import the public FNC v2 green collection without inventing instance labels."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from skimage.draw import polygon


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_fnc_archive(archive: Path, root: Path, expected_sha256: str) -> None:
    """Verify registered bytes and reject unsafe ZIP members before extraction."""
    if sha256(archive) != expected_sha256:
        raise ValueError("archive checksum mismatch")
    if (root / "green").exists():
        raise FileExistsError(root / "green")
    with zipfile.ZipFile(archive) as stream:
        for member in stream.infolist():
            target = (root / member.filename).resolve()
            allowed = (member.filename.startswith("green/")
                       or member.filename in {"README.md", "metadata_v2_g.xlsx"})
            if (not allowed
                    or not target.is_relative_to(root.resolve())
                    or "\\" in member.filename
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("unsafe archive member")
            if target.exists():
                raise FileExistsError(target)
        root.mkdir(parents=True, exist_ok=True)
        stream.extractall(root)


def rasterize_cells(parts: list, shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """One ID per author polygon; earlier polygons own overlapping pixels."""
    labels = np.zeros(shape, dtype=np.int32)
    overlap = np.zeros(shape, dtype=bool)
    for instance_id, part in enumerate(parts, 1):
        points = np.asarray(part, dtype=float)
        if points.size < 6 or points.size % 2 or not np.isfinite(points).all():
            raise ValueError("invalid cell polygon coordinates")
        points = points.reshape(-1, 2)
        area = abs(np.dot(points[:, 0], np.roll(points[:, 1], 1))
                   - np.dot(points[:, 1], np.roll(points[:, 0], 1))) / 2
        if area == 0:
            raise ValueError("degenerate cell polygon")
        rr, cc = polygon(points[:, 1], points[:, 0], shape=shape)
        occupied = labels[rr, cc] > 0
        overlap[rr[occupied], cc[occupied]] = True
        rr, cc = rr[~occupied], cc[~occupied]
        if not len(rr):
            raise ValueError("cell polygon has no visible pixels")
        labels[rr, cc] = instance_id
    return labels, int(overlap.sum())


def _filename(value: str) -> str:
    if not isinstance(value, str) or Path(value).name != value or "\\" in value:
        raise ValueError("unsafe image filename")
    if value in {"", ".", ".."}:
        raise ValueError("invalid image filename")
    return value


def read_green(path: Path) -> np.ndarray:
    """Retain native grayscale values, or explicitly take RGB's green channel."""
    source = iio.imread(path)
    if source.ndim == 3 and source.shape[-1] in {3, 4}:
        source = source[..., 1]
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError(f"requires finite 2D image: {path}")
    return source


def prepare_fnc(root: Path, output: Path) -> dict:
    """Audit existing extracted files; log absent image pairs explicitly."""
    if output.exists():
        raise FileExistsError(output)
    samples, excluded = [], []
    for split in ("trainval", "test"):
        folder = root / "green" / split
        coco_files = sorted((folder / "ground_truths" / "COCO").glob("*.json"))
        if not coco_files:
            continue
        if len(coco_files) != 1:
            raise ValueError(f"expected one COCO file for {split}")
        coco_path = coco_files[0]
        data = json.loads(coco_path.read_text())
        images = {}
        names = set()
        for item in data["images"]:
            name = _filename(item["file_name"])
            if item["id"] in images or name in names:
                raise ValueError("duplicate COCO image")
            images[item["id"]] = item
            names.add(name)
        seen = set()
        for annotation in data["annotations"]:
            image_id = annotation["image_id"]
            if image_id in seen:
                raise ValueError("duplicate image annotation")
            seen.add(image_id)
            item = images[image_id]
            name = item["file_name"]
            path = folder / "images" / name
            mask_path = folder / "ground_truths" / "masks" / name
            if not path.is_file():
                excluded.append({"split": split, "file": name, "reason": "missing_image"})
                continue
            if not mask_path.is_file():
                raise ValueError(f"missing binary mask for {path}")
            image = read_green(path)
            mask = iio.imread(mask_path)
            if mask.ndim == 3 and np.all(mask == mask[..., :1]):
                mask = mask[..., 0]
            shape = image.shape
            if mask.shape != shape or shape != (item["height"], item["width"]):
                raise ValueError(f"image/reference shape mismatch: {name}")
            labels, overlap = rasterize_cells(annotation["segmentation"], shape)
            paths = {"image": path, "binary": mask_path, "coco": coco_path}
            samples.append({
                "id": f"green-{split}-{Path(name).stem}", "split": split,
                "image_id": image_id, "shape": list(shape),
                "paths": {key: str(p.relative_to(root)) for key, p in paths.items()},
                "hashes": {key: sha256(p) for key, p in paths.items()},
                "reference_count": int(labels.max()), "overlap_pixels": overlap,
                "binary_polygon_disagreement_pixels": int(np.count_nonzero(
                    (labels > 0) != (mask > 0))),
            })
        for image_id in images.keys() - seen:
            excluded.append({"split": split, "file": images[image_id]["file_name"],
                             "reason": "missing_annotation"})
    if not samples:
        raise ValueError("no labeled FNC green samples found")
    payload = {
        "dataset": "FNC v2 green", "license": "CC-BY-4.0",
        "target": "cFOS-positive neuronal nuclei; not all DAPI nuclei",
        "modality": "widefield fluorescence, Nikon Eclipse 80i; not confocal",
        "source": "https://amsacta.unibo.it/id/eprint/7347/",
        "input_policy": "native grayscale, or RGB green channel; no resizing",
        "instance_policy": "author COCO polygons; earlier polygon owns overlaps",
        "pretraining_overlap": "unverified; descriptive comparison only",
        "samples": samples, "excluded": excluded,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    return payload


def load_fnc_sample(row: dict, root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = {}
    for key, relative in row["paths"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("source path escapes dataset root")
        if sha256(path) != row["hashes"][key]:
            raise ValueError(f"source hash changed: {path}")
        paths[key] = path
    image = read_green(paths["image"])
    data = json.loads(paths["coco"].read_text())
    annotations = [a for a in data["annotations"] if a["image_id"] == row["image_id"]]
    if len(annotations) != 1:
        raise ValueError("expected exactly one annotation for sample")
    labels, _ = rasterize_cells(annotations[0]["segmentation"], image.shape)
    binary = iio.imread(paths["binary"])
    if binary.ndim == 3 and np.all(binary == binary[..., :1]):
        binary = binary[..., 0]
    if binary.shape != image.shape or list(image.shape) != row["shape"]:
        raise ValueError("source shape changed")
    return image, labels, binary > 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--source-config", type=Path, default=Path("configs/fnc-green.json"))
    args = parser.parse_args()
    if args.archive:
        settings = json.loads(args.source_config.read_text())
        extract_fnc_archive(args.archive, args.root, settings["expected_sha256"])
    result = prepare_fnc(args.root, args.output)
    print(f"Imported {len(result['samples'])} samples; excluded {len(result['excluded'])}")
