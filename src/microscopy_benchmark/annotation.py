"""Non-destructive instance-mask corrections and reviewed crop exports."""

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.draw import line, polygon


def apply_edit(labels, event):
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("editor requires nonnegative integer instance labels")
    points = np.asarray(event.get("points", []), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("select points on the crop first")
    if (
        np.any(points < 0)
        or np.any(points[:, 0] >= labels.shape[1])
        or np.any(points[:, 1] >= labels.shape[0])
    ):
        raise ValueError("edit points must remain inside the crop")
    result = labels.astype(np.int32, copy=True)
    xy = np.rint(points).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, labels.shape[1] - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, labels.shape[0] - 1)
    ids = np.unique(labels[xy[:, 1], xy[:, 0]])
    ids = ids[ids > 0]
    tool = event.get("tool")
    if tool == "delete":
        if len(ids) != 1:
            raise ValueError("click exactly one detected object to delete")
        result[result == ids[0]] = 0
    elif tool == "merge":
        if len(ids) < 2:
            raise ValueError("click at least two different detected objects")
        result[np.isin(result, ids)] = ids[0]
    elif tool in {"add", "redraw"}:
        if len(points) < 3:
            raise ValueError("outline at least three polygon vertices")
        rows, columns = polygon(points[:, 1], points[:, 0], shape=labels.shape)
        if len(rows) < 3:
            raise ValueError("polygon has no usable area")
        selected = int(event.get("label_id", 0)) if tool == "redraw" else 0
        if tool == "redraw" and (selected <= 0 or not np.any(labels == selected)):
            raise ValueError("choose an existing label ID to redraw")
        overlaps = np.unique(labels[rows, columns])
        if any(value not in {0, selected} for value in overlaps):
            raise ValueError("polygon overlaps another object; merge/delete it first")
        if selected:
            result[result == selected] = 0
        else:
            selected = int(result.max()) + 1
        result[rows, columns] = selected
    elif tool == "split":
        if len(points) < 2:
            raise ValueError("draw a line across exactly one object, extending past its boundaries")
        cut = np.zeros(labels.shape, bool)
        for first, second in zip(xy[:-1], xy[1:], strict=True):
            rows, columns = line(first[1], first[0], second[1], second[0])
            cut[rows, columns] = True
        # Include objects crossed between endpoints (not only sampled vertices).
        crossed = np.unique(labels[cut])
        crossed = crossed[crossed > 0]
        if len(crossed) != 1:
            raise ValueError("split line must cross exactly one object")
        selected = crossed[0]
        foreground = labels == selected
        components, count = ndi.label(foreground & ~cut)
        if count < 2:
            raise ValueError(
                "split line does not divide the object; extend it past both boundaries"
            )
        nearest = ndi.distance_transform_edt(
            components == 0, return_distances=False, return_indices=True
        )
        filled = components[tuple(nearest)]
        next_id = int(result.max())
        for component in range(1, count + 1):
            target = int(selected) if component == 1 else next_id + component - 1
            result[foreground & (filled == component)] = target
    else:
        raise ValueError("unknown annotation tool")
    return result


def save_annotation(image, labels, metadata, output_root, *, edits):
    image, labels = np.asarray(image), np.asarray(labels)
    if (
        image.ndim != 2
        or image.shape != labels.shape
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any(labels < 0)
    ):
        raise ValueError("native crop and integer reference labels must have matching 2D shape")
    if not metadata.get("reviewed") or not str(metadata.get("reviewer", "")).strip():
        raise ValueError("review the entire crop and enter your reviewer name before saving")
    if not str(metadata.get("mouse_id", "")).strip():
        raise ValueError("mouse ID is required to keep related images in one data partition")
    if metadata.get("partition") not in {"development", "validation", "test"}:
        raise ValueError("choose development, validation or test partition")
    root = Path(output_root).resolve()
    if "frozen" in {part.lower() for part in root.parts}:
        raise ValueError("annotation exports cannot overwrite frozen results")
    for existing in root.glob("*/case.json"):
        old = json.loads(existing.read_text("utf-8"))
        if (
            old.get("mouse_id") == metadata["mouse_id"]
            and old.get("partition") != metadata["partition"]
        ):
            raise ValueError("this mouse already belongs to a different partition")
    destination = root / f"annotation-{uuid.uuid4().hex}"
    destination.mkdir(parents=True, exist_ok=False)
    tifffile.imwrite(destination / "image.tif", image)
    tifffile.imwrite(destination / "labels.tif", labels.astype(np.int32))
    payload = {
        **metadata,
        "status": "user_reviewed_annotation",
        "edits": edits,
        "image_sha256": hashlib.sha256((destination / "image.tif").read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256((destination / "labels.tif").read_bytes()).hexdigest(),
    }
    (destination / "case.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination
