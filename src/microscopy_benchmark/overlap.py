"""Evidence-based audit of BBBC039 against the StarDist training source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from microscopy_benchmark.io import load_image
from microscopy_benchmark.provenance import write_json_atomic


def _array_hash(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([array.dtype.str, list(array.shape)]).encode("utf-8"))
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _record(path: Path) -> dict:
    array = load_image(path, benchmark=True).array
    return {
        "array": array,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "array_sha256": _array_hash(array),
    }


def _scaled(array: np.ndarray) -> np.ndarray:
    value = array.astype(np.float64, copy=True)
    low, high = np.percentile(value, (1.0, 99.0))
    return np.clip((value - low) / (high - low), 0, 1) if high > low else value * 0


def audit_overlap(bbbc039_manifest: Path, bbbc038_root: Path, output: Path) -> Path:
    """Write deterministic match evidence and official-test cohort membership."""
    manifest_path = Path(bbbc039_manifest)
    manifest = json.loads(manifest_path.read_text("utf-8"))
    root = Path(manifest.get(
        "image_root", manifest_path.parents[2] / "prepared" / "BBBC039"
    )).resolve()
    candidates = []
    for path in sorted(Path(bbbc038_root).rglob("*")):
        if path.is_file() and path.parent.name == "images":
            candidates.append((path.parent.parent.name, path, _record(path)))
    if not candidates:
        raise ValueError("BBBC038 root contains no stage1_train */images/* files")
    rows = []
    for row in sorted(manifest["images"], key=lambda item: item["image_id"]):
        path = (root / row["image_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("manifest image path escapes image root")
        query = _record(path)
        matches = []
        for image_id, candidate_path, candidate in candidates:
            if query["array"].shape != candidate["array"].shape:
                continue
            method = None
            scores = {}
            if query["file_sha256"] == candidate["file_sha256"]:
                method = "exact_file_sha256"
            elif query["array_sha256"] == candidate["array_sha256"]:
                method = "decoded_array_sha256"
            else:
                left, right = _scaled(query["array"]), _scaled(candidate["array"])
                if min(left.shape) < 3 or left.std() == 0 or right.std() == 0:
                    continue
                pearson = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
                window = min(7, min(left.shape))
                window -= 1 - window % 2
                ssim = float(structural_similarity(left, right, data_range=1.0, win_size=window))
                if pearson >= 0.999 and ssim >= 0.99:
                    method = "normalized_similarity_candidate"
                    scores = {"pearson": pearson, "ssim": ssim}
            if method:
                matches.append({
                    "method": method,
                    "bbbc038_image_id": image_id,
                    "candidate_path": candidate_path.relative_to(bbbc038_root).as_posix(),
                    "query_file_sha256": query["file_sha256"],
                    "candidate_file_sha256": candidate["file_sha256"],
                    "query_array_sha256": query["array_sha256"],
                    "candidate_array_sha256": candidate["array_sha256"],
                    "status": "candidate_unverified" if scores else "confirmed",
                    **scores,
                })
        confirmed = any(match["status"] == "confirmed" for match in matches)
        official_test = row["official_split"] == "test"
        rows.append({
            **row,
            "matches": matches,
            "overlap_status": "confirmed" if confirmed else (
                "candidate_unverified" if matches else "no_match"
            ),
            "complete_test": official_test,
            "primary_non_overlap": official_test and not confirmed,
            "overlap_subset": official_test and confirmed,
        })
    write_json_atomic(output, {
        "schema_version": 1,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "similarity_thresholds": {"pearson": 0.999, "ssim": 0.99},
        "normalization_percentiles": [1.0, 99.0],
        "images": rows,
    })
    return output
