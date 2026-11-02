import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from microscopy_benchmark.overlap import audit_overlap


@pytest.mark.parametrize(
    ("variant", "method", "status"),
    [
        ("exact", "exact_file_sha256", "confirmed"),
        ("reencoded", "decoded_array_sha256", "confirmed"),
        ("scaled", "normalized_similarity_candidate", "candidate_unverified"),
        ("shape", None, "no_match"),
    ],
)
def test_audit_match_evidence_and_cohorts(tmp_path: Path, variant, method, status) -> None:
    root = tmp_path / "prepared"
    root.mkdir()
    audit_root = tmp_path / "audit"
    target = audit_root / "source" / "images"
    target.mkdir(parents=True)
    image = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    source = root / "query.tif"
    tifffile.imwrite(source, image)
    destination = target / "source.tif"
    if variant == "exact":
        destination.write_bytes(source.read_bytes())
    else:
        candidate = image * 2 + 100 if variant == "scaled" else image
        if variant == "shape":
            candidate = candidate[:16]
        tifffile.imwrite(destination, candidate, description="different encoding")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"image_root": str(root), "images": [
        {"image_id": "query", "image_path": "query.tif", "official_split": "test"}
    ]}))
    output = tmp_path / "overlap.json"

    assert audit_overlap(manifest, audit_root, output) == output
    first = output.read_bytes()
    audit_overlap(manifest, audit_root, output)
    assert output.read_bytes() == first
    report = json.loads(first)
    assert report["similarity_thresholds"] == {"pearson": 0.999, "ssim": 0.99}
    row = report["images"][0]
    assert row["overlap_status"] == status
    assert row["complete_test"] is True
    assert row["primary_non_overlap"] is (status != "confirmed")
    assert row["overlap_subset"] is (status == "confirmed")
    if method:
        match = row["matches"][0]
        assert match["method"] == method
        assert match["bbbc038_image_id"] == "source"
        assert len(match["query_file_sha256"]) == 64
        assert len(match["candidate_array_sha256"]) == 64
        assert match["status"] == status
        if variant == "scaled":
            assert match["pearson"] >= 0.999
            assert match["ssim"] >= 0.99
    else:
        assert row["matches"] == []
