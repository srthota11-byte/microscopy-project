import json

import numpy as np
import pytest
import tifffile

from microscopy_benchmark.annotation import apply_edit, save_annotation


def test_merge_delete_and_polygon_preserve_original():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[2:6, 2:6] = 1
    labels[2:6, 8:12] = 2
    before = labels.copy()
    merged = apply_edit(labels, {"tool": "merge", "points": [[3, 3], [9, 3]]})
    assert merged[3, 3] == merged[3, 9] > 0
    np.testing.assert_array_equal(labels, before)
    deleted = apply_edit(merged, {"tool": "delete", "points": [[3, 3]]})
    assert not deleted.any()
    added = apply_edit(deleted, {"tool": "add", "points": [[2, 2], [6, 2], [6, 6], [2, 6]]})
    assert added[4, 4] > 0
    with pytest.raises(ValueError, match="overlap"):
        apply_edit(added, {"tool": "add", "points": [[3, 3], [7, 3], [7, 7], [3, 7]]})


def test_split_keeps_foreground_and_creates_two_instances():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[3:16, 3:16] = 1
    split = apply_edit(labels, {"tool": "split", "points": [[9, 1], [9, 18]]})
    assert set(np.unique(split)) == {0, 1, 2}
    np.testing.assert_array_equal(split > 0, labels > 0)
    with pytest.raises(ValueError):
        apply_edit(labels, {"tool": "split", "points": [[4, 4], [5, 5]]})


def test_redraw_replaces_only_selected_instance_and_rejects_outside_points():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[2:5, 2:5] = 1
    labels[12:15, 12:15] = 2
    edited = apply_edit(
        labels, {"tool": "redraw", "label_id": 1, "points": [[1, 1], [6, 1], [6, 6], [1, 6]]}
    )
    assert edited[1, 1] == 1
    assert np.count_nonzero(edited == 2) == 9
    assert np.count_nonzero(labels == 1) == 9
    with pytest.raises(ValueError, match="inside"):
        apply_edit(labels, {"tool": "delete", "points": [[100, 100]]})


def test_annotation_export_requires_review_and_preserves_native_crop(tmp_path):
    image = np.arange(100, dtype=np.uint16).reshape(10, 10)
    labels = np.zeros((10, 10), dtype=np.int32)
    labels[2:5, 2:5] = 1
    metadata = {
        "source": "input.nd2",
        "source_sha256": "abc",
        "selection": {"z": 3},
        "crop": {"x0": 20, "y0": 30, "x1": 30, "y1": 40},
        "reviewer": "user",
        "mouse_id": "mouse-1",
        "partition": "development",
        "reviewed": True,
    }
    out = save_annotation(image, labels, metadata, tmp_path / "annotations", edits=[])
    np.testing.assert_array_equal(tifffile.imread(out / "image.tif"), image)
    np.testing.assert_array_equal(tifffile.imread(out / "labels.tif"), labels)
    assert json.loads((out / "case.json").read_text())["mouse_id"] == "mouse-1"
    with pytest.raises(ValueError, match="review"):
        save_annotation(
            image, labels, {**metadata, "reviewed": False}, tmp_path / "annotations", edits=[]
        )
    with pytest.raises(ValueError, match="partition"):
        save_annotation(
            image, labels, {**metadata, "partition": "test"}, tmp_path / "annotations", edits=[]
        )
