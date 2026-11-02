import io

import numpy as np
import pytest
import tifffile
from PIL import Image

from microscopy_benchmark.app_logic import analyze_upload, export_label_mask
from microscopy_benchmark.config import BaselineConfig


def test_upload_counts_and_export_match_without_reference(tmp_path):
    image = np.zeros((32, 32), dtype=np.uint16)
    image[10:20, 10:20] = 60000
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, image)
    result = analyze_upload(path, baseline_config=BaselineConfig(
        threshold_method="global_otsu", min_object_size=16, marker_min_distance=5
    ))
    labels = tifffile.imread(io.BytesIO(result["baseline"]["mask_bytes"]))
    assert labels.dtype == np.int32
    assert result["baseline"]["count"] == len(np.unique(labels[labels > 0])) == 1
    assert result["baseline"]["metrics"] is None
    assert result["status"] == "exploratory"


def test_mask_bytes_preserve_integer_labels():
    labels = np.array([[0, 70000], [2, 2]], dtype=np.int32)
    np.testing.assert_array_equal(tifffile.imread(io.BytesIO(export_label_mask(labels))), labels)


def test_rgb_requires_channel_and_stack_is_rejected(tmp_path):
    rgb = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(rgb)
    with pytest.raises(ValueError):
        analyze_upload(rgb)
    assert analyze_upload(rgb, channel=1)["image"].shape == (16, 16)
    stack = tmp_path / "stack.tif"
    tifffile.imwrite(stack, np.zeros((5, 16, 16), dtype=np.uint16), photometric="minisblack")
    with pytest.raises(ValueError):
        analyze_upload(stack)


def test_jpeg_is_exploratory_only(tmp_path):
    path = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(path)
    with pytest.warns(UserWarning, match="lossy"):
        result = analyze_upload(path)
    assert result["benchmark_eligible"] is False


def test_frozen_output_is_read_only(tmp_path):
    with pytest.raises(ValueError, match="read.only"):
        analyze_upload(tmp_path / "missing.tif", output_directory=tmp_path / "frozen")
