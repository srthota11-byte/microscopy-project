from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from microscopy_benchmark.io import (
    decode_bbbc039_mask,
    load_image,
    validate_image_mask_pair,
)


def test_load_image_preserves_uint16_tiff_values(tmp_path: Path) -> None:
    source = np.array([[0, 1, 1024], [4096, 32768, 65535]], dtype=np.uint16)
    path = tmp_path / "field.tif"
    tifffile.imwrite(path, source)

    loaded = load_image(path)

    assert loaded.array.dtype == np.uint16
    np.testing.assert_array_equal(loaded.array, source)
    assert loaded.metadata == {
        "source_format": "tiff",
        "shape": (2, 3),
        "dtype": "uint16",
        "selected_channel": None,
        "lossy": False,
    }


def test_load_image_rejects_multi_page_tiff(tmp_path: Path) -> None:
    path = tmp_path / "pages.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((4, 5), dtype=np.uint16))
        writer.write(np.ones((4, 5), dtype=np.uint16))

    with pytest.raises(ValueError, match="multi-page TIFF"):
        load_image(path)


@pytest.mark.parametrize("axes", ["ZYX", "TYX"])
def test_load_image_rejects_stacks_before_squeezing(tmp_path: Path, axes: str) -> None:
    path = tmp_path / f"{axes}.ome.tif"
    tifffile.imwrite(path, np.zeros((2, 4, 5), dtype=np.uint16), metadata={"axes": axes})

    with pytest.raises(ValueError, match="unsupported TIFF axes"):
        load_image(path)


def test_load_image_rejects_rgb_without_explicit_channel(tmp_path: Path) -> None:
    path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8), mode="RGB").save(path)

    with pytest.raises(ValueError, match="explicit channel"):
        load_image(path)


def test_load_image_selects_requested_rgba_channel(tmp_path: Path) -> None:
    source = np.zeros((3, 4, 4), dtype=np.uint8)
    source[..., 2] = np.arange(12, dtype=np.uint8).reshape(3, 4)
    source[..., 3] = 255
    path = tmp_path / "rgba.png"
    Image.fromarray(source, mode="RGBA").save(path)

    loaded = load_image(path, channel=2)

    np.testing.assert_array_equal(loaded.array, source[..., 2])
    assert loaded.metadata["selected_channel"] == 2
    assert loaded.metadata["shape"] == (3, 4)


def test_load_image_warns_for_exploratory_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "lossy.jpg"
    Image.fromarray(np.full((4, 5), 127, dtype=np.uint8), mode="L").save(path)

    with pytest.warns(UserWarning, match="lossy"):
        loaded = load_image(path)

    assert loaded.metadata["lossy"] is True
    assert loaded.metadata["source_format"] == "jpeg"


def test_load_image_rejects_jpeg_for_benchmark(tmp_path: Path) -> None:
    path = tmp_path / "lossy.jpeg"
    Image.fromarray(np.full((4, 5), 127, dtype=np.uint8), mode="L").save(path)

    with pytest.raises(ValueError, match="not eligible for benchmark"):
        load_image(path, benchmark=True)


def test_decode_bbbc039_mask_separates_reused_colors_and_touching_instances(tmp_path: Path) -> None:
    black = (0, 0, 0)
    red = (200, 0, 0)
    other = (150, 0, 0)
    colors = np.array(
        [
            [black, red, red, other, black, red],
            [black, red, black, other, black, red],
        ],
        dtype=np.uint8,
    )
    path = tmp_path / "mask.png"
    Image.fromarray(colors, mode="RGB").save(path)

    labels = decode_bbbc039_mask(path)

    expected = np.array([[0, 1, 1, 2, 0, 3], [0, 1, 0, 2, 0, 3]], dtype=np.int32)
    np.testing.assert_array_equal(labels, expected)
    assert labels.dtype == np.int32


def test_validate_image_mask_pair_rejects_unequal_shapes() -> None:
    image = np.zeros((4, 5), dtype=np.uint16)
    mask = np.zeros((5, 4), dtype=np.int32)

    with pytest.raises(ValueError, match=r"image shape \(4, 5\).*mask shape \(5, 4\)"):
        validate_image_mask_pair(image, mask)
