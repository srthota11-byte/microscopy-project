"""Strict scientific image and manual-reference mask loading."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

_TIFF_SUFFIXES = {".tif", ".tiff"}
_PNG_SUFFIXES = {".png"}
_JPEG_SUFFIXES = {".jpg", ".jpeg"}


@dataclass(frozen=True)
class LoadedImage:
    array: np.ndarray
    metadata: Mapping[str, object]


def load_image(
    path: Path, *, channel: int | None = None, benchmark: bool = False
) -> LoadedImage:
    """Load one supported image without rescaling or changing its precision."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix in _TIFF_SUFFIXES:
        array, is_color = _load_tiff(path)
        source_format = "tiff"
        lossy = False
    elif suffix in _PNG_SUFFIXES | _JPEG_SUFFIXES:
        array, is_color = _load_display_image(path)
        source_format = "jpeg" if suffix in _JPEG_SUFFIXES else "png"
        lossy = source_format == "jpeg"
        if lossy and benchmark:
            raise ValueError("JPEG is lossy and not eligible for benchmark analysis")
        if lossy:
            warnings.warn(
                "JPEG is a lossy format and is accepted for exploratory inspection only",
                UserWarning,
                stacklevel=2,
            )
    else:
        raise ValueError(f"Unsupported image format: {suffix or '<none>'}")

    selected = _select_2d_channel(array, is_color=is_color, channel=channel)
    return LoadedImage(
        array=selected,
        metadata={
            "source_format": source_format,
            "shape": tuple(int(size) for size in selected.shape),
            "dtype": str(selected.dtype),
            "selected_channel": channel,
            "lossy": lossy,
        },
    )


def decode_bbbc039_mask(path: Path) -> np.ndarray:
    """Decode BBBC039 RGB colors into deterministic consecutive instance IDs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        colors = np.asarray(image.convert("RGB"), dtype=np.uint8)

    flat_colors = colors.reshape(-1, 3)
    unique_colors, inverse = np.unique(flat_colors, axis=0, return_inverse=True)
    foreground = np.any(unique_colors != 0, axis=1)
    color_labels = np.zeros(len(unique_colors), dtype=np.int32)
    color_labels[foreground] = np.arange(1, int(foreground.sum()) + 1, dtype=np.int32)
    return color_labels[inverse].reshape(colors.shape[:2])


def validate_image_mask_pair(image: np.ndarray, mask: np.ndarray) -> None:
    """Reject arrays that cannot form one 2D benchmark record."""
    if image.ndim != 2 or mask.ndim != 2:
        raise ValueError(
            f"image and mask must both be 2D; received {image.ndim}D and {mask.ndim}D"
        )
    if image.shape != mask.shape:
        raise ValueError(f"image shape {image.shape} does not match mask shape {mask.shape}")


def _load_tiff(path: Path) -> tuple[np.ndarray, bool]:
    with tifffile.TiffFile(path) as tif:
        if not tif.series:
            raise ValueError(f"TIFF has no readable image series: {path}")
        series = tif.series[0]
        axes = series.axes
        if axes not in {"YX", "YXS", "YXC"}:
            raise ValueError(f"unsupported TIFF axes {axes!r}; expected one 2D image")
        if len(tif.pages) != 1:
            raise ValueError("multi-page TIFF is not supported; provide one 2D field")
        array = series.asarray()
    is_color = axes in {"YXS", "YXC"} and array.ndim == 3 and array.shape[-1] in {3, 4}
    return array, is_color


def _load_display_image(path: Path) -> tuple[np.ndarray, bool]:
    with Image.open(path) as image:
        mode = image.mode
        array = np.asarray(image)
    return array, mode in {"RGB", "RGBA"}


def _select_2d_channel(
    array: np.ndarray, *, is_color: bool, channel: int | None
) -> np.ndarray:
    if array.ndim == 2:
        if channel is not None:
            raise ValueError("channel selection is only valid for RGB/RGBA images")
        return array

    if not is_color:
        raise ValueError(f"unsupported {array.ndim}D image; expected exactly two dimensions")
    if channel is None:
        raise ValueError("RGB/RGBA images require an explicit channel selection")
    if not 0 <= channel < array.shape[-1]:
        raise ValueError(f"channel {channel} is outside the valid range 0..{array.shape[-1] - 1}")
    selected = array[..., channel]
    if selected.ndim != 2:
        raise ValueError("selected channel did not produce a 2D image")
    return selected
