"""Axis-aware, calibrated local ND2 and TIFF plane access."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
from nd2 import ND2File


@dataclass(frozen=True)
class VolumeInfo:
    path: Path
    sizes: dict[str, int]
    dtype: str
    channel_names: tuple[str, ...]
    pixel_size_um: tuple[float, float] | None
    z_step_um: float | None
    significant_bits: int | None
    objective: str | None
    series: int


def _sizes(axes: str, shape) -> dict[str, int]:
    if len(set(axes)) != len(axes) or set(axes) - set("PTZCYX") or not {"Y", "X"} <= set(axes):
        raise ValueError(f"unsupported or ambiguous axes: {axes}")
    sizes = dict.fromkeys("PTZCYX", 1)
    sizes.update(zip(axes, map(int, shape), strict=True))
    return sizes


def _length(pixels, axis):
    value = pixels.get(f"PhysicalSize{axis}")
    unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
    factor = {"µm": 1, "um": 1, "nm": 0.001, "mm": 1000}.get(unit)
    if value is None or factor is None:
        return None
    result = float(value) * factor
    return result if np.isfinite(result) and result > 0 else None


def inspect_volume(path: Path, *, series: int = 0) -> VolumeInfo:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".nd2":
        if series != 0:
            raise ValueError("ND2 series must be 0; choose position for multipoint acquisitions")
        reader = ND2File(path)
        try:
            sizes = _sizes("".join(reader.sizes), tuple(reader.sizes.values()))
            channels = reader.metadata.channels or []
            first = channels[0] if channels else None
            voxel = reader.voxel_size()
            calibrated = (
                getattr(first.volume, "axesCalibrated", (True, True, True)) if first else ()
            )
            xy = (
                (float(voxel.x), float(voxel.y))
                if (len(calibrated) >= 2 and all(calibrated[:2]) and voxel.x > 0 and voxel.y > 0)
                else None
            )
            z_step = (
                float(voxel.z) if (len(calibrated) >= 3 and calibrated[2] and voxel.z > 0) else None
            )
            return VolumeInfo(
                path,
                sizes,
                str(reader.dtype),
                tuple(c.channel.name for c in channels),
                xy,
                z_step,
                first.volume.bitsPerComponentSignificant if first else None,
                first.microscope.objectiveName if first else None,
                series,
            )
        finally:
            reader.close()
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("volume import supports ND2 and TIFF only")
    with tifffile.TiffFile(path) as reader:
        if not 0 <= series < len(reader.series):
            raise ValueError("series index out of range")
        image = reader.series[series]
        sizes = _sizes(image.axes, image.shape)
        names = tuple(f"Channel {i}" for i in range(sizes["C"]))
        xy, step, bits = None, None, None
        if reader.ome_metadata:
            tree = ET.fromstring(reader.ome_metadata)
            images = tree.findall("{*}Image")
            pixels = images[series].find("{*}Pixels")
            x, y = _length(pixels, "X"), _length(pixels, "Y")
            xy = (x, y) if x is not None and y is not None else None
            step = _length(pixels, "Z")
            bits = int(pixels.get("SignificantBits")) if pixels.get("SignificantBits") else None
            names = tuple(
                c.get("Name", f"Channel {i}") for i, c in enumerate(pixels.findall("{*}Channel"))
            )
        return VolumeInfo(path, sizes, str(image.dtype), names, xy, step, bits, None, series)


def read_plane(
    path: Path,
    *,
    channel: int,
    z: int = 0,
    time: int = 0,
    position: int = 0,
    series: int = 0,
) -> np.ndarray:
    info = inspect_volume(path, series=series)
    selection = {"C": channel, "Z": z, "T": time, "P": position}
    for axis, index in selection.items():
        if not isinstance(index, int) or not 0 <= index < info.sizes[axis]:
            raise ValueError(f"{axis} index {index} out of range [0,{info.sizes[axis]})")
    if info.path.suffix.lower() == ".nd2":
        reader = ND2File(info.path)
        try:
            index = next(
                (
                    i
                    for i, coordinates in enumerate(reader.loop_indices)
                    if all(
                        coordinates.get(axis, 0) == value
                        for axis, value in selection.items()
                        if axis != "C"
                    )
                ),
                None,
            )
            if index is None:
                raise ValueError("selected ND2 coordinates are unavailable")
            frame = np.asarray(reader.read_frame(index))
            if frame.ndim == 2 and info.sizes["C"] == 1:
                return frame.copy()
            if frame.shape != (info.sizes["C"], info.sizes["Y"], info.sizes["X"]):
                raise ValueError(f"unsupported ND2 frame shape {frame.shape}")
            return frame[channel].copy()
        finally:
            reader.close()
    with tifffile.TiffFile(info.path) as reader:
        image = reader.series[series]
        axes, shape = image.axes, image.shape
        if axes[-2:] != "YX":
            raise ValueError("TIFF plane access requires trailing YX axes")
        plane_shape = shape[:-2]
        index = int(np.ravel_multi_index(tuple(selection[a] for a in axes[:-2]), plane_shape))
        if image.pages[0].shape != shape[-2:]:
            raise ValueError("TIFF layout packs multiple planes per page; convert to OME-TIFF")
        return image.pages[index].asarray().copy()


def read_projection(path: Path, *, channel: int, time=0, position=0, series=0) -> np.ndarray:
    """Stream maximum projection for display; never used for quantitative analysis."""
    info = inspect_volume(path, series=series)
    result = read_plane(path, channel=channel, time=time, position=position, series=series)
    for z in range(1, info.sizes["Z"]):
        np.maximum(
            result,
            read_plane(path, channel=channel, z=z, time=time, position=position, series=series),
            out=result,
        )
    return result
