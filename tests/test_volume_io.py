from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from microscopy_benchmark import volume_io


def test_ome_selection_retains_native_values_and_calibration(tmp_path):
    values = np.arange(2 * 3 * 4 * 8 * 9, dtype=np.uint16).reshape(2, 3, 4, 8, 9)
    path = tmp_path / "test.ome.tif"
    tifffile.imwrite(
        path,
        values,
        photometric="minisblack",
        metadata={
            "axes": "TCZYX",
            "Channel": {"Name": ["Blue", "Green", "Red"]},
            "PhysicalSizeX": 0.25,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": 0.3,
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeZ": 0.5,
            "PhysicalSizeZUnit": "µm",
        },
    )
    info = volume_io.inspect_volume(path)
    assert info.sizes == {"P": 1, "T": 2, "Z": 4, "C": 3, "Y": 8, "X": 9}
    assert info.pixel_size_um == (0.25, 0.3)
    assert info.z_step_um == 0.5
    assert info.channel_names == ("Blue", "Green", "Red")
    plane = volume_io.read_plane(path, time=1, channel=2, z=3)
    np.testing.assert_array_equal(plane, values[1, 2, 3])
    assert plane.dtype == np.uint16
    with pytest.raises(ValueError, match="Z"):
        volume_io.read_plane(path, channel=0, z=4)


def test_grayscale_has_singleton_axes_and_unknown_calibration(tmp_path):
    path = tmp_path / "gray.tif"
    tifffile.imwrite(path, np.full((8, 9), 4000, dtype=np.uint16))
    info = volume_io.inspect_volume(path)
    assert info.sizes["Z"] == info.sizes["C"] == 1
    assert info.pixel_size_um is None
    assert info.significant_bits is None
    assert volume_io.read_plane(path, channel=0)[0, 0] == 4000


def test_projection_uses_all_z_planes_and_rejects_unknown_axes(tmp_path):
    path = tmp_path / "z.ome.tif"
    data = np.zeros((3, 8, 9), dtype=np.uint16)
    data[0, 1, 1], data[2, 2, 2] = 1000, 2000
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "ZYX"})
    projection = volume_io.read_projection(path, channel=0)
    assert projection[1, 1] == 1000
    assert projection[2, 2] == 2000
    ambiguous = tmp_path / "unknown.tif"
    tifffile.imwrite(ambiguous, data, photometric="minisblack", metadata={"axes": "QYX"})
    with pytest.raises(ValueError, match="axes"):
        volume_io.inspect_volume(ambiguous)


def test_tiff_series_and_ambiguous_samples(tmp_path):
    path = tmp_path / "series.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 9), dtype=np.uint16))
        writer.write(np.full((6, 7), 12, dtype=np.uint16))
    assert volume_io.read_plane(path, channel=0, series=1).shape == (6, 7)
    with pytest.raises(ValueError, match="series"):
        volume_io.inspect_volume(path, series=2)
    rgb = tmp_path / "rgb.tif"
    tifffile.imwrite(rgb, np.zeros((8, 9, 3), dtype=np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="axes"):
        volume_io.inspect_volume(rgb)


def test_nd2_metadata_and_plane_read_are_lazy(monkeypatch, tmp_path):
    calls = []
    channel = SimpleNamespace(
        channel=SimpleNamespace(name="Blue"),
        volume=SimpleNamespace(bitsPerComponentSignificant=12),
        microscope=SimpleNamespace(objectiveName="40x oil"),
    )

    class Reader:
        sizes = {"Z": 46, "C": 4, "Y": 1024, "X": 1024}
        dtype = np.dtype("uint16")
        metadata = SimpleNamespace(channels=[channel] * 4)
        loop_indices = [{"Z": z} for z in range(46)]

        def __init__(self, path):
            pass

        def voxel_size(self):
            return SimpleNamespace(x=0.28772249, y=0.28772249, z=0.5)

        def read_frame(self, index):
            calls.append(index)
            return np.full((4, 1024, 1024), index, dtype=np.uint16)

        def close(self):
            pass

    monkeypatch.setattr(volume_io, "ND2File", Reader)
    path = tmp_path / "sample.nd2"
    path.touch()
    info = volume_io.inspect_volume(path)
    assert calls == []
    assert info.significant_bits == 12
    assert info.pixel_size_um == (0.28772249, 0.28772249)
    assert volume_io.read_plane(path, z=20, channel=3)[0, 0] == 20
    assert calls == [20]
    for selection in ({"z": 46}, {"time": 1}, {"position": 1}, {"channel": 4}):
        with pytest.raises(ValueError):
            volume_io.read_plane(path, **({"channel": 0} | selection))
