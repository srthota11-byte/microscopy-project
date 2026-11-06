import json
import zipfile

import imageio.v3 as iio
import numpy as np
import pytest

from microscopy_benchmark.public_data import load_fnc_sample, prepare_fnc, rasterize_cells


def make_collection(tmp_path):
    root = tmp_path / "source"
    split = root / "green" / "test"
    (split / "images").mkdir(parents=True)
    (split / "ground_truths" / "masks").mkdir(parents=True)
    (split / "ground_truths" / "COCO").mkdir(parents=True)
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    iio.imwrite(split / "images" / "1.png", image)
    polygons = [[1, 1, 4, 1, 4, 4, 1, 4], [4, 1, 7, 1, 7, 4, 4, 4]]
    labels, _ = rasterize_cells(polygons, (10, 10))
    iio.imwrite(split / "ground_truths" / "masks" / "1.png", (labels > 0).astype("uint8") * 255)
    data = {
        "images": [{"id": 1, "file_name": "1.png", "height": 10, "width": 10},
                   {"id": 2, "file_name": "missing.png", "height": 10, "width": 10}],
        "annotations": [{"image_id": 1, "segmentation": polygons},
                        {"image_id": 2, "segmentation": polygons}],
    }
    coco = split / "ground_truths" / "COCO" / "test.json"
    coco.write_text(json.dumps(data))
    return root, coco, data


def test_touching_cells_stay_separate_and_overlap_is_logged():
    labels, overlap = rasterize_cells(
        [[1, 1, 4, 1, 4, 4, 1, 4], [4, 1, 7, 1, 7, 4, 4, 4]], (10, 10)
    )
    assert set(np.unique(labels)) == {0, 1, 2}
    assert overlap == 4
    assert labels[2, 4] == 1  # earlier polygon owns shared pixels


@pytest.mark.parametrize("part", [[1, 2, 3], [1, 1, 2, 2, 3, 3],
                                  [1, 1, 5, 1, float("nan"), 5],
                                  [-10, -10, -5, -10, -5, -5]])
def test_reject_invalid_polygons(part):
    with pytest.raises(ValueError):
        rasterize_cells([part], (10, 10))


def test_import_records_missing_and_preserves_split_and_native_pixels(tmp_path):
    root, _, _ = make_collection(tmp_path)
    manifest = prepare_fnc(root, tmp_path / "manifest.json")
    assert len(manifest["samples"]) == 1
    assert manifest["excluded"][0]["reason"] == "missing_image"
    row = manifest["samples"][0]
    assert row["split"] == "test"
    assert row["overlap_pixels"] == 4
    image, instances, binary = load_fnc_sample(row, root)
    np.testing.assert_array_equal(image, np.arange(100).reshape(10, 10))
    assert instances.max() == 2
    assert binary.dtype == bool


def test_duplicate_annotation_fails(tmp_path):
    root, coco, data = make_collection(tmp_path)
    data["annotations"].append(data["annotations"][0])
    coco.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        prepare_fnc(root, tmp_path / "manifest.json")


def test_unsafe_filename_fails(tmp_path):
    root, coco, data = make_collection(tmp_path)
    data["images"][0]["file_name"] = "../../escape.png"
    coco.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="filename"):
        prepare_fnc(root, tmp_path / "manifest.json")


def test_shape_mismatch_fails(tmp_path):
    root, _, _ = make_collection(tmp_path)
    iio.imwrite(root / "green/test/ground_truths/masks/1.png", np.zeros((5, 5), "uint8"))
    with pytest.raises(ValueError, match="shape"):
        prepare_fnc(root, tmp_path / "manifest.json")


def test_archive_checksum_and_traversal_rejected(tmp_path):
    from microscopy_benchmark.public_data import extract_fnc_archive, sha256

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="checksum"):
        extract_fnc_archive(archive, tmp_path / "extract", "0" * 64)
    with pytest.raises(ValueError, match="unsafe"):
        extract_fnc_archive(archive, tmp_path / "extract", sha256(archive))
    assert not (tmp_path / "escape.txt").exists()


def test_verified_archive_extracts_once(tmp_path):
    from microscopy_benchmark.public_data import extract_fnc_archive, sha256

    archive = tmp_path / "green.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("green/test/images/one.txt", "fixture")
        stream.writestr("README.md", "official archive metadata")
        stream.writestr("metadata_v2_g.xlsx", "official archive metadata")
    root = tmp_path / "extract"
    extract_fnc_archive(archive, root, sha256(archive))
    assert (root / "green/test/images/one.txt").read_text() == "fixture"
    with pytest.raises(FileExistsError):
        extract_fnc_archive(archive, root, sha256(archive))
