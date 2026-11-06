import numpy as np
import pytest

from microscopy_benchmark.target_data import crop_bounds, reserve_dapi_splits


def item(x, y, group="trainset", value=0):
    return {"id": f"{group}-section-x{x}_y{y}_w256_h256", "original_split": group,
            "bounds": [x, y, 256, 256], "pixel_sha256": str(value)}


def test_crop_bounds_parsed_without_stain_assumptions():
    assert crop_bounds("Z_DAPI_regist-x12800_y13568_w256_h256-img.tif") == [12800, 13568, 256, 256]
    with pytest.raises(ValueError):
        crop_bounds("image.tif")


def test_training_overlap_and_pixel_duplicates_excluded_before_reserving_validation():
    rows = [item(0, 0, "testset", 99), item(0, 0, value=1), item(128, 0, value=2),
            item(512, 0, value=99)]
    rows += [item(i * 256, 512, value=i + 100) for i in range(10)]
    selected, excluded = reserve_dapi_splits(rows, validation_count=4)
    assert len([r for r in selected if r["split"] == "validation"]) == 4
    assert len([r for r in selected if r["split"] == "train"]) == 6
    assert len(excluded) == 3
    assert {r["reason"] for r in excluded} == {"test_coordinate_overlap", "test_pixel_duplicate"}


def test_split_does_not_use_mask_contents_or_input_order():
    rows = [item(i * 256, 0, value=i) for i in range(10)]
    a, _ = reserve_dapi_splits(rows)
    b, _ = reserve_dapi_splits(rows[::-1])
    assert {r["id"]: r["split"] for r in a} == {r["id"]: r["split"] for r in b}


def test_duplicate_training_crops_do_not_cross_validation():
    rows = [item(i * 256, 0, value=i) for i in range(10)]
    rows.append(item(0, 512, value=1))
    selected, excluded = reserve_dapi_splits(rows)
    assert len(selected) == 10
    assert len(excluded) == 1


def test_insufficient_disjoint_training_data_fails():
    with pytest.raises(ValueError):
        reserve_dapi_splits([item(0, 0)])


def test_acct_roi_pairs_primary_plane_and_groups_auxiliary_planes(tmp_path):
    import imageio.v3 as iio
    from roifile import ImagejRoi

    from microscopy_benchmark.target_data import prepare_acct

    (tmp_path / "Validation_data").mkdir()
    (tmp_path / "Validation_Hand_Counts").mkdir()
    stem = "BKO-426-S42-Iba-Syn-Cortex-10x-F2a_XY1562195154_Z0_T0_C2"
    name = stem + ".tiff8bit.pngcropped.pngNpt3.png"
    iio.imwrite(tmp_path / "Validation_data" / name, np.zeros((40, 50), "uint8"))
    iio.imwrite(tmp_path / "Validation_data" / name.replace("F2a_", "F2b_"),
                np.ones((40, 50), "uint8"))
    roi = ImagejRoi.frompoints(np.array([[10, 12], [20, 22]], dtype="float32"))
    roi.tofile(tmp_path / "Validation_Hand_Counts" / (stem + ".roi"))
    result = prepare_acct(tmp_path, tmp_path / "manifest.json")
    assert len(result["samples"]) == 1
    row = result["samples"][0]
    assert row["reference_count"] == 2
    assert len(row["auxiliary_planes"]) == 1
    assert row["image"].endswith(name)


def test_csrefiner_import_preserves_label_types_and_detects_changed_source(tmp_path):
    import tifffile

    from microscopy_benchmark.target_data import prepare_csrefiner, read_target_sample

    for split, count in (("trainset", 7), ("testset", 1)):
        base = tmp_path / "Z96512T5" / split
        kind = "instance_gt" if split == "trainset" else "semantic_gt"
        (base / "image").mkdir(parents=True)
        (base / kind).mkdir()
        for i in range(count):
            x = i * 8 if split == "trainset" else 1000
            stem = f"DAPI-x{x}_y0_w8_h8"
            image = np.full((8, 8), i if split == "trainset" else 42, "uint16")
            mask = np.zeros((8, 8), "uint16")
            mask[1:3, 1:3] = 1 if split == "trainset" else 255
            tifffile.imwrite(base / "image" / f"{stem}-img.tif", image)
            tifffile.imwrite(base / kind / f"{stem}-mask.tif", mask)
    result = prepare_csrefiner(tmp_path, tmp_path / "manifest.json")
    test = next(row for row in result["samples"] if row["split"] == "test")
    assert test["reference_type"] == "foreground" and test["reference_count"] is None
    image, _ = read_target_sample(test, tmp_path)
    assert image.dtype == "uint16"
    (tmp_path / test["image"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        read_target_sample(test, tmp_path)
