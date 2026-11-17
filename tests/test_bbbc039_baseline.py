import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from microscopy_benchmark.batch_analytics import load_batch
from microscopy_benchmark.bbbc039_baseline import run_bbbc039_baseline
from microscopy_benchmark.panels import AnalysisSettings


def test_fixed_benchmark_scores_official_test_and_exports_batch_measurements(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    root = data / "prepared/BBBC039"
    provenance = data / "provenance/BBBC039"
    for folder in (root / "metadata", provenance):
        folder.mkdir(parents=True)
    (root / "metadata/test.txt").write_text("test-field.png\n")
    native = np.zeros((24, 24), dtype=np.uint16)
    native[6:16, 6:16] = 4000
    tifffile.imwrite(root / "test-field.tif", native)
    rgb = np.zeros((24, 24, 3), dtype=np.uint8)
    rgb[native > 0] = 100
    Image.fromarray(rgb).save(root / "test-field.png")
    row = {"image_id": "test-field", "official_split": "test"}
    for name, suffix in (("image", "tif"), ("mask", "png")):
        relative = f"test-field.{suffix}"
        row[f"{name}_path"] = relative
        row[f"{name}_sha256"] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    manifest = {"dataset": "BBBC039v1", "images": [
        row, {"image_id": "unused", "official_split": "train"},
    ]}
    (provenance / "manifest.json").write_text(json.dumps(manifest))
    (provenance / "observed-downloads.json").write_text('{"artifacts": []}')

    config = AnalysisSettings().nuclei
    output = run_bbbc039_baseline(data, Path("report"), config)
    scores = pd.read_csv(output / "per-image.csv")
    assert scores["image_id"].tolist() == ["test-field"]
    assert scores["f1"].tolist() == [1]
    report = json.loads((output / "report.json").read_text())
    assert report["aggregate"]["macro_binary_dice"] == 1
    assert report["execution_mode"] == "cpu"
    assert (output / "overlays/highest_f1.png").is_file()
    batch = load_batch([output / report["measurement_run"]])
    assert batch.images["marker"].tolist() == ["Hoechst"]
    assert batch.images["object_count"].tolist() == scores["predicted_count"].tolist()
    assert batch.images["count_density_per_mm2"].isna().all()
    assert batch.specimens.empty
    with pytest.raises(FileExistsError):
        run_bbbc039_baseline(data, output, config)

    (root / "metadata/test.txt").write_text("test-field.png\nmissing-field.png\n")
    with pytest.raises(ValueError, match="entire official test split"):
        run_bbbc039_baseline(data, tmp_path / "incomplete", config)
