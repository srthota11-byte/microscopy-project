import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from streamlit.testing.v1 import AppTest

from microscopy_benchmark.batch_analytics import load_batch
from microscopy_benchmark.multichannel import run_multichannel
from microscopy_benchmark.panels import AnalysisSettings, Marker, MarkerSettings, PanelConfig


@pytest.fixture
def synthetic_batch(tmp_path):
    paths = []
    for index, xy in enumerate((0.5, 0.5, 1.0, None)):
        path = tmp_path / f"field-{index}.ome.tif"
        image = np.zeros((16, 16), dtype=np.uint16)
        image[2:6, 2:6] = 100 + index
        metadata = {"axes": "YX", "SignificantBits": 12}
        if xy is not None:
            metadata.update(PhysicalSizeX=xy, PhysicalSizeY=xy)
        tifffile.imwrite(path, image, metadata=metadata, photometric="minisblack")
        paths.append(path)
    panel = PanelConfig(
        name="Synthetic", mapping_confirmed=True,
        markers=[Marker(name="Signal", channel=0, roles=["regional"])],
    )
    settings = AnalysisSettings(marker_settings={"Signal": MarkerSettings(min_area=4)})
    first = run_multichannel(
        [paths[0], paths[1], tmp_path / "absent.ome.tif"], panel, settings, tmp_path / "runs"
    )
    second = run_multichannel(paths[2:], panel, settings, tmp_path / "runs")
    manifest = tmp_path / "specimens.csv"
    pd.DataFrame([
        {
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "specimen_id": "S01",
            "animal_id": "Mouse01",
            "group": "Synthetic control",
            "region": "Hippocampus",
            "staining_batch": "B01",
        }
        for path in paths
    ]).to_csv(manifest, index=False)
    return first, second, manifest


def test_batch_preserves_raw_values_and_separates_calibration(synthetic_batch):
    first, second, manifest = synthetic_batch
    batch = load_batch([first, second], manifest)
    assert len(batch.images) == len(batch.objects) == 4
    assert batch.images["raw_integrated"].tolist() == [1600, 1616, 1632, 1648]
    assert batch.images["cohort_id"].nunique() == 3
    assert batch.images["count_density_per_mm2"].iloc[0] == 15_625
    assert np.isnan(batch.images["count_density_per_mm2"].iloc[3])
    assert batch.specimens["animal_id"].nunique() == 1
    pooled = batch.specimens.loc[batch.specimens["field_count"] == 2].iloc[0]
    assert pooled["positive_fraction"] == 32 / 512
    assert pooled["count_density_per_mm2"] == 15_625
    assert batch.qc["status"].tolist().count("failed") == 1
    assert "missing_calibration" in batch.images["qc_flags"].iloc[3]
    assert batch.images["qc_flags"].str.contains("different_calibration").all()


def test_batch_reports_duplicate_import_and_conflicting_export(synthetic_batch, tmp_path):
    first, _, manifest = synthetic_batch
    duplicate = tmp_path / "copied-run"
    shutil.copytree(first, duplicate)
    batch = load_batch([first, duplicate], manifest)
    assert len(batch.images) == 2
    assert batch.qc["status"].tolist().count("duplicate") == 2

    csv = duplicate / "image-0000" / "image-summary.csv"
    summary = pd.read_csv(csv)
    summary.loc[0, "raw_integrated"] = 1234
    summary.to_csv(csv, index=False)
    batch = load_batch([first, duplicate], manifest)
    assert len(batch.images) == 1
    assert batch.qc["status"].tolist().count("conflict") == 2


def test_missing_measurement_and_missing_specimen_are_visible(synthetic_batch):
    first, _, manifest = synthetic_batch
    csv = first / "image-0000" / "image-summary.csv"
    summary = pd.read_csv(csv)
    summary["object_count"] = None
    summary.to_csv(csv, index=False)
    batch = load_batch([first])
    assert len(batch.images) == 1
    assert batch.specimens.empty
    assert "missing_manifest" in batch.images["qc_flags"].iloc[0]
    errors = batch.qc.loc[batch.qc["status"] == "invalid", "message"]
    assert errors.str.contains("object_count").any()

    rows = pd.read_csv(manifest)
    pd.concat([rows, rows.iloc[:1]]).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_batch([first], manifest)


def test_batch_separates_other_settings_and_rejects_inconsistent_units(
    synthetic_batch, tmp_path,
):
    first, _, manifest = synthetic_batch
    alternate = tmp_path / "alternate"
    shutil.copytree(first, alternate)
    path = alternate / "provenance.json"
    provenance = json.loads(path.read_text())
    provenance["settings"]["nuclei_method"] = "smoothed_baseline"
    path.write_text(json.dumps(provenance))
    batch = load_batch([first, alternate], manifest)
    assert len(batch.images) == 4
    assert batch.images["image_id"].nunique() == 2
    assert batch.images["analysis_config_id"].nunique() == 2
    assert batch.specimens["field_count"].tolist() == [2, 2]
    assert batch.images["qc_flags"].str.contains("field_in_multiple_cohorts").all()

    path = alternate / "image-0000" / "input.json"
    acquisition = json.loads(path.read_text())
    acquisition["metadata"]["pixel_size_um"] = [1, 1]
    path.write_text(json.dumps(acquisition))
    batch = load_batch([alternate], manifest)
    assert len(batch.images) == 1
    errors = batch.qc.loc[batch.qc["status"] == "invalid", "message"]
    assert errors.str.contains("disagrees with exported XY calibration").any()


def test_batch_analytics_streamlit_smoke(synthetic_batch):
    first, _, manifest = synthetic_batch
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_file), default_timeout=90).run()
    app.radio(key="source_mode").set_value("Batch Analytics").run()
    app.text_area(key="ba_runs").set_value(str(first))
    app.text_input(key="ba_manifest").set_value(str(manifest))
    app.button(key="ba_import").click().run()
    assert not app.exception and not app.error
    assert app.session_state["ba_batch"].images.shape[0] == 2
    assert any(button.label == "Download specimen CSV" for button in app.get("download_button"))
    app.multiselect(key="ba_marker").select("Signal").run()
    assert not app.exception and not app.error
