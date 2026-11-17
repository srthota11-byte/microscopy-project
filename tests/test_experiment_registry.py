import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from streamlit.testing.v1 import AppTest

from microscopy_benchmark.batch_analytics import load_batch
from microscopy_benchmark.experiment_registry import (
    REGISTRY_VERSION,
    import_batch,
    open_registry,
    query_images,
    query_objects,
)
from microscopy_benchmark.multichannel import run_multichannel
from microscopy_benchmark.panels import AnalysisSettings, Marker, PanelConfig, RectROI


@pytest.fixture
def export(tmp_path):
    source = tmp_path / "field.ome.tif"
    image = np.zeros((16, 16), dtype=np.uint16)
    image[2:6, 2:6] = 100
    tifffile.imwrite(source, image, metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 1.0})
    panel = PanelConfig(
        name="Synthetic", mapping_confirmed=True,
        markers=[Marker(name="Signal", channel=0, roles=["regional"])],
    )
    settings = AnalysisSettings(roi=RectROI(x0=0, y0=0, x1=12, y1=12))
    run = run_multichannel(
        [source, tmp_path / "absent.ome.tif"], panel, settings, tmp_path / "exports"
    )
    manifest = tmp_path / "specimens.csv"
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest.write_text(
        "source_sha256,specimen_id,animal_id,group,region,staining_batch\n"
        f"{sha},S01,Mouse01,Control,Hippocampus,B01\n"
    )
    return run, manifest


def test_registry_migrates_empty_database_and_rejects_foreign_database(tmp_path):
    path = tmp_path / "registry.sqlite"
    sqlite3.connect(path).close()
    with open_registry(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == REGISTRY_VERSION
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO animals VALUES ('missing-group', 'absent')")
    with open_registry(path) as db:
        db.execute(f"PRAGMA user_version = {REGISTRY_VERSION + 1}")
    with pytest.raises(ValueError, match="version"), open_registry(path):
        pass
    unrelated = tmp_path / "unrelated.sqlite"
    with sqlite3.connect(unrelated) as db:
        db.execute("CREATE TABLE unrelated (id TEXT)")
    with pytest.raises(ValueError, match="LabLens"), open_registry(unrelated):
        pass


def test_registry_reopens_and_returns_original_batch_values(tmp_path, export):
    run, manifest = export
    batch = load_batch([run], manifest)
    path = tmp_path / "registry.sqlite"
    with open_registry(path) as db:
        assert import_batch(db, batch) == {"inserted": 1, "failed": 1}
    with open_registry(path) as db:
        images = query_images(db, animal_id="Mouse01", marker="Signal", region="Hippocampus")
        row = images.iloc[0]
        assert row["source_sha256"] == batch.images["source_sha256"].iloc[0]
        assert row["analysis_config_id"] == batch.images["analysis_config_id"].iloc[0]
        assert row["roi_area_um2"] == 72
        assert row["pixel_size_x_um"] == 0.5 and row["pixel_size_y_um"] == 1
        assert row["staining_batch"] == "B01"
        assert pd.isna(row["analysis_date"])
        assert query_images(db, analysis_date="2026-11-16").empty
        assert json.loads(row["roi_json"]) == {"x0": 0, "x1": 12, "y0": 0, "y1": 12}
        objects = query_objects(db, animal_id="Mouse01")
        assert objects["raw_integrated"].tolist() == batch.objects["raw_integrated"].tolist()
        assert objects["area_um2"].tolist() == [8]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        failures = db.execute("SELECT count(*) FROM import_outcomes WHERE status='failed'")
        assert failures.fetchone()[0] == 1
        assert "run_path" not in images


def test_registry_deduplicates_copies_and_records_conflicts(tmp_path, export):
    run, manifest = export
    copy = tmp_path / "renamed"
    shutil.copytree(run, copy)
    with open_registry(tmp_path / "registry.sqlite") as db:
        assert import_batch(db, load_batch([run]))["inserted"] == 1
        assert pd.isna(query_images(db)["animal_id"].iloc[0])
        assert import_batch(db, load_batch([copy], manifest))["duplicate"] == 1
        assert query_images(db)["animal_id"].tolist() == ["Mouse01"]
        csv = copy / "image-0000/image-summary.csv"
        table = pd.read_csv(csv)
        table["raw_integrated"] = 1234
        table.to_csv(csv, index=False)
        assert import_batch(db, load_batch([copy], manifest))["conflict"] == 1
        assert query_images(db)["raw_integrated"].tolist() == [1600]
        other = tmp_path / "other.csv"
        other.write_text(manifest.read_text().replace("Mouse01", "Mouse02"))
        assert import_batch(db, load_batch([run], other))["conflict"] == 1
        assert query_images(db)["animal_id"].tolist() == ["Mouse01"]
        assert db.execute("SELECT count(*) FROM animals").fetchone()[0] == 1


def test_registry_preserves_alternate_configuration_and_known_date(tmp_path, export):
    run, manifest = export
    alternate = tmp_path / "alternate"
    shutil.copytree(run, alternate)
    file = alternate / "provenance.json"
    provenance = json.loads(file.read_text())
    provenance["settings"]["nuclei_method"] = "smoothed_baseline"
    provenance["captured_at_utc"] = "2026-11-16T18:00:00Z"
    file.write_text(json.dumps(provenance))
    with open_registry(tmp_path / "registry.sqlite") as db:
        import_batch(db, load_batch([run, alternate], manifest))
        images = query_images(db)
        assert images["image_id"].nunique() == 1
        assert images["cohort_id"].nunique() == images["analysis_config_id"].nunique() == 2
        assert len(query_images(db, analysis_date="2026-11-16")) == 1
        assert db.execute("SELECT count(*) FROM analysis_runs").fetchone()[0] == 2


def test_registry_keeps_calibration_revisions_separate(tmp_path, export):
    run, manifest = export
    alternate = tmp_path / "calibration-revision"
    shutil.copytree(run, alternate)
    case = alternate / "image-0000"
    meta = json.loads((case / "input.json").read_text())
    meta["metadata"]["pixel_size_um"] = [1, 1]
    (case / "input.json").write_text(json.dumps(meta))
    for name, area in (("image-summary.csv", "positive_area_um2"), ("objects.csv", "area_um2")):
        table = pd.read_csv(case / name)
        table[area] *= 2
        table.to_csv(case / name, index=False)

    with open_registry(tmp_path / "registry.sqlite") as db:
        assert import_batch(db, load_batch([run, alternate], manifest))["inserted"] == 2
        images = query_images(db)
        assert images["source_sha256"].nunique() == images["analysis_config_id"].nunique() == 1
        assert images["run_id"].nunique() == images["cohort_id"].nunique() == 2
        assert images["roi_area_um2"].tolist() == [72, 144]
        assert query_objects(db)["area_um2"].tolist() == [8, 16]
        assert query_images(db, marker="' OR 1=1 --").empty


def test_registry_rolls_back_entire_import_on_storage_failure(tmp_path, export):
    run, manifest = export
    with open_registry(tmp_path / "registry.sqlite") as db:
        db.execute("""
            CREATE TRIGGER fail_object BEFORE INSERT ON object_measurements
            BEGIN SELECT RAISE(ABORT, 'synthetic storage failure'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="synthetic storage failure"):
            import_batch(db, load_batch([run], manifest))
        for table in ("analysis_runs", "acquisitions", "animals", "import_history"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_registry_streamlit_workflow(tmp_path, export):
    run, manifest = export
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90)
    app.run()
    app.radio(key="source_mode").set_value("Batch Analytics").run()
    app.text_area(key="ba_runs").set_value(str(run))
    app.text_input(key="ba_manifest").set_value(str(manifest))
    app.button(key="ba_import").click().run()
    app.text_input(key="registry_path").set_value(str(tmp_path / "registry.sqlite"))
    app.button(key="registry_open").click().run()
    app.button(key="registry_import").click().run()
    assert not app.exception and not app.error
    downloads = [button.label for button in app.get("download_button")]
    assert "Download registry image CSV" in downloads
