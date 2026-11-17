import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import tifffile

from microscopy_benchmark.multichannel import bundle_run, load_selected_plane, run_multichannel
from microscopy_benchmark.panels import AnalysisSettings, Marker, MarkerSettings, PanelConfig


def test_selected_plane_rejects_external_ome_tiff_links(tmp_path):
    source = tmp_path / "source.ome.tif"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="urn:uuid:local">'
        '<Image><Pixels><TiffData><UUID FileName="other.tif">urn:uuid:external</UUID>'
        '</TiffData></Pixels></Image></OME>'
    )
    tifffile.imwrite(source, np.zeros((8, 8), dtype=np.uint16), description=xml, ome=False)
    panel = PanelConfig(name="test", markers=[Marker(name="tau", channel=0, roles=["regional"])])
    with pytest.raises(ValueError, match="self-contained OME-TIFF"):
        load_selected_plane(source, panel, {"series": 0, "position": 0, "time": 0, "z": 0})


def test_batch_plane_exports_provenance_and_partial_failure(tmp_path):
    source = tmp_path / "source.ome.tif"
    image = np.zeros((3, 8, 9), dtype=np.uint16)
    image[1, 2:4, 2:4] = 20
    tifffile.imwrite(source, image, metadata={"axes": "ZYX"}, photometric="minisblack")
    panel = PanelConfig(name="test", markers=[Marker(name="tau", channel=0, roles=["regional"])])
    settings = AnalysisSettings(
        marker_settings={
            "tau": MarkerSettings(threshold_method="manual", manual_threshold=10, min_area=1)
        }
    )
    run = run_multichannel([source, tmp_path / "absent.nd2"], panel, settings, tmp_path / "results")
    status = json.loads((run / "status.json").read_text())
    assert status["status"] == "partial"
    assert status["items"][0]["status"] == "complete"
    assert status["items"][1]["status"] == "failed"
    case = run / status["items"][0]["directory"]
    metadata = json.loads((case / "input.json").read_text())
    assert metadata["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert metadata["selection"]["z"] == 1
    mask = tifffile.imread(case / "marker-0-labels.tif")
    assert mask.dtype == np.int32 and np.count_nonzero(mask) == 4
    row = pd.read_csv(case / "image-summary.csv").iloc[0]
    assert row["positive_pixels"] == 4
    assert row["raw_integrated"] == 80
    assert (case / "qc.png").is_file()
    provenance = json.loads((run / "provenance.json").read_text())
    assert provenance["panel"]["mapping_confirmed"] is False
    assert provenance["command"]
    with zipfile.ZipFile(io.BytesIO(bundle_run(run))) as archive:
        assert all(
            not name.endswith(".nd2") and "source.ome.tif" not in name
            for name in archive.namelist()
        )
    assert run_multichannel([source], panel, settings, tmp_path / "results") != run


def test_frozen_output_refused_before_processing(tmp_path):
    panel = PanelConfig(name="test", markers=[])
    with pytest.raises(ValueError, match="frozen"):
        run_multichannel([], panel, AnalysisSettings(), tmp_path / "frozen")
