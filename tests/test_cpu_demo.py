import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import tifffile
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo_image(tmp_path):
    path = tmp_path / "synthetic.ome.tif"
    subprocess.run(
        [sys.executable, str(PROJECT / "scripts/generate_demo.py"), str(path)], check=True
    )
    return path


def test_synthetic_demo_workflow(tmp_path, monkeypatch, demo_image):
    monkeypatch.delenv("LABLENS_DATA_DIR", raising=False)
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=90).run()
    assert app.text_area(key="mc_paths_text").value == ""
    app.text_area(key="mc_paths_text").set_value(str(demo_image))
    app.button(key="mc_open").click().run()
    assert app.selectbox(key="mc_channel_0").value == 0
    assert app.selectbox(key="mc_channel_1").value == 1
    app.slider(key="mc_z").set_value(2)
    app.button(key="mc_analyze").click().run()
    assert not app.exception and not app.error
    captions = {caption for image in app.get("image") for caption in image.captions}
    assert "DAPI • magenta: detected boundaries" in captions
    assert "Iba1 • magenta: detected boundaries" in captions

    app.text_input(key="mc_output").set_value(str(tmp_path / "exports"))
    app.button(key="mc_export").click().run()
    assert not app.exception and not app.error
    assert any("Saved locally" in message.value for message in app.success)
    with ZipFile(io.BytesIO(app.session_state["mc_bundle"][1])) as archive:
        case = "image-0000/"
        assert archive.testzip() is None
        assert json.loads(archive.read("status.json"))["status"] == "complete"
        source = json.loads(archive.read(case + "input.json"))
        assert source["selection"] == {"series": 0, "time": 0, "position": 0, "z": 2}
        assert source["metadata"]["pixel_size_um"] == [0.5, 0.5]
        provenance = json.loads(archive.read("provenance.json"))
        assert provenance["settings"]["nuclei_method"] == "baseline"
        assert [m["channel"] for m in provenance["panel"]["markers"]][:2] == [0, 1]
        summary = pd.read_csv(archive.open(case + "image-summary.csv")).set_index("marker")
        assert summary.loc["DAPI", "object_count"] == 2
        assert summary.loc["Iba1", "object_count"] == 1
        assert summary.loc["Iba1", "positive_pixels"] == 96
        assert summary.loc["Iba1", "positive_area_um2"] == 24
        assert summary.loc["Iba1", "raw_integrated"] == 192_000
        labels = tifffile.imread(io.BytesIO(archive.read(case + "marker-0-labels.tif")))
        assert set(np.unique(labels)) == {0, 1, 2}
        assert archive.read(case + "qc.png").startswith(b"\x89PNG")
        assert not any(name.endswith(".ome.tif") for name in archive.namelist())


def test_cpu_demo_cli_export(tmp_path, demo_image):
    command = [
        str(Path(sys.executable).with_name("microscopy-benchmark")),
        "analyze-multichannel", str(demo_image),
        "--panel", str(PROJECT / "configs/panels/demo.json"),
        "--plane-policy", "index", "--z", "2", "--output", str(tmp_path / "results"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    run = Path(result.stdout.strip())
    assert json.loads((run / "status.json").read_text())["status"] == "complete"
    summary = pd.read_csv(run / "image-0000/image-summary.csv").set_index("marker")
    assert summary["object_count"].to_dict() == {"DAPI": 2, "Iba1": 1}
