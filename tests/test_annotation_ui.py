import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile
from streamlit.testing.v1 import AppTest


def test_reviewed_crop_can_be_started_and_saved_from_ui(tmp_path):
    path = tmp_path / "native.tif"
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint16))
    script = f"""
from pathlib import Path
import numpy as np
from microscopy_benchmark.annotation_ui import render_annotation
from microscopy_benchmark.panels import Marker,PanelConfig,AnalysisSettings
labels=np.zeros((32,32),dtype=np.int32)
labels[10:20,10:20]=1
panel=PanelConfig(name="test",markers=[Marker(name="DAPI",channel=0,roles=["nuclei"])])
render_annotation({{"DAPI":np.zeros((32,32),dtype=np.uint16)}},{{"masks":{{"DAPI":labels}}}},
    Path({str(path)!r}),{{"z":0}},panel,AnalysisSettings(),"fixed",Path({str(tmp_path)!r}),
    source_sha256={sha256(path.read_bytes()).hexdigest()!r})
"""
    app = AppTest.from_string(script, default_timeout=90).run()
    app.button(key="ann_start").click().run()
    assert not app.exception
    assert app.session_state["annotation_draft"]["labels"].max() == 1
    app.text_input(key="ann_reviewer").set_value("reviewer")
    app.text_input(key="ann_mouse").set_value("mouse1")
    reviewed = [box for box in app.checkbox if "reviewed the entire" in box.label][0]
    reviewed.check()
    app.button(key="ann_save").click().run()
    assert not app.exception
    saved = Path(app.session_state["annotation_saved"][2])
    metadata = json.loads((saved / "case.json").read_text())
    assert metadata["reviewer"] == "reviewer"
    assert metadata["crop"] == {"x0": 0, "y0": 0, "x1": 32, "y1": 32}
