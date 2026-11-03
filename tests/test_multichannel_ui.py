import json

import numpy as np
import tifffile
from streamlit.testing.v1 import AppTest


def _app():
    return AppTest.from_string(
        "from microscopy_benchmark.multichannel_ui import render_multichannel\n"
        "render_multichannel()",
        default_timeout=90,
    )


def test_invalid_path_shows_actionable_error():
    app = _app().run()
    app.text_area(key="mc_paths_text").set_value("/missing/sample.nd2")
    app.button(key="mc_open").click().run()
    assert app.error
    assert not app.exception


def test_native_plane_analysis_and_stale_results(tmp_path):
    path = tmp_path / "example.ome.tif"
    data = np.zeros((3, 4, 32, 32), dtype=np.uint16)
    data[:, :, 10:20, 10:20] = 1000
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "ZCYX"})
    app = _app().run()
    app.text_area(key="mc_paths_text").set_value(str(path))
    app.button(key="mc_open").click().run()
    assert not app.exception
    assert app.slider(key="mc_z").value == 1
    assert app.checkbox(key="mc_confirmed").value is True
    app.button(key="mc_analyze").click().run()
    assert not app.exception
    assert len(app.dataframe) >= 2
    app.button(key="mc_candidate_defaults").click().run()
    assert app.selectbox(key="mc_detector_1").value == "process_hysteresis"
    assert any("stale" in warning.value.lower() for warning in app.warning)
    app.button(key="mc_compare").click().run()
    assert not app.exception
    assert set(app.session_state["mc_comparison"]) == {"fingerprint", "baseline", "candidate"}
    reference = tmp_path / "reviewed-mask.tif"
    tifffile.imwrite(reference, (data[1, 0] > 0).astype(np.uint8))
    app.text_input(key="mc_ref_path").set_value(str(reference))
    app.button(key="mc_validate").click().run()
    assert not app.exception
    report = json.loads(app.json[-1].value)
    assert report["metrics"]["candidate"]["binary_dice"] == 1
    assert report["reference_sha256"]
    app.text_input(key="mc_output").set_value(str(tmp_path / "exports"))
    app.button(key="mc_export").click().run()
    assert not app.exception
    assert app.session_state["mc_bundle"][1][:2] == b"PK"
    fingerprint = app.session_state["mc_result"]["fingerprint"]
    app.slider(key="mc_contrast").set_value((2.0, 99.0)).run()
    assert app.session_state["mc_result"]["fingerprint"] == fingerprint
    assert not any("stale" in warning.value.lower() for warning in app.warning)
    app.slider(key="mc_z").set_value(0).run()
    assert any("stale" in warning.value.lower() for warning in app.warning)
    assert not app.exception
    app.selectbox(key="mc_preset").select("tau-template").run()
    assert app.selectbox(key="mc_channel_0").value is None
    assert app.text_input(key="mc_name_1").value == "Tau marker"


def test_legacy_modes_remain_available():
    from pathlib import Path

    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=90).run()
    assert "Upload" in app.radio[0].options
    assert "Frozen results" in app.radio[0].options
    assert "Multichannel confocal" in app.radio[0].options
