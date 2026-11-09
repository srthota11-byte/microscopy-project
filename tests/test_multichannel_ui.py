import io
import json
from zipfile import ZipFile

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


def test_trained_comparison_is_opt_in_and_clears_on_plane_change(tmp_path, monkeypatch):
    import microscopy_benchmark.multichannel_ui as ui

    path = tmp_path / "example.ome.tif"
    data = np.zeros((3, 4, 32, 32), dtype=np.uint16)
    data[:, :, 10:20, 10:20] = np.arange(1, 13).reshape(3, 4, 1, 1) * 100
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "ZCYX"})
    second = tmp_path / "second.ome.tif"
    second.write_bytes(path.read_bytes())
    calls = []

    def predict(project, channels):
        calls.append(channels)
        return {
            "DAPI": (channels["DAPI"] > 0).astype(np.int32),
            "Iba1": np.array([[15, 15]], dtype=float),
        }, {"models": {}}

    monkeypatch.setattr(ui, "run_trained_candidates", predict)
    app = _app().run()
    app.text_area(key="mc_paths_text").set_value(f"{path}\n{second}")
    app.button(key="mc_open").click().run()
    assert not calls
    assert app.button(key="mc_trained").disabled
    next(w for w in app.checkbox if w.label.startswith("Use DAPI channel")).check().run()
    app.multiselect(key="mc_roles_1").select("nuclei").run()
    assert app.button(key="mc_trained").disabled
    app.multiselect(key="mc_roles_1").unselect("nuclei").run()
    next(w for w in app.checkbox if w.label.startswith("Use DAPI channel")).check().run()
    app.radio(key="mc_preview_mode").set_value("Maximum projection (display only)").run()
    app.button(key="mc_project").click().run()
    app.button(key="mc_trained").click().run()
    assert not app.exception
    assert set(calls[0]) == {"DAPI", "Iba1"}
    np.testing.assert_array_equal(calls[0]["DAPI"], data[1, 0])
    np.testing.assert_array_equal(calls[0]["Iba1"], data[1, 1])
    assert app.session_state["mc_trained_result"]["report"]["counts"]["iba1_centers"] == 1
    with ZipFile(io.BytesIO(app.session_state["mc_trained_result"]["bundle"])) as archive:
        report = json.loads(archive.read("comparison.json"))
        assert len(report["source_sha256"]) == 64
        assert archive.read("iba1-centers.csv") == b"x,y\n15,15\n"
    assert "mc_result" not in app.session_state
    app.slider(key="mc_z").set_value(0).run()
    assert not any(
        button.label == "Download trained comparison ZIP"
        for button in app.get("download_button")
    )
    app.selectbox(key="mc_active").select(str(second)).run()
    assert app.button(key="mc_trained").disabled
    assert len(calls) == 1


def test_at8_hcar2_panel_measures_only_assigned_channels(tmp_path):
    path = tmp_path / "tau.ome.tif"
    data = np.zeros((4, 32, 32), dtype=np.uint16)
    data[3, 4:14, 4:14] = 800
    data[0, 8:18, 8:18] = 1200
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "CYX"})
    app = _app().run()
    app.text_area(key="mc_paths_text").set_value(str(path))
    app.button(key="mc_open").click().run()
    app.selectbox(key="mc_preset").select("at8-hcar2").run()
    assert not app.checkbox(key="mc_confirmed").value
    assert app.button(key="mc_analyze").disabled
    assert app.text_input(key="mc_name_2").value == "AT8"
    assert app.text_input(key="mc_name_3").value == "HCAR2"
    app.selectbox(key="mc_channel_2").select(3).run()
    app.selectbox(key="mc_channel_3").select(0).run()
    app.button(key="mc_analyze").click().run()
    assert not app.error and not app.exception
    result = app.session_state["mc_result"]["result"]
    assert set(result["masks"]) == {"AT8", "HCAR2"}
    assert np.array_equal(result["masks"]["AT8"] > 0, data[3] > 0)
    assert np.array_equal(result["masks"]["HCAR2"] > 0, data[0] > 0)
    app.text_input(key="mc_output").set_value(str(tmp_path / "exports"))
    app.button(key="mc_export").click().run()
    assert not app.error and not app.exception
    with ZipFile(io.BytesIO(app.session_state["mc_bundle"][1])) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("status.json"))["status"] == "complete"
        summary = archive.read("image-0000/image-summary.csv").decode()
        for index, (name, channel) in enumerate((("AT8", 3), ("HCAR2", 0))):
            assert f"\n{name}," in summary
            encoded_mask = archive.read(f"image-0000/marker-{index}-binary.tif")
            mask = tifffile.imread(io.BytesIO(encoded_mask))
            np.testing.assert_array_equal(mask > 0, data[channel] > 0)
