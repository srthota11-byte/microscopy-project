from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from microscopy_benchmark.panels import (
    AnalysisSettings,
    Marker,
    MarkerSettings,
    PanelConfig,
    RectROI,
    display_scale,
    load_panel,
    request_fingerprint,
    save_panel,
)


def test_panel_round_trip_retains_provisional_mapping(tmp_path):
    panel = load_panel(Path(__file__).parents[1] / "configs/panels/lab-provisional.json")
    assert [(m.name, m.channel) for m in panel.markers] == [
        ("DAPI", 0),
        ("Iba1", 1),
        ("CD68", 2),
        ("MC1", 3),
    ]
    assert not panel.mapping_confirmed
    save_panel(panel, tmp_path / "panel.json")
    assert load_panel(tmp_path / "panel.json") == panel
    renamed = Marker(name="other", channel=0, roles=panel.markers[0].roles)
    assert renamed.roles == ("nuclei",)


@pytest.mark.parametrize(
    "markers",
    [
        [{"name": "a", "channel": 0}, {"name": "b", "channel": 0}],
        [{"name": "a", "channel": 0}, {"name": "a", "channel": 1}],
        [{"name": "a", "channel": 0, "roles": ["unknown"]}],
    ],
)
def test_invalid_panel_rejected(markers):
    with pytest.raises(ValidationError):
        PanelConfig(name="invalid", markers=markers)


def test_unassigned_templates_and_invalid_settings():
    for name in ("tau-template", "glia-template"):
        panel = load_panel(Path(__file__).parents[1] / f"configs/panels/{name}.json")
        assert all(m.channel is None for m in panel.markers)
        assert not panel.mapping_confirmed
    with pytest.raises(ValidationError):
        RectROI(x0=2, y0=0, x1=1, y1=3)
    with pytest.raises(ValidationError):
        MarkerSettings(threshold_method="manual")
    with pytest.raises(ValidationError):
        MarkerSettings(threshold_method="unknown")


def test_display_scaling_and_request_fingerprint(tmp_path):
    native = np.array([[0, 100], [200, 4000]], dtype=np.uint16)
    original = native.copy()
    scaled = display_scale(native, low=0, high=100)
    np.testing.assert_array_equal(native, original)
    assert scaled[0, 0] == 0 and scaled[1, 1] == 1
    file = tmp_path / "input.nd2"
    file.write_bytes(b"first")
    panel = PanelConfig(name="p", markers=[Marker(name="DAPI", channel=0, roles=["nuclei"])])
    settings = AnalysisSettings()
    first = request_fingerprint(file, {"z": 0}, panel, settings)
    assert first != request_fingerprint(file, {"z": 1}, panel, settings)
    assert first != request_fingerprint(
        file, {"z": 0}, panel, AnalysisSettings(roi=RectROI(x0=0, y0=0, x1=1, y1=1))
    )
    file.write_bytes(b"changed input")
    assert first != request_fingerprint(file, {"z": 0}, panel, settings)
