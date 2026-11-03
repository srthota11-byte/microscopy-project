import numpy as np
import pytest

from microscopy_benchmark.measurements import analyze_plane
from microscopy_benchmark.panels import (
    AnalysisSettings,
    Marker,
    MarkerSettings,
    PanelConfig,
    RectROI,
)


def test_native_intensity_background_area_and_source_immutability():
    image = np.array([[0, 10], [20, 30]], dtype=np.uint16)
    original = image.copy()
    panel = PanelConfig(name="test", markers=[Marker(name="tau", channel=0, roles=["regional"])])
    settings = AnalysisSettings(
        marker_settings={
            "tau": MarkerSettings(
                threshold_method="manual", manual_threshold=15, min_area=1, background=25
            )
        }
    )
    result = analyze_plane({"tau": image}, panel, settings, pixel_size_um=(0.5, 0.25))
    row = result["summaries"][0]
    assert row["raw_mean"] == 15
    assert row["raw_integrated"] == 60
    assert row["corrected_mean"] == -10
    assert row["corrected_integrated"] == -40
    assert row["positive_pixels"] == 2
    assert row["positive_fraction"] == 0.5
    assert row["positive_area_um2"] == 0.25
    np.testing.assert_array_equal(image, original)
    assert result["validation_status"] == "experimental_unvalidated"


def test_roi_and_background_median_preserve_full_frame_coordinates():
    image = np.array([[0, 10, 0], [20, 30, 0], [0, 0, 0]], dtype=np.uint16)
    panel = PanelConfig(name="test", markers=[Marker(name="spots", channel=0, roles=["puncta"])])
    result = analyze_plane(
        {"spots": image},
        panel,
        AnalysisSettings(
            roi=RectROI(x0=1, y0=0, x1=2, y1=2),
            marker_settings={
                "spots": MarkerSettings(
                    threshold_method="manual",
                    manual_threshold=5,
                    min_area=1,
                    background_roi=RectROI(x0=0, y0=0, x1=2, y1=1),
                )
            },
        ),
        significant_bits=5,
    )
    row = result["objects"][0]
    assert row["centroid_x"] == 1
    assert row["centroid_y"] == 0.5
    assert row["corrected_mean"] == 15
    assert row["area_um2"] is None
    assert row["touches_roi_border"] is True
    assert result["summaries"][0]["saturation_fraction"] == 0
    with pytest.raises(ValueError, match="ROI"):
        analyze_plane(
            {"spots": image}, panel, AnalysisSettings(roi=RectROI(x0=0, y0=0, x1=4, y1=4))
        )


def test_spatial_associations_have_distinct_denominators_and_centroid_assignment():
    cell = np.zeros((4, 4), dtype=np.uint16)
    cell[1:3, 1:3] = 10
    puncta = np.zeros_like(cell)
    puncta[1, 1] = 10
    puncta[0, 3] = 10
    panel = PanelConfig(
        name="test",
        markers=[
            Marker(name="cell", channel=0, roles=["cell_signal"]),
            Marker(name="puncta", channel=1, roles=["puncta"]),
        ],
    )
    options = MarkerSettings(threshold_method="manual", manual_threshold=5, min_area=1)
    result = analyze_plane(
        {"cell": cell, "puncta": puncta},
        panel,
        AnalysisSettings(
            compartment_marker="cell", marker_settings={"cell": options, "puncta": options}
        ),
    )
    row = result["associations"][0]
    assert row["intersection_pixels"] == 1
    assert row["fraction_of_compartment"] == 0.25
    assert row["fraction_of_target"] == 0.5
    assert row["puncta_centroids_inside"] == 1
    assert result["summaries"][0]["saturation_fraction"] is None


def test_empty_masks_and_diagonal_components():
    panel = PanelConfig(name="test", markers=[Marker(name="p", channel=0, roles=["puncta"])])
    image = np.zeros((3, 3), dtype=np.uint16)
    image[0, 0] = image[1, 1] = 10
    options = MarkerSettings(threshold_method="manual", manual_threshold=5, min_area=1)
    result = analyze_plane({"p": image}, panel, AnalysisSettings(marker_settings={"p": options}))
    assert len(result["objects"]) == 2
    assert result["masks"]["p"].dtype == np.int32
    empty = analyze_plane({"p": image * 0}, panel, AnalysisSettings())
    assert empty["objects"] == []
    assert empty["summaries"][0]["positive_fraction"] == 0


def test_nuclei_mode_uses_instance_baseline():
    image = np.zeros((32, 32), dtype=np.uint16)
    image[8:18, 8:18] = 1000
    panel = PanelConfig(name="test", markers=[Marker(name="DAPI", channel=0, roles=["nuclei"])])
    result = analyze_plane({"DAPI": image}, panel, AnalysisSettings())
    assert len(result["objects"]) == 1
    assert result["objects"][0]["area_pixels"] == 100
