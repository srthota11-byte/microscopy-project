import hashlib
import json

import click
import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image
from typer.testing import CliRunner

from microscopy_benchmark import analysis
from microscopy_benchmark.cli import app
from microscopy_benchmark.config import BaselineConfig, canonical_config_hash
from microscopy_benchmark.metrics import evaluate_image


def test_frozen_cli_requires_explicit_test_authorization():
    result = CliRunner().invoke(app, [
        "evaluate-frozen-test", "--frozen", "missing", "--manifest", "missing",
        "--inclusion", "missing", "--output", "missing",
    ])
    assert result.exit_code == 2
    assert "authorize-test" in click.unstyle(result.output)


def test_bootstrap_is_image_level_deterministic_and_reports_denominator():
    rows = [{"f1": 0.1}, {"f1": 0.5}, {"f1": 0.9}, {"f1": None}]
    result = analysis.bootstrap_macro_ci(rows, "f1")
    samples = np.random.default_rng(39).choice([0.1, 0.5, 0.9], size=(2000, 3)).mean(axis=1)
    assert result["lower"] == np.percentile(samples, 2.5)
    assert result["upper"] == np.percentile(samples, 97.5)
    assert result["contributing_images"] == 3
    assert result == analysis.bootstrap_macro_ci(rows, "f1")


@pytest.mark.parametrize("field", ["environment_hash", "execution_mode"])
def test_aggregate_rejects_mixed_provenance(field):
    rows = [dict(environment_hash="a", execution_mode="cpu"),
            dict(environment_hash="a", execution_mode="cpu")]
    rows[1][field] = "different"
    with pytest.raises(ValueError, match="provenance"):
        analysis.summarize_cohorts(rows)


def test_frozen_exports_match_direct_calculation_and_refuse_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "images"
    root.mkdir()
    image = np.zeros((32, 32), dtype=np.uint16)
    image[10:20, 10:20] = 60000
    reference = np.zeros((32, 32), dtype=np.int32)
    reference[10:20, 10:20] = 1
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[reference == 1] = (255, 0, 0)
    tifffile.imwrite(root / "image.tif", image)
    Image.fromarray(rgb).save(root / "mask.png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"image_root": str(root), "images": [
        {"image_id": "one", "official_split": "test", "image_path": "image.tif",
         "mask_path": "mask.png"}
    ]}))
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    inclusion = tmp_path / "inclusion.json"
    inclusion.write_text(json.dumps({"manifest_sha256": manifest_hash, "images": [
        {"image_id": "one", "official_split": "test", "overlap_status": "no_match",
         "complete_test": True, "primary_non_overlap": True, "overlap_subset": False}
    ]}))
    config = BaselineConfig(threshold_method="global_otsu", min_object_size=16,
                            marker_min_distance=5)
    environment = {"execution_mode": "cpu", "platform": {"machine": "test"},
                   "hardware": {"cpu_model": "synthetic"}, "packages": {"numpy": "test"}}
    monkeypatch.setattr(analysis, "capture_environment", lambda mode: environment)
    frozen = tmp_path / "frozen.toml"
    analysis.freeze_configuration({
        "execution_mode": "cpu", "input_manifest_hash": manifest_hash,
        "environment": environment, "selections": {"baseline": {"selected": {
            "config": config.model_dump(mode="json"),
            "config_hash": canonical_config_hash(config),
        }}},
    }, frozen)
    destination = analysis.run_frozen_evaluation(
        frozen, manifest, inclusion, tmp_path / "results", execution_mode="cpu"
    )
    prediction = tifffile.imread(destination / "baseline" / "one.tif")
    np.testing.assert_array_equal(prediction, analysis.segment_baseline(image, config))
    table = pd.read_csv(destination / "per-image.csv")
    expected = evaluate_image(reference, prediction)
    for key, value in expected.items():
        if value is not None:
            assert table.iloc[0][key] == pytest.approx(value)
    report = json.loads((destination / "aggregate.json").read_text())
    primary = report["baseline"]["non_overlap_official_test"]
    assert primary["image_count"] == 1
    assert primary["interpretation"] == "small-cohort descriptive"
    assert primary["total_reference_objects"] == 1
    assert report["baseline"]["confirmed_overlap_subset"]["image_count"] == 0
    provenance = json.loads((destination / "provenance.json").read_text())
    assert provenance["command"]
    assert provenance["frozen_config_hash"]
    assert provenance["input_manifest_hash"] == manifest_hash
    packet = analysis.build_review_packet(
        destination, manifest, tmp_path / "review", method="baseline"
    )
    assert (packet / "one.png").is_file()
    review = pd.read_csv(packet / "human-review.csv")
    assert review.iloc[0]["status"] == "unverified"
    selection = json.loads((packet / "selection.json").read_text())
    assert selection["qualitative_status"] == "incomplete"
    with pytest.raises(FileExistsError):
        analysis.run_frozen_evaluation(
            frozen, manifest, inclusion, tmp_path / "results", execution_mode="cpu"
        )
