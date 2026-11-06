import json

import numpy as np
import pytest
from test_public_data import make_collection

from microscopy_benchmark.public_benchmark import (
    checked_prediction,
    score_prediction,
    select_samples,
)
from microscopy_benchmark.public_data import load_fnc_sample, prepare_fnc


def test_selection_is_repeatable_independent_of_order_and_reference_count():
    rows = [{"id": str(i), "split": "test", "reference_count": i} for i in range(20)]
    first = select_samples(rows, "test", 5)
    changed = [dict(row, reference_count=0) for row in rows[::-1]]
    assert [r["id"] for r in first] == [r["id"] for r in select_samples(changed, "test", 5)]
    assert len(first) == 5
    with pytest.raises(ValueError):
        select_samples(rows, "trainval", 5)


@pytest.mark.parametrize("prediction", [np.zeros((2, 2)), np.full((4, 4), -1),
                                         np.full((4, 4), .5), np.zeros((4, 4, 1))])
def test_bad_prediction_rejected(prediction):
    with pytest.raises(ValueError):
        checked_prediction(prediction, (4, 4))


def test_binary_and_polygon_scores_are_separate():
    reference = np.zeros((10, 10), "int32")
    reference[1:4, 1:4] = 1
    binary = reference > 0
    binary[7:9, 7:9] = True
    scores = score_prediction(reference, binary, reference.copy())
    assert scores["f1"] == 1
    assert scores["binary_dice"] == 1  # polygon union
    assert scores["author_binary_dice"] < 1  # original author's binary mask


def test_source_mutation_is_detected(tmp_path):
    root, _, _ = make_collection(tmp_path)
    row = prepare_fnc(root, tmp_path / "manifest.json")["samples"][0]
    (root / row["paths"]["coco"]).write_text(json.dumps({}))
    with pytest.raises(ValueError, match="hash"):
        load_fnc_sample(row, root)


def test_existing_output_rejected(tmp_path):
    from microscopy_benchmark.public_benchmark import run_public_benchmark

    root, _, _ = make_collection(tmp_path)
    manifest = tmp_path / "manifest.json"
    prepare_fnc(root, manifest)
    output = tmp_path / "report"
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_public_benchmark(manifest, root, output, "test", 1, ("watershed",), None)


def test_watershed_run_writes_complete_auditable_report(tmp_path):
    from microscopy_benchmark.public_benchmark import run_public_benchmark

    root, _, _ = make_collection(tmp_path)
    manifest = tmp_path / "manifest.json"
    prepare_fnc(root, manifest)
    output = tmp_path / "report"
    result = run_public_benchmark(manifest, root, output, "test", 1, ("watershed",), None)
    assert result["selected_count"] == 1
    assert result["models"]["watershed"]["total_reference_objects"] == 2
    assert (output / "summary.json").is_file()
    assert (output / "per-image.csv").is_file()
    assert (output / "green-test-1" / "green-test-1.png").is_file()
