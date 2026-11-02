import json
import tomllib

import pandas as pd
import pytest

from microscopy_benchmark.analysis import (
    freeze_configuration,
    run_validation_search,
    select_configuration,
    validate_frozen_configuration,
)


def test_selection_ranks_f1_then_mae_then_hash_and_preserves_candidates():
    rows = pd.DataFrame([
        {"config_hash": "c", "macro_f1": 0.9, "count_mae": 2, "split": "validation"},
        {"config_hash": "b", "macro_f1": 0.9, "count_mae": 1, "split": "validation"},
        {"config_hash": "a", "macro_f1": 0.9, "count_mae": 1, "split": "validation"},
        {"config_hash": "d", "macro_f1": 0.8, "count_mae": 0, "split": "validation"},
    ])
    result = select_configuration(rows)
    assert result["selected"]["config_hash"] == "a"
    assert len(result["candidates"]) == 4
    assert result == select_configuration(rows.iloc[::-1])


def test_selection_rejects_test_split():
    with pytest.raises(ValueError, match="validation"):
        select_configuration(pd.DataFrame([
            {"config_hash": "a", "macro_f1": 1, "count_mae": 0, "split": "test"}
        ]))


def test_search_rejects_held_out_split_before_reading_data(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        run_validation_search(
            tmp_path / "missing.json", {}, tmp_path / "exploratory", split="test"
        )


def test_search_rejects_frozen_output_directory(tmp_path):
    with pytest.raises(ValueError, match="exploratory"):
        run_validation_search(tmp_path / "missing.json", {}, tmp_path / "frozen")


def test_frozen_toml_is_immutable_and_checks_manifest_and_mode(tmp_path):
    selected = {
        "selected": {"config_hash": "abc", "config": {"threshold_method": "global_otsu"}},
        "candidates": [],
        "input_manifest_hash": "manifest-hash",
        "execution_mode": "cpu",
        "environment": {"versions": {"tensorflow": "2.21.0"}},
    }
    destination = tmp_path / "frozen.toml"
    freeze_configuration(selected, destination)
    payload = tomllib.loads(destination.read_text())
    assert payload["input_manifest_hash"] == "manifest-hash"
    assert json.loads(payload["selection_json"]) == selected
    with pytest.raises(FileExistsError):
        freeze_configuration(selected, destination)
    validate_frozen_configuration(destination, "manifest-hash", "cpu")
    with pytest.raises(ValueError, match="manifest"):
        validate_frozen_configuration(destination, "changed", "cpu")
    with pytest.raises(ValueError, match="mode"):
        validate_frozen_configuration(destination, "manifest-hash", "gpu")
