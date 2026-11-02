"""Validation-only selection and immutable configuration freezing."""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from microscopy_benchmark.baseline import segment_baseline
from microscopy_benchmark.config import BaselineConfig, StarDistConfig, canonical_config_hash
from microscopy_benchmark.io import decode_bbbc039_mask, load_image
from microscopy_benchmark.metrics import aggregate_metrics, evaluate_image
from microscopy_benchmark.pretrained import load_stardist_model, segment_stardist
from microscopy_benchmark.provenance import (
    capture_environment,
    environment_identity,
    write_json_atomic,
)


def bootstrap_macro_ci(rows, metric: str, *, resamples: int = 2000, seed: int = 39) -> dict:
    """Percentile-bootstrap an image-level mean; omit undefined image values."""
    if resamples < 1:
        raise ValueError("resamples must be positive")
    values = np.asarray([row[metric] for row in rows if row[metric] is not None], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("bootstrap values must be finite")
    if values.size == 0:
        return {
            "mean": None,
            "lower": None,
            "upper": None,
            "contributing_images": 0,
            "resamples": resamples,
            "seed": seed,
        }
    samples = np.random.default_rng(seed).choice(values, size=(resamples, len(values))).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lower": float(np.percentile(samples, 2.5)),
        "upper": float(np.percentile(samples, 97.5)),
        "contributing_images": len(values),
        "resamples": resamples,
        "seed": seed,
    }


def summarize_cohorts(rows) -> dict:
    """Summarize one method and one fixed environment across the three test cohorts."""
    for key in ("environment_hash", "execution_mode"):
        if len({row[key] for row in rows}) > 1:
            raise ValueError("mixed provenance cannot enter one aggregate")
    result = {}
    for name, flag in (
        ("non_overlap_official_test", "primary_non_overlap"),
        ("complete_official_test", "complete_test"),
        ("confirmed_overlap_subset", "overlap_subset"),
    ):
        subset = [row for row in rows if row[flag]]
        summary = aggregate_metrics(subset) if subset else {"image_count": 0}
        summary["definitions"] = {
            "matching": "one-to-one instance matching at IoU >= 0.50",
            "macro": "unweighted mean across contributing images",
            "micro": "pooled TP, FP and FN across images",
            "confidence_intervals": "95% percentile bootstrap of images; 2000 resamples; seed 39",
        }
        summary["interpretation"] = (
            "small-cohort descriptive"
            if name == "non_overlap_official_test" and len(subset) < 10
            else "descriptive benchmark"
        )
        summary["confidence_intervals"] = {
            metric: bootstrap_macro_ci(subset, metric)
            for metric in ("f1", "absolute_count_error", "mean_matched_iou")
        }
        result[name] = summary
    return result


def run_frozen_evaluation(
    frozen_path: Path,
    manifest_path: Path,
    inclusion_path: Path,
    output_root: Path,
    *,
    execution_mode: str = "cpu",
    image_root: Path | None = None,
) -> Path:
    """Evaluate frozen choices on official test images in a new immutable run folder."""
    frozen_path, manifest_path, inclusion_path = map(
        Path, (frozen_path, manifest_path, inclusion_path)
    )
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    frozen = validate_frozen_configuration(frozen_path, manifest_hash, execution_mode)
    environment = capture_environment(execution_mode)
    environment_hash = environment_identity(environment)
    if environment_hash != environment_identity(frozen["environment"]):
        raise ValueError("current environment differs from frozen environment provenance")
    inclusion = json.loads(inclusion_path.read_text("utf-8"))
    if inclusion["manifest_sha256"] != manifest_hash:
        raise ValueError("inclusion manifest provenance differs from input manifest")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    membership = {row["image_id"]: row for row in inclusion["images"]}
    test_rows = sorted(
        [row for row in manifest["images"] if row["official_split"] == "test"],
        key=lambda row: row["image_id"],
    )
    if not test_rows:
        raise ValueError("no official test images")
    if len({row["image_id"] for row in test_rows}) != len(test_rows):
        raise ValueError("duplicate test image IDs")
    root = Path(
        image_root or manifest.get("image_root", manifest_path.parents[2] / "prepared" / "BBBC039")
    ).resolve()
    provenance = {
        "frozen_config_hash": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "input_manifest_hash": manifest_hash,
        "inclusion_manifest_hash": hashlib.sha256(inclusion_path.read_bytes()).hexdigest(),
        "environment_hash": environment_hash,
        "execution_mode": execution_mode,
    }
    run_id = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    destination = Path(output_root) / "frozen" / run_id
    selections = frozen["selections"]
    if not selections or set(selections) - {"baseline", "stardist"}:
        raise ValueError("frozen selections must contain supported methods")
    configurations = {}
    for method, selection in selections.items():
        model_type = BaselineConfig if method == "baseline" else StarDistConfig
        config = model_type.model_validate(selection["selected"]["config"])
        if canonical_config_hash(config) != selection["selected"]["config_hash"]:
            raise ValueError("frozen configuration hash mismatch")
        configurations[method] = config
    destination.mkdir(parents=True, exist_ok=False)
    provenance.update({"command": list(sys.argv), "environment": environment})
    write_json_atomic(destination / "provenance.json", provenance)
    model = load_stardist_model() if "stardist" in selections else None
    exported = []
    summaries = {}
    for method, config in configurations.items():
        directory = destination / method
        directory.mkdir()
        metrics = []
        for row in test_rows:
            identifier = row["image_id"]
            if Path(identifier).name != identifier or identifier in {".", ".."}:
                raise ValueError("unsafe image ID")
            member = membership[identifier]
            if member["official_split"] != "test" or not member["complete_test"]:
                raise ValueError("inclusion manifest does not match official test split")
            confirmed = member["overlap_status"] == "confirmed"
            if member["primary_non_overlap"] != (not confirmed) or (
                member["overlap_subset"] != confirmed
            ):
                raise ValueError("inconsistent cohort membership")
            paths = [(root / row[key]).resolve() for key in ("image_path", "mask_path")]
            if any(not path.is_relative_to(root) for path in paths):
                raise ValueError("image or mask escapes prepared root")
            for key, path in zip(("image_sha256", "mask_sha256"), paths, strict=True):
                if key in row and hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
                    raise ValueError("input file hash differs from manifest")
            image = load_image(paths[0], benchmark=True).array
            reference = decode_bbbc039_mask(paths[1])
            prediction = (
                segment_baseline(image, config)
                if method == "baseline"
                else segment_stardist(image, config, model)
            )
            tifffile.imwrite(directory / f"{identifier}.tif", prediction)
            metrics.append(
                {
                    "image_id": identifier,
                    "method": method,
                    "config_hash": canonical_config_hash(config),
                    "environment_hash": environment_hash,
                    "execution_mode": execution_mode,
                    **{
                        key: member[key]
                        for key in ("primary_non_overlap", "complete_test", "overlap_subset")
                    },
                    **evaluate_image(reference, prediction),
                }
            )
        summaries[method] = summarize_cohorts(metrics)
        exported.extend(metrics)
    pd.DataFrame(exported).to_csv(destination / "per-image.csv", index=False)
    write_json_atomic(destination / "aggregate.json", summaries)
    write_json_atomic(destination / "status.json", {"status": "complete", "run_id": run_id})
    return destination


def select_configuration(results: pd.DataFrame) -> dict[str, object]:
    """Select by macro F1 at IoU .50, then count MAE, then stable config hash."""
    if results.empty or not results["split"].eq("validation").all():
        raise ValueError("selection requires only nonempty validation results")
    if not np.isfinite(results[["macro_f1", "count_mae"]].to_numpy()).all():
        raise ValueError("candidate scores must be finite")
    ranked = results.sort_values(
        ["macro_f1", "count_mae", "config_hash"], ascending=[False, True, True]
    ).to_dict("records")
    return {
        "selected": ranked[0],
        "candidates": ranked,
        "selection_rule": "macro_f1@IoU0.50 descending; count_mae ascending; config_hash ascending",
    }


def build_review_packet(
    run_directory: Path, manifest_path: Path, output: Path, *, method: str
) -> Path:
    """Build a fixed review packet from completed frozen outputs, without tuning."""
    import matplotlib.pyplot as plt

    from microscopy_benchmark.matching import match_instances
    from microscopy_benchmark.visualization import (
        classify_failure_candidates,
        compute_condition_descriptors,
        exploratory_condition_summary,
        render_overlay,
        select_review_images,
    )

    run_directory, manifest_path, output = map(Path, (run_directory, manifest_path, output))
    status = json.loads((run_directory / "status.json").read_text("utf-8"))
    if status["status"] != "complete":
        raise ValueError("review requires a completed frozen run")
    provenance = json.loads((run_directory / "provenance.json").read_text("utf-8"))
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != provenance["input_manifest_hash"]:
        raise ValueError("review manifest differs from frozen run")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    root = Path(
        manifest.get("image_root", manifest_path.parents[2] / "prepared" / "BBBC039")
    ).resolve()
    indexed = {row["image_id"]: row for row in manifest["images"]}
    table = pd.read_csv(run_directory / "per-image.csv")
    table = table[table["method"] == method]
    if table.empty:
        raise ValueError("requested method has no measured outputs")
    rows, all_flags = [], {}
    for row in table.to_dict("records"):
        source = indexed[row["image_id"]]
        paths = [(root / source[key]).resolve() for key in ("image_path", "mask_path")]
        if any(not path.is_relative_to(root) for path in paths):
            raise ValueError("review image path escapes prepared root")
        image = load_image(paths[0], benchmark=True).array
        reference = decode_bbbc039_mask(paths[1])
        prediction = tifffile.imread(run_directory / method / f"{row['image_id']}.tif")
        flags = classify_failure_candidates(
            match_instances(reference, prediction), reference, prediction
        )
        all_flags[row["image_id"]] = flags
        rows.append(
            {
                **row,
                **compute_condition_descriptors(image, reference),
                "unmatched_prediction_rate": row["fp"] / max(1, row["predicted_count"]),
                "merge_split_count": sum(flag["category"] in {"merge", "split"} for flag in flags),
            }
        )
    descriptors = pd.DataFrame(rows)
    selected = select_review_images(descriptors)
    output.mkdir(parents=True, exist_ok=False)
    descriptors.to_csv(output / "conditions.csv", index=False)
    write_json_atomic(
        output / "exploratory-summary.json", exploratory_condition_summary(descriptors)
    )
    write_json_atomic(
        output / "selection.json",
        {
            "method": method,
            "run_id": status["run_id"],
            "selections": selected,
            "flags": all_flags,
            "qualitative_status": "incomplete",
            "provenance": provenance,
        },
    )
    review = []
    for row in selected:
        identifier = row["image_id"]
        source = indexed[identifier]
        image = load_image(root / source["image_path"], benchmark=True).array
        reference = decode_bbbc039_mask(root / source["mask_path"])
        prediction = tifffile.imread(run_directory / method / f"{identifier}.tif")
        figure = render_overlay(image, reference, prediction, title=f"{identifier}: {method}")
        figure.savefig(output / f"{identifier}.png", dpi=150)
        plt.close(figure)
        review.append(
            {
                "image_id": identifier,
                "selection_reason": row["selection_reason"],
                "dim_nuclei": "",
                "debris": "",
                "crowding": "",
                "merge_split_plausible": "",
                "notes": "",
                "status": "unverified",
            }
        )
    pd.DataFrame(review).to_csv(output / "human-review.csv", index=False)
    return output


def freeze_configuration(selected: Mapping[str, object], destination: Path) -> Path:
    """Create an exclusive TOML snapshot, embedding canonical selection evidence."""
    if selected["execution_mode"] not in {"cpu", "gpu"}:
        raise ValueError("execution mode must be cpu or gpu")
    serialized = json.dumps(dict(selected), sort_keys=True, allow_nan=False)
    payload = {
        "schema_version": 1,
        "input_manifest_hash": selected["input_manifest_hash"],
        "execution_mode": selected["execution_mode"],
        "selection_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "selection_json": serialized,
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        for key, value in payload.items():
            handle.write(f"{key} = {json.dumps(value)}\n")
    return destination


def validate_frozen_configuration(path: Path, manifest_hash: str, mode: str) -> dict:
    frozen = tomllib.loads(Path(path).read_text("utf-8"))
    if frozen["input_manifest_hash"] != manifest_hash:
        raise ValueError("current manifest differs from frozen manifest")
    if frozen["execution_mode"] != mode:
        raise ValueError("current execution mode differs from frozen mode")
    serialized = frozen["selection_json"]
    if hashlib.sha256(serialized.encode()).hexdigest() != frozen["selection_sha256"]:
        raise ValueError("frozen selection integrity check failed")
    return json.loads(serialized)


def run_validation_search(
    manifest_path: Path,
    candidates: Mapping[str, list[BaselineConfig | StarDistConfig]],
    output: Path,
    *,
    execution_mode: str = "cpu",
    split: str = "validation",
    image_root: Path | None = None,
) -> Path:
    """Run exploratory predictions on validation (or one training smoke image)."""
    if split not in {"validation", "train"}:
        raise ValueError("search permits validation; smoke permits train only")
    output = Path(output).resolve()
    if "exploratory" not in output.parts or "frozen" in output.parts:
        raise ValueError("output must be under exploratory and outside frozen results")
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text("utf-8"))
    root = Path(
        image_root or manifest.get("image_root", manifest_path.parents[2] / "prepared" / "BBBC039")
    ).resolve()
    rows = [row for row in manifest["images"] if row["official_split"] == split]
    rows.sort(key=lambda row: row["image_id"])
    if split == "train":
        rows = rows[:1]
    if not rows:
        raise ValueError(f"manifest has no {split} images")
    environment = capture_environment(execution_mode)
    output.mkdir(parents=True, exist_ok=False)
    model = load_stardist_model() if candidates.get("stardist") else None
    scores = []
    for method, configurations in candidates.items():
        for config in configurations:
            config_hash = canonical_config_hash(config)
            directory = output / method / config_hash
            directory.mkdir(parents=True)
            metrics = []
            for row in rows:
                paths = [(root / row[key]).resolve() for key in ("image_path", "mask_path")]
                if any(not path.is_relative_to(root) for path in paths):
                    raise ValueError("image or mask path escapes prepared root")
                image = load_image(paths[0], benchmark=True).array
                reference = decode_bbbc039_mask(paths[1])
                if method == "baseline" and isinstance(config, BaselineConfig):
                    prediction = segment_baseline(image, config)
                elif method == "stardist" and isinstance(config, StarDistConfig):
                    prediction = segment_stardist(image, config, model)
                else:
                    raise ValueError(f"unsupported adapter/configuration pair: {method}")
                identifier = Path(row["image_id"]).name
                tifffile.imwrite(directory / f"{identifier}.tif", prediction)
                metrics.append({"image_id": identifier, **evaluate_image(reference, prediction)})
            pd.DataFrame(metrics).to_csv(directory / "per-image.csv", index=False)
            scores.append(
                {
                    "method": method,
                    "config_hash": config_hash,
                    "config": config.model_dump(mode="json"),
                    "split": split,
                    **aggregate_metrics(metrics),
                }
            )
    selections = {}
    if split == "validation":
        for method in candidates:
            subset = [score for score in scores if score["method"] == method]
            selections[method] = select_configuration(pd.DataFrame(subset))
    destination = output / "search.json"
    write_json_atomic(
        destination,
        {
            "candidates": scores,
            "selections": selections,
            "input_manifest_hash": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "execution_mode": execution_mode,
            "environment": environment,
        },
    )
    return destination
