"""Secure data retrieval, extraction, and canonical manifest construction."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import numpy as np
import requests

from microscopy_benchmark.io import (
    decode_bbbc039_mask,
    load_image,
    validate_image_mask_pair,
)
from microscopy_benchmark.provenance import write_json_atomic


@dataclass(frozen=True)
class DownloadSpec:
    name: str
    url: str
    expected_sha256: str | None


def download_atomic(spec: DownloadSpec, destination: Path) -> Path:
    """Stream one ZIP, validate it, and atomically promote accepted bytes."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        existing_hash = _sha256_file(destination)
        if spec.expected_sha256 is None or existing_hash == spec.expected_sha256:
            _validate_zip(destination)
            return destination
        raise RuntimeError(
            f"Refusing to overwrite accepted archive {destination}; existing SHA-256 "
            f"{existing_hash} differs from required {spec.expected_sha256}"
        )

    partial = destination.with_name(f"{destination.name}.partial")
    if partial.exists():
        stale_hash = _sha256_file(partial)
        os.replace(
            partial,
            destination.with_name(f"{destination.name}.stale-partial-{stale_hash[:12]}"),
        )

    digest = hashlib.sha256()
    try:
        with requests.get(spec.url, stream=True, timeout=(10, 120)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)
                handle.flush()
                os.fsync(handle.fileno())
    except requests.RequestException as error:
        disposition = "partial file was not created"
        if partial.exists():
            observed = _sha256_file(partial)
            quarantine = destination.with_name(
                f"{destination.name}.download-failed-{observed[:12]}"
            )
            os.replace(partial, quarantine)
            disposition = f"partial evidence preserved at {quarantine}"
        status = getattr(error.response, "status_code", None)
        status_text = f" HTTP {status};" if status is not None else ""
        raise RuntimeError(
            f"Download failed for {spec.url};{status_text} {disposition}; retry with "
            f"microscopy-benchmark prepare-bbbc039"
        ) from error

    observed_hash = digest.hexdigest()
    if spec.expected_sha256 is not None and observed_hash != spec.expected_sha256:
        quarantine = destination.with_name(
            f"{destination.name}.sha256-mismatch-{observed_hash[:12]}"
        )
        os.replace(partial, quarantine)
        raise RuntimeError(
            f"SHA-256 mismatch for {spec.url}: expected {spec.expected_sha256}, observed "
            f"{observed_hash}; evidence preserved at {quarantine}"
        )

    try:
        _validate_zip(partial)
    except (ValueError, zipfile.BadZipFile) as error:
        quarantine = destination.with_name(
            f"{destination.name}.invalid-zip-{observed_hash[:12]}"
        )
        os.replace(partial, quarantine)
        raise RuntimeError(
            f"invalid ZIP from {spec.url}; evidence preserved at {quarantine}"
        ) from error

    os.replace(partial, destination)
    return destination


def safe_extract_zip(archive: Path, destination: Path) -> list[Path]:
    """Extract one expected top-level directory without traversal or overwrite."""
    archive = Path(archive)
    destination = Path(destination)
    expected_root = archive.stem
    accepted_root = destination / expected_root
    if accepted_root.exists():
        return sorted(path for path in accepted_root.rglob("*") if path.is_file())

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{expected_root}.extracting-", dir=destination.parent)
    )
    try:
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            if not members:
                raise ValueError(f"ZIP archive is empty: {archive}")
            for member in members:
                normalized_name = member.filename.replace("\\", "/")
                member_path = PurePosixPath(normalized_name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"ZIP path traversal rejected: {member.filename}")
                if not member_path.parts or member_path.parts[0] != expected_root:
                    raise ValueError(
                        f"expected top-level directory '{expected_root}', got {member.filename!r}"
                    )
                if _is_zip_symlink(member):
                    raise ValueError(f"ZIP symbolic link rejected: {member.filename}")
                target = temporary.joinpath(*member_path.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)

        extracted_root = temporary / expected_root
        destination.mkdir(parents=True, exist_ok=True)
        os.replace(extracted_root, accepted_root)
        return sorted(path for path in accepted_root.rglob("*") if path.is_file())
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def build_bbbc039_manifest(root: Path) -> list[dict[str, object]]:
    """Validate prepared BBBC039 files and return canonical manifest rows."""
    root = Path(root)
    images = _index_files(root / "images", {".tif", ".tiff"}, "image")
    masks = _index_files(root / "masks", {".png"}, "mask")
    splits = _read_official_splits(root / "metadata")

    all_ids = set(images) | set(masks) | set(splits)
    for image_id in sorted(all_ids):
        if image_id not in images:
            raise ValueError(f"missing image for {image_id}")
        if image_id not in masks:
            raise ValueError(f"missing mask for {image_id}")
        if image_id not in splits:
            raise ValueError(f"missing official split for {image_id}")

    rows: list[dict[str, object]] = []
    for image_id in sorted(all_ids):
        image_path = images[image_id]
        mask_path = masks[image_id]
        loaded = load_image(image_path, benchmark=True)
        labels = decode_bbbc039_mask(mask_path)
        validate_image_mask_pair(loaded.array, labels)
        reference_count = int(np.unique(labels[labels > 0]).size)
        if reference_count == 0:
            raise ValueError(f"no reference instances found for {image_id}")
        rows.append(
            {
                "image_id": image_id,
                "official_split": splits[image_id],
                "image_path": image_path.relative_to(root).as_posix(),
                "mask_path": mask_path.relative_to(root).as_posix(),
                "image_shape": list(loaded.array.shape),
                "mask_shape": list(labels.shape),
                "image_dtype": str(loaded.array.dtype),
                "mask_dtype": str(labels.dtype),
                "image_sha256": _sha256_file(image_path),
                "mask_sha256": _sha256_file(mask_path),
                "reference_count": reference_count,
                "overlap_status": "not_audited",
                "inclusion_status": "pending_overlap_audit",
            }
        )
    return rows


def prepare_bbbc039(
    data_directory: Path,
    source_config: Path,
    *,
    accept_observed_hashes: bool = False,
) -> Path:
    """Prepare BBBC039 while requiring explicit acceptance of first-seen hashes."""
    data_directory = Path(data_directory)
    source_config = Path(source_config)
    raw_directory = data_directory / "raw" / "BBBC039"
    prepared_directory = data_directory / "prepared" / "BBBC039"
    provenance_directory = data_directory / "provenance" / "BBBC039"
    accepted_path = provenance_directory / "accepted-downloads.json"
    observed_path = provenance_directory / "observed-downloads.json"

    with source_config.open("rb") as handle:
        config = tomllib.load(handle)
    accepted: dict[str, object] = {}
    if accepted_path.exists():
        accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
    accepted_artifacts = {
        row["name"]: row for row in accepted.get("artifacts", []) if isinstance(row, dict)
    }

    records: list[dict[str, object]] = []
    archives: list[Path] = []
    needs_acceptance = False
    for artifact in config["artifacts"]:
        name = str(artifact["name"])
        configured_hash = str(artifact.get("expected_sha256", "")) or None
        accepted_hash = accepted_artifacts.get(name, {}).get("sha256")
        expected_hash = str(accepted_hash) if accepted_hash else configured_hash
        needs_acceptance = needs_acceptance or expected_hash is None
        archive = download_atomic(
            DownloadSpec(name, str(artifact["url"]), expected_hash),
            raw_directory / f"{name}.zip",
        )
        archives.append(archive)
        records.append(
            {
                "name": name,
                "url": str(artifact["url"]),
                "size_bytes": archive.stat().st_size,
                "sha256": _sha256_file(archive),
            }
        )

    provenance = {
        "dataset": "BBBC039v1",
        "retrieved_at_utc": datetime.now(UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "artifacts": records,
    }
    write_json_atomic(observed_path, provenance)
    if needs_acceptance and not accept_observed_hashes:
        raise RuntimeError(
            f"Observed download hashes require review at {observed_path}; rerun with "
            "--accept-observed-hashes after approval"
        )
    if needs_acceptance:
        write_json_atomic(accepted_path, provenance)

    for archive in archives:
        safe_extract_zip(archive, prepared_directory)
    manifest_path = provenance_directory / "manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "schema_version": 1,
            "dataset": "BBBC039v1",
            "images": build_bbbc039_manifest(prepared_directory),
        },
    )
    return manifest_path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        if not archive.infolist():
            raise ValueError("ZIP archive is empty")
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise ValueError(f"corrupt ZIP member: {corrupt_member}")


def _is_zip_symlink(member: zipfile.ZipInfo) -> bool:
    return ((member.external_attr >> 16) & 0o170000) == 0o120000


def _index_files(directory: Path, suffixes: set[str], kind: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"missing {kind} directory: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(candidate for candidate in directory.rglob("*") if candidate.is_file()):
        if path.suffix.lower() not in suffixes:
            continue
        image_id = path.stem
        if image_id in indexed:
            raise ValueError(f"duplicate {kind} ID: {image_id}")
        indexed[image_id] = path
    return indexed


def _read_official_splits(metadata_directory: Path) -> dict[str, str]:
    aliases = {
        "train": "train",
        "training": "train",
        "validation": "validation",
        "val": "validation",
        "test": "test",
    }
    split_files: dict[str, Path] = {}
    for path in metadata_directory.rglob("*"):
        if not path.is_file():
            continue
        key = aliases.get(path.stem.lower())
        if key is not None:
            if key in split_files:
                raise ValueError(f"duplicate metadata file for split {key}")
            split_files[key] = path
    missing = {"train", "validation", "test"} - set(split_files)
    if missing:
        raise ValueError(f"missing official split metadata: {sorted(missing)}")

    membership: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        for line in split_files[split].read_text(encoding="utf-8-sig").splitlines():
            token = line.strip().split(",", 1)[0].strip()
            if not token or token.lower() in {"filename", "image", "image_id"}:
                continue
            image_id = Path(token).stem
            if image_id in membership:
                raise ValueError(f"{image_id} appears in multiple official splits")
            membership[image_id] = split
    return membership
