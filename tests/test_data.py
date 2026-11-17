from __future__ import annotations

import hashlib
import json
import threading
import tomllib
import zipfile
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from microscopy_benchmark.data import (
    DownloadSpec,
    build_bbbc039_manifest,
    download_atomic,
    prepare_bbbc039,
    safe_extract_zip,
)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return


@pytest.fixture
def local_http_server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    root = tmp_path / "server"
    root.mkdir()
    def handler(*args: object, **kwargs: object) -> _QuietHandler:
        return _QuietHandler(*args, directory=root, **kwargs)

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", root
    finally:
        server.shutdown()
        thread.join()


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def _zip_directory(path: Path, directory: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        members = sorted(
            candidate for candidate in directory.rglob("*") if candidate.is_file()
        )
        for member in members:
            archive.write(member, member.relative_to(directory.parent).as_posix())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_download_atomic_promotes_only_valid_matching_zip(
    tmp_path: Path, local_http_server: tuple[str, Path]
) -> None:
    base_url, server_root = local_http_server
    source = server_root / "images.zip"
    _write_zip(source, {"images/example.tif": b"image-bytes"})
    destination = tmp_path / "downloads" / "images.zip"

    result = download_atomic(
        DownloadSpec("images", f"{base_url}/images.zip", _sha256(source)), destination
    )

    assert result == destination
    assert destination.read_bytes() == source.read_bytes()
    assert list(destination.parent.glob("*.partial")) == []


def test_download_atomic_reports_http_failure_and_retry_command(
    tmp_path: Path, local_http_server: tuple[str, Path]
) -> None:
    base_url, _ = local_http_server
    destination = tmp_path / "missing.zip"

    with pytest.raises(RuntimeError) as error:
        download_atomic(DownloadSpec("missing", f"{base_url}/missing.zip", None), destination)

    message = str(error.value)
    assert f"{base_url}/missing.zip" in message
    assert "404" in message
    assert "prepare-bbbc039" in message
    assert not destination.exists()


def test_download_atomic_quarantines_checksum_mismatch(
    tmp_path: Path, local_http_server: tuple[str, Path]
) -> None:
    base_url, server_root = local_http_server
    source = server_root / "masks.zip"
    _write_zip(source, {"masks/mask.png": b"mask-bytes"})
    destination = tmp_path / "masks.zip"

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_atomic(DownloadSpec("masks", f"{base_url}/masks.zip", "0" * 64), destination)

    assert not destination.exists()
    assert len(list(tmp_path.glob("masks.zip.sha256-mismatch-*"))) == 1


def test_download_atomic_quarantines_invalid_zip(
    tmp_path: Path, local_http_server: tuple[str, Path]
) -> None:
    base_url, server_root = local_http_server
    source = server_root / "metadata.zip"
    source.write_bytes(b"not a zip")
    destination = tmp_path / "metadata.zip"

    with pytest.raises(RuntimeError, match="invalid ZIP"):
        download_atomic(
            DownloadSpec("metadata", f"{base_url}/metadata.zip", _sha256(source)), destination
        )

    assert not destination.exists()
    assert len(list(tmp_path.glob("metadata.zip.invalid-zip-*"))) == 1


def test_download_atomic_reuses_identical_accepted_archive(tmp_path: Path) -> None:
    destination = tmp_path / "images.zip"
    _write_zip(destination, {"images/example.tif": b"accepted"})

    result = download_atomic(
        DownloadSpec("images", "http://127.0.0.1:1/unreachable.zip", _sha256(destination)),
        destination,
    )

    assert result == destination


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    _write_zip(archive, {"images/ok.tif": b"ok", "../escape.txt": b"bad"})

    with pytest.raises(ValueError, match="path traversal"):
        safe_extract_zip(archive, tmp_path / "extracted")

    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_zip_rejects_unexpected_top_level_layout(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    _write_zip(archive, {"unexpected/example.tif": b"bad"})

    with pytest.raises(ValueError, match="expected top-level directory 'images'"):
        safe_extract_zip(archive, tmp_path / "extracted")


def test_safe_extract_zip_ignores_bbbc039_macos_metadata(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    _write_zip(archive, {
        "images/sample.tif": b"image-bytes",
        "__MACOSX/": b"",
        "__MACOSX/images/._sample.tif": b"sidecar",
    })
    destination = tmp_path / "extracted"
    assert safe_extract_zip(archive, destination) == [destination / "images/sample.tif"]
    assert not (destination / "__MACOSX").exists()


def _write_dataset(root: Path) -> None:
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    (root / "metadata").mkdir()
    for index, image_id in enumerate(("train_a", "val_b", "test_c"), start=1):
        image = np.full((3, 4), index * 100, dtype=np.uint16)
        mask = np.zeros((3, 4, 3), dtype=np.uint8)
        mask[0, :index, 0] = 100
        tifffile.imwrite(root / "images" / f"{image_id}.tif", image)
        Image.fromarray(mask, mode="RGB").save(root / "masks" / f"{image_id}.png")
    (root / "metadata" / "train.txt").write_text("train_a\n", encoding="utf-8")
    (root / "metadata" / "validation.txt").write_text("val_b\n", encoding="utf-8")
    (root / "metadata" / "test.txt").write_text("test_c\n", encoding="utf-8")


def test_build_manifest_is_canonical_and_complete(tmp_path: Path) -> None:
    _write_dataset(tmp_path)

    first = build_bbbc039_manifest(tmp_path)
    second = build_bbbc039_manifest(tmp_path)

    assert [row["image_id"] for row in first] == ["test_c", "train_a", "val_b"]
    assert [row["official_split"] for row in first] == ["test", "train", "validation"]
    assert all(row["image_shape"] == [3, 4] for row in first)
    assert all(row["image_dtype"] == "uint16" for row in first)
    assert all(row["reference_count"] == 1 for row in first)
    assert all(len(row["image_sha256"]) == 64 for row in first)
    assert all(len(row["mask_sha256"]) == 64 for row in first)
    assert all(row["overlap_status"] == "not_audited" for row in first)
    assert all(row["inclusion_status"] == "pending_overlap_audit" for row in first)
    assert json.dumps(first, sort_keys=True, separators=(",", ":")) == json.dumps(
        second, sort_keys=True, separators=(",", ":")
    )


def test_build_manifest_rejects_duplicate_split_membership(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    with (tmp_path / "metadata" / "test.txt").open("a", encoding="utf-8") as handle:
        handle.write("train_a\n")

    with pytest.raises(ValueError, match="multiple official splits"):
        build_bbbc039_manifest(tmp_path)


def test_build_manifest_rejects_missing_mask(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    (tmp_path / "masks" / "val_b.png").unlink()

    with pytest.raises(ValueError, match="missing mask.*val_b"):
        build_bbbc039_manifest(tmp_path)


def test_build_manifest_rejects_shape_mismatch(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    wrong_shape = np.zeros((2, 4, 3), dtype=np.uint8)
    wrong_shape[0, 0] = (1, 2, 3)
    Image.fromarray(wrong_shape, mode="RGB").save(tmp_path / "masks" / "test_c.png")

    with pytest.raises(ValueError, match="does not match"):
        build_bbbc039_manifest(tmp_path)


def test_build_manifest_keeps_empty_reference_mask(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8), mode="RGB").save(
        tmp_path / "masks" / "train_a.png"
    )

    rows = build_bbbc039_manifest(tmp_path)
    assert next(row for row in rows if row["image_id"] == "train_a")["reference_count"] == 0


def test_data_sources_config_lists_only_official_bbbc039_archives() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "data_sources.toml"

    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    assert config["dataset"]["source_page"] == "https://bbbc.broadinstitute.org/BBBC039"
    assert config["dataset"]["license"] == "CC0"
    assert [artifact["name"] for artifact in config["artifacts"]] == [
        "images",
        "masks",
        "metadata",
    ]
    assert [artifact["url"] for artifact in config["artifacts"]] == [
        "https://data.broadinstitute.org/bbbc/BBBC039/images.zip",
        "https://data.broadinstitute.org/bbbc/BBBC039/masks.zip",
        "https://data.broadinstitute.org/bbbc/BBBC039/metadata.zip",
    ]
    for artifact in config["artifacts"]:
        checksum = artifact["expected_sha256"]
        assert len(checksum) == 64
        assert bytes.fromhex(checksum)


def test_prepare_bbbc039_requires_review_before_accepting_first_hashes(
    tmp_path: Path, local_http_server: tuple[str, Path]
) -> None:
    base_url, server_root = local_http_server
    source_tree = tmp_path / "source-tree"
    _write_dataset(source_tree)
    for name in ("images", "masks", "metadata"):
        _zip_directory(server_root / f"{name}.zip", source_tree / name)
    config = tmp_path / "sources.toml"
    config.write_text(
        "\n".join(
            [
                '[dataset]',
                'name = "BBBC039v1"',
                *[
                    "\n[[artifacts]]\n"
                    f'name = "{name}"\n'
                    f'url = "{base_url}/{name}.zip"\n'
                    'expected_sha256 = ""'
                    for name in ("images", "masks", "metadata")
                ],
            ]
        ),
        encoding="utf-8",
    )
    data_directory = tmp_path / "data"

    with pytest.raises(RuntimeError, match="require review"):
        prepare_bbbc039(data_directory, config)

    observed_path = data_directory / "provenance" / "BBBC039" / "observed-downloads.json"
    observed = json.loads(observed_path.read_text(encoding="utf-8"))
    assert observed["retrieved_at_utc"].endswith("Z")
    assert not (data_directory / "prepared" / "BBBC039").exists()

    manifest_path = prepare_bbbc039(data_directory, config, accept_observed_hashes=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["images"]) == 3
    assert (data_directory / "provenance" / "BBBC039" / "accepted-downloads.json").exists()


@pytest.fixture
def pinned_dataset(tmp_path):
    source = tmp_path / "source"
    _write_dataset(source)
    data = tmp_path / "data"
    raw = data / "raw/BBBC039"
    raw.mkdir(parents=True)
    sections = []
    for kind in ("images", "masks", "metadata"):
        archive = raw / f"{kind}.zip"
        _zip_directory(archive, source / kind)
        sections.append(
            f'[[artifacts]]\nname = "{kind}"\nurl = "https://example.invalid/{kind}.zip"\n'
            f'expected_sha256 = "{_sha256(archive)}"\n'
        )
    config = tmp_path / "sources.toml"
    config.write_text("\n".join(sections), encoding="utf-8")
    manifest = prepare_bbbc039(data, config)
    return data, raw, config, manifest


@pytest.mark.parametrize("damage", ["modified TIFF", "missing TIFF", "extra file", "corrupt ZIP"])
def test_prepare_rejects_damaged_cache_and_preserves_manifest(pinned_dataset, damage):
    data, raw, config, manifest = pinned_dataset
    original = manifest.read_bytes()
    image = data / "prepared/BBBC039/images/test_c.tif"
    if damage == "modified TIFF":
        tifffile.imwrite(image, np.full((3, 4), 999, dtype=np.uint16))
    elif damage == "missing TIFF":
        image.unlink()
    elif damage == "extra file":
        (image.parent / "extra.csv").write_text("unexpected")
    else:
        (raw / "images.zip").write_bytes(b"corrupt")

    match = "SHA-256" if damage == "corrupt ZIP" else "Extracted cache"
    with pytest.raises((ValueError, RuntimeError), match=match):
        prepare_bbbc039(data, config)
    assert manifest.read_bytes() == original


def test_prepare_reuses_verified_cache_without_rewriting(pinned_dataset):
    data, _, config, manifest = pinned_dataset
    original = manifest.read_bytes()
    image = data / "prepared/BBBC039/images/test_c.tif"
    timestamp = image.stat().st_mtime_ns
    assert prepare_bbbc039(data, config) == manifest
    assert image.stat().st_mtime_ns == timestamp
    assert manifest.read_bytes() == original


def test_configured_archive_pin_overrides_local_acceptance(pinned_dataset):
    data, raw, config, manifest = pinned_dataset
    original = manifest.read_bytes()
    archive = raw / "metadata.zip"
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr("metadata/readme.txt", "untrusted revision")
    (manifest.parent / "accepted-downloads.json").write_text(json.dumps({
        "artifacts": [{"name": "metadata", "sha256": _sha256(archive)}],
    }))
    with pytest.raises(RuntimeError, match="SHA-256"):
        prepare_bbbc039(data, config, accept_observed_hashes=True)
    assert manifest.read_bytes() == original
