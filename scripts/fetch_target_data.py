"""Fetch pinned public datasets; preserve checksums and refuse changed bytes."""

import argparse
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

from microscopy_benchmark.public_data import sha256
from microscopy_benchmark.target_data import prepare_csrefiner

ACCT_REVISION = "567b4e2872e519506cc98b8562c0f6e871f8dbdc"


def prepare_dapi(root: Path):
    archive = root / "Z96512T5.zip.part"
    if not archive.exists():
        archive = root / "Z96512T5.zip"
    digest = hashlib.md5()  # official repository's integrity checksum, not authentication
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != "74c2a6af44b21a66e5c389def32c8f5b":
        raise ValueError("CSRefiner archive checksum mismatch")
    archive_sha = sha256(archive)
    if not (root / "Z96512T5").exists():
        with zipfile.ZipFile(archive) as stream:
            for member in stream.infolist():
                target = (root / member.filename).resolve()
                if (not target.is_relative_to(root.resolve()) or "\\" in member.filename
                        or (member.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError("unsafe ZIP member")
                # GEF expression matrices/full-slide images are not needed for patch training.
                if "/trainset/" in member.filename or "/testset/" in member.filename:
                    stream.extract(member, root)
    payload = prepare_csrefiner(root, root / "manifest.json")
    (root / "download.json").write_text(json.dumps({
        "url": "https://zenodo.org/records/17710903/files/Z96512T5.zip",
        "bytes": archive.stat().st_size, "md5": digest.hexdigest(), "sha256": archive_sha,
        "extraction_policy": "only provided trainset/testset patches and masks",
    }, indent=2))
    counts = {s: sum(r["split"] == s for r in payload["samples"])
              for s in ("train", "validation", "test")}
    print("CSRefiner", counts, payload["excluded"], flush=True)


def fetch_acct(root: Path):
    tree_url = f"https://api.github.com/repos/tkataras/ACCT-Data-Repository/git/trees/{ACCT_REVISION}"
    response = requests.get(tree_url, params={"recursive": 1}, timeout=45)
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated"):
        raise ValueError("GitHub returned incomplete source tree")
    selected = [r for r in tree["tree"] if r["type"] == "blob" and (
        r["path"].startswith(("Validation_data/", "Validation_Hand_Counts/"))
        or r["path"] in {"README.md", "LICENSE", "genotype.csv"})]
    root.mkdir(parents=True, exist_ok=True)

    def retrieve(row):
        target = (root / row["path"]).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ValueError("unsafe source path")
        url = ("https://raw.githubusercontent.com/tkataras/ACCT-Data-Repository/"
               f"{ACCT_REVISION}/{quote(row['path'])}")
        if target.exists():
            data = target.read_bytes()
        else:
            result = requests.get(url, timeout=60)
            result.raise_for_status()
            data = result.content
        git_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_sha != row["sha"]:
            raise ValueError(f"downloaded bytes differ from pinned source: {row['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        return {"path": row["path"], "url": url, "git_blob": git_sha,
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(retrieve, selected))
    (root / "download.json").write_text(json.dumps({"revision": ACCT_REVISION,
                                                   "files": files}, indent=2))
    print(f"ACCT fetched {len(files)} pinned source files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("dapi", "iba1"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare_dapi(args.root) if args.target == "dapi" else fetch_acct(args.root)
