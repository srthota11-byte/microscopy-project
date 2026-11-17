# Data provenance

BBBC039v1 is retrieved only from the Broad Bioimage Benchmark Collection. The three authoritative artifacts are `images.zip`, `masks.zip`, and `metadata.zip`; the source page identifies the dataset as CC0.

The three official archive SHA-256 values are pinned in
`configs/data_sources.toml`. The downloader validates archive integrity and
records its URL, byte size, and hash. Configured pins take precedence over
earlier locally accepted hashes. A custom source configuration with
unpinned hashes still uses the review and `--accept-observed-hashes` workflow.
Preparation skips `__MACOSX` sidecars and retains valid empty reference masks.
See the [CPU benchmark](bbbc039-baseline.md) for the evaluated split and decoder.

Preparation compares the file inventory and SHA-256 of cached extracted files
against the corresponding archive members. A valid cache is reused in place.
If verification fails, move the reported cache directory aside and rerun
preparation to extract a fresh copy. Failed verification leaves the prior
prepared manifest intact.

Downloaded archives, extracted data, and generated manifests live under `data/` and are excluded from Git.

The overlap source is Broad's BBBC038 `stage1_train.zip`, registered in
`configs/data_sources.toml`. Retrieval must record URL, UTC time, HTTP metadata,
size and SHA-256 and follow the same observed-then-accepted checksum review.
The audit accepts an already extracted stage1_train directory and scans only
`*/images/*`, excluding reference masks. It compares file hashes, then decoded
dtype/shape-tagged pixel hashes, then independently percentile-normalized images.
Similarity requires Pearson >= 0.999 and SSIM >= 0.99 and remains
`candidate_unverified`. Only confirmed hash matches enter the overlap subset and
are excluded from the primary official-test non-overlap cohort.
