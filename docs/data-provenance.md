# Data provenance

BBBC039v1 is retrieved only from the Broad Bioimage Benchmark Collection. The three authoritative artifacts are `images.zip`, `masks.zip`, and `metadata.zip`; the source page identifies the dataset as CC0.

The first successful retrieval records URL, byte size, and observed SHA-256 values without treating them as accepted. A human must review that evidence and rerun preparation with `--accept-observed-hashes`. Later runs require the accepted hashes and refuse to overwrite different bytes.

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
