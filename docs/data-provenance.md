# Data provenance

BBBC039v1 is retrieved only from the Broad Bioimage Benchmark Collection. The three authoritative artifacts are `images.zip`, `masks.zip`, and `metadata.zip`; the source page identifies the dataset as CC0.

The first successful retrieval records URL, byte size, and observed SHA-256 values without treating them as accepted. A human must review that evidence and rerun preparation with `--accept-observed-hashes`. Later runs require the accepted hashes and refuse to overwrite different bytes.

Downloaded archives, extracted data, and generated manifests live under `data/` and are excluded from Git.
