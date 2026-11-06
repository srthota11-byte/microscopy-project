# Microscopy Nuclei Benchmark

Reproducible comparison of a threshold-and-watershed baseline with pretrained StarDist for 2D fluorescence nuclei instance segmentation on BBBC039v1.

The approved design and implementation plan are under `docs/superpowers/`. Setup and usage instructions will be expanded as the tested workflow is implemented.

The [public brain fluorescence workflow](docs/public-brain-benchmark.md) imports
existing FNC v2 annotations and compares watershed, StarDist and an isolated
Cellpose-SAM worker. Public benchmark scores are separate from lab validation.
