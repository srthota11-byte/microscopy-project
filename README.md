# Microscopy Nuclei Benchmark

Reproducible comparison of a threshold-and-watershed baseline with pretrained StarDist for 2D fluorescence nuclei instance segmentation on BBBC039v1.

The approved design and implementation plan are under `docs/superpowers/`. Setup and usage instructions will be expanded as the tested workflow is implemented.

The [public brain fluorescence workflow](docs/public-brain-benchmark.md) imports
existing FNC v2 annotations and compares watershed, StarDist and an isolated
Cellpose-SAM worker. Public benchmark scores are separate from lab validation.

The [target-matched experiments](docs/target-matched-experiments.md) adapt DAPI
segmentation using CSRefiner labels and benchmark Iba1 counts against ACCT human
points. The trained DAPI candidate remains experimental and opt-in.

The [ordered Iba1 improvement](docs/iba1-ordered-improvement.md) compares default
and tuned Cellpose with a point-supervised counting candidate using separate
training, development and evaluation mice.
