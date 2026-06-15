# Geo/Polar-Group-SSC

This repository implements the geometry-residual model-merging framework described
in `paper/main.tex`.

The core package is NumPy-first so that the method can be tested without a GPU:

- orthogonal Procrustes and left-polar decompositions,
- Cayley and log-Euclidean matrix maps,
- conflict-aware group-wise SSC merging,
- delta, TIES, DARE+TIES, OrthoMerge-style, Geo-Group-SSC, and Polar-Group-SSC baselines,
- low-rank private residual experts,
- controlled synthetic experiments that stress shared, private, and conflict residual structure.

Large CLIP/GLUE/LoRA benchmark scripts are intentionally scaffolded separately from
the numerical core because those runs require public fine-tuned checkpoints and GPU
evaluation.

## Quick start

```bash
PYTHONPATH=src /Users/han/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m unittest discover -s tests
PYTHONPATH=src /Users/han/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/run_synthetic_experiment.py
```

Outputs are written to `results/synthetic/`, `figures/`, and `paper/generated/`.

