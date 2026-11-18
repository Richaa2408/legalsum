# Hardware and reproducibility

## Environments

| Role | Minimum | Used for |
|---|---|---|
| Development (CPU) | 4 cores, 16 GB RAM, 20 GB free disk, Python 3.11 | data prep, EDA, BM25, evaluation, tests, small-model smoke runs |
| Training (GPU) | CUDA GPU with ≥ 16 GB VRAM (T4 16 GB is the floor), Linux, Python 3.11 | QLoRA Track A, DeBERTa-large / LEGAL-BERT encoder training |
| Inference (target) | 4-core CPU for quantised inference (NFR-6), or any CUDA GPU | demonstration and evaluation runs |

The development machine this repository was started on (recorded by `legalsum-env`):
Intel Core i5-1335U (12 logical cores), 15.7 GB RAM, no CUDA GPU, Windows 11, Python 3.11.0.
It **cannot** run QLoRA training: `bitsandbytes` 4-bit NF4 requires CUDA.

## Setup

```bash
py -3.11 -m venv .venv              # Windows; on Linux: python3.11 -m venv .venv
.venv/Scripts/python -m pip install -U pip   # Linux: .venv/bin/python
.venv/Scripts/python -m pip install -e ".[dev]"          # CPU core + tests
.venv/Scripts/python -m pip install -e ".[dev,ml]"       # + encoders / NLI / CPU inference
pip install -e ".[dev,train]"                            # GPU machine only
```

**Windows path-length caveat.** Keep the checkout at a short, ordinary path (e.g.
`C:\work\legalsum`). Deep or virtualised folders (such as app-managed sandboxes redirected to
another drive) make `pip install -e .` fail with `WinError 206` / `WinError 17`. Workaround if you
cannot move it: create the venv at a short path, install the dependencies listed in
`pyproject.toml` directly, and add a `.pth` file containing the absolute path of `src/` to the
venv's `site-packages`.

After installing, `legalsum-env` prints the interpreter, OS, CPU, RAM, CUDA availability and
installed package versions; attach its output to any reported run.

## What makes a run reproducible

Every reported metric must carry an MLflow run ID, and that run must record:

1. Dataset archive SHA-256 and source commit (from `configs/base.yaml`).
2. Split-manifest hash (`data/manifests/`, produced in Phase 2).
3. Resolved-config hash (`legalsum.config.config_hash`).
4. Git commit of this repository and whether the tree was dirty.
5. Base-model and adapter revisions (pinned commit hashes, not `main`).
6. Random seed and the output of `legalsum-env`.

A figure that cannot be tied to all six is not reported.

## Known sources of non-determinism

- CUDA kernels (cuBLAS, flash attention) are not bit-reproducible across GPU types; results are
  reported with bootstrap confidence intervals, and NFR-7 asks for reproduction within that
  interval, not bit-identity.
- 4-bit quantisation output differs from 8-bit / full precision; the delta is measured (NFR-10).
- Hugging Face `main` revisions change; reported runs pin commit hashes.
