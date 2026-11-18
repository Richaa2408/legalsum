# legalsum — grounded clause localisation and cited summarisation on CUAD

Research code for *LLM-Powered Legal Document Summarisation and Clause Extraction*. Given a
commercial contract, the system aims to return, for each supported CUAD clause category, either
a located span with a plain-language summary in which **every sentence cites its source span**,
or an **explicit abstention** when the evidence does not support an answer.

> **Not legal advice.** This is a research artefact. Its output is machine-generated, has a
> measured, non-zero error rate, and must be reviewed by a qualified lawyer before any use.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Repository foundation, configs, docs, policy guard tests | done |
| 2 | Pinned CUAD download, validation, offset-preserving normalisation, windows, EDA | done |
| 3 | BM25 and encoder baselines | BM25 + CUAD RoBERTa-base reproduced; own encoder fine-tune pending GPU |
| 4 | Track A (QLoRA decoder) and Track B (encoder → decoder) behind one interface | implemented + CPU smoke-tested; GPU training/eval pending |
| 5 | Evidence-only summarisation, citations, NLI verification, abstention | implemented; verifier measured on validation (D-021); decoder summaries pending GPU |
| 6 | Official-split and adversarial evaluation | not started |
| 7 | Model card, data card, error analysis, local demo | not started |

Data facts (Phase 2): see [reports/eda/README.md](reports/eda/README.md) and
[docs/data_card.md](docs/data_card.md). Baseline results: [reports/results/README.md](reports/results/README.md) (generated). Numbers will appear in `reports/results/` only when backed by an
MLflow run ID.

## Approach

```
contract ─► ingest + normalise (offset map) ─► overlapping windows ─► locate clause spans
        ─► summarise from retrieved evidence only ─► per-sentence citation
        ─► NLI / evidence-consistency check ─► accept | review | abstain
```

- **Track A** — one decoder (Mistral-7B-Instruct, QLoRA 4-bit NF4) does localisation and
  summarisation together, emitting a fixed JSON schema.
- **Track B** — an encoder extractive-QA model localises spans; the decoder only summarises the
  spans it is given.
- **Baselines** — BM25 sentence retrieval and an encoder QA model, evaluated per category before
  any fine-tuning.

## Data

CUAD v1 (The Atticus Project), 510 contracts, 41 clause categories, licensed **CC BY 4.0**.
The official split is **408 train / 102 test** contracts; validation is carved out of train only.
The archive is pinned by commit and SHA-256 in `configs/base.yaml`. Raw text is not committed.
See [docs/decisions.md](docs/decisions.md) for how these facts were verified and where they
differ from the original project report.

## Quick start (CPU)

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/legalsum-env
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/prepare_data.py   # download + verify CUAD, build splits, EDA
.venv/Scripts/python scripts/run_bm25.py       # BM25 baselines (CPU, ~2 min)
.venv/Scripts/python scripts/score_cuad_released_predictions.py  # paper reproduction (needs checkpoint)
.venv/Scripts/python scripts/run_encoder_qa.py train        # own encoder fine-tune (CUDA GPU)
.venv/Scripts/python scripts/run_track.py track_a smoke     # CPU path check (tiny model)
.venv/Scripts/python scripts/run_track.py track_b smoke     # one contract -> review JSON
.venv/Scripts/python scripts/run_pipeline.py demo      # locate -> summarise -> verify (CPU demo)
.venv/Scripts/python scripts/eval_verifier.py          # checker FPR / detection on validation
.venv/Scripts/python scripts/summarise_results.py
```

GPU jobs (encoder fine-tune, official-weights inference, Track A training, Track B evaluation)
run from [notebooks/gpu_runs.ipynb](notebooks/gpu_runs.ipynb): create the upload with
`python scripts/export_bundle.py`, merge results with `python scripts/import_gpu_results.py`.

GPU training setup and reproducibility requirements:
[docs/hardware_and_reproducibility.md](docs/hardware_and_reproducibility.md).

## Layout

```
configs/            YAML configs; every file `extends` base.yaml
data/raw/           pinned CUAD archive (git-ignored)
data/manifests/     split manifests and hashes (committed)
data/processed/     normalised contracts, windows (git-ignored)
data/derived/       adversarial partition, reference summaries (git-ignored)
docs/               decisions, reproducibility, traceability, data/model cards
reports/            EDA and evaluation outputs
scripts/            entry points for each pipeline stage
src/legalsum/       package: data, baselines, models, summarise, verify, evaluation, tracking
tests/              unit and property-based tests
```

## Limitations

The system locates and explains clause *types*; CUAD does not label clause risk, so the system
makes no judgement about whether a clause is favourable. Hallucination and omission are measured
and reported, not eliminated. Summaries are evaluated against team-written references that have
not been reviewed by a lawyer.

## Citation

Hendrycks, Burns, Chen, Ball. *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.*
arXiv:2103.06268, 2021. Dataset © The Atticus Project, CC BY 4.0.
