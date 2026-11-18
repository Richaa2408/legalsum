# Decision log

Each entry records what was decided, the evidence, and what would change it. Entries are
append-only; superseded decisions are marked, not deleted.

## D-001 — Dataset source and pin (2026-10-26)

**Decision.** Use CUAD v1 from the official `data.zip` in the Atticus Project GitHub repository,
pinned to commit `67faa0e6023b04fcaae6cc09497ab00e5d63a2a2` and SHA-256
`f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a` (18,309,308 bytes).

**Evidence.** The repository has moved from `TheAtticusProject/cuad` to
`The-Atticus-Project/cuad` (GitHub returns a 301). `data.zip` was last changed in commit
`7aad6491…` (2021-03-11), so pinning the later head commit pins the same bytes. The archive
holds `CUADv1.json`, `train_separate_questions.json` and `test.json`; all report
`"version": "aok_v1.0"`.

**Not used.** The Hugging Face `theatticusproject/cuad-qa` loader script calls `.strip()` on
every context and answer text. Stripping a context with leading whitespace shifts every
`answer_start`, which would break requirement 5 (exact offsets). We read the raw JSON instead.

## D-002 — Licence correction (2026-10-26)

**Decision.** Record the dataset licence as **CC BY 4.0**, not Apache 2.0.

**Evidence.** The HF dataset card metadata (`license: cc-by-4.0`) and the official loader's
`_LICENSE` string ("CUAD is licensed under the Creative Commons Attribution 4.0 (CC BY 4.0)
license"). The project report and presentation state Apache 2.0; that is incorrect.
**Consequence.** Attribution to The Atticus Project is required in the data card, README and any
redistributed derived data (e.g. the adversarial partition).

## D-003 — Official split sizes (2026-10-26)

**Decision.** The official split is **408 train / 102 test contracts**, not 400 / 110.

**Evidence.** Counted directly from the pinned archive:

| File | Contracts | QA items | Answers |
|---|---:|---:|---:|
| `CUADv1.json` | 510 | 20,910 | 13,823 |
| `train_separate_questions.json` | 408 | 22,450 | 11,180 |
| `test.json` | 102 | 4,182 | 2,643 |

408 + 102 = 510 and 11,180 + 2,643 = 13,823, so train and test partition the full corpus.
The train file has more QA items than 408 × 41 = 16,728; the cause is investigated in Phase 2
and must be understood before any per-category training data is built.

**Consequence.** The derived validation split is taken from the 408 train contracts
(10%, grouped by contract, fixed seed), replacing the report's "360 / 40".

## D-004 — Headline extraction metric (2026-10-26)

**Decision.** Primary metrics follow the CUAD paper: AUPR and precision at 80% recall, on the
head-10 categories (gated) and all 41 (descriptive). Span precision / recall / F1 are also
reported, as the brief requires, with the matching rule stated next to every number.

## D-005 — Compute split (2026-10-26)

**Decision.** Development, data processing, BM25, evaluation and small-model smoke tests run
on the local CPU machine. QLoRA training (Track A) and large-encoder training run on an
external CUDA GPU (e.g. a Colab/Kaggle T4 or a university GPU) from the same pinned
configuration. No result is reported from a smoke-test model.

## D-006 — Self-hosting constraint (2026-10-26)

**Decision.** No dependency on proprietary inference APIs. All models are open-weight and loaded
locally. A test (`tests/unit/test_policy.py`) fails the build if source code imports a hosted
LLM client or a config enables one.

## D-007 — Annotation source and the 22,450 train items (2026-10-26)

**Finding.** `train_separate_questions.json` splits every multi-answer question into one QA item
per answer, suffixing the category (`Parties_0` … `Parties_4`). That is why it has 22,450 items
instead of 408 × 41. Regrouped by base category, its answers and contexts are identical to the
corresponding contracts in `CUADv1.json`; `test.json` is likewise identical. Train ∪ test titles
equal the 510 corpus titles with no overlap, and all 13,823 `answer_start` offsets slice exactly.

**Decision.** Annotations are read from `CUADv1.json`; split membership from the official train /
test files. `legalsum.data.cuad.load_corpus` re-checks all of the above on every run and refuses
to proceed on any mismatch.

## D-008 — Normalisation contract (2026-10-26)

**Decision.** Cluster-local normalisation (see `legalsum/data/normalise.py`): whitespace and
invisible format characters (`Cf`) collapse to one `" "` or `"\n"` (or vanish if only format
characters); other characters get NFKC unless NFKC would inject whitespace/format characters.
Every normalised character maps to its original cluster.

**Evidence.** Property-based tests (Hypothesis) on adversarial Unicode found one real defect
during development: NFKC turns spacing marks such as U+00AF into `" " + combining mark`, which
re-introduced whitespace after the collapse step. Fixed by keeping such clusters unchanged.
On the real corpus, **all 13,823 gold spans round-trip exactly** (original → normalised →
original), asserted by the pipeline and by `tests/unit/test_cuad_data.py`.

## D-009 — Windowing (2026-10-26)

**Decision.** 4,000-character windows with a 3,000 stride (1,000 overlap) on normalised text.
Any span ≤ 1,000 characters is guaranteed to fit in some window (property-tested). 323 gold spans
are longer than the overlap and 35 are not fully inside any window, so model evaluation must
merge predictions across adjacent windows rather than score windows independently. Encoder QA
models apply their own token-level stride inside this scheme.

## D-010 — Near-duplicate policy and validation split (2026-10-26)

**Decision.** Exact Jaccard on word 5-gram shingle sets (MinHash-LSH only proposes candidates).
Char 5-grams were rejected: over legal English they make unrelated contracts look similar.
Pairs ≥ 0.5 are reported; ≥ 0.8 counts as leakage and as one cluster. The official split is not
changed. Validation (41 contracts = 10% of 408) is drawn from official train by whole cluster,
seed 13.

**Finding.** No pair ≥ 0.8 crosses the official train/test boundary. One test contract has a
train neighbour at 0.76 (two Ideanomics content-licence agreements); it is listed in
`near_duplicates.json` so results can also be reported without it. CUAD contains one exact
duplicate inside train (`ADUROBIOTECH…CONSULTING AGREEMENT` and its `(1)` copy).

## D-011 — Head-10 selection (2026-10-26)

**Decision.** Top 10 categories by the number of official-train contracts with ≥ 1 span
(test counts not used), written to `data/manifests/head10.json`. Rank 10 (Audit Rights, 176
contracts) is separated from rank 11 (Termination For Convenience, 154); every head-10 category
has ≥ 20 test contracts.

**Open issue for the project owner.** Five of the ten (Document Name, Parties, Agreement Date,
Effective Date, Expiration Date) are document metadata found near the start of almost every
contract, not substantive clauses. They are likely to be easy and will lift head-10 averages.
The report's intent ("risk clause" review) may be better served by also reporting — or gating
on — a substantive-clause subset. Not changed without a decision (loop L1).

## D-012 — Evaluation protocol and parity with CUAD (2026-10-26)

**Decision.** Headline extraction metrics use CUAD's official protocol, reimplemented in
`legalsum.evaluation.cuad_metrics` (the reference `evaluate.py` has no licence file, so it is not
vendored). `scripts/check_cuad_metric_parity.py` downloads the reference at the pinned commit and
compares both on randomised predictions built from real test answers: **20/20 trials agree
exactly** (difference 0.0), including trials with non-zero precision at 80% / 90% recall.

Protocol details reproduced on purpose, because they change numbers:
- the reference's precision-at-recall loop never examines the final threshold (0);
- `Parties` also matches when the gold answer is a substring of the prediction;
- duplicate prediction strings are merged (we keep the max probability; the reference keeps the
  last; identical when strings are unique, which they are in our outputs).

Additions (ours, reported separately): character-offset span P/R/F1 at IoU ≥ 0.5 with a
threshold fixed on validation; "max recall"; bootstrap 95% CIs resampling contracts.

## D-013 — BM25 baseline design (2026-10-26)

**Decision.** Line/sentence segments of normalised text; IDF from train segments only; two query
variants (CUAD question only vs. question + 30 train-derived expansion terms); per-category
logistic calibration of scores fitted on validation segments (CUAD's metric thresholds one global
probability, so raw BM25 scores must be made comparable across categories).

**Known limitation.** Sentence units cannot reach Jaccard ≥ 0.5 against very short gold spans
(dates, names), so BM25's maximum recall stays well below 80% and its P@80R is 0 by protocol.
This is a property of the baseline, reported with "max recall", not a metric bug.

## D-014 — Encoder baselines (2026-10-26)

**Decision.** Two encoder baselines share `EncoderQALocalizer` (SQuAD-v2 post-processing on
normalised text, offsets mapped back, CUAD's 64-token question truncation, 512 / 256 windows):

1. **CUAD official RoBERTa-base** (Zenodo 4599830, CC BY 4.0, md5-verified). It was trained on
   all 408 official-train contracts, which include our validation split, so it is evaluated on
   **test only** and nothing (including the span-F1 threshold, fixed at 0.5) is tuned for it.
   Our inference re-implementation differs from CUAD's original feature code (fast tokenizer on
   normalised text vs. whitespace tokens on raw text), so small differences from the paper's
   numbers are expected and are not a reproduction failure by themselves.
2. **Our own fine-tuned encoder** (DeBERTa-v3-base default) trained on the 367 train contracts
   with CUAD-style 1:1 negative subsampling, selected on validation. Requires a CUDA GPU; on this
   machine only the smoke path (tiny random model) has been run, and its numbers are not results.

The transformers 5.x API removed `warmup_ratio`; `warmup_steps` takes the ratio instead.

## D-015 — Baseline findings that change Phase 4 targets (2026-10-26)

**Finding 1 (validation).** The CUAD authors' released RoBERTa-base test predictions, scored
with our metric on our split, reproduce the paper's Table 2 exactly (AUPR 42.6, P@80R 31.1,
P@90R 0.0). See `scripts/score_cuad_released_predictions.py`.

**Finding 2 (NFR-1).** On the frequency-selected head-10 that baseline already reaches
P@80R 0.665 (95% CI 0.629–0.700) > 0.40, because three head-10 categories are near-solved
metadata. Per the owner's decision (head-10 kept as the only gated set), the gate is unchanged;
but NFR-1 is now read as "significant margin over the strongest baseline", i.e. over CUAD
RoBERTa-base on head-10, not over BM25. Results will also show head-10 per category.

**Finding 3 (compute).** Encoder inference measured at ~0.5 s per 512-token window on the
development CPU (~38 h for the test split). Encoder fine-tuning and our own encoder inference
are deferred to a CUDA GPU (`scripts/run_encoder_qa.py train|official`).

## D-016 — Repository defect: model interface was git-ignored (2026-10-26)

**Finding.** A bare `models/` pattern in `.gitignore` (meant for a top-level model directory)
also matched `src/legalsum/models/`, so `src/legalsum/models/__init__.py` and `interface.py` were
never committed. Commits `b82ecc9` through `9f27b78` import them and therefore do not run from a
clean checkout; the Phase 3 results recorded against those commits were produced from a working
tree that contained the files. `interface.py` was not modified between its creation and the
fix, so the code that produced those results is the code now committed.

**Fix.** Ignore patterns are anchored to the repository root (`/models/`, `/checkpoints/`,
`/outputs/`, `/mlruns/`, `/dist/`); the files are committed; `test_policy.py` now fails if any
`.py` / `.yaml` / `.ipynb` file under the source directories is ignored by git. Results imported
from GPU runs are produced from a commit that includes them.

## D-017 — Phase 4 design: two tracks behind one interface (2026-10-26)

**Common interface.** Both tracks implement `ClauseLocalizer` (ranked spans in original-text
offsets with calibrated scores), so the parity-checked CUAD evaluation applies unchanged.
`ClauseReviewer` turns any localiser into the fixed output schema (`legalsum.models.schema`),
whose validators make an uncited summary sentence, a `found` result without evidence, or an
`abstain` without a reason unconstructible.

**Localisation-level abstention.** Two thresholds fitted on validation: `t_found` (top-span
precision ≥ 0.80) and `t_absent` (≤ 5% of present clauses fall below it). Between them the
result is `abstain` with the band stated. Phase 5 adds verification-driven abstention.

**Track A.** BM25-expanded selects the top-3 4,000-char windows per category; the decoder
answers `{"quotes": [...]}` (generation prefilled with the schema prefix). Quotes are mapped
to offsets by exact, then whitespace-insensitive, search inside the excerpt; quotes not found
are dropped and counted as unsupported. Span confidence comes from model probabilities
(P(non-empty answer) × geometric-mean probability of the quote's tokens), never from text the
model writes. Training: one example per (category, window); windows a gold span only partly
overlaps are skipped; negatives 1:1, half hard (BM25 top window without gold), half random;
capped at 8,000 examples for a single-T4 budget (a choice to revisit, not a measured optimum).

**Track B.** Encoder QA locator (default: CUAD's released RoBERTa-base weights). Those weights
were trained on all official-train contracts, which include our validation split, so Track B's
validation-fitted decision thresholds are optimistic until our own fine-tuned encoder (trained
on the 367-contract train split only) replaces it.

**Compute.** Track A training and Track B evaluation are optional jobs in
`notebooks/gpu_runs.ipynb`. Track A evaluation (≈12,500 generations on the test split at 3
windows × 41 categories) is not feasible as one-at-a-time generation on a single T4 and needs
batched inference (e.g. vLLM with the merged adapter) before it is run. On CPU only the smoke
path (tiny random decoder) and a zero-shot sanity check with Qwen2.5-0.5B-Instruct are run;
neither produces reportable numbers.

## D-018 — Track A chunk selection chosen on validation recall (2026-10-26)

Window recall = share of validation gold spans fully inside one of the windows the decoder
reads (`reports/results/track_a_retrieval/window_recall_validation.json`):

| Selection | all 41 | head-10 |
|---|---|---|
| BM25 top-3 | 0.677 | 0.646 |
| BM25 top-5 | 0.793 | 0.774 |
| first window + BM25 top-3 | 0.741 | 0.833 |
| first window + BM25 top-5 | 0.840 | 0.899 |

BM25 top-3 (the D-017 default) would cap Track A's recall below 80%, making its P@80R zero by
construction. Adopted: first window always + BM25 top-5 (metadata clauses sit at the start of
contracts, EDA). This raises generation cost by 5/3 over D-017's estimate (≈21,000 generations
for the test split), reinforcing that Track A evaluation needs batched inference. Selected on
validation only; test retrieval recall is reported with the Track A evaluation.

## D-019 — Encoder training set, measured (2026-10-26)

Measured on the 367 train contracts with the pinned DeBERTa-v3-base tokenizer (512 tokens,
256-token overlap, 64-token questions): 12,095 positive windows, 797,520 negative windows,
1:1 subsample → **24,190 training features (149 MB as int32 arrays)**; building them took
72 min on the development CPU (shared with other jobs). Only **73.6%** of the 10,097 train
gold spans fit fully inside some window: longer clauses never appear as positives, so the
encoder cannot learn to return them whole. This is inherited from CUAD's SQuAD-style setup and
is a known ceiling for long categories; Phase 6 error analysis reports recall by span length.

## D-020 — CPU limits and the zero-shot sanity check (2026-10-26)

**Throughput.** The development CPU sustains ~33–41 GFLOP/s on a 2048² fp32 matmul with no
gain from 4 or 10 threads (it reports 1.3 GHz under the vendor power plan), i.e. it is power-
or thermally-limited. One Qwen2.5-0.5B generation over an 866-token prompt took 167 s with no
other load. Decoder work is therefore GPU-only; nothing about model quality is inferred from
CPU timings.

**Zero-shot sanity check (qualitative, not a result).** Qwen2.5-0.5B-Instruct, no adapter, one
validation contract, three categories: all 6 quotes it produced were absent from the excerpt
(one example: it "quoted" the `>>>` delimiter), so the verbatim-quote check dropped all of them
and nothing was emitted. This shows the guard works and that the zero-shot small model is not a
usable localiser; it says nothing about the fine-tuned 7B Track A. Prompt delimiters were
changed to `<excerpt>` tags.

## D-021 — Verification layer measured on validation (2026-10-27)

`scripts/eval_verifier.py --max-spans 100` (MLflow `9147e917`, commit `f3da263`): 441 labelled
items from 100 validation gold spans: 200 faithful (100 verbatim, 100 templated "Under this
clause, …"), 241 unsupported (86 wrong citation, 64 inserted negation, 55 modal flip, 33 changed
number, 3 changed state). Thresholds: entailment 0.5, contradiction 0.5.

| | FPR (verbatim / templated) | detection | modal | negation | number | wrong citation |
|---|---|---|---|---|---|---|
| NLI only | 0.135 (0.02 / 0.25) | 0.763 | 0.164 | 0.906 | 0.970 | 0.953 |
| checks only | 0.000 | 0.585 | 0.509 | 0.594 | 1.000 | 0.488 |
| combined | 0.135 | 0.871 | 0.582 | 0.906 | 1.000 | 0.977 |

Findings:
1. **NLI misses modal weakening/strengthening** (shall ↔ may detected 16%), the CLAUSE failure
   mode; the deterministic modal check lifts it to 58%, still the weakest type.
2. **Faithful rewording is penalised**: a harmless "Under this clause, …" prefix raises NLI false
   positives from 2% to 25%. Real plain-language summaries will be reworded more, so expect a
   higher abstention rate than this table suggests.
3. **The entailment threshold is not the main lever**: sweeping it from 0.1 to 0.9 moves
   detection only 0.75 → 0.80 while FPR rises 0.08 → 0.185; most detections come from the
   contradiction score.
4. Combined detection 0.871 meets the NFR-4 routing-recall target (≥ 0.80) **on this synthetic
   set only**; the checks target these perturbation types by design, so this is optimistic.
   NLI-only (0.763) and wrong-citation detection (0.977 combined) are the less circular numbers.
   The "state" type has 3 items and is not interpretable.

The entailment threshold stays at the provisional 0.5 until the project owner sets the
routing/abstention operating point (a human decision per the project's accountability split).

## D-022 — Entailment operating point: keep 0.5 for now (owner decision, 2026-11-03)

The project owner chose to keep the verifier's entailment threshold at 0.5 (contradiction 0.5)
until the GPU `pipeline_validate` run measures the unsupported-claim and abstention rates of real
decoder summaries on validation. Rationale: D-021 shows the threshold moves detection little
(0.75–0.80) while false positives move more (0.08–0.185), and the synthetic faithful set
understates rewording, so the real operating point should be set on real summaries. The NFR-2
gate value is fixed from that run, on validation, before any test-split summary evaluation.

## D-023 — First GPU results imported (Kaggle, 2026-11-16)

Kaggle background run of commit `21120c0` (one T4, Python 3.13, torch 2.11, transformers 5.20)
completed both jobs; only the final packaging cell failed (`summarise_results.py` assumed every
`metrics.json` has `splits`; fixed in `459c0bb`). Results were imported from the full Kaggle
output with `scripts/import_gpu_results.py` (MLflow `9f138e59`, `f26e607f`).

- **"Dirty" checkout, checked.** The only tracked files that differed from `21120c0` were the
  four EDA PNGs, re-rendered with Kaggle's fonts during data preparation; every code, config,
  manifest and numeric file was byte-identical. The notebook now restores `reports/eda` after
  the manifest check.
- **MLflow versions.** Kaggle wrote a 3.18 schema; local 3.17 could not read it. Local MLflow
  upgraded to 3.18 (database backed up, then `mlflow db upgrade`); `mlflow>=3.18` pinned.
- **Reproducibility across hosts.** The official RoBERTa-base job gave identical metrics on
  Colab (torch 2.14) and Kaggle (torch 2.11): head-10 AUPR 0.6757, P@80R 0.6322.

## D-024 — Encoder results and a training-data defect (2026-11-16)

Official test split, CUAD protocol (95% CI over contracts):

| | head-10 AUPR | head-10 P@80R | all-41 AUPR | all-41 P@80R |
|---|---|---|---|---|
| CUAD RoBERTa-base weights, our pipeline | 0.676 (0.644–0.709) | 0.632 (0.599–0.668) | 0.378 (0.352–0.406) | 0.271 (0.220–0.326) |
| Our DeBERTa-v3-base (367 train contracts) | 0.565 (0.530–0.601) | 0.000 | 0.397 (0.366–0.429) | 0.000 |

Findings (from `per_category_test.csv` and the prediction files):

1. **Defect: one label per window.** `_window_labels` labelled a window with only the earliest
   gold span it contained; CUAD's `train_separate_questions` makes one example per answer. The
   damage concentrates where contracts have several answers: Parties AUPR 0.531 vs 0.909
   (543 of 1,490 head-10 gold spans), which accounts for most of the head-10 gap. Fix: one
   feature per (window, contained answer).
2. **Elsewhere DeBERTa is better**: 22 of 24 non-head categories with ≥ 15 test spans
   (e.g. Termination For Convenience 0.551 vs 0.360), and roughly tied on single-answer head-10
   categories.
3. **Calibration, not detection, zeroes P@80R.** Median top-span probability 0.016 (RoBERTa
   0.343); 46% of top spans fall below CUAD's lowest threshold 0.001, so recall ≥ 0.8 is only
   reached at the excluded threshold 0. Likely causes: 1:1 negative sampling and a learning
   rate (1e-4) high for DeBERTa-v3. P@80R therefore says nothing about ranking quality here;
   AUPR and per-category results do.

Neither model is claimed better overall from this run. The next encoder run should change one
thing at a time, starting with the labelling defect.

## D-025 — Per-answer labelling fixes the encoder (Kaggle, 2026-11-17)

Kaggle run of commit `e7c36b4` (clean checkout; one T4; 4.4 h incl. 31 min feature building).
Only change from D-024: one training feature per (window, contained answer), giving 34,520
features. Same learning rate, epochs, negative ratio and seed. Imported as MLflow `eca56da4`.

Official test split, CUAD protocol (95% CI over contracts):

| | head-10 AUPR | head-10 P@80R | all-41 AUPR | all-41 P@80R |
|---|---|---|---|---|
| CUAD RoBERTa-base weights, our pipeline | 0.676 (0.644–0.709) | 0.632 | 0.378 (0.352–0.406) | 0.271 |
| DeBERTa-v3-base, one label per window (D-024) | 0.565 (0.530–0.601) | 0.000 | 0.397 (0.366–0.429) | 0.000 |
| **DeBERTa-v3-base, per answer** | **0.684 (0.653–0.717)** | **0.669** | **0.469 (0.438–0.504)** | **0.471** |

Validation (41 contracts) agrees: head-10 AUPR 0.672, P@80R 0.653.

1. **The defect was the cause.** Parties AUPR 0.531 → 0.896 (RoBERTa 0.909). Head-10 is now
   level with RoBERTa-base: the CIs overlap, so no claim of being better.
2. **Across all 41 categories DeBERTa is better.** The all-41 CIs do not overlap. It beats
   RoBERTa in all 24 non-head categories with at least 15 test spans.
3. **Correction to D-024 item 3.** The statistic "46% of top spans below 0.001" was computed
   over every (contract, category) question, including the many with no answer, where a low
   score is the correct output. So it did not measure calibration. The fixed model gets
   P@80R 0.669 with the same learning rate and negative sampling. That makes the labelling
   defect, not those settings, the explanation for P@80R = 0. The learning-rate hypothesis is
   withdrawn.

This model (`encoder_qa_deberta_v3_base_per_answer`) is the Track B localiser candidate going
forward. Remaining caveats: a single seed and a single run, and RoBERTa-base is not the
strongest CUAD baseline (the paper's RoBERTa-large / DeBERTa-xlarge were not rerun).

## D-026 — Track B uses our trained encoder; decoder in 4-bit (2026-11-17)

- **Locator.** `configs/tracks/track_b_hybrid.yaml` now points at
  `encoder_qa_deberta_v3_base_per_answer` (D-025) instead of CUAD's released RoBERTa-base.
  Our model never saw the validation contracts, so the abstention thresholds fitted on
  validation are clean; this lifts the D-017 compromise. The weights are pinned by sha256 and
  checked before every use (`ensure_locator_checkpoint`). `source: official` switches back.
- **Decoder.** Mistral-7B-Instruct in fp16 (14.5 GB) does not fit one 15 GB T4 next to the
  encoder and the NLI verifier. It loads in 4-bit NF4 for `pipeline_validate`. Quantisation
  can change the generated text, so any number from this run is for the 4-bit decoder.
- **Fix found by the smoke run.** `ClauseReviewer` now stores locator provenance (`describe()`,
  which contains ints and None) as strings, as the review schema requires.
- **First GPU attempt failed (Kaggle, 07d3c10).** Every setup check passed (commit, job-cell
  hash, model copy and sha256), and the locator predicted all 41 validation contracts in
  7.2 min. The first Mistral generation then crashed: transformers 5 returns a
  `BatchEncoding` from `apply_chat_template(return_tensors=...)`. Fixed with `return_dict=True`.
  A regression test now runs real generation with a tiny chat model on CPU. A CPU smoke of the
  full `validate` path (3 contracts; tiny decoder, then a stub summariser to reach verification
  and self-consistency) completed. No results came from the failed attempt.
