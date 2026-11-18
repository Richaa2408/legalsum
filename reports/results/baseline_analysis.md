# Baseline error analysis (Phase 3)

Sources (all on the official test split, 102 contracts):
- BM25: `bm25_question/`, `bm25_expanded/` (MLflow `0ace5852`, `f831a78a`; commit `b82ecc9`)
- Encoder: `cuad_released_roberta_base_predictions/` (MLflow `8075af8e`; commit `4792e90`)

Numbers below are copied from those runs' `metrics.json` / `per_category_test.csv`; the
generated summary table is in [README.md](README.md).

## 1. The evaluation chain is validated end to end

Scoring the CUAD authors' released RoBERTa-base predictions with our metric, split and gold
reproduces the paper's Table 2 row exactly (all 41 categories: AUPR 42.6, P@80R 31.1,
P@90R 0.0). Combined with the 20/20 exact parity check against the reference `evaluate.py`,
this rules out split, annotation-loading and metric errors as explanations for later results.

## 2. The NFR-1 target does not discriminate on the frequency-selected head-10

On the head-10, the off-the-shelf CUAD RoBERTa-base reaches **P@80R 0.665 (95% CI
0.629–0.700)**, above the NFR-1 target of 0.40 before any project model exists. The reason
is the composition of the head-10: Document Name (AUPR 0.923), Parties (0.918) and Agreement
Date (0.907) are near-solved metadata categories. The substantive head-10 categories are much
weaker: Cap On Liability 0.447, Effective Date 0.441, Audit Rights 0.538.

Consequence: a project model can only claim success on NFR-1 by beating this baseline with
a significant margin, not by clearing 0.40. The comparison target for Phase 4 is therefore the
RoBERTa-base head-10 figure above, and BM25 is a floor, not the bar.

## 3. BM25 fails where spans are short, and is competitive where clauses are lexical

- **Structural failure on short spans.** Sentence-level units cannot reach Jaccard ≥ 0.5
  against short gold spans, so BM25 scores ~0 AUPR on Document Name (0.000), Agreement Date
  (0.001) and Effective Date (0.051), and its maximum recall on head-10 is 0.481. P@80R is
  therefore 0 by protocol for both BM25 variants.
- **Query expansion matters.** Train-derived expansion raises head-10 AUPR from 0.118
  (0.100–0.140) to 0.283 (0.253–0.314); the intervals do not overlap.
- **Lexically distinctive clauses.** BM25-expanded is close to or above RoBERTa-base on some
  categories with stereotyped wording, e.g. Governing Law 0.834 vs 0.970, Cap On Liability
  0.443 vs 0.447, and above it on 9 tail categories (e.g. Notice Period To Terminate Renewal,
  Irrevocable Or Perpetual License, Uncapped Liability). Several of these have very few test
  spans (Source Code Escrow: 5; Third Party Beneficiary: 11), so per-category differences there
  are not reliable.

## 4. Implications for Phases 4–5

1. Track B's localiser should be evaluated against the RoBERTa-base numbers, per category, and
   the decoder tracks should report head-10 results with and without the three metadata
   categories so improvements on substantive clauses are visible.
2. A hybrid retrieval stage (BM25-expanded candidates re-scored by an encoder) is worth testing
   for the lexical tail categories.
3. Long spans: 35 gold spans fit no 4,000-char window (D-009) and encoder windows are 512 tokens;
   merging adjacent-window predictions is required before span metrics are compared.

## 5. What has not been run

- Our own encoder fine-tune (DeBERTa-v3-base on the 367 train contracts) and our own inference
  with the official RoBERTa-base weights: estimated at 38+ hours on this CPU (measured ~0.5 s
  per 512-token window, ~276k windows for the test split), so they require a CUDA GPU. Only
  the CPU smoke path has been executed; its numbers are meaningless and are not reported.
- Offset-based span metrics for RoBERTa-base: the released predictions are text-only.
