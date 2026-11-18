# Data card — CUAD v1 as used in this project

Draft from Phase 2; extended when the adversarial partition and reference summaries are built.
Figures here come from `data/manifests/` and `reports/eda/`, which are produced by
`scripts/prepare_data.py`.

## Source

| | |
|---|---|
| Dataset | Contract Understanding Atticus Dataset (CUAD) v1 |
| Creator | The Atticus Project |
| Licence | **CC BY 4.0** — attribution required (not Apache 2.0, see D-002) |
| Paper | Hendrycks, Burns, Chen, Ball, *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*, arXiv:2103.06268 (2021) |
| Obtained from | `data.zip` in github.com/The-Atticus-Project/cuad at commit `67faa0e6023b04fcaae6cc09497ab00e5d63a2a2` |
| Integrity | 18,309,308 bytes, SHA-256 `f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a`, verified before every use |
| Contents | 510 commercial contracts filed publicly on SEC EDGAR; 41 clause categories; 13,823 expert-annotated spans |

## What the labels mean — and do not mean

Each annotation marks text that a lawyer would review for a given clause *type*. CUAD does not
label whether a clause is favourable, risky or standard, so this project makes no risk judgement.
About two thirds of contract × category cells are empty (the category is absent), so "no clause"
is the most common correct answer and must be distinguishable from "could not tell" (abstention).

## Splits

| Split | Contracts | Source |
|---|---:|---|
| train | 367 | official train minus validation |
| validation | 41 | 10% of official train, drawn by near-duplicate cluster, seed 13 |
| test | 102 | official test, unchanged; never used for training, tuning or category selection |

Contract IDs, titles, text hashes and split assignment are committed in
`data/manifests/split_manifest.json`; `SHA256SUMS` pins every manifest.

## Known issues

- **Duplicates.** One exact duplicate contract exists inside train; one test contract has a train
  neighbour at word-5-gram Jaccard 0.76 (below the 0.8 leakage threshold). See
  `near_duplicates.json`.
- **Skew.** Category frequency ranges from every contract (Document Name) to 12 of 408 train
  contracts (Source Code Escrow). Per-category estimates for tail categories are unreliable;
  only the head-10 are gated (`head10.json`), all 41 are reported descriptively.
- **Metadata-heavy head-10.** Half of the head-10 are document metadata (name, parties, dates)
  rather than substantive clauses (D-011).
- **Length.** Most contracts exceed a 4,096-token context; nearly half of all spans start beyond
  it (`reports/eda/README.md`), so truncation is not an option.
- **Source text.** Contracts were converted from EDGAR filings; text contains layout artefacts
  (bullets, ellipsis leaders, unusual spaces, zero-width characters). The normaliser handles
  these with an exact offset map back to the original text.
- **Domain.** US public-company commercial agreements only. No claim is made about other
  jurisdictions, private contracts, or other document types.

## Processing

`download` (verify pin) → `cuad.load_corpus` (cross-file consistency, exact offsets) →
`normalise` (offset-preserving) → `make_windows` (4,000 / 3,000 chars) → near-duplicate check →
validation split → manifests + MLflow run (`legalsum-data` experiment) → EDA.

Raw and processed text is not committed. Derived artefacts that contain contract text (the
adversarial partition, reference summaries) inherit CC BY 4.0 and must carry attribution.
