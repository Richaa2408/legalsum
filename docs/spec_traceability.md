# Requirement traceability

Maps the project specification (Unit 1–2 report and presentation) to where each requirement is
implemented and how it is verified. Status is updated only when a test or run actually exists.

| ID | Requirement (short) | Implemented in | Verified by | Status |
|---|---|---|---|---|
| FR-1 | Candidate spans with char offsets into source text | `legalsum.data.normalise` (offset map) | property tests + all 13,823 gold spans round-trip | data layer done; model outputs Phase 3+ |
| FR-2 / ETH-4 / NFR-3 | Every summary sentence cites its span; 100% coverage | schema + `summarise.generator.clean_drafts` + `summarise.pipeline` | blocking `test_citation_gate_*` (hypothesis); citation coverage measured per run | done |
| FR-3 | Explicit abstention state, distinct from found / absent | `legalsum.models.schema`, `models.review` (localisation-level); `legalsum.verify` (Phase 5) | schema + reviewer tests (`test_phase4.py`) | localisation-level done |
| FR-4 | NLI entailment score + unsupported flag per sentence | `verify.nli`, `verify.checks`; `SummarySentence.entailment/flags` | `scripts/eval_verifier.py` (D-021) | done; FPR 0.135, detection 0.871 combined (validation, synthetic) |
| FR-5 | accept / review / abstain from flags + N=3 disagreement | `summarise.pipeline` (self-consistency, per-clause abstain) | unit tests; GPU run pending | per-clause done; document-level state not yet |
| FR-6 | Fixed output schema | `legalsum.models.schema`; Track A JSON quotes | schema tests; Track A parse status counted | done (schema); constrained decoding not used |
| FR-7 | Model-info: versions, split hashes, notice | `legalsum.env_report`, demo (Phase 7) | test against committed manifest hash | planned |
| FR-9 / NFR-9 | Not-for-legal-advice notice on every response | `configs/base.yaml` policy, demo | test on every response path | planned |
| NFR-1 | P@80%R ≥ 0.40 on head-10, margin over BM25 | `legalsum.evaluation.cuad_metrics`, `runner` | CUAD protocol (parity-checked) + bootstrap CI; BM25 + encoder baselines in `reports/results/` | metric validated (paper reproduced); baselines done; bar = CUAD RoBERTa-base head-10 (D-015) |
| NFR-2 | Unsupported-claim rate below Week-9 gate | `legalsum.evaluation` (Phase 6) | NLI on test partition | planned |
| NFR-5 | Clean-to-perturbed gap reported | adversarial partition (Phase 6) | recomputed NFR-1/2 metrics | planned |
| NFR-7 | Reproducible from pinned config | configs, MLflow, manifests | `docs/hardware_and_reproducibility.md` | in progress |
| NFR-8 | Official split unmodified, hashes committed | `legalsum.data.{download,cuad,prepare}`, `data/manifests` | archive SHA-256, cross-file consistency checks, manifest test | done |
| Leakage | Near-duplicates across split measured | `legalsum.data.splits` | `data/manifests/near_duplicates.json` | done |
| NFR-10 | 4-bit vs 8-bit delta measured | Track A eval (Phase 6) | head-10 comparison | planned |
| ETH-2 | Self-hostable, no third-party inference API | whole repo | `tests/unit/test_policy.py` | done (guard test) |
| ETH-6 | Residual error published, never "eliminated" | docs, model card | `tests/unit/test_policy.py` prohibited-claims scan | done (guard test) |
