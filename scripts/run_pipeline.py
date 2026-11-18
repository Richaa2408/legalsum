"""End-to-end review pipeline: locate -> evidence-only summary -> verify -> emit or abstain.

  demo      CPU: BM25-expanded locator (thresholds fitted on validation) + extractive summariser
            + NLI verifier on a few validation contracts; writes review JSON (not a result)
  validate  GPU: Track B locator + decoder summariser + NLI verifier on the VALIDATION split;
            reports the pre-verification unsupported-claim rate (input to the NFR-2 gate),
            citation coverage and abstention rates. The test split is used only in Phase 6.

Usage: python scripts/run_pipeline.py {demo,validate} [--contracts N] [--categories head10|all]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from legalsum.baselines.bm25 import BM25Localizer
from legalsum.config import load_config
from legalsum.data.store import load_categories, load_split
from legalsum.evaluation.runner import predict_split
from legalsum.models.review import ClauseReviewer, calibrate, thresholds_dict
from legalsum.paths import CONFIGS_DIR, resolve
from legalsum.summarise.generator import DecoderSummariser, ExtractiveSummariser
from legalsum.summarise.pipeline import VerifiedReviewPipeline
from legalsum.verify.nli import NLIVerifier


def reason_type(reason: str) -> str:
    """Group abstention reasons by kind (the full text is kept in the review JSON)."""
    for prefix, kind in (
        ("best evidence score", "uncertain_localisation"),
        ("verification failed", "verification_failed"),
        ("no summary sentence", "no_cited_summary"),
        ("self-consistency", "self_consistency"),
    ):
        if reason.startswith(prefix):
            return kind
    return "other"


def pipeline_metrics(reviews, audit) -> dict:
    sentences = [a for a in audit if a.get("event") == "sentence"]
    emitted = [s for r in reviews for c in r.results for s in c.summary]
    status = Counter(c.status for r in reviews for c in r.results)
    reasons = Counter(
        reason_type(c.abstain_reason) for r in reviews for c in r.results if c.status == "abstain"
    )
    return {
        "clauses": sum(status.values()),
        "status_counts": dict(status),
        "abstain_reasons": dict(reasons),
        "draft_sentences_verified": len(sentences),
        "unsupported_claim_rate_pre_verification": (
            sum(not s["supported"] for s in sentences) / len(sentences) if sentences else None
        ),
        "emitted_sentences": len(emitted),
        "citation_coverage_emitted": (
            sum(bool(s.citations) for s in emitted) / len(emitted) if emitted else None
        ),
        "rejected_uncited_drafts": sum(
            a["count"] for a in audit if a.get("event") == "rejected_uncited_drafts"
        ),
        "flag_counts": dict(Counter(f.split(":")[0] for s in sentences for f in s["flags"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["demo", "validate"])
    parser.add_argument("--contracts", type=int, default=None)
    parser.add_argument("--categories", choices=["head10", "all"], default="head10")
    args = parser.parse_args()

    vcfg = load_config(CONFIGS_DIR / "verify.yaml")
    tcfg = load_config(CONFIGS_DIR / "tracks" / "track_b_hybrid.yaml")
    categories, questions, head = load_categories(tcfg)
    cats = head if args.categories == "head10" else categories
    train, val = load_split(tcfg, "train"), load_split(tcfg, "validation")
    v = vcfg["verifier"]
    verifier = NLIVerifier(
        v["nli_model"], v["revision"], v["entailment_threshold"], v["contradiction_threshold"]
    )

    if args.mode == "demo":
        b = load_config(CONFIGS_DIR / "baselines" / "bm25.yaml")["bm25"]
        locator = BM25Localizer(
            questions, "expanded", b["k1"], b["b"], b["top_k"], b["expansion_terms"]
        )
        locator.fit(train, val)
        summariser, name, n = (
            ExtractiveSummariser(),
            "pipeline_demo_bm25_extractive",
            args.contracts or 2,
        )
        self_consistency = 0
    else:
        from legalsum.baselines.encoder_qa import EncoderQALocalizer

        loc = tcfg["locator"]
        from legalsum.baselines.checkpoints import ensure_locator_checkpoint

        ensure_locator_checkpoint(loc)
        locator = EncoderQALocalizer(
            str(resolve(loc["checkpoint"])),
            questions,
            max_seq_length=loc["max_seq_length"],
            doc_stride=loc["doc_stride"],
            n_best=loc["n_best"],
            max_query_tokens=loc["max_query_tokens"],
            batch_size=loc["batch_size"],
        )
        s = tcfg["summariser"]
        summariser = DecoderSummariser(
            s["name_or_path"],
            s["revision"],
            s["max_new_tokens"],
            s["temperature"],
            quantization=s.get("quantization"),
        )
        name, n = "pipeline_validate_trackb_decoder", args.contracts or len(val)
        self_consistency = v["self_consistency_samples"]

    d = tcfg["decision"]
    cache = resolve(tcfg["paths"]["checkpoints_dir"]) / "prediction_cache" / name / "validation"
    val_preds, _ = predict_split(
        locator, val, cats, cache_dir=None if args.mode == "demo" else cache, progress=True
    )
    th = calibrate(val, val_preds, cats, d["target_precision"], d["target_recall"])
    reviewer = ClauseReviewer(
        locator,
        th,
        tcfg["policy"]["not_legal_advice_notice"],
        {"locator": type(locator).__name__}
        | (locator.describe() if hasattr(locator, "describe") else {}),
    )
    pipe = VerifiedReviewPipeline(
        reviewer,
        summariser,
        verifier,
        on_failure=v["on_failure"],
        self_consistency_samples=self_consistency,
    )
    reviews = [pipe.run(c, cats) for c in val[:n]]

    out = resolve("outputs") / name
    out.mkdir(parents=True, exist_ok=True)
    for r in reviews:
        (out / f"{r.contract_id}.json").write_text(r.model_dump_json(indent=2), "utf-8")
    (out / "audit.jsonl").write_text("\n".join(json.dumps(a) for a in pipe.audit) + "\n", "utf-8")
    metrics = {
        "split": "validation",
        "contracts": n,
        "categories": args.categories,
        "thresholds": thresholds_dict(th),
        **pipeline_metrics(reviews, pipe.audit),
        "note": "demo: CPU path check, not a result" if args.mode == "demo" else "",
    }
    res_dir = resolve("reports") / "results" / name
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "pipeline_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
