"""Evaluate a ClauseLocalizer on a split and record everything needed to reproduce the numbers.

Outputs per run, under ``reports/results/<run_name>/``:
- ``metrics.json``: CUAD-protocol metrics (all 41 / head-10 micro, with bootstrap 95% CIs over
  contracts) and offset-based span P/R/F1 at a threshold fixed on validation;
- ``per_category_<split>.csv``.
Raw predictions (they quote contract text) go to ``outputs/<run_name>/`` (git-ignored).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from legalsum.data.store import ContractRecord
from legalsum.evaluation.cuad_metrics import (
    THRESHOLDS,
    QuestionOutcome,
    bootstrap,
    f1_by_threshold,
    pr_curve,
    score_question,
    score_question_spans,
    summarise,
)
from legalsum.models.interface import Predictions, check_predictions
from legalsum.paths import resolve


def outcomes_for(
    contracts: list[ContractRecord], preds: dict[str, Predictions], categories: list[str]
) -> tuple[list[QuestionOutcome], list[QuestionOutcome]]:
    """(CUAD text-match outcomes, offset IoU outcomes) for every contract x category."""
    text_out, span_out = [], []
    for c in contracts:
        p = preds[c.contract_id]
        for cat in categories:
            gold = c.gold_for(cat)
            cand = p.get(cat, [])
            key = (c.contract_id, cat)
            text_out.append(
                score_question(key, [g.text for g in gold], [(x.text, x.score) for x in cand])
            )
            span_out.append(
                score_question_spans(
                    key, [(g.start, g.end) for g in gold], [(x.start, x.end, x.score) for x in cand]
                )
            )
    return text_out, span_out


def span_prf(span_out: list[QuestionOutcome], threshold: float) -> dict[str, float]:
    gold = np.concatenate([o.gold_best for o in span_out])
    fps = np.concatenate([o.fp_probs for o in span_out])
    tp = int((gold > threshold).sum())
    fp = int((fps > threshold).sum())
    fn = len(gold) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "span_threshold": threshold,
        "span_precision": p,
        "span_recall": r,
        "span_f1": 2 * p * r / (p + r) if p + r else 0.0,
    }


def best_f1_threshold(span_out: list[QuestionOutcome]) -> float:
    return float(THRESHOLDS[int(np.argmax(f1_by_threshold(pr_curve(span_out))))])


def summarise_split(
    text_out: list[QuestionOutcome],
    span_out: list[QuestionOutcome] | None,
    head: list[str],
    span_threshold: float,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    def subset(out, cats):
        return [o for o in out if o.key[1] in cats]

    all_cats = sorted({o.key[1] for o in text_out})
    result: dict[str, Any] = {}
    for name, cats in (("all41", all_cats), ("head10", head)):
        t = subset(text_out, set(cats))
        s = summarise(pr_curve(t))
        if span_out is not None:  # None for text-only predictions (no offsets)
            s.update(span_prf(subset(span_out, set(cats)), span_threshold))
        if n_boot:
            s["prec_at_80_recall_ci95"] = bootstrap(t, n_boot, seed, "prec_at_80_recall")
            s["aupr_ci95"] = bootstrap(t, n_boot, seed, "aupr")
        result[name] = s
    rows = []
    for cat in all_cats:
        s = summarise(pr_curve(subset(text_out, {cat})))
        if span_out is not None:
            s.update(span_prf(subset(span_out, {cat}), span_threshold))
        rows.append({"category": cat, "head10": cat in head, **s})
    table = pd.DataFrame(rows).sort_values(["head10", "aupr"], ascending=[False, False])
    return result, table


def _cache_key(model, categories: list[str]) -> str:
    import hashlib

    describe = (
        model.describe() if hasattr(model, "describe") else {"name": getattr(model, "name", "")}
    )
    blob = json.dumps({"model": describe, "categories": categories}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def predict_split(
    model,
    contracts: list[ContractRecord],
    categories: list[str],
    cache_dir: Path | None = None,
    progress: bool = False,
):
    """Predict every contract. With ``cache_dir``, each contract's predictions are written as
    soon as they exist and reused on a rerun (keyed by model description + categories), so an
    interrupted GPU session resumes instead of starting over."""
    from legalsum.models.interface import SpanPrediction

    preds, t0 = {}, time.perf_counter()
    if cache_dir is not None:
        cache_dir = cache_dir / _cache_key(model, categories)
        cache_dir.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(contracts, 1):
        cached = cache_dir / f"{c.contract_id}.json" if cache_dir is not None else None
        if cached is not None and cached.exists():
            raw = json.loads(cached.read_text("utf-8"))
            p = {cat: [SpanPrediction(**x) for x in spans] for cat, spans in raw.items()}
            source = "cached"
        else:
            p = model.predict(c, categories)
            source = "predicted"
            if cached is not None:
                tmp = cached.with_suffix(".part")
                tmp.write_text(
                    json.dumps({cat: [x.__dict__ for x in spans] for cat, spans in p.items()}),
                    "utf-8",
                )
                tmp.replace(cached)
        check_predictions(c, p)
        preds[c.contract_id] = p
        if progress:
            elapsed = (time.perf_counter() - t0) / 60
            print(
                f"  contract {i}/{len(contracts)} {c.contract_id} {source} ({elapsed:.1f} min)",
                flush=True,
            )
    return preds, time.perf_counter() - t0


def save_predictions(run_name: str, split: str, preds: dict[str, Predictions]) -> Path:
    out = resolve("outputs") / run_name / f"{split}_predictions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for cid, p in sorted(preds.items()):
            for cat, spans in sorted(p.items()):
                f.write(
                    json.dumps(
                        {
                            "contract_id": cid,
                            "category": cat,
                            "predictions": [
                                {"start": x.start, "end": x.end, "score": x.score} for x in spans
                            ],
                        }
                    )
                    + "\n"
                )
    return out


def evaluate_model(
    cfg: dict[str, Any],
    model,
    run_name: str,
    splits: dict[str, list[ContractRecord]],
    categories: list[str],
    head: list[str],
    threshold_split: str | None = "validation",
    fixed_threshold: float = 0.5,
    n_boot: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Predict, score, write ``reports/results/<run_name>/`` and log one MLflow run.

    The span-F1 threshold is chosen on ``threshold_split`` (must be evaluated first in
    ``splits``); pass ``threshold_split=None`` to use ``fixed_threshold`` instead (e.g. for a
    model whose training data includes the validation contracts).
    """
    import mlflow

    from legalsum.config import config_hash
    from legalsum.env_report import collect
    from legalsum.tracking import manifest_sha256, start_run

    env = collect()
    n_boot = cfg["evaluation"]["bootstrap_resamples"] if n_boot is None else n_boot
    out_dir = resolve(cfg["paths"]["reports_dir"]) / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    describe = model.describe() if hasattr(model, "describe") else {}
    results: dict[str, Any] = {"model": describe, "notes": notes, "splits": {}}
    threshold = fixed_threshold
    threshold_source = "fixed"
    for split, contracts in splits.items():
        print(f"[{run_name}] predicting {split}: {len(contracts)} contracts", flush=True)
        cache = resolve(cfg["paths"]["checkpoints_dir"]) / "prediction_cache" / run_name / split
        preds, seconds = predict_split(model, contracts, categories, cache_dir=cache, progress=True)
        text_out, span_out = outcomes_for(contracts, preds, categories)
        if split == threshold_split:
            threshold, threshold_source = best_f1_threshold(span_out), split
        summary, table = summarise_split(text_out, span_out, head, threshold, n_boot, cfg["seed"])
        summary["n_contracts"] = len(contracts)
        summary["seconds_per_contract"] = seconds / max(len(contracts), 1)
        summary["contract_ids_sha256"] = _ids_hash(contracts)
        results["splits"][split] = summary
        table.to_csv(out_dir / f"per_category_{split}.csv", index=False, lineterminator="\n")
        save_predictions(run_name, split, preds)
    results["span_threshold"] = {"value": threshold, "source": threshold_source}
    results["lineage"] = {
        "git_commit": env["git_commit"],
        "git_dirty": env["git_dirty"],
        "config_sha256": config_hash(cfg),
        "split_manifest_sha256": manifest_sha256(cfg, "split_manifest.json"),
        "head10_sha256": manifest_sha256(cfg, "head10.json"),
        "archive_sha256": cfg["dataset"]["archive_sha256"],
    }
    with start_run(cfg, "baselines", run_name) as run:
        results["mlflow_run_id"] = run.info.run_id
        mlflow.set_tags({"stage": "baseline", **{k: str(v) for k, v in results["lineage"].items()}})
        mlflow.log_params({k: str(v) for k, v in describe.items()} | {"span_threshold": threshold})
        for split, s in results["splits"].items():
            for scope in ("all41", "head10"):
                for m in ("aupr", "prec_at_80_recall", "prec_at_90_recall", "span_f1"):
                    mlflow.log_metric(f"{split}.{scope}.{m}", s[scope][m])
        _write_json(out_dir / "metrics.json", results)
        mlflow.log_artifacts(str(out_dir))
        mlflow.log_dict(cfg, "resolved_config.json")
        mlflow.log_dict(env, "environment.json")
    return results


def _ids_hash(contracts: list[ContractRecord]) -> str:
    import hashlib

    return hashlib.sha256(",".join(c.contract_id for c in contracts).encode()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
