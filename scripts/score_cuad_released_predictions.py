"""Score the CUAD authors' released RoBERTa-base test predictions with our metric.

The Zenodo checkpoint archive (record 4599830) ships ``nbest_predictions_.json``: the authors'
own n-best output on ``test.json``. Scoring it with ``legalsum.evaluation.cuad_metrics`` (which
matches the reference evaluate.py exactly) must reproduce the paper's Table 2 row for
RoBERTa-base; any gap would indicate a data or metric problem on our side.

Predictions are text-only (no offsets), so offset-based span metrics are not computed.

Usage: python scripts/score_cuad_released_predictions.py
"""

from __future__ import annotations

import hashlib
import json

from legalsum.config import config_hash, load_config
from legalsum.data.store import load_categories, load_split
from legalsum.env_report import collect
from legalsum.evaluation.cuad_metrics import score_question
from legalsum.evaluation.runner import _write_json, summarise_split
from legalsum.paths import CONFIGS_DIR, resolve
from legalsum.tracking import manifest_sha256, start_run

# Hendrycks et al. (2021), Table 2, RoBERTa-base, all 41 categories, official test split (%).
PAPER = {"aupr": 42.6, "prec_at_80_recall": 31.1, "prec_at_90_recall": 0.0}
RUN = "cuad_released_roberta_base_predictions"


def main() -> int:
    cfg = load_config(CONFIGS_DIR / "baselines" / "cuad_roberta_base.yaml")
    categories, _, head = load_categories(cfg)
    test = load_split(cfg, "test")
    path = resolve(cfg["checkpoint"]["dir"]) / "nbest_predictions_.json"
    raw = path.read_bytes()
    nbest = json.loads(raw)
    by_title = {c.title: c for c in test}

    outcomes, missing = [], 0
    for c in test:
        for cat in categories:
            entries = nbest.get(f"{c.title}__{cat}")
            if entries is None:
                missing += 1
                entries = []
            outcomes.append(
                score_question(
                    (c.contract_id, cat),
                    [g.text for g in c.gold_for(cat)],
                    [(e["text"], e["probability"]) for e in entries],
                )
            )
    extra = {k for k in nbest if k.split("__", 1)[0] not in by_title}
    summary, table = summarise_split(
        outcomes, None, head, 0.0, cfg["evaluation"]["bootstrap_resamples"], cfg["seed"]
    )
    summary["n_contracts"] = len(test)
    ours = {k: round(100 * summary["all41"][k], 1) for k in PAPER}
    env = collect()
    results = {
        "model": {"source": "CUAD authors' released predictions (Zenodo 4599830)"},
        "notes": "Authors' own inference; scored with our parity-checked metric. Text-only, so "
        "no offset-based span metrics.",
        "splits": {"test": summary},
        "paper_table2_all41_percent": PAPER,
        "ours_all41_percent": ours,
        "reproduces_paper": all(abs(ours[k] - PAPER[k]) <= 0.1 for k in PAPER),
        "question_ids_missing": missing,
        "question_ids_not_in_test": len(extra),
        "lineage": {
            "git_commit": env["git_commit"],
            "git_dirty": env["git_dirty"],
            "config_sha256": config_hash(cfg),
            "split_manifest_sha256": manifest_sha256(cfg, "split_manifest.json"),
            "head10_sha256": manifest_sha256(cfg, "head10.json"),
            "predictions_sha256": hashlib.sha256(raw).hexdigest(),
            "checkpoint_md5": cfg["checkpoint"]["md5"],
        },
    }
    out = resolve(cfg["paths"]["reports_dir"]) / "results" / RUN
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_category_test.csv", index=False, lineterminator="\n")
    with start_run(cfg, "baselines", RUN) as run:
        import mlflow

        results["mlflow_run_id"] = run.info.run_id
        mlflow.set_tags({"stage": "baseline", **{k: str(v) for k, v in results["lineage"].items()}})
        for scope in ("all41", "head10"):
            for m in ("aupr", "prec_at_80_recall", "prec_at_90_recall"):
                mlflow.log_metric(f"test.{scope}.{m}", summary[scope][m])
        _write_json(out / "metrics.json", results)
        mlflow.log_artifacts(str(out))
    print(
        json.dumps(
            {
                k: results[k]
                for k in (
                    "paper_table2_all41_percent",
                    "ours_all41_percent",
                    "reproduces_paper",
                    "question_ids_missing",
                    "question_ids_not_in_test",
                )
            },
            indent=2,
        )
    )
    h = summary["head10"]
    print(
        f"head-10: AUPR {h['aupr']:.3f} {h.get('aupr_ci95')} P@80R {h['prec_at_80_recall']:.3f} "
        f"{h.get('prec_at_80_recall_ci95')} max recall {h['max_recall']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
