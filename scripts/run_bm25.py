"""BM25 baselines: fit on train, calibrate on validation, evaluate on validation then test.

Usage: python scripts/run_bm25.py [--config configs/baselines/bm25.yaml] [--no-bootstrap]
"""

from __future__ import annotations

import argparse

from legalsum.baselines.bm25 import BM25Localizer
from legalsum.config import load_config
from legalsum.data.store import load_categories, load_split
from legalsum.evaluation.runner import evaluate_model
from legalsum.paths import CONFIGS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "baselines" / "bm25.yaml"))
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    b = cfg["bm25"]
    categories, questions, head = load_categories(cfg)
    train, val, test = (load_split(cfg, s) for s in ("train", "validation", "test"))
    for variant in b["variants"]:
        model = BM25Localizer(
            questions=questions,
            query=variant,
            k1=b["k1"],
            b=b["b"],
            top_k=b["top_k"],
            expansion_terms=b["expansion_terms"],
            name=f"bm25_{variant}",
        )
        model.fit(train, val)
        res = evaluate_model(
            cfg,
            model,
            model.name,
            {"validation": val, "test": test},
            categories,
            head,
            n_boot=0 if args.no_bootstrap else None,
            notes="IDF/expansion fitted on train; calibration and span threshold on validation.",
        )
        t = res["splits"]["test"]["head10"]
        print(
            f"{model.name}: test head-10 AUPR {t['aupr']:.3f} P@80R {t['prec_at_80_recall']:.3f} "
            f"CI {t.get('prec_at_80_recall_ci95')} span-F1 {t['span_f1']:.3f} "
            f"(mlflow {res['mlflow_run_id']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
