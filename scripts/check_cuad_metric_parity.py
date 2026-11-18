"""Check legalsum.evaluation.cuad_metrics against CUAD's reference evaluate.py.

The reference script has no licence file, so it is not vendored: this script downloads it at the
pinned commit into a temporary directory, runs both implementations on randomised synthetic
predictions built from real CUAD test answers, and fails on any disagreement.

Usage: python scripts/check_cuad_metric_parity.py [--trials 30]
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import tempfile
import urllib.request
from pathlib import Path

from legalsum.config import load_config
from legalsum.data.store import load_split
from legalsum.evaluation.cuad_metrics import pr_curve, score_question, summarise
from legalsum.paths import CONFIGS_DIR

REF = "https://raw.githubusercontent.com/The-Atticus-Project/cuad/{commit}/{name}"


def load_reference(commit: str, workdir: Path):
    for name in ("evaluate.py", "category_descriptions.csv"):
        (workdir / name).write_bytes(
            urllib.request.urlopen(REF.format(commit=commit, name=name)).read()
        )
    spec = importlib.util.spec_from_file_location("cuad_reference_eval", workdir / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    cwd = Path.cwd()
    try:
        import os

        os.chdir(workdir)  # the reference reads category_descriptions.csv at import time
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
    return module


def synthetic_predictions(rng: random.Random, contracts, categories, easy: bool):
    # "easy" trials: mostly-correct, confidently-scored predictions, so that high recall is
    # reached and the precision-at-recall branch of the protocol is exercised.
    hit_rate, keep_lo = (0.97, 0.8) if easy else (0.7, 0.3)
    preds, gold = {}, {}
    for c in contracts:
        for cat in categories:
            key = f"{c.contract_id}__{cat}"
            answers = [g.text for g in c.gold_for(cat)]
            gold[key] = answers
            cands = []
            for a in answers:
                words = a.split(" ")
                if rng.random() < hit_rate:  # near-correct prediction
                    keep = max(1, int(len(words) * rng.uniform(keep_lo, 1.0)))
                    cands.append(" ".join(words[:keep]))
            for _ in range(rng.randint(0, 4)):  # distractors from elsewhere in the contract
                s = rng.randrange(0, max(1, len(c.text) - 200))
                cands.append(c.text[s : s + rng.randint(5, 200)])
            # unique texts: the reference keeps the last probability for duplicates, we keep max
            uniq = list(dict.fromkeys(t for t in cands if t))
            preds[key] = [
                {"text": t, "probability": round(rng.random(), rng.choice([2, 3, 6]))} for t in uniq
            ]
    return preds, gold


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--contracts", type=int, default=15)
    args = parser.parse_args()
    cfg = load_config(CONFIGS_DIR / "eval.yaml")
    test = load_split(cfg, "test")
    categories = sorted({g.category for c in test for g in c.gold})
    with tempfile.TemporaryDirectory() as tmp:
        ref = load_reference(cfg["dataset"]["source_commit"], Path(tmp))
        failures = 0
        for trial in range(args.trials):
            rng = random.Random(trial)
            sample = rng.sample(test, args.contracts)
            preds, gold = synthetic_predictions(rng, sample, categories, easy=trial % 2 == 1)
            p, r, confs = ref.get_precisions_recalls(preds, gold)
            expected = {
                "aupr": ref.get_aupr(p, r),
                "prec_at_80_recall": ref.get_prec_at_recall(p, r, confs, 0.8)[0],
                "prec_at_90_recall": ref.get_prec_at_recall(p, r, confs, 0.9)[0],
            }
            outcomes = [
                score_question(
                    tuple(k.split("__", 1)), gold[k], [(d["text"], d["probability"]) for d in v]
                )
                for k, v in preds.items()
            ]
            got = summarise(pr_curve(outcomes))
            diff = max(abs(expected[m] - got[m]) for m in expected)
            status = "ok" if diff < 1e-9 else "MISMATCH"
            failures += status != "ok"
            print(f"trial {trial:2d} {status} max|diff|={diff:.2e} ref={expected}")
    print(f"{args.trials - failures}/{args.trials} trials agree")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
