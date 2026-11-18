"""Optuna hyperparameter search for the BM25-expanded baseline (CPU).

Objective: head-10 AUPR (CUAD protocol) on the 41 VALIDATION contracts.

Validation must not also be the calibration set inside a trial, or the objective would be
in-sample. So during the search a tuning subset is carved out of TRAIN (``--tune-contracts``,
fixed seed): IDF and query expansion are fitted on the rest of train, the per-category logistic
calibration on the tuning subset, and the trial is scored on validation. The test split is not
loaded until the search has finished.

After the search, the best configuration is refitted with the standard baseline procedure
(IDF/expansion on all 367 train contracts, calibration on validation; the same procedure as the
committed ``bm25_expanded`` run) and evaluated once on validation and test via ``evaluate_model``
(MLflow run ``bm25_optuna_best``). Trial 0 is the committed default configuration, so the
study's improvement is measured under the same protocol.

Usage: python scripts/tune_bm25_optuna.py [--trials 40] [--tune-contracts 37]
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import time

import optuna

import legalsum.baselines.bm25 as bm25_mod
from legalsum.baselines.bm25 import BM25Localizer
from legalsum.config import load_config
from legalsum.data.store import load_categories, load_split
from legalsum.evaluation.cuad_metrics import pr_curve, summarise
from legalsum.evaluation.runner import evaluate_model, outcomes_for
from legalsum.paths import CONFIGS_DIR, resolve

# Segmentation and tokenisation do not depend on any hyperparameter: memoise them so a trial
# only re-does scoring and calibration.
bm25_mod.segments = functools.lru_cache(maxsize=None)(bm25_mod.segments)
bm25_mod.tokens = functools.lru_cache(maxsize=None)(bm25_mod.tokens)
_tokens = bm25_mod.tokens
bm25_mod.tokens = lambda text: list(_tokens(text))  # callers may mutate; hand out copies

DEFAULT = {"k1": 1.5, "b": 0.75, "expansion_terms": 30, "top_k": 20}


def head10_aupr(model, contracts, categories, head) -> float:
    preds = {c.contract_id: model.predict(c, categories) for c in contracts}
    text_out, _ = outcomes_for(contracts, preds, categories)
    return summarise(pr_curve([o for o in text_out if o.key[1] in set(head)]))["aupr"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(CONFIGS_DIR / "baselines" / "bm25.yaml"))
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-contracts", type=int, default=37)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    categories, questions, head = load_categories(cfg)
    train, val = load_split(cfg, "train"), load_split(cfg, "validation")
    rng = random.Random(seed)
    tune_ids = set(rng.sample(sorted(c.contract_id for c in train), args.tune_contracts))
    fit_part = [c for c in train if c.contract_id not in tune_ids]
    tune_part = [c for c in train if c.contract_id in tune_ids]
    print(f"search: fit {len(fit_part)} train, calibrate {len(tune_part)} train, "
          f"score {len(val)} validation", flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "k1": trial.suggest_float("k1", 0.5, 3.0),
            "b": trial.suggest_float("b", 0.3, 1.0),
            "expansion_terms": trial.suggest_int("expansion_terms", 0, 80, step=5),
            "top_k": trial.suggest_int("top_k", 10, 40, step=5),
        }
        t0 = time.time()
        model = BM25Localizer(questions=questions, query="expanded", **params)
        model.fit(fit_part, tune_part)
        value = head10_aupr(model, val, categories, head)
        print(f"trial {trial.number:3d}  {json.dumps(params)}  val head-10 AUPR {value:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        return value

    study = optuna.create_study(
        study_name="bm25_expanded", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=10),
    )
    study.enqueue_trial(DEFAULT)
    study.optimize(objective, n_trials=args.trials)

    out = resolve(cfg["paths"]["reports_dir"]) / "results" / "bm25_optuna"
    out.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe()
    df.to_csv(out / "trials.csv", index=False, lineterminator="\n")
    best = study.best_trial
    summary = {
        "objective": "validation head-10 AUPR; IDF/expansion fit on train minus tuning subset, "
                     "calibration on the tuning subset (train)",
        "sampler": "TPE", "seed": seed, "n_trials": len(study.trials),
        "tune_contracts": sorted(tune_ids),
        "default_params": DEFAULT, "default_value": study.trials[0].value,
        "best_trial": best.number, "best_params": best.params, "best_value": best.value,
    }
    (out / "study.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_history(study, out / "optimisation_history.png")
    print(f"best trial {best.number}: {best.params} -> {best.value:.4f} "
          f"(default {study.trials[0].value:.4f})", flush=True)

    # Refit the winner with the standard procedure; only now is test loaded.
    test = load_split(cfg, "test")
    model = BM25Localizer(questions=questions, query="expanded", name="bm25_optuna_best",
                          **best.params)
    model.fit(train, val)
    res = evaluate_model(
        cfg, model, model.name, {"validation": val, "test": test}, categories, head,
        notes=f"Optuna best of {len(study.trials)} TPE trials (reports/results/bm25_optuna). "
              "IDF/expansion fitted on train; calibration and span threshold on validation.",
    )
    import mlflow

    with mlflow.start_run(run_id=res["mlflow_run_id"]):
        mlflow.log_params({"optuna_trials": len(study.trials), "optuna_best_trial": best.number,
                           "optuna_search_value": best.value})
        mlflow.log_artifacts(str(out), artifact_path="optuna")
    t = res["splits"]["test"]["head10"]
    print(f"bm25_optuna_best: test head-10 AUPR {t['aupr']:.3f} {t.get('aupr_ci95')} "
          f"(mlflow {res['mlflow_run_id']})", flush=True)
    return 0


def plot_history(study: optuna.Study, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vals = [t.value for t in study.trials]
    best = [max(vals[: i + 1]) for i in range(len(vals))]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ax.scatter(range(len(vals)), vals, s=22, color="#2563eb", label="trial", zorder=3)
    ax.plot(range(len(vals)), best, color="#d97706", lw=2, label="best so far")
    ax.scatter([0], [vals[0]], s=60, facecolors="none", edgecolors="#1f2937", lw=1.5,
               label="trial 0 = committed default", zorder=4)
    ax.set_xlabel("Trial"), ax.set_ylabel("Validation head-10 AUPR")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e5e7eb"), ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
