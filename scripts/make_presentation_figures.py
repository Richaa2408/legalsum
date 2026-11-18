"""Figures and numbers for the final presentation, from committed results only.

Reads saved encoder predictions (outputs/), processed gold annotations (data/processed/),
results metrics (reports/results/) and the MLflow database. Writes PNGs and a JSON of every
number used to reports/presentation/. No model is run.

Calibration here is *clause presence*: for each (contract, category) question the model's
top-span score is read as P(clause present), and the label is whether any gold span exists.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "presentation"
BINS = 10
MIN_BIN = 20  # bins with fewer questions are not drawn (still counted in Brier/ECE)

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
C1, C2, C3 = "#2563eb", "#d97706", "#059669"


def gold_presence() -> set[tuple[str, str]]:
    present = set()
    with open(ROOT / "data/processed/annotations.jsonl", encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            present.add((a["contract_id"], a["category"]))
    return present


def presence_scores(path: Path, gold: set[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    p, y = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p.append(max((s["score"] for s in r["predictions"]), default=0.0))
            y.append(1.0 if (r["contract_id"], r["category"]) in gold else 0.0)
    return np.clip(np.array(p), 0, 1), np.array(y)


def reliability(p: np.ndarray, y: np.ndarray) -> dict:
    edges = np.linspace(0, 1, BINS + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, BINS - 1)
    rows, ece = [], 0.0
    for b in range(BINS):
        m = idx == b
        if not m.any():
            continue
        conf, acc, n = float(p[m].mean()), float(y[m].mean()), int(m.sum())
        ece += n / len(p) * abs(acc - conf)
        rows.append({"bin": b, "mean_pred": conf, "observed": acc, "n": n})
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "brier_base_rate": float(np.mean((y.mean() - y) ** 2)),
        "ece": float(ece),
        "n": int(len(p)),
        "positive_rate": float(y.mean()),
        "bins": rows,
    }


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_reliability(curves: dict[str, tuple[dict, str]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="perfect calibration")
    for label, (rel, colour) in curves.items():
        shown = [b for b in rel["bins"] if b["n"] >= MIN_BIN]
        xs = [b["mean_pred"] for b in shown]
        ys = [b["observed"] for b in shown]
        ax.plot(xs, ys, marker="o", color=colour, lw=2,
                label=f"{label}  (Brier {rel['brier']:.3f}, ECE {rel['ece']:.3f})")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(clause present)", color=INK)
    ax.set_ylabel("Observed frequency", color=INK)
    style(ax)
    ax.text(0.99, 0.02, f"10 equal-width bins; bins with < {MIN_BIN} questions not drawn",
            ha="right", fontsize=7.5, color=MUTED, transform=ax.transAxes)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.05))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_model_comparison(metrics: dict, path: Path) -> None:
    runs = [
        ("BM25\n(question)", "bm25_question"),
        ("BM25\n(expanded)", "bm25_expanded"),
        ("BM25\n(tuned)", "bm25_optuna_best"),
        ("RoBERTa\n(CUAD)", "cuad_official_roberta_base"),
        ("DeBERTa\n(1 label)", "encoder_qa_deberta_v3_base"),
        ("DeBERTa\n(per answer)", "encoder_qa_deberta_v3_base_per_answer"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=200, sharey=True)
    for ax, scope, title in ((axes[0], "head10", "Head-10 categories"), (axes[1], "all41", "All 41 categories")):
        x = np.arange(len(runs))
        aupr = [metrics[r]["test"][scope]["aupr"] for _, r in runs]
        p80 = [metrics[r]["test"][scope]["p80"] for _, r in runs]
        lo = [metrics[r]["test"][scope]["aupr_ci"][0] for _, r in runs]
        hi = [metrics[r]["test"][scope]["aupr_ci"][1] for _, r in runs]
        err = [np.array(aupr) - np.array(lo), np.array(hi) - np.array(aupr)]
        ax.bar(x - 0.2, aupr, 0.38, color=C1, label="AUPR", yerr=err, ecolor=INK, capsize=3)
        ax.bar(x + 0.2, p80, 0.38, color=C2, label="Precision @ 80% recall")
        for xi, v in zip(x, aupr):
            ax.text(xi - 0.2, v + 0.04, f"{v:.2f}", ha="center", fontsize=8, color=INK)
        for xi, v in zip(x, p80):
            ax.text(xi + 0.2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=INK)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_ylim(0, 1)
        style(ax)
        ax.set_xticks(x, [n for n, _ in runs])
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].legend(frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "Official CUAD test split (102 contracts). Error bars: 95% bootstrap CI over contracts.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def load_metrics() -> dict:
    out = {}
    for d in (ROOT / "reports/results").iterdir():
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        if "splits" not in m:
            continue
        out[d.name] = {}
        for split, sv in m["splits"].items():
            out[d.name][split] = {}
            for scope in ("head10", "all41"):
                s = sv.get(scope)
                if not s:
                    continue
                out[d.name][split][scope] = {
                    "aupr": s.get("aupr"),
                    "aupr_ci": s.get("aupr_ci95") or s.get("aupr_ci") or [s.get("aupr")] * 2,
                    "p80": s.get("prec_at_80_recall"),
                }
    return out


def mlflow_runs() -> list[dict]:
    c = sqlite3.connect(ROOT / "mlruns/mlflow.db")
    rows = c.execute(
        "select r.run_uuid, r.name, e.name, r.status, r.start_time from runs r "
        "join experiments e on r.experiment_id = e.experiment_id order by r.start_time"
    ).fetchall()
    runs = []
    for uuid, name, exp, status, start in rows:
        params = dict(c.execute("select key, value from params where run_uuid=?", (uuid,)).fetchall())
        mets = dict(c.execute("select key, value from latest_metrics where run_uuid=?", (uuid,)).fetchall())
        tags = dict(c.execute("select key, value from tags where run_uuid=?", (uuid,)).fetchall())
        runs.append({"id": uuid[:8], "name": name, "experiment": exp, "status": status, "start_ms": start,
                     "n_params": len(params), "n_metrics": len(mets),
                     "git": tags.get("mlflow.source.git.commit", tags.get("git_commit", ""))[:7]})
    return runs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gold = gold_presence()
    deb = ROOT / "outputs/encoder_qa_deberta_v3_base_per_answer"
    p_val, y_val = presence_scores(deb / "validation_predictions.jsonl", gold)
    p_test, y_test = presence_scores(deb / "test_predictions.jsonl", gold)
    p_rob, y_rob = presence_scores(ROOT / "outputs/cuad_official_roberta_base/test_predictions.jsonl", gold)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, y_val)
    p_test_iso = iso.predict(p_test)

    calib = {
        "deberta_val_raw": reliability(p_val, y_val),
        "deberta_test_raw": reliability(p_test, y_test),
        "deberta_test_isotonic_fit_on_val": reliability(p_test_iso, y_test),
        "roberta_test_raw": reliability(p_rob, y_rob),
    }
    plot_reliability({
        "DeBERTa-v3, raw score": (calib["deberta_test_raw"], C1),
        "DeBERTa-v3, isotonic (fit on val)": (calib["deberta_test_isotonic_fit_on_val"], C3),
        "RoBERTa-base (CUAD), raw": (calib["roberta_test_raw"], C2),
    }, OUT / "reliability_test.png")

    metrics = load_metrics()
    plot_model_comparison(metrics, OUT / "model_comparison_test.png")

    runs = mlflow_runs()
    (OUT / "numbers.json").write_text(json.dumps(
        {"calibration": calib, "metrics": metrics, "mlflow_runs": runs}, indent=2), encoding="utf-8")
    for k, v in calib.items():
        print(f"{k:36s} n={v['n']} pos={v['positive_rate']:.3f} brier={v['brier']:.4f} "
              f"(base-rate {v['brier_base_rate']:.4f}) ece={v['ece']:.4f}")
    print(f"mlflow runs: {len(runs)}")


if __name__ == "__main__":
    main()
