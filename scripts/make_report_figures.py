"""Figures and statistics for the final project report, from committed data and results only.

Reads processed CUAD data (data/processed/), saved predictions (outputs/), results
(reports/results/) and the Optuna study (reports/results/bm25_optuna/). No model is trained.
Writes PNGs and report_numbers.json to reports/final_report/.

Usage: python scripts/make_report_figures.py
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from legalsum.evaluation.cuad_metrics import is_match, pr_curve, summarise  # noqa: E402
from legalsum.evaluation.runner import outcomes_for  # noqa: E402
from legalsum.models.interface import SpanPrediction  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_report"
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
C1, C2, C3, C4 = "#2563eb", "#d97706", "#059669", "#7c3aed"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def describe(x) -> dict:
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (x - x.mean()) / x.std(ddof=1)
    return {
        "n": int(len(x)), "mean": float(x.mean()), "median": float(med),
        "variance": float(x.var(ddof=1)), "sd": float(x.std(ddof=1)),
        "min": float(x.min()), "max": float(x.max()), "q1": float(q1), "q3": float(q3),
        "iqr": float(iqr), "iqr_low": float(lo), "iqr_high": float(hi),
        "iqr_outliers": int(((x < lo) | (x > hi)).sum()), "z3_outliers": int((np.abs(z) > 3).sum()),
        "skew": float(pd.Series(x).skew()),
    }


def contract_type(title: str) -> str:
    t = title.upper()
    rules = [
        ("Licence / IP", r"LICEN|TRADEMARK|PATENT|CONTENT"),
        ("Supply / manufacturing", r"SUPPLY|MANUFACTUR|PURCHASE"),
        ("Distribution / agency / reseller", r"DISTRIBUT|AGENCY|RESELL|FRANCHIS|DEALER"),
        ("Services / outsourcing", r"SERVICE|OUTSOURC|CONSULT|MAINTENANCE|HOSTING|TRANSPORT"),
        ("Marketing / endorsement", r"ENDORSE|SPONSOR|PROMOT|MARKETING|CO-BRAND|AFFILIATE"),
        ("Development / collaboration / JV", r"DEVELOP|COLLABORAT|JOINT VENTURE|STRATEGIC|ALLIANCE|COOPERATION"),
    ]
    for name, pat in rules:
        if re.search(pat, t):
            return name
    return "Other"


def load_preds(path: Path, texts: dict[str, str]) -> dict[str, dict[str, list[SpanPrediction]]]:
    preds: dict[str, dict[str, list[SpanPrediction]]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = texts[r["contract_id"]]
            preds[r["contract_id"]][r["category"]] = [
                SpanPrediction(p["start"], p["end"], min(max(p["score"], 0.0), 1.0), t[p["start"]:p["end"]])
                for p in r["predictions"] if p["end"] > p["start"]
            ]
    return preds


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from legalsum.config import load_config
    from legalsum.data.store import load_categories, load_split

    cfg = load_config(str(ROOT / "configs" / "base.yaml"))
    categories, _, head = load_categories(cfg)
    splits = {s: load_split(cfg, s) for s in ("train", "validation", "test")}
    allc = [c for s in splits.values() for c in s]
    nums: dict = {}

    # ---- 6.3 / 6.4 descriptive statistics and outliers ---------------------------------
    lengths = [len(c.text) for c in allc]
    spans_per = [len(c.gold) for c in allc]
    cats_per = [len({g.category for g in c.gold}) for c in allc]
    span_len = [len(g.text) for c in allc for g in c.gold]
    words = [len(c.text.split()) for c in allc]
    nums["descriptive"] = {
        "contract_chars": describe(lengths), "contract_words": describe(words),
        "spans_per_contract": describe(spans_per), "categories_per_contract": describe(cats_per),
        "span_chars": describe(span_len),
    }
    nums["log_contract_chars"] = describe(np.log10(lengths))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    axes[0].hist(np.log10(lengths), bins=30, color=C1)
    axes[0].set_xlabel("log10(contract length, characters)"), axes[0].set_ylabel("Contracts")
    axes[1].hist(spans_per, bins=30, color=C2)
    axes[1].set_xlabel("Annotated spans per contract"), axes[1].set_ylabel("Contracts")
    axes[2].hist(cats_per, bins=range(0, 42, 2), color=C3)
    axes[2].set_xlabel("Clause categories present per contract"), axes[2].set_ylabel("Contracts")
    for a in axes:
        style(a)
    save(fig, "fig_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].boxplot([np.log10(lengths)], vert=False, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#dbeafe"), flierprops=dict(marker="o", markersize=3))
    axes[0].set_yticks([1], ["Contract length"]), axes[0].set_xlabel("log10(characters)")
    sp = pd.DataFrame([(g.category, len(g.text)) for c in allc for g in c.gold], columns=["cat", "len"])
    order = [c for c in head]
    axes[1].boxplot([np.log10(sp[sp.cat == c].len) for c in order], vert=False, widths=0.6,
                    patch_artist=True, boxprops=dict(facecolor="#fef3c7"),
                    flierprops=dict(marker="o", markersize=2))
    axes[1].set_yticks(range(1, len(order) + 1), order, fontsize=7)
    axes[1].set_xlabel("log10(span length, characters)")
    for a in axes:
        style(a)
    save(fig, "fig_boxplots.png")

    # ---- 6.2 missingness: presence rate per category, train vs test --------------------
    pres = defaultdict(dict)
    for s, cs in splits.items():
        for cat in categories:
            pres[cat][s] = float(np.mean([any(g.category == cat for g in c.gold) for c in cs]))
    nums["presence"] = pres
    nums["empty_cell_rate"] = float(1 - np.mean([pres[c]["train"] for c in categories]))
    # test of whether absence depends on contract length (MAR evidence)
    corr_len = []
    for cat in categories:
        y = np.array([any(g.category == cat for g in c.gold) for c in allc], dtype=float)
        if 0 < y.mean() < 1:
            corr_len.append((cat, float(np.corrcoef(np.log10(lengths), y)[0, 1])))
    nums["presence_vs_length_corr"] = dict(corr_len)

    # ---- 6.6 correlation: category co-occurrence (phi) + numeric features -------------
    sel = head + ["Termination For Convenience", "Exclusivity", "Non-Compete", "Insurance",
                  "Change Of Control", "Ip Ownership Assignment"]
    sel = [c for c in sel if c in categories]
    M = pd.DataFrame({cat: [float(any(g.category == cat for g in c.gold)) for c in allc] for cat in sel})
    M = M.loc[:, M.std() > 0]
    phi = M.corr()
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(phi.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(phi)), phi.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(phi)), phi.columns, fontsize=7)
    for i in range(len(phi)):
        for j in range(len(phi)):
            ax.text(j, i, f"{phi.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(phi.values[i, j]) > 0.5 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Phi correlation of clause presence")
    save(fig, "fig_cooccurrence_heatmap.png")
    num = pd.DataFrame({"log_length": np.log10(lengths), "spans": spans_per, "categories": cats_per,
                        "mean_span_chars": [np.mean([len(g.text) for g in c.gold]) if c.gold else 0 for c in allc]})
    nums["numeric_corr"] = num.corr(method="spearman").round(3).to_dict()
    pairs = [(a, b, phi.loc[a, b]) for i, a in enumerate(phi.columns) for b in phi.columns[i + 1:]]
    pairs.sort(key=lambda t: -abs(t[2]))
    nums["top_phi_pairs"] = [(a, b, float(v)) for a, b, v in pairs[:6]]

    # ---- 6.7 quality: duplicates, whitespace artefacts --------------------------------
    nd = json.loads((ROOT / "data/manifests/near_duplicates.json").read_text("utf-8"))
    nums["near_duplicates"] = nd if isinstance(nd, dict) else {"pairs": nd}
    art = Counter()
    for c in allc:
        art["zero_width"] += len(re.findall("[​‌‍﻿]", c.text))
        art["nbsp"] += c.text.count(" ")
        art["ellipsis_leaders"] += len(re.findall(r"\.{5,}", c.text))
        art["contracts_with_zero_width"] += int(bool(re.search("[​‌‍﻿]", c.text)))
        art["contracts_with_nbsp"] += int(" " in c.text)
    nums["artefacts"] = dict(art)

    # ---- 11: confusion matrix, error analysis, groups (DeBERTa per-answer) -------------
    texts = {c.contract_id: c.text for c in allc}
    deb = ROOT / "outputs/encoder_qa_deberta_v3_base_per_answer"
    pv = load_preds(deb / "validation_predictions.jsonl", texts)
    pt = load_preds(deb / "test_predictions.jsonl", texts)

    def presence(cs, preds):
        p, y, keys = [], [], []
        for c in cs:
            for cat in categories:
                ps = preds[c.contract_id].get(cat, [])
                p.append(max((x.score for x in ps), default=0.0))
                y.append(int(any(g.category == cat for g in c.gold)))
                keys.append((c.contract_id, cat))
        return np.array(p), np.array(y), keys

    p_val, y_val, _ = presence(splits["validation"], pv)
    p_te, y_te, keys_te = presence(splits["test"], pt)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, y_val)
    q_te = iso.predict(p_te)
    yhat = (q_te >= 0.5).astype(int)
    cm = confusion_matrix(y_te, yhat, labels=[1, 0])
    tp, fn, fp, tn = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    nums["presence_cm"] = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "accuracy": (tp + tn) / len(y_te),
                           "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec),
                           "baseline_accuracy_all_absent": float(1 - y_te.mean()), "n": int(len(y_te))}
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    lab = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lab[i][j]}\n{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Predicted present", "Predicted absent"])
    ax.set_yticks([0, 1], ["Actually present", "Actually absent"])
    save(fig, "fig_confusion_matrix.png")

    # per-category test AUPR, DeBERTa vs RoBERTa vs BM25 tuned
    def pc(run):
        d = pd.read_csv(ROOT / f"reports/results/{run}/per_category_test.csv")
        return d.set_index("category")
    dd, rr, bb = pc("encoder_qa_deberta_v3_base_per_answer"), pc("cuad_official_roberta_base"), pc("bm25_optuna_best")
    order = dd.sort_values("aupr").index.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 8.6))
    y = np.arange(len(order))
    ax.barh(y + 0.27, [dd.loc[c, "aupr"] for c in order], 0.27, color=C1, label="DeBERTa-v3 (per answer)")
    ax.barh(y, [rr.loc[c, "aupr"] for c in order], 0.27, color=C2, label="RoBERTa-base (CUAD)")
    ax.barh(y - 0.27, [bb.loc[c, "aupr"] for c in order], 0.27, color=MUTED, label="BM25 (tuned)")
    ax.set_yticks(y, [f"{c} ({int(dd.loc[c, 'n_gold'])})" for c in order], fontsize=6.5)
    ax.set_xlabel("Test AUPR (number of gold spans in brackets)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    save(fig, "fig_per_category_aupr.png")
    nums["per_category_deberta"] = dd[["aupr", "prec_at_80_recall", "n_gold", "span_f1"]].round(3).to_dict("index")
    nums["deberta_beats_roberta"] = int(sum(dd.loc[c, "aupr"] > rr.loc[c, "aupr"] for c in order))

    # recall by gold span length (DeBERTa, test, span threshold from validation)
    thr = json.loads((ROOT / "reports/results/encoder_qa_deberta_v3_base_per_answer/metrics.json").read_text())["span_threshold"]["value"]
    rows = []
    for c in splits["test"]:
        for g in c.gold:
            cand = [x for x in pt[c.contract_id].get(g.category, []) if x.score > thr]
            rows.append((len(g.text), any(is_match(g.text, x.text, g.category) for x in cand)))
    bins = [0, 50, 100, 200, 400, 800, 10 ** 6]
    names = ["<50", "50–99", "100–199", "200–399", "400–799", "≥800"]
    df = pd.DataFrame(rows, columns=["len", "hit"])
    df["bin"] = pd.cut(df.len, bins, right=False, labels=names)
    rb = df.groupby("bin", observed=False).agg(n=("hit", "size"), recall=("hit", "mean"))
    nums["recall_by_length"] = {k: {"n": int(v["n"]), "recall": float(v["recall"])} for k, v in rb.iterrows()}
    nums["span_threshold"] = thr
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(names, rb.recall, color=C1)
    for i, (n, r) in enumerate(zip(rb.n, rb.recall)):
        ax.text(i, r + 0.02, f"{r:.2f}\n(n={n})", ha="center", fontsize=7)
    ax.set_ylim(0, 1.1), ax.set_xlabel("Gold span length (characters)"), ax.set_ylabel("Recall at span threshold")
    style(ax)
    save(fig, "fig_recall_by_length.png")

    # group analysis by contract type (test): AUPR all-41 and calibration (Brier) per group
    text_out, _ = outcomes_for(splits["test"], pt, categories)
    ctype = {c.contract_id: contract_type(c.title) for c in allc}
    groups = defaultdict(list)
    for o in text_out:
        groups[ctype[o.key[0]]].append(o)
    qmap = {k: (q, yv) for k, q, yv in zip(keys_te, q_te, y_te)}
    grp = {}
    for gname, outs in groups.items():
        ids = {o.key[0] for o in outs}
        qs = np.array([qmap[k][0] for k in qmap if k[0] in ids])
        ys = np.array([qmap[k][1] for k in qmap if k[0] in ids])
        s = summarise(pr_curve(outs))
        grp[gname] = {"contracts": len(ids), "aupr": s["aupr"], "brier_calibrated": float(np.mean((qs - ys) ** 2)),
                      "mean_pred": float(qs.mean()), "observed_rate": float(ys.mean()),
                      "tpr": float(((qs >= 0.5) & (ys == 1)).sum() / max((ys == 1).sum(), 1)),
                      "fpr": float(((qs >= 0.5) & (ys == 0)).sum() / max((ys == 0).sum(), 1)),
                      "selection_rate": float((qs >= 0.5).mean())}
    nums["groups_test"] = grp
    nums["groups_all"] = dict(Counter(ctype.values()))
    gs = sorted(grp, key=lambda g: -grp[g]["contracts"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].barh(gs, [grp[g]["aupr"] for g in gs], color=C1)
    axes[0].set_xlabel("Test AUPR, all 41 categories")
    axes[1].barh(gs, [grp[g]["mean_pred"] for g in gs], 0.4, color=C2, label="Mean predicted P(present)")
    axes[1].barh([i + 0.4 for i in range(len(gs))], [grp[g]["observed_rate"] for g in gs], 0.4, color=C3, label="Observed rate")
    axes[1].set_yticks(range(len(gs)), ["" for _ in gs])
    axes[1].legend(frameon=False, fontsize=7)
    for a in axes:
        style(a)
    axes[0].set_yticks(range(len(gs)), [f"{g} (n={grp[g]['contracts']})" for g in gs], fontsize=7)
    save(fig, "fig_groups.png")

    # ---- 10: Optuna importance + search space scatter ----------------------------------
    import optuna

    tr = pd.read_csv(ROOT / "reports/results/bm25_optuna/trials.csv")
    dists = {"k1": optuna.distributions.FloatDistribution(0.5, 3.0),
             "b": optuna.distributions.FloatDistribution(0.3, 1.0),
             "expansion_terms": optuna.distributions.IntDistribution(0, 80, step=5),
             "top_k": optuna.distributions.IntDistribution(10, 40, step=5)}
    study = optuna.create_study(direction="maximize")
    for _, r in tr.iterrows():
        params = {"k1": float(r.params_k1), "b": float(r.params_b),
                  "expansion_terms": int(r.params_expansion_terms), "top_k": int(r.params_top_k)}
        study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=float(r.value)))
    imp = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=13))
    nums["optuna_importance"] = {k: float(v) for k, v in imp.items()}
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ks = list(imp)[::-1]
    ax.barh(ks, [imp[k] for k in ks], color=C4)
    for i, k in enumerate(ks):
        ax.text(imp[k] + 0.01, i, f"{imp[k]:.2f}", va="center", fontsize=8)
    ax.set_xlabel("fANOVA importance (share of objective variance)"), ax.set_xlim(0, 1)
    style(ax)
    save(fig, "fig_optuna_importance.png")
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    for a, k in zip(axes, ["k1", "b", "expansion_terms", "top_k"]):
        a.scatter(tr[f"params_{k}"], tr.value, s=14, color=C1)
        a.set_xlabel(k)
        style(a)
    axes[0].set_ylabel("Validation head-10 AUPR")
    save(fig, "fig_optuna_slices.png")

    # ---- diagrams ------------------------------------------------------------------------
    def flow(name, boxes, colours=None, figsize=(10, 1.9), fs=7.5):
        figsize, fs = (figsize[0], figsize[1] * 1.5), fs * 1.3
        fig, ax = plt.subplots(figsize=figsize)
        n = len(boxes)
        w = 1.0 / n
        for i, b in enumerate(boxes):
            col = (colours or ["#16233B"] * n)[i]
            ax.add_patch(FancyBboxPatch((i * w + 0.008, 0.15), w - 0.03, 0.7, boxstyle="round,pad=0.01",
                                        fc=col, ec="none", transform=ax.transAxes))
            ax.text(i * w + w / 2 - 0.007, 0.5, b, ha="center", va="center", color="white", fontsize=fs,
                    transform=ax.transAxes, wrap=True)
            if i < n - 1:
                ax.annotate("", xy=((i + 1) * w + 0.006, 0.5), xytext=((i + 1) * w - 0.024, 0.5),
                            xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#A3502A", lw=1.5))
        ax.axis("off")
        save(fig, name)

    flow("fig_lifecycle.png", ["1 Initiation\n& feasibility", "2 Data\nacquisition", "3 EDA &\nquality",
                               "4 Baselines\n(BM25,\nRoBERTa)", "5 Modelling\n(DeBERTa,\ntracks)",
                               "6 Tuning\n(Optuna)", "7 Evaluation\n& calibra-\ntion", "8 Deploy-\nment\n(prototype)",
                               "9 Monitoring\n(planned)"],
         ["#2F5D8C"] * 3 + ["#16233B"] * 4 + ["#A3502A"] * 2, figsize=(11, 1.6), fs=7)
    flow("fig_lineage.png", ["data.zip\n(CUAD v1)\nSHA-256 pinned", "load_corpus\ncross-file\nchecks",
                             "normalise\n+ offset map", "near-dup check\n+ split\n(seed 13)",
                             "windows\n4,000 / 3,000\nchars", "QA features\n512 / 256\ntokens",
                             "manifests +\nSHA256SUMS\n+ MLflow run"], figsize=(11, 1.8), fs=7)
    flow("fig_preprocessing.png", ["Raw contract text", "Unicode\ncleanup (NFKC,\nwhitespace)",
                                   "Offset map\nnormalised ↔\noriginal", "Sentence segments\n(BM25)",
                                   "Token windows +\nquestion (encoder)", "Model input\n(train / val / test)"],
         figsize=(10.5, 1.7), fs=7)
    flow("fig_cicd.png", ["git push", "GitHub Actions\n(proposed)", "ruff lint", "pytest\n(154 tests)",
                          "export_\nbundle.py", "Kaggle / Colab\nGPU job", "import_gpu_\nresults\n→ MLflow"],
         ["#16233B"] + ["#A3502A"] * 1 + ["#16233B"] * 5, figsize=(11, 1.6), fs=7)
    flow("fig_deployment.png", ["Lawyer / analyst\n(browser or CLI)", "run_pipeline.py\n(local, self-hosted)",
                                "DeBERTa locator\n(sha256-checked)", "Summariser\n(evidence only)",
                                "NLI + rule\nverifier", "Review JSON:\nfound / review\n/ abstain"],
         figsize=(10.5, 1.7), fs=7)

    # data split diagram
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.axis("off")
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color="white", fontsize=8)
    box(0.0, 0.35, 0.18, 0.3, "CUAD v1\n510 contracts", "#16233B")
    box(0.28, 0.6, 0.2, 0.3, "Official train\n408", "#2F5D8C")
    box(0.28, 0.05, 0.2, 0.3, "Official test\n102 (used once)", "#A3502A")
    box(0.6, 0.72, 0.38, 0.24, "Train 367: weights, IDF, expansion", "#2F5D8C")
    box(0.6, 0.42, 0.38, 0.24, "Validation 41: selection, thresholds,\ncalibration, Optuna objective", "#059669")
    for (x1, y1, x2, y2) in [(0.18, 0.5, 0.28, 0.75), (0.18, 0.5, 0.28, 0.2), (0.48, 0.75, 0.6, 0.84), (0.48, 0.75, 0.6, 0.54)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#A3502A"))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    save(fig, "fig_split.png")

    # stakeholder influence-interest matrix
    st = [("Contract reviewers (lawyers)", 0.9, 0.55), ("Project owner / faculty mentor", 0.75, 0.9),
          ("Student developers", 0.85, 0.7), ("The Atticus Project (data owner)", 0.3, 0.6),
          ("Contracting parties (data subjects)", 0.45, 0.15), ("Bar councils / regulators", 0.35, 0.85),
          ("Clients of law firms", 0.6, 0.25), ("Model providers (HF authors)", 0.2, 0.35),
          ("Adversarial drafters", 0.4, 0.3), ("Examiners", 0.55, 0.95)]
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ax.axhline(0.5, color=MUTED, lw=0.8), ax.axvline(0.5, color=MUTED, lw=0.8)
    for name, interest, infl in st:
        ax.scatter(interest, infl, s=40, color=C1)
        ax.annotate(name, (interest, infl), xytext=(5, 4), textcoords="offset points", fontsize=7)
    for (x, y, t) in [(0.02, 0.97, "Keep satisfied"), (0.6, 0.97, "Manage closely"),
                      (0.02, 0.02, "Monitor"), (0.6, 0.02, "Keep informed")]:
        ax.text(x, y, t, fontsize=8, color=MUTED, va="top" if y > 0.5 else "bottom", style="italic")
    ax.set_xlim(0, 1.15), ax.set_ylim(0, 1.02)
    ax.set_xlabel("Interest in the project"), ax.set_ylabel("Influence over the project")
    save(fig, "fig_stakeholders.png")

    # Gantt (actual dates from the decision record and MLflow runs)
    tasks = [("Repository foundation (Phase 1)", "2026-10-26", "2026-10-26", "done"),
             ("Data pipeline + EDA (Phase 2)", "2026-10-26", "2026-10-26", "done"),
             ("Baselines: BM25, RoBERTa (Phase 3)", "2026-10-26", "2026-10-27", "done"),
             ("Track A / Track B (Phase 4)", "2026-10-26", "2026-10-27", "done"),
             ("Verification + abstention (Phase 5)", "2026-10-27", "2026-11-03", "done"),
             ("GPU runs: RoBERTa, DeBERTa (Kaggle)", "2026-11-15", "2026-11-17", "done"),
             ("Optuna study + presentation", "2026-11-17", "2026-11-18", "done"),
             ("Final report", "2026-11-26", "2026-11-27", "done"),
             ("Track B summaries on GPU", "2026-11-28", "2026-12-05", "planned"),
             ("Adversarial eval, model card, demo", "2026-12-05", "2026-12-15", "planned")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (t, s, e, st_) in enumerate(tasks):
        s, e = pd.Timestamp(s), pd.Timestamp(e) + pd.Timedelta(days=1)
        ax.barh(len(tasks) - i, (e - s).days, left=s, color=C1 if st_ == "done" else "#d1d5db",
                edgecolor=MUTED if st_ != "done" else "none", hatch="//" if st_ != "done" else None)
    ax.set_yticks(range(len(tasks), 0, -1), [t[0] for t in tasks], fontsize=7)
    ax.xaxis_date()
    fig.autofmt_xdate()
    style(ax)
    save(fig, "fig_gantt.png")

    (OUT / "report_numbers.json").write_text(json.dumps(nums, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: nums[k] for k in ("presence_cm", "recall_by_length", "optuna_importance",
                                           "groups_test", "artefacts", "top_phi_pairs", "deberta_beats_roberta")},
                     indent=1, default=float))
    print(json.dumps(nums["descriptive"], indent=1))


if __name__ == "__main__":
    main()
