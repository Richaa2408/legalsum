"""CUAD's official evaluation protocol, reimplemented (Hendrycks et al., 2021; ``evaluate.py`` in
github.com/The-Atticus-Project/cuad @ 67faa0e). Agreement with the reference script is checked by
``scripts/check_cuad_metric_parity.py``.

Protocol, per (contract, category) question:
- a prediction is a text string with a probability; empty strings are ignored, duplicate strings
  are merged (here: keeping the highest probability);
- at threshold ``t`` the predictions with probability ``> t`` are kept;
- a gold answer is a true positive if any kept prediction matches it, else a false negative;
  a kept prediction matching no gold answer is a false positive (pooled over all questions);
- match = word-set Jaccard >= 0.5 after the reference's text cleaning; for ``Parties`` a gold
  answer that is a substring of the prediction also matches;
- thresholds 0.99, 0.98, ..., 0.01, 0.001, 0; precision is made monotone in recall; AUPR is the
  trapezoidal area starting from (recall 0, precision 1).

Deviation: categories are selected by exact name, not by the reference's substring test on the
question id (which is equivalent for the 41 CUAD names).

Because matching does not depend on the threshold, each question reduces to
``gold_best``: the highest probability among predictions matching each gold answer, and
``fp_probs``: probabilities of predictions matching no gold answer. All counts at any threshold
follow from these arrays, which makes curves and bootstrap resampling cheap.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

IOU_THRESH = 0.5
THRESHOLDS = np.array(list(np.arange(0.99, 0, -0.01)) + [0.001, 0.0])
SUBSTRING_CATEGORIES = frozenset({"Parties"})
_REMOVE = (".", ",", ";", ":")


def cuad_words(text: str) -> set[str]:
    for tok in _REMOVE:
        text = text.replace(tok, "")
    # split(" ") (not split()) mirrors the reference exactly, including its empty tokens.
    return set(text.lower().replace("/", " ").split(" "))


def cuad_jaccard(gold: str, pred: str) -> float:
    g, p = cuad_words(gold), cuad_words(pred)
    return len(g & p) / len(g | p)


def is_match(gold: str, pred: str, category: str) -> bool:
    if category in SUBSTRING_CATEGORIES and gold in pred:
        return True
    return cuad_jaccard(gold, pred) >= IOU_THRESH


@dataclass(frozen=True)
class QuestionOutcome:
    key: tuple[str, str]  # (contract_id, category)
    gold_best: np.ndarray  # one entry per gold answer; -inf if no prediction matches it
    fp_probs: np.ndarray  # one entry per prediction that matches no gold answer


def score_question(
    key: tuple[str, str], gold: list[str], preds: Iterable[tuple[str, float]]
) -> QuestionOutcome:
    merged: dict[str, float] = {}
    for text, prob in preds:
        if text:
            merged[text] = max(prob, merged.get(text, -np.inf))
    category = key[1]
    gold_best = np.full(len(gold), -np.inf)
    fp = []
    for text, prob in merged.items():
        hits = [i for i, g in enumerate(gold) if is_match(g, text, category)]
        if not hits:
            fp.append(prob)
        for i in hits:
            gold_best[i] = max(gold_best[i], prob)
    return QuestionOutcome(key, gold_best, np.array(fp, dtype=float))


def char_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def score_question_spans(
    key: tuple[str, str],
    gold: list[tuple[int, int]],
    preds: Iterable[tuple[int, int, float]],
    iou: float = IOU_THRESH,
) -> QuestionOutcome:
    """Offset-based variant (this project's span metric): char-interval IoU >= ``iou``."""
    merged: dict[tuple[int, int], float] = {}
    for s, e, prob in preds:
        merged[(s, e)] = max(prob, merged.get((s, e), -np.inf))
    gold_best = np.full(len(gold), -np.inf)
    fp = []
    for span, prob in merged.items():
        hits = [i for i, g in enumerate(gold) if char_iou(g, span) >= iou]
        if not hits:
            fp.append(prob)
        for i in hits:
            gold_best[i] = max(gold_best[i], prob)
    return QuestionOutcome(key, gold_best, np.array(fp, dtype=float))


def f1_by_threshold(curve: Curve) -> np.ndarray:
    p, r = np.nan_to_num(curve.precision), np.nan_to_num(curve.recall)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(p + r > 0, 2 * p * r / (p + r), 0.0)


@dataclass(frozen=True)
class Curve:
    thresholds: np.ndarray
    precision: np.ndarray  # raw, nan where nothing is predicted
    recall: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray


def pr_curve(outcomes: list[QuestionOutcome]) -> Curve:
    gold = np.concatenate([o.gold_best for o in outcomes]) if outcomes else np.empty(0)
    fps = np.concatenate([o.fp_probs for o in outcomes]) if outcomes else np.empty(0)
    gold_sorted, fp_sorted = np.sort(gold), np.sort(fps)
    # count of values strictly greater than each threshold
    tp = len(gold_sorted) - np.searchsorted(gold_sorted, THRESHOLDS, side="right")
    fp = len(fp_sorted) - np.searchsorted(fp_sorted, THRESHOLDS, side="right")
    fn = len(gold) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
    return Curve(THRESHOLDS, precision, recall, tp, fp, fn)


def _monotone(precisions: list[float]) -> list[float]:
    # Same semantics as the reference, including Python's max() behaviour with nan.
    best = precisions[::-1]
    for i in range(1, len(best)):
        best[i] = max(best[i - 1], best[i])
    return best[::-1]


def summarise(curve: Curve) -> dict[str, float]:
    precisions = [1.0, *curve.precision.tolist()]
    recalls = [0.0, *curve.recall.tolist()]
    processed = _monotone(list(precisions))

    def prec_at(r: float) -> float:
        # The reference zips 102 points with 101 thresholds, so the last point (threshold 0)
        # is never examined; reproduced here for parity.
        for p, rec in zip(processed[:-1], recalls[:-1], strict=True):
            if rec >= r:
                return float(p)
        return 0.0

    aupr = float(np.trapezoid(processed, recalls))
    return {
        "aupr": 0.0 if np.isnan(aupr) else aupr,
        "prec_at_80_recall": prec_at(0.8),
        "prec_at_90_recall": prec_at(0.9),
        "max_recall": float(np.nanmax(curve.recall)) if np.any(~np.isnan(curve.recall)) else 0.0,
        "n_gold": int(curve.tp[0] + curve.fn[0]),
    }


def bootstrap(
    outcomes: list[QuestionOutcome], n: int, seed: int, metric: str = "prec_at_80_recall"
) -> tuple[float, float]:
    """95% percentile CI, resampling contracts (all of a contract's questions move together)."""
    by_contract: dict[str, list[QuestionOutcome]] = {}
    for o in outcomes:
        by_contract.setdefault(o.key[0], []).append(o)
    ids = sorted(by_contract)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        sample = rng.choice(len(ids), size=len(ids), replace=True)
        values.append(summarise(pr_curve([o for i in sample for o in by_contract[ids[i]]]))[metric])
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
