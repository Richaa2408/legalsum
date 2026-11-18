import numpy as np
import pytest

from legalsum.evaluation.cuad_metrics import (
    char_iou,
    cuad_jaccard,
    is_match,
    pr_curve,
    score_question,
    score_question_spans,
    summarise,
)


def test_jaccard_follows_reference_cleaning() -> None:
    assert cuad_jaccard("Governing Law: New York.", "governing law new york") == 1.0
    assert cuad_jaccard("a/b", "a b") == 1.0
    assert cuad_jaccard("alpha beta", "gamma delta") == 0.0


def test_parties_substring_rule_only_for_parties() -> None:
    gold, pred = "Acme Corp", "This Agreement is made between Acme Corp and Beta LLC dated today"
    assert is_match(gold, pred, "Parties")
    assert not is_match(gold, pred, "Governing Law")


def test_counts_tp_fp_fn() -> None:
    o1 = score_question(
        ("c1", "Governing Law"),
        ["governed by the laws of New York"],
        [("governed by the laws of New York", 0.9), ("unrelated text here", 0.6)],
    )
    o2 = score_question(("c2", "Governing Law"), [], [("spurious", 0.3)])
    o3 = score_question(("c3", "Governing Law"), ["laws of Delaware apply"], [])
    curve = pr_curve([o1, o2, o3])
    i = int(np.where(np.isclose(curve.thresholds, 0.5))[0][0])  # threshold 0.5
    assert (curve.tp[i], curve.fp[i], curve.fn[i]) == (1, 1, 1)
    j = int(np.where(curve.thresholds == 0.0)[0][0])
    assert (curve.tp[j], curve.fp[j], curve.fn[j]) == (1, 2, 1)


def test_perfect_predictions_score_one() -> None:
    outs = [
        score_question((f"c{i}", "X"), [f"clause number {i}"], [(f"clause number {i}", 0.95)])
        for i in range(10)
    ]
    s = summarise(pr_curve(outs))
    assert s["prec_at_80_recall"] == 1.0 and s["aupr"] == pytest.approx(1.0)


def test_no_predictions_score_zero() -> None:
    outs = [score_question(("c", "X"), ["some clause"], [])]
    s = summarise(pr_curve(outs))
    assert s["prec_at_80_recall"] == 0.0 and s["aupr"] == 0.0


def test_duplicate_prediction_texts_merge_with_max() -> None:
    o = score_question(("c", "X"), ["the clause"], [("the clause", 0.2), ("the clause", 0.7)])
    assert o.gold_best.tolist() == [0.7]


def test_char_iou_and_span_outcomes() -> None:
    assert char_iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert char_iou((0, 10), (20, 30)) == 0.0
    o = score_question_spans(("c", "X"), [(100, 200)], [(110, 200, 0.8), (0, 50, 0.4)])
    assert o.gold_best.tolist() == [0.8] and o.fp_probs.tolist() == [0.4]
