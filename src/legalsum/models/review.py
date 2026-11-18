"""Common reviewer: any ClauseLocalizer -> ContractReview in the fixed schema.

Per (contract, category), the top candidate's calibrated score decides the status:

- ``found``   if top score >= t_found  (t_found reached at ``target_precision`` on validation:
               among questions scored at or above it, that share have a correct top span);
- ``absent``  if no candidate or top score < t_absent (t_absent chosen so that at most
               ``1 - target_recall`` of validation questions WITH a gold clause fall below it);
- ``abstain`` otherwise: the evidence is in the uncertain band; the reason states the band.

Both thresholds come from validation only. Summaries are added in Phase 5 (evidence-only,
cited); in this phase ``summary`` is always empty, which the schema allows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from legalsum.data.store import ContractRecord
from legalsum.evaluation.cuad_metrics import THRESHOLDS, is_match
from legalsum.models.interface import ClauseLocalizer, Predictions
from legalsum.models.schema import ClauseResult, ContractReview, EvidenceSpan


@dataclass(frozen=True)
class DecisionThresholds:
    t_found: float
    t_absent: float
    target_precision: float
    target_recall: float
    achieved_precision: float
    achieved_recall: float


def calibrate(
    contracts: list[ContractRecord],
    preds: dict[str, Predictions],
    categories: list[str],
    target_precision: float,
    target_recall: float,
) -> DecisionThresholds:
    top_scores, correct, present = [], [], []
    for c in contracts:
        for cat in categories:
            cand = preds[c.contract_id].get(cat, [])
            gold = [g.text for g in c.gold_for(cat)]
            top = max(cand, key=lambda p: p.score) if cand else None
            top_scores.append(top.score if top else -1.0)
            present.append(bool(gold))
            correct.append(bool(top and gold and any(is_match(g, top.text, cat) for g in gold)))
    s, ok, has = np.array(top_scores), np.array(correct), np.array(present)

    t_found, prec_found = 1.0, 0.0
    for t in sorted(THRESHOLDS):  # lowest threshold that still meets the precision target
        sel = s >= t
        if sel.sum() and ok[sel].mean() >= target_precision:
            t_found, prec_found = float(t), float(ok[sel].mean())
            break
    t_absent, rec = 0.0, 1.0
    for t in sorted(THRESHOLDS, reverse=True):  # highest threshold keeping recall of present
        r = float((s[has] >= t).mean()) if has.any() else 1.0
        if r >= target_recall:
            t_absent, rec = float(t), r
            break
    t_absent = min(t_absent, t_found)
    return DecisionThresholds(t_found, t_absent, target_precision, target_recall, prec_found, rec)


@dataclass
class ClauseReviewer:
    localizer: ClauseLocalizer
    thresholds: DecisionThresholds
    notice: str
    model_info: dict[str, str]
    max_spans: int = 5

    def __post_init__(self) -> None:
        # The review schema stores provenance as strings; describe() dicts carry ints and None.
        self.model_info = {
            k: v if isinstance(v, str) else json.dumps(v) for k, v in self.model_info.items()
        }

    def review(self, contract: ContractRecord, categories: list[str]) -> ContractReview:
        preds = self.localizer.predict(contract, categories)
        th = self.thresholds
        results = []
        for cat in categories:
            cand = sorted(preds.get(cat, []), key=lambda p: -p.score)
            top = cand[0].score if cand else None
            if top is not None and top >= th.t_found:
                spans = [
                    EvidenceSpan(start=p.start, end=p.end, text=p.text, score=p.score)
                    for p in cand
                    if p.score >= th.t_found
                ][: self.max_spans]
                results.append(ClauseResult(category=cat, status="found", spans=spans))
            elif top is None or top < th.t_absent:
                results.append(ClauseResult(category=cat, status="absent"))
            else:
                candidates = [
                    EvidenceSpan(start=p.start, end=p.end, text=p.text, score=p.score)
                    for p in cand[: self.max_spans]
                ]
                results.append(
                    ClauseResult(
                        category=cat,
                        status="abstain",
                        spans=candidates,  # best candidates, for the human reviewer
                        abstain_reason=(
                            f"best evidence score {top:.3f} is between the absent threshold "
                            f"{th.t_absent:.3f} and the found threshold {th.t_found:.3f}"
                        ),
                    )
                )
        review = ContractReview(
            contract_id=contract.contract_id,
            model_info=self.model_info,
            notice=self.notice,
            results=results,
        )
        review.verify_against(contract.text)
        return review


def thresholds_dict(th: DecisionThresholds) -> dict[str, Any]:
    return dict(th.__dict__)


def decision_report(
    contracts: list[ContractRecord],
    preds: dict[str, Predictions],
    categories: list[str],
    th: DecisionThresholds,
) -> dict[str, float]:
    """Outcome rates of the found / absent / abstain policy on a split (from predictions)."""
    n = found = found_ok = absent = absent_but_present = abstain = abstain_present = 0
    for c in contracts:
        for cat in categories:
            cand = preds[c.contract_id].get(cat, [])
            gold = [g.text for g in c.gold_for(cat)]
            top = max(cand, key=lambda p: p.score) if cand else None
            n += 1
            if top is not None and top.score >= th.t_found:
                found += 1
                found_ok += bool(gold and any(is_match(g, top.text, cat) for g in gold))
            elif top is None or top.score < th.t_absent:
                absent += 1
                absent_but_present += bool(gold)
            else:
                abstain += 1
                abstain_present += bool(gold)
    return {
        "questions": n,
        "found_rate": found / n,
        "found_precision": found_ok / found if found else 0.0,
        "absent_rate": absent / n,
        "absent_miss_rate": absent_but_present / absent if absent else 0.0,
        "abstain_rate": abstain / n,
        "abstain_share_with_clause": abstain_present / abstain if abstain else 0.0,
    }
