"""BM25 clause-localisation baseline.

Unit: sentence/line segments of normalised text. IDF and average length come from TRAIN segments
only. Two query variants:

- ``question``: the category name plus its CUAD question description (zero-shot);
- ``expanded``: ``question`` plus the ``expansion_terms`` terms most over-represented in train
  segments that overlap gold spans of that category (log-odds with add-one smoothing).

Raw BM25 scores are not comparable across categories, but CUAD's metric thresholds one global
confidence. Scores are therefore mapped to probabilities by a per-category logistic model fitted
on VALIDATION segments (features: score, score minus the contract's best score), labelled by the
CUAD match rule. Test data is never seen before prediction.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from legalsum.baselines.segment import Segment, segments
from legalsum.data.store import ContractRecord
from legalsum.evaluation.cuad_metrics import is_match
from legalsum.models.interface import Predictions, SpanPrediction

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORD_TEXT = (
    "a an and are as at be by for from has have in is it its of on or such that the their this "
    "to was were which will with any all shall may other under parts if related should reviewed "
    "lawyer highlight details contract agreement party parties"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def question_query(category: str, question: str) -> list[str]:
    details = question.split("Details:", 1)[-1]
    return tokens(category) + tokens(details)


@dataclass
class _Calibrator:
    model: LogisticRegression | None = None
    constant: float = 0.0  # used when validation has a single class for this category

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.full(len(feats), self.constant)
        return self.model.predict_proba(feats)[:, 1]


@dataclass
class BM25Localizer:
    questions: dict[str, str]
    query: str = "expanded"  # "question" | "expanded"
    k1: float = 1.5
    b: float = 0.75
    top_k: int = 20
    expansion_terms: int = 30
    name: str = "bm25"
    idf: dict[str, float] = field(default_factory=dict)
    avgdl: float = 0.0
    queries: dict[str, list[str]] = field(default_factory=dict)
    calibrators: dict[str, _Calibrator] = field(default_factory=dict)

    # -- fitting ----------------------------------------------------------------------------
    def fit(self, train: list[ContractRecord], validation: list[ContractRecord]) -> None:
        df: Counter[str] = Counter()
        n_docs, total_len = 0, 0
        pos: dict[str, Counter[str]] = {c: Counter() for c in self.questions}
        background: Counter[str] = Counter()
        for c in train:
            segs = segments(c.norm.text)
            for seg in segs:
                toks = tokens(seg.text)
                df.update(set(toks))
                background.update(toks)
                n_docs += 1
                total_len += len(toks)
            if self.query == "expanded":
                for cat in self.questions:
                    for seg in self._gold_segments(c, cat, segs):
                        pos[cat].update(tokens(seg.text))
        self.idf = {t: math.log(1 + (n_docs - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.avgdl = total_len / max(n_docs, 1)
        for cat, q in self.questions.items():
            base = question_query(cat, q)
            if self.query == "expanded":
                base = base + self._expansion(pos[cat], background)
            self.queries[cat] = base
        self._calibrate(validation)

    @staticmethod
    def _gold_segments(c: ContractRecord, category: str, segs: list[Segment]) -> list[Segment]:
        out = []
        for g in c.gold_for(category):
            ns, ne = c.norm.to_normalised(g.start, g.end)
            out += [s for s in segs if s.start < ne and ns < s.end]
        return out

    def _expansion(self, pos: Counter[str], background: Counter[str]) -> list[str]:
        if not pos:
            return []
        n_pos, n_bg, vocab = sum(pos.values()), sum(background.values()), len(background)
        score = {
            t: math.log((pos[t] + 1) / (n_pos + vocab))
            - math.log((background[t] + 1) / (n_bg + vocab))
            for t in pos
            if pos[t] >= 3
        }
        return sorted(score, key=lambda t: (-score[t], t))[: self.expansion_terms]

    # -- scoring ----------------------------------------------------------------------------
    def _scores(self, query: list[str], seg_tokens: list[list[str]]) -> np.ndarray:
        q = Counter(query)
        out = np.zeros(len(seg_tokens))
        for i, toks in enumerate(seg_tokens):
            tf = Counter(toks)
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl)
            out[i] = sum(
                qn * self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                for t, qn in q.items()
                if t in tf
            )
        return out

    def _ranked(self, c: ContractRecord, category: str, segs, seg_tokens):
        scores = self._scores(self.queries[category], seg_tokens)
        order = np.argsort(-scores, kind="stable")[: self.top_k]
        order = [i for i in order if scores[i] > 0]
        best = scores[order[0]] if order else 0.0
        feats = np.array([[scores[i], scores[i] - best] for i in order]).reshape(-1, 2)
        return [segs[i] for i in order], feats

    def _calibrate(self, validation: list[ContractRecord]) -> None:
        data: dict[str, tuple[list, list]] = {cat: ([], []) for cat in self.questions}
        for c in validation:
            segs = segments(c.norm.text)
            seg_tokens = [tokens(s.text) for s in segs]
            for cat in self.questions:
                ranked, feats = self._ranked(c, cat, segs, seg_tokens)
                gold = [g.text for g in c.gold_for(cat)]
                for seg, f in zip(ranked, feats, strict=True):
                    text = self._original_text(c, seg)
                    data[cat][0].append(f)
                    data[cat][1].append(int(any(is_match(g, text, cat) for g in gold)))
        for cat, (x, y) in data.items():
            if len(set(y)) < 2:
                self.calibrators[cat] = _Calibrator(constant=float(np.mean(y)) if y else 0.0)
            else:
                lr = LogisticRegression(C=1.0, max_iter=1000)
                lr.fit(np.array(x), np.array(y))
                self.calibrators[cat] = _Calibrator(lr)

    @staticmethod
    def _original_text(c: ContractRecord, seg: Segment) -> str:
        s, e = c.norm.to_original(seg.start, seg.end)
        return c.text[s:e]

    # -- prediction -------------------------------------------------------------------------
    def predict(self, contract: ContractRecord, categories: list[str]) -> Predictions:
        segs = segments(contract.norm.text)
        seg_tokens = [tokens(s.text) for s in segs]
        out: Predictions = {}
        for cat in categories:
            ranked, feats = self._ranked(contract, cat, segs, seg_tokens)
            probs = self.calibrators[cat](feats) if len(feats) else []
            preds = []
            for seg, p in zip(ranked, probs, strict=True):
                s, e = contract.norm.to_original(seg.start, seg.end)
                preds.append(SpanPrediction(s, e, float(np.clip(p, 0.0, 1.0)), contract.text[s:e]))
            out[cat] = preds
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "k1": self.k1,
            "b": self.b,
            "top_k": self.top_k,
            "expansion_terms": self.expansion_terms if self.query == "expanded" else 0,
            "vocab": len(self.idf),
        }
