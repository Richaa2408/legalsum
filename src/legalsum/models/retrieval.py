"""Chunk selection: rank a contract's windows per category with the fitted BM25 model.

Decoders cannot read a whole contract per category, so both decoder-based components (Track A
localisation, Phase 5 summarisation) read only the top-k windows chosen here. Recall of this
stage bounds everything downstream and is reported by ``window_recall``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from legalsum.baselines.bm25 import BM25Localizer, tokens
from legalsum.data.store import ContractRecord
from legalsum.data.windows import make_windows


@dataclass(frozen=True)
class Window:
    index: int
    start: int  # offsets into NORMALISED text
    end: int
    text: str
    score: float


@dataclass
class WindowRetriever:
    bm25: BM25Localizer  # fitted; supplies IDF and per-category queries
    size: int
    stride: int
    always_first: bool = False  # metadata clauses cluster at the start of contracts (EDA)
    _cache: dict[str, tuple[list[tuple[int, int]], list[list[str]]]] = field(
        default_factory=dict, repr=False
    )

    def windows(self, contract: ContractRecord) -> list[tuple[int, int]]:
        return make_windows(len(contract.norm.text), self.size, self.stride)

    def rank(self, contract: ContractRecord, category: str, k: int) -> list[Window]:
        text = contract.norm.text
        if contract.contract_id not in self._cache:
            if len(self._cache) > 64:  # bounded: one entry per recently seen contract
                self._cache.clear()
            spans = self.windows(contract)
            self._cache[contract.contract_id] = (spans, [tokens(text[s:e]) for s, e in spans])
        spans, toks = self._cache[contract.contract_id]
        scores = self.bm25._scores(self.bm25.queries[category], toks)
        order = list(np.argsort(-scores, kind="stable")[:k])
        if self.always_first and 0 not in order:
            order = [0, *order[: max(k - 1, 0)]]
        return [
            Window(
                int(i), spans[i][0], spans[i][1], text[spans[i][0] : spans[i][1]], float(scores[i])
            )
            for i in order
        ]


def window_recall(
    retriever: WindowRetriever, contracts: list[ContractRecord], categories: list[str], k: int
) -> dict[str, float]:
    """Share of gold spans fully inside at least one of the top-k windows of their category."""
    hit = total = 0
    for c in contracts:
        for cat in categories:
            gold = c.gold_for(cat)
            if not gold:
                continue
            top = retriever.rank(c, cat, k)
            for g in gold:
                ns, ne = c.norm.to_normalised(g.start, g.end)
                total += 1
                hit += any(w.start <= ns and ne <= w.end for w in top)
    return {"gold_spans": total, "window_recall": hit / total if total else 0.0}
