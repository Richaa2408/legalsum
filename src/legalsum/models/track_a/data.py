"""Supervised examples for Track A (built from TRAIN contracts only).

One example = (category, window) -> verbatim quotes of the gold spans fully inside the window.
- positive: the window fully contains >= 1 gold span of the category;
- skipped: a gold span only partly overlaps the window (its correct target would be ambiguous);
- negatives: ``negative_ratio`` x positives, half "hard" (the BM25 top window of a contract x
  category with no gold) and half random, so the model learns to answer ``{"quotes": []}``.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from legalsum.data.store import ContractRecord
from legalsum.models.retrieval import WindowRetriever
from legalsum.models.track_a.prompts import category_definition


@dataclass(frozen=True)
class Example:
    contract_id: str
    category: str
    window_start: int  # normalised-text offsets
    window_end: int
    excerpt: str
    definition: str
    quotes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BuildStats:
    positives: int = 0
    skipped_partial: int = 0
    negatives_hard: int = 0
    negatives_random: int = 0
    gold_spans: int = 0
    gold_spans_in_examples: int = 0


def build_examples(
    contracts: list[ContractRecord],
    questions: dict[str, str],
    retriever: WindowRetriever,
    categories: list[str],
    negative_ratio: float,
    seed: int,
    max_examples: int | None = None,
) -> tuple[list[Example], BuildStats]:
    rng = random.Random(seed)
    stats = BuildStats()
    positives: list[Example] = []
    hard_pool: list[Example] = []
    random_pool: list[tuple[ContractRecord, str, tuple[int, int]]] = []
    for c in contracts:
        text = c.norm.text
        spans = retriever.windows(c)
        for cat in categories:
            definition = category_definition(questions[cat])
            gold = sorted(c.norm.to_normalised(g.start, g.end) for g in c.gold_for(cat))
            stats.gold_spans += len(gold)
            covered: set[int] = set()
            for ws, we in spans:
                inside = [(gs, ge) for gs, ge in gold if ws <= gs and ge <= we]
                partial = [
                    (gs, ge) for gs, ge in gold if gs < we and ws < ge and (gs, ge) not in inside
                ]
                if partial:
                    stats.skipped_partial += 1
                    continue
                if inside:
                    covered.update(gold.index(g) for g in inside)
                    positives.append(
                        Example(
                            c.contract_id,
                            cat,
                            ws,
                            we,
                            text[ws:we],
                            definition,
                            [text[gs:ge] for gs, ge in inside],
                        )
                    )
                elif not gold:
                    random_pool.append((c, cat, (ws, we)))
            stats.gold_spans_in_examples += len(covered)
            if not gold:
                top = retriever.rank(c, cat, 1)
                if top:
                    w = top[0]
                    hard_pool.append(
                        Example(c.contract_id, cat, w.start, w.end, w.text, definition, [])
                    )

    n_neg = int(round(negative_ratio * len(positives)))
    hard = rng.sample(hard_pool, min(len(hard_pool), n_neg // 2))
    hard_keys = {(e.contract_id, e.category, e.window_start) for e in hard}
    rand_candidates = [r for r in random_pool if (r[0].contract_id, r[1], r[2][0]) not in hard_keys]
    rand = rng.sample(rand_candidates, min(len(rand_candidates), n_neg - len(hard)))
    negatives = hard + [
        Example(
            c.contract_id, cat, ws, we, c.norm.text[ws:we], category_definition(questions[cat]), []
        )
        for c, cat, (ws, we) in rand
    ]
    stats.positives = len(positives)
    stats.negatives_hard, stats.negatives_random = len(hard), len(rand)
    examples = positives + negatives
    rng.shuffle(examples)
    if max_examples is not None and len(examples) > max_examples:
        examples = examples[:max_examples]
    return examples, stats
