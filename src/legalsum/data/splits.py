"""Near-duplicate detection and the derived train/validation split.

The official train/test split is never modified (NFR-8). Near-duplicates that cross it are
*reported* so results can also be given on a de-duplicated test subset. The validation split is
carved from official train by whole near-duplicate clusters, so a template family never sits on
both sides of the train/validation boundary.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

_WORD = re.compile(r"\w+")


def shingles(text: str, n: int) -> set[bytes]:
    words = _WORD.findall(text.lower())
    if len(words) < n:
        return {" ".join(words).encode("utf-8")} if words else set()
    return {" ".join(words[i : i + n]).encode("utf-8") for i in range(len(words) - n + 1)}


def jaccard(a: set[bytes], b: set[bytes]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class DuplicatePair:
    a: str
    b: str
    jaccard: float  # exact, on shingle sets (MinHash is only used to find candidates)


def near_duplicate_pairs(
    docs: dict[str, str],
    shingle_words: int,
    num_perm: int,
    candidate_threshold: float,
    seed: int = 1,
) -> list[DuplicatePair]:
    """All pairs with exact shingle Jaccard >= ``candidate_threshold`` (via MinHash-LSH)."""
    sets = {k: shingles(v, shingle_words) for k, v in docs.items()}
    lsh = MinHashLSH(threshold=candidate_threshold, num_perm=num_perm)
    for key, s in sets.items():
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch(list(s))
        lsh.insert(key, m)
    candidates: set[tuple[str, str]] = set()
    for key in sets:
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch(list(sets[key]))
        for other in lsh.query(m):
            if other != key:
                candidates.add(tuple(sorted((key, other))))
    pairs = [DuplicatePair(a, b, jaccard(sets[a], sets[b])) for a, b in sorted(candidates)]
    return [p for p in pairs if p.jaccard >= candidate_threshold]


def clusters(ids: list[str], pairs: list[DuplicatePair], threshold: float) -> list[list[str]]:
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if p.jaccard >= threshold and p.a in parent and p.b in parent:
            parent[find(p.a)] = find(p.b)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def validation_split(
    train_ids: list[str], pairs: list[DuplicatePair], threshold: float, fraction: float, seed: int
) -> set[str]:
    """Pick whole near-duplicate clusters from train until ``round(fraction * n)`` is reached."""
    target = round(fraction * len(train_ids))
    groups = clusters(sorted(train_ids), pairs, threshold)
    random.Random(seed).shuffle(groups)
    chosen: set[str] = set()
    for g in groups:
        if len(chosen) >= target:
            break
        if len(chosen) + len(g) <= target or not chosen:
            chosen.update(g)
    return chosen


def cross_split_pairs(
    pairs: list[DuplicatePair], split_of: dict[str, str], threshold: float
) -> list[DuplicatePair]:
    return [p for p in pairs if p.jaccard >= threshold and split_of[p.a] != split_of[p.b]]
