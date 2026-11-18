import pandas as pd

from legalsum.data.eda import select_head
from legalsum.data.splits import (
    DuplicatePair,
    clusters,
    cross_split_pairs,
    jaccard,
    near_duplicate_pairs,
    shingles,
    validation_split,
)

BASE = " ".join(f"clause{i} shall apply to party{i % 7} under section {i}" for i in range(80))


def test_shingles_and_jaccard() -> None:
    a = shingles("the licensee shall not assign this agreement", 3)
    assert jaccard(a, a) == 1.0
    assert jaccard(a, shingles("completely different words in this one sentence", 3)) == 0.0
    assert shingles("Two words", 5) == {b"two words"}


def test_near_duplicates_found_and_distinct_docs_not() -> None:
    docs = {
        "a": BASE,
        "b": BASE.replace("clause3 ", "clause3x "),
        "c": " ".join(f"unrelated{i} text about topic{i}" for i in range(200)),
    }
    pairs = near_duplicate_pairs(docs, shingle_words=5, num_perm=128, candidate_threshold=0.5)
    assert [(p.a, p.b) for p in pairs] == [("a", "b")]
    assert pairs[0].jaccard > 0.9


def test_validation_split_keeps_clusters_together_and_is_deterministic() -> None:
    ids = [f"c{i:02d}" for i in range(40)]
    pairs = [DuplicatePair("c00", "c01", 0.95), DuplicatePair("c01", "c02", 0.9)]
    for seed in range(20):
        val = validation_split(ids, pairs, 0.8, 0.1, seed)
        assert len(val) in {4, 5, 6}
        assert {"c00", "c01", "c02"} <= val or not {"c00", "c01", "c02"} & val
        assert val == validation_split(ids, pairs, 0.8, 0.1, seed)


def test_clusters_and_cross_split() -> None:
    pairs = [DuplicatePair("a", "b", 0.9), DuplicatePair("c", "d", 0.6)]
    assert clusters(["a", "b", "c", "d"], pairs, 0.8) == [["a", "b"], ["c"], ["d"]]
    split = {"a": "train", "b": "test", "c": "train", "d": "test"}
    assert cross_split_pairs(pairs, split, 0.8) == [pairs[0]]


def test_head_selection_ignores_test_counts() -> None:
    table = pd.DataFrame(
        {
            "rank": [1, 2, 3],
            "category": ["A", "B", "C"],
            "train_contracts": [30, 20, 10],
            "test_contracts": [1, 50, 50],
        }
    )
    head = select_head(table, 2, min_test=20)
    assert head["categories"] == ["A", "B"]
    assert head["below_min_test_contracts"] == ["A"]
    assert head["boundary"]["rank_k_plus_1"] == "C"
