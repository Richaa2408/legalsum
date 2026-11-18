"""Encoder feature construction: labels must point at the gold span (uses a tiny cached model)."""

import hashlib

import pytest

from legalsum.data.normalise import normalise
from legalsum.data.store import ContractRecord, GoldSpan

TINY = "hf-internal-testing/tiny-random-RobertaForQuestionAnswering"


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TINY, use_fast=True)
    except OSError:
        pytest.skip("tiny test tokenizer unavailable (offline)")


def _contract() -> ContractRecord:
    filler = " ".join(f"Clause {i} covers routine delivery matters." for i in range(60))
    gold = "This Agreement shall be governed by the laws of the State of Delaware."
    text = f"SUPPLY AGREEMENT\n{filler}\n{gold}\n{filler}"
    n = normalise(text)
    c = ContractRecord("c1", "c1", "train", text, hashlib.sha256(n.text.encode()).hexdigest())
    s = text.index(gold)
    c.gold.append(GoldSpan("Governing Law", s, s + len(gold), gold))
    return c


def test_truncate_question(tokenizer) -> None:
    from legalsum.baselines.encoder_qa import truncate_question

    long_q = "Highlight the parts " * 40
    short = truncate_question(tokenizer, long_q, 16)
    assert len(tokenizer(short, add_special_tokens=False)["input_ids"]) <= 17
    assert truncate_question(tokenizer, "Short question?", 64) == "Short question?"


def test_positive_labels_cover_gold_span(tokenizer) -> None:
    from legalsum.baselines.train_encoder_qa import build_features

    c = _contract()
    cols, stats = build_features(
        [c], {"Governing Law": "Which law governs?"}, tokenizer, 128, 32, 1.0, seed=0
    )
    assert stats.gold_spans == 1 and stats.gold_spans_in_some_window == 1
    assert stats.positives >= 1 and stats.negatives_kept == stats.positives
    ns, ne = c.norm.to_normalised(c.gold[0].start, c.gold[0].end)
    gold_norm = c.norm.text[ns:ne]
    for ids, s, e in zip(
        cols["input_ids"], cols["start_positions"], cols["end_positions"], strict=True
    ):
        if (s, e) != (0, 0):
            decoded = tokenizer.decode(ids[s : e + 1]).strip()
            assert decoded.replace(" ", "") == gold_norm.replace(" ", "")


def test_training_model_loads_in_fp32() -> None:
    """transformers >= 5 keeps a checkpoint's stored dtype; fp16 weights break AMP training."""
    torch = pytest.importorskip("torch")
    from legalsum.baselines.train_encoder_qa import load_qa_model

    try:
        model = load_qa_model(TINY, None)
    except OSError:
        pytest.skip("tiny test model unavailable (offline)")
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_window_with_several_answers_yields_one_feature_per_answer(tokenizer) -> None:
    """Regression for D-024: a window labelled with only its first answer starved Parties."""
    from legalsum.baselines.train_encoder_qa import build_features

    text = "SUPPLY AGREEMENT between Acme Corporation and Beta Industries LLC. Fees apply."
    n = normalise(text)
    c = ContractRecord("c2", "c2", "train", text, hashlib.sha256(n.text.encode()).hexdigest())
    for name in ("Acme Corporation", "Beta Industries LLC"):
        s = text.index(name)
        c.gold.append(GoldSpan("Parties", s, s + len(name), name))
    cols, stats = build_features(
        [c], {"Parties": "Who are the parties?"}, tokenizer, 128, 32, 1.0, seed=0
    )
    assert stats.gold_spans == 2 and stats.gold_spans_in_some_window == 2
    assert stats.positives == 2  # one window, two answers -> two features
    answers = set()
    for ids, s, e in zip(
        cols["input_ids"], cols["start_positions"], cols["end_positions"], strict=True
    ):
        if (s, e) != (0, 0):
            answers.add(tokenizer.decode(ids[s : e + 1]).strip().replace(" ", ""))
    assert answers == {"AcmeCorporation", "BetaIndustriesLLC"}
