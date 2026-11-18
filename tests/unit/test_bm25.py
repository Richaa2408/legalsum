from hypothesis import given
from hypothesis import strategies as st

from legalsum.baselines.bm25 import BM25Localizer, question_query, tokens
from legalsum.baselines.segment import segments
from legalsum.data.normalise import normalise
from legalsum.data.store import ContractRecord, GoldSpan
from legalsum.models.interface import check_predictions


@given(st.text(alphabet=st.sampled_from(list("ab .;:\nXY(1")), max_size=300))
def test_segments_quote_their_offsets(text: str) -> None:
    norm = normalise(text).text
    for seg in segments(norm, max_chars=40):
        assert norm[seg.start : seg.end] == seg.text
        assert seg.text == seg.text.strip() and len(seg.text) <= 40


def test_segments_split_lines_and_sentences() -> None:
    segs = [s.text for s in segments("TITLE\nThis applies. Section 2: The fee is due.")]
    assert segs == ["TITLE", "This applies.", "Section 2:", "The fee is due."]


def test_tokens_and_query() -> None:
    assert tokens("The Governing-Law of New York shall apply") == [
        "governing",
        "law",
        "new",
        "york",
        "apply",
    ]
    q = question_query(
        "Governing Law", 'Highlight ... "Governing Law" ... Details: Which state law governs?'
    )
    assert "governs" in q and "state" in q


def _contract(cid: str, split: str, body: str, gold_phrase: str) -> ContractRecord:
    import hashlib

    text = f"SUPPLY AGREEMENT\n{body} {gold_phrase} Payment is due in thirty days."
    n = normalise(text)
    c = ContractRecord(cid, cid, split, text, hashlib.sha256(n.text.encode()).hexdigest())
    s = text.index(gold_phrase)
    c.gold.append(GoldSpan("Governing Law", s, s + len(gold_phrase), gold_phrase))
    return c


def test_bm25_end_to_end_on_toy_corpus() -> None:
    law = "This Agreement shall be governed by the laws of the State of {}."
    states = ["Texas", "Ohio", "Utah", "Iowa", "Maine", "Idaho"]
    train = [
        _contract(f"t{i}", "train", "The supplier delivers goods.", law.format(s))
        for i, s in enumerate(states[:4])
    ]
    val = [
        _contract(f"v{i}", "validation", "Goods ship monthly.", law.format(s))
        for i, s in enumerate(states[4:])
    ]
    val.append(
        _contract(
            "v9", "validation", "Nothing relevant here at all.", "The buyer may audit records."
        )
    )
    val[-1].gold.clear()
    model = BM25Localizer(
        questions={"Governing Law": "Details: Which state law governs the contract?"}
    )
    model.fit(train, val)
    test = _contract("x", "test", "Deliveries are weekly.", law.format("Nevada"))
    preds = model.predict(test, ["Governing Law"])
    check_predictions(test, preds)
    top = preds["Governing Law"][0]
    assert "Nevada" in top.text and 0.0 <= top.score <= 1.0
