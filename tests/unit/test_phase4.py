import hashlib

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from legalsum.data.normalise import normalise
from legalsum.data.store import ContractRecord, GoldSpan
from legalsum.models.interface import SpanPrediction
from legalsum.models.review import ClauseReviewer, DecisionThresholds, calibrate, decision_report
from legalsum.models.schema import ClauseResult, ContractReview, EvidenceSpan, SummarySentence
from legalsum.models.track_a.prompts import ANSWER_PREFIX, locate, parse, target

NOTICE = "Research output only; not legal advice; must be reviewed by a qualified lawyer."
SPAN = EvidenceSpan(start=0, end=5, text="Hello", score=0.9)


# --- schema (FR-2, FR-3, FR-6) ---------------------------------------------------------------
def test_uncited_summary_sentence_is_unconstructible() -> None:
    with pytest.raises(ValidationError):
        SummarySentence(text="The fee is $5.", citations=[])


def test_citation_must_point_at_an_existing_span() -> None:
    with pytest.raises(ValidationError, match="citation index"):
        ClauseResult(
            category="X",
            status="found",
            spans=[SPAN],
            summary=[SummarySentence(text="Says hello.", citations=[1])],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "found"},  # found without evidence
        {"status": "abstain"},  # abstain without reason
        {
            "status": "absent",
            "spans": [SPAN],
            "summary": [SummarySentence(text="x", citations=[0])],
        },
    ],
)
def test_status_invariants(kwargs) -> None:
    with pytest.raises(ValidationError):
        ClauseResult(category="X", **kwargs)


def test_review_requires_notice_and_verifies_offsets() -> None:
    with pytest.raises(ValidationError):
        ContractReview(contract_id="c", model_info={}, notice="", results=[])
    r = ContractReview(
        contract_id="c",
        model_info={},
        notice=NOTICE,
        results=[ClauseResult(category="X", status="found", spans=[SPAN])],
    )
    r.verify_against("Hello world")
    with pytest.raises(ValueError, match="mismatch"):
        r.verify_against("Jello world")


# --- Track A parsing and quote location ------------------------------------------------------
def test_parse_ok_recovered_failed() -> None:
    assert parse('"a clause", "b"]}').quotes == ["a clause", "b"]
    assert parse('"a clause", "b"]}').status == "ok"
    rec = parse('"complete one", "trunc')
    assert rec.status == "recovered" and rec.quotes == ["complete one"]
    assert parse("garbage without strings").status == "failed"
    assert parse("]}").quotes == [] and parse("]}").status == "ok"


@given(st.lists(st.text(min_size=1, max_size=30), max_size=4))
def test_target_round_trips_through_parse(quotes) -> None:
    text = target(quotes)
    assert text.startswith(ANSWER_PREFIX)
    assert parse(text[len(ANSWER_PREFIX) :]).quotes == [q for q in quotes if q.strip()]


def test_locate_exact_whitespace_insensitive_and_missing() -> None:
    excerpt = "Section 9.  This Agreement\nshall be governed by Delaware law. Delaware law."
    i = excerpt.index("Delaware law")
    assert locate("Delaware law", excerpt, set()) == (i, i + 12)
    j = excerpt.index("Delaware law", i + 1)
    assert locate("Delaware law", excerpt, {(i, i + 12)}) == (j, j + 12)
    s, e = locate("This Agreement shall be governed", excerpt, set())
    assert excerpt[s:e] == "This Agreement\nshall be governed"
    assert locate("Texas law", excerpt, set()) is None


@given(st.text(min_size=5, max_size=200), st.data())
def test_locate_returns_the_quoted_text(excerpt, data) -> None:
    a = data.draw(st.integers(0, len(excerpt) - 1))
    b = data.draw(st.integers(a + 1, len(excerpt)))
    quote = excerpt[a:b]
    span = locate(quote, excerpt, set())
    assert span is not None and excerpt[span[0] : span[1]] == quote


# --- decision thresholds and reviewer --------------------------------------------------------
def _contract(cid: str, text: str, gold: list[tuple[str, str]]) -> ContractRecord:
    n = normalise(text)
    c = ContractRecord(cid, cid, "validation", text, hashlib.sha256(n.text.encode()).hexdigest())
    for cat, phrase in gold:
        s = text.index(phrase)
        c.gold.append(GoldSpan(cat, s, s + len(phrase), phrase))
    return c


class _FixedLocalizer:
    name = "fixed"

    def __init__(self, preds):
        self.preds = preds

    def fit(self, train, validation):
        pass

    def predict(self, contract, categories):
        return self.preds[contract.contract_id]


def test_calibrate_and_review_statuses() -> None:
    law = "governed by the laws of Ohio"
    contracts = [
        _contract(
            f"c{i}", f"Intro text. This is {law}. End.", [("Governing Law", law)] if i < 6 else []
        )
        for i in range(10)
    ]
    preds = {}
    for i, c in enumerate(contracts):
        s = c.text.index(law)
        score = 0.9 if i < 5 else (0.4 if i < 8 else 0.05)
        preds[c.contract_id] = {"Governing Law": [SpanPrediction(s, s + len(law), score, law)]}
    th = calibrate(contracts, preds, ["Governing Law"], target_precision=0.8, target_recall=0.8)
    assert th.t_absent <= th.t_found
    rep = decision_report(contracts, preds, ["Governing Law"], th)
    assert rep["found_precision"] >= 0.8
    assert abs(rep["found_rate"] + rep["absent_rate"] + rep["abstain_rate"] - 1) < 1e-9

    reviewer = ClauseReviewer(
        _FixedLocalizer(preds), DecisionThresholds(0.8, 0.1, 0.8, 0.8, 1, 1), NOTICE, {}
    )
    statuses = [reviewer.review(c, ["Governing Law"]).results[0].status for c in contracts]
    assert statuses[:5] == ["found"] * 5
    assert statuses[5:8] == ["abstain"] * 3
    assert statuses[8:] == ["absent"] * 2
    abstained = reviewer.review(contracts[5], ["Governing Law"]).results[0]
    assert abstained.spans and abstained.spans[0].score == 0.4  # candidates kept for review
    found = reviewer.review(contracts[0], ["Governing Law"]).results[0]
    assert found.spans[0].text == law and found.summary == []


def test_prediction_cache_resumes_without_recomputing(tmp_path) -> None:
    from legalsum.evaluation.runner import predict_split

    law = "governed by the laws of Ohio"
    contracts = [_contract(f"c{i}", f"Intro. This is {law}. End.", []) for i in range(3)]

    class Counting:
        name = "counting"
        calls = 0

        def describe(self):
            return {"name": "counting", "v": 1}

        def predict(self, contract, categories):
            Counting.calls += 1
            s = contract.text.index(law)
            return {"Governing Law": [SpanPrediction(s, s + len(law), 0.7, law)]}

    first, _ = predict_split(Counting(), contracts[:2], ["Governing Law"], cache_dir=tmp_path)
    assert Counting.calls == 2
    again, _ = predict_split(Counting(), contracts, ["Governing Law"], cache_dir=tmp_path)
    assert Counting.calls == 3  # only the new contract was predicted
    assert again["c0"] == first["c0"]
