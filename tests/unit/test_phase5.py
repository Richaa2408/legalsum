"""Phase 5: evidence-only summaries, citations, verification, abstention.

``test_citation_gate_*`` are the blocking tests required by NFR-3 / ETH-4: whatever the
summariser emits, no uncited sentence can reach a ContractReview.
"""

import hashlib

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from legalsum.data.normalise import normalise
from legalsum.data.store import ContractRecord
from legalsum.models.interface import SpanPrediction
from legalsum.models.review import ClauseReviewer, DecisionThresholds
from legalsum.summarise.generator import (
    DraftSentence,
    ExtractiveSummariser,
    clean_drafts,
    parse_sentences,
)
from legalsum.summarise.pipeline import VerifiedReviewPipeline
from legalsum.verify.checks import check_modality, check_negation, check_numbers, numbers
from legalsum.verify.nli import Verdict

NOTICE = "Research output only; not legal advice; must be reviewed by a qualified lawyer."
CLAUSES = [
    "This Agreement shall be governed by the laws of the State of Ohio.",
    "Licensee may not assign this Agreement without prior written consent.",
    "The term is thirty (30) days.",
]
TEXT = "PREAMBLE. " + " ".join(CLAUSES) + " END."


def _contract() -> ContractRecord:
    n = normalise(TEXT)
    return ContractRecord(
        "c1", "c1", "validation", TEXT, hashlib.sha256(n.text.encode()).hexdigest()
    )


class _Localizer:
    name = "fixed"

    def fit(self, train, validation):
        pass

    def predict(self, contract, categories):
        out = {}
        for cat, clause in zip(categories, CLAUSES, strict=False):
            s = contract.text.index(clause)
            out[cat] = [SpanPrediction(s, s + len(clause), 0.9, clause)]
        return out


def _reviewer() -> ClauseReviewer:
    return ClauseReviewer(_Localizer(), DecisionThresholds(0.5, 0.1, 0.8, 0.95, 1, 1), NOTICE, {})


class _Stub:
    name = "stub"

    def __init__(self, drafts):
        self.drafts = drafts

    def summarise(self, category, evidence):
        return list(self.drafts)


class _AlwaysSupported:
    def verify(self, sentence, evidence):
        return Verdict(0.99, 0.0, [], True)


class _RejectContaining:
    def __init__(self, word):
        self.word = word

    def verify(self, sentence, evidence):
        bad = self.word in sentence
        return Verdict(
            0.1 if bad else 0.99, 0.0, ["entailment_below_threshold:0.10"] if bad else [], not bad
        )


CATS = ["Governing Law", "Anti-Assignment", "Expiration Date"]
drafts_st = st.lists(
    st.builds(
        DraftSentence,
        text=st.text(max_size=40),
        citations=st.lists(st.integers(-3, 6), max_size=3),
    ),
    max_size=5,
)


# --- blocking citation gate (NFR-3 / ETH-4) -----------------------------------------------------
@settings(max_examples=150, deadline=None)
@given(drafts_st)
def test_citation_gate_no_uncited_sentence_is_ever_emitted(drafts) -> None:
    pipe = VerifiedReviewPipeline(_reviewer(), _Stub(drafts), _AlwaysSupported())
    review = pipe.run(_contract(), CATS)
    for r in review.results:
        for s in r.summary:
            assert s.citations, "uncited sentence emitted"
            assert all(0 <= i < len(r.spans) for i in s.citations), "citation to missing span"
        if r.status == "found":
            assert r.summary, "found clause without a verified summary"


def test_citation_gate_all_uncited_drafts_cause_abstention() -> None:
    pipe = VerifiedReviewPipeline(
        _reviewer(), _Stub([DraftSentence("Ohio law.", [])]), _AlwaysSupported()
    )
    r = pipe.run(_contract(), CATS[:1]).results[0]
    assert r.status == "abstain" and "valid citation" in r.abstain_reason and r.spans


# --- verification failure -> explicit abstention --------------------------------------------
def test_unsupported_sentence_turns_clause_into_abstention() -> None:
    drafts = [DraftSentence("Ohio law governs.", [0]), DraftSentence("Texas law governs.", [0])]
    pipe = VerifiedReviewPipeline(_reviewer(), _Stub(drafts), _RejectContaining("Texas"))
    r = pipe.run(_contract(), CATS[:1]).results[0]
    assert r.status == "abstain" and r.summary == [] and r.spans
    assert "1 of 2" in r.abstain_reason and "entailment_below_threshold" in r.abstain_reason
    assert any(a.get("supported") is False for a in pipe.audit)


def test_drop_mode_keeps_supported_sentences() -> None:
    drafts = [DraftSentence("Ohio law governs.", [0]), DraftSentence("Texas law governs.", [0])]
    pipe = VerifiedReviewPipeline(
        _reviewer(), _Stub(drafts), _RejectContaining("Texas"), on_failure="drop"
    )
    r = pipe.run(_contract(), CATS[:1]).results[0]
    assert r.status == "found" and [s.text for s in r.summary] == ["Ohio law governs."]
    assert r.summary[0].entailment == pytest.approx(0.99)


# --- summarisers -----------------------------------------------------------------------------
def test_extractive_sentences_are_substrings_of_their_evidence() -> None:
    drafts = ExtractiveSummariser().summarise("X", CLAUSES)
    for d in drafts:
        assert d.text in CLAUSES[d.citations[0]]


def test_clean_drafts_and_parse() -> None:
    kept, rejected = clean_drafts(
        [DraftSentence("a", [0, 9]), DraftSentence(" ", [0]), DraftSentence("b", [])], 2
    )
    assert [(d.text, d.citations) for d in kept] == [("a", [0])] and rejected == 2
    parsed = parse_sentences('noise {"sentences": [{"text": "Ohio law.", "cites": [1, 2]}]} tail')
    assert parsed == [DraftSentence("Ohio law.", [0, 1])]
    assert parse_sentences("not json") == []


# --- deterministic checks --------------------------------------------------------------------
def test_number_check() -> None:
    assert numbers("thirty (30) days and $1,000.") >= {"30", "1000"}
    assert check_numbers("The term is 30 days.", CLAUSES[2]) is None
    assert check_numbers("The term is 60 days.", CLAUSES[2]) == "number_not_in_evidence:60"


def test_negation_and_modality_checks() -> None:
    assert check_negation("Ohio law does not apply.", CLAUSES[0]) == "negation_not_in_evidence"
    assert check_negation("Licensee cannot assign it.", CLAUSES[1]) is None
    assert (
        check_modality("The licensee may choose Ohio law.", CLAUSES[0])
        == "permission_not_in_evidence"
    )
    assert check_modality(
        "Payment must be made.", "Payment may be made at the buyer's option."
    ) == ("obligation_not_in_evidence")
    assert check_modality("Ohio law shall govern.", CLAUSES[0]) is None


# --- real NLI model (downloads the pinned cross-encoder) ------------------------------------
@pytest.mark.slow
def test_nli_verifier_separates_entailed_from_contradicted() -> None:
    from legalsum.config import load_config
    from legalsum.paths import CONFIGS_DIR
    from legalsum.verify.nli import NLIVerifier

    v = load_config(CONFIGS_DIR / "verify.yaml")["verifier"]
    nli = NLIVerifier(v["nli_model"], v["revision"])
    good = nli.verify("Ohio law governs the agreement.", [CLAUSES[0]])
    bad = nli.verify("Texas law governs the agreement.", [CLAUSES[0]])
    assert good.entailment > bad.entailment
    assert good.supported and not bad.supported
