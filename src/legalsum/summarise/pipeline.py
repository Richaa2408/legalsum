"""Locate -> summarise from evidence only -> verify each sentence -> emit or abstain.

For every clause the reviewer reports as ``found``:

1. the top ``max_evidence`` evidence spans (and nothing else) go to the summariser;
2. drafts without a valid citation are rejected (``clean_drafts``);
3. each remaining sentence is verified against the spans IT cites (NLI + deterministic checks);
4. ``on_failure = "abstain"`` (default): one unsupported sentence turns the clause into an
   explicit ``abstain`` whose reason lists the failed checks; evidence spans are kept for the
   reviewer and the failing summary is not emitted.
   ``on_failure = "drop"``: unsupported sentences are removed; if none remain -> ``abstain``.
5. optional self-consistency (FR-5): N sampled summaries are verified too; if more than
   ``max_inconsistency`` of their sentences are unsupported, the clause abstains.

Every verdict, including those of rejected sentences, is returned in the audit log so the
unsupported-claim rate and abstention behaviour can be measured (Phase 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from legalsum.data.store import ContractRecord
from legalsum.models.review import ClauseReviewer
from legalsum.models.schema import ClauseResult, ContractReview, SummarySentence
from legalsum.summarise.generator import Summariser, clean_drafts
from legalsum.verify.nli import Verdict


class Verifier(Protocol):
    def verify(self, sentence: str, evidence: list[str]) -> Verdict: ...


@dataclass
class VerifiedReviewPipeline:
    reviewer: ClauseReviewer
    summariser: Summariser
    verifier: Verifier
    on_failure: Literal["abstain", "drop"] = "abstain"
    max_evidence: int = 3
    self_consistency_samples: int = 0
    max_inconsistency: float = 0.34
    audit: list[dict[str, Any]] = field(default_factory=list)

    def _summarise(self, contract_id: str, result: ClauseResult) -> ClauseResult:
        spans = result.spans[: self.max_evidence]
        evidence = [s.text for s in spans]
        drafts, rejected = clean_drafts(
            self.summariser.summarise(result.category, evidence), len(evidence)
        )
        base = {"contract_id": contract_id, "category": result.category}
        if rejected:
            self.audit.append(base | {"event": "rejected_uncited_drafts", "count": rejected})
        if not drafts:
            return self._abstain(result, "no summary sentence with a valid citation was produced")

        verified, failures = [], []
        for d in drafts:
            v = self.verifier.verify(d.text, [evidence[i] for i in d.citations])
            self.audit.append(
                base
                | {
                    "event": "sentence",
                    "text": d.text,
                    "citations": d.citations,
                    "entailment": v.entailment,
                    "contradiction": v.contradiction,
                    "flags": v.flags,
                    "supported": v.supported,
                }
            )
            if v.supported:
                verified.append(
                    SummarySentence(text=d.text, citations=d.citations, entailment=v.entailment)
                )
            else:
                failures.append(v.flags)

        if failures and (self.on_failure == "abstain" or not verified):
            flags = sorted({f.split(":")[0] for fl in failures for f in fl})
            return self._abstain(
                result,
                f"verification failed for {len(failures)} of {len(drafts)} sentences "
                f"({', '.join(flags)})",
            )

        if self.self_consistency_samples and hasattr(self.summariser, "samples"):
            bad = total = 0
            for sample in self.summariser.samples(
                result.category, evidence, self.self_consistency_samples
            ):
                kept, _ = clean_drafts(sample, len(evidence))
                for d in kept:
                    total += 1
                    bad += not self.verifier.verify(
                        d.text, [evidence[i] for i in d.citations]
                    ).supported
            rate = bad / total if total else 1.0
            self.audit.append(
                base | {"event": "self_consistency", "unsupported_rate": rate, "sentences": total}
            )
            if rate > self.max_inconsistency:
                return self._abstain(
                    result, f"self-consistency: {rate:.0%} of sampled sentences unsupported"
                )

        return ClauseResult(
            category=result.category, status="found", spans=result.spans, summary=verified
        )

    @staticmethod
    def _abstain(result: ClauseResult, reason: str) -> ClauseResult:
        return ClauseResult(
            category=result.category, status="abstain", spans=result.spans, abstain_reason=reason
        )

    def run(self, contract: ContractRecord, categories: list[str]) -> ContractReview:
        located = self.reviewer.review(contract, categories)
        results = [
            self._summarise(contract.contract_id, r) if r.status == "found" else r
            for r in located.results
        ]
        review = ContractReview(
            contract_id=contract.contract_id,
            model_info=located.model_info
            | {"summariser": self.summariser.name, "on_failure": self.on_failure},
            notice=located.notice,
            results=results,
        )
        review.verify_against(contract.text)
        return review
