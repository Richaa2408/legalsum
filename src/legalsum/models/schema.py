"""Fixed output schema for a contract review (FR-2, FR-3, FR-6, FR-9).

Invariants are enforced at construction time, so no code path can build a result that violates
them:

- every summary sentence cites at least one span of the same result, by index (FR-2, ETH-4);
- ``found`` requires at least one span; ``absent`` and ``abstain`` carry no summary;
- ``abstain`` requires a reason (FR-3: abstention is distinct from "absent" and "found");
- span text must equal the original contract text at its offsets (checked by ``verify_against``);
- every review carries the not-for-legal-advice notice (FR-9).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceSpan(_Frozen):
    start: int = Field(ge=0)  # character offsets into the ORIGINAL contract text
    end: int
    text: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> EvidenceSpan:
        if self.end <= self.start:
            raise ValueError("span end must be after start")
        return self


class SummarySentence(_Frozen):
    text: str = Field(min_length=1)
    citations: list[int] = Field(min_length=1)  # indices into ClauseResult.spans
    # FR-4: verification outcome attached to every emitted sentence (None = not yet verified)
    entailment: float | None = Field(default=None, ge=0.0, le=1.0)
    flags: list[str] = Field(default_factory=list)


class ClauseResult(_Frozen):
    category: str
    status: Literal["found", "absent", "abstain"]
    spans: list[EvidenceSpan] = Field(default_factory=list)
    summary: list[SummarySentence] = Field(default_factory=list)
    abstain_reason: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ClauseResult:
        if self.status == "found" and not self.spans:
            raise ValueError("status 'found' requires at least one evidence span")
        if self.status != "found" and self.summary:
            raise ValueError(f"status {self.status!r} must not carry a summary")
        if self.status == "abstain" and not self.abstain_reason:
            raise ValueError("status 'abstain' requires abstain_reason")
        for sentence in self.summary:
            bad = [i for i in sentence.citations if not 0 <= i < len(self.spans)]
            if bad:
                raise ValueError(f"citation index {bad} does not refer to an evidence span")
        return self


class ContractReview(_Frozen):
    contract_id: str
    model_info: dict[str, str]
    notice: str = Field(min_length=40)
    results: list[ClauseResult]

    @model_validator(mode="after")
    def _unique_categories(self) -> ContractReview:
        cats = [r.category for r in self.results]
        if len(cats) != len(set(cats)):
            raise ValueError("duplicate category in review")
        return self

    def verify_against(self, original_text: str) -> None:
        """Raise if any evidence span does not quote the original text exactly."""
        for r in self.results:
            for s in r.spans:
                if original_text[s.start : s.end] != s.text:
                    raise ValueError(f"{r.category}: span ({s.start}, {s.end}) text mismatch")
