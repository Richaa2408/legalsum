"""Evidence-only summarisers.

A summariser receives ONLY the category and the evidence span texts (never the contract), so it
cannot draw on anything the citations do not cover. Every draft sentence names the evidence it
relies on by 1-based index; ``clean_drafts`` rejects drafts without valid citations before they
reach the schema (which would reject them anyway).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

_SENT_END = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")


@dataclass(frozen=True)
class DraftSentence:
    text: str
    citations: list[int]  # 0-based indices into the evidence list


class Summariser(Protocol):
    name: str

    def summarise(self, category: str, evidence: list[str]) -> list[DraftSentence]: ...


def clean_drafts(drafts: list[DraftSentence], n_evidence: int) -> tuple[list[DraftSentence], int]:
    """Keep drafts with >= 1 valid citation and non-empty text; return (kept, rejected)."""
    kept = []
    for d in drafts:
        cites = sorted({c for c in d.citations if 0 <= c < n_evidence})
        if d.text.strip() and cites:
            kept.append(DraftSentence(d.text.strip(), cites))
    return kept, len(drafts) - len(kept)


@dataclass
class ExtractiveSummariser:
    """Baseline: one sentence per evidence span, restating the span's first sentence verbatim.

    Faithful by construction (the sentence is a substring of its evidence); it is the reference
    point for faithfulness and the CPU path for the pipeline, not a plain-language summary.
    """

    max_sentences: int = 3
    max_chars: int = 300
    name: str = "extractive"

    def summarise(self, category: str, evidence: list[str]) -> list[DraftSentence]:
        out = []
        for i, span in enumerate(evidence[: self.max_sentences]):
            first = _SENT_END.split(" ".join(span.split()), maxsplit=1)[0]
            if len(first) > self.max_chars:
                cut = first[: self.max_chars].rsplit(" ", 1)[0]
                first = cut + " ..."
            out.append(DraftSentence(first, [i]))
        return out


SYSTEM = (
    "You explain contract clauses in plain English for a lawyer who will check your work. Use "
    "ONLY the numbered evidence. Every sentence must cite the evidence numbers it relies on. "
    "Do not add facts, numbers, dates, parties or conditions that are not in the evidence. "
    "Answer with JSON only."
)


def user_prompt(category: str, evidence: list[str]) -> str:
    items = "\n".join(f"[{i + 1}] {e}" for i, e in enumerate(evidence))
    return (
        f"Clause category: {category}\n\nEvidence:\n{items}\n\n"
        "Write 1-3 short plain-language sentences explaining what this evidence says. Answer as "
        '{"sentences": [{"text": "...", "cites": [1]}]}.'
    )


def parse_sentences(text: str) -> list[DraftSentence]:
    """Parse the decoder's JSON; citations converted from 1-based to 0-based. Never raises."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for s in obj.get("sentences", []) if isinstance(obj, dict) else []:
        if not isinstance(s, dict) or not isinstance(s.get("text"), str):
            continue
        cites = s.get("cites", [])
        cites = [c - 1 for c in cites if isinstance(c, int)] if isinstance(cites, list) else []
        out.append(DraftSentence(s["text"], cites))
    return out


@dataclass
class DecoderSummariser:
    """Self-hosted instruction-tuned decoder (Mistral-7B-Instruct by default; GPU)."""

    model_name: str
    revision: str | None = None
    max_new_tokens: int = 200
    temperature: float = 0.0
    name: str = "decoder"
    quantization: dict[str, Any] | None = None  # e.g. 4-bit NF4 so a 7B model fits one T4
    stats: dict[str, int] = field(default_factory=lambda: {"generations": 0, "unparsed": 0})

    def __post_init__(self) -> None:
        from legalsum.models.track_a.train import load_base

        self.model, self.tok = load_base(self.model_name, self.revision, self.quantization)
        self.model.eval()

    def _generate(self, category: str, evidence: list[str], sample: bool) -> str:
        import torch

        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(category, evidence)},
        ]
        # return_dict=True gives the same type on transformers 4 and 5 (5 returns a
        # BatchEncoding by default; 4 returned a bare tensor).
        enc = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        device = next(self.model.parameters()).device
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tok.pad_token_id,
        }
        if sample:
            kwargs |= {"do_sample": True, "temperature": 0.7, "top_p": 0.95}
        else:
            kwargs["do_sample"] = False
        with torch.inference_mode():
            out = self.model.generate(ids, attention_mask=mask, **kwargs)
        self.stats["generations"] += 1
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

    def summarise(self, category: str, evidence: list[str]) -> list[DraftSentence]:
        drafts = parse_sentences(self._generate(category, evidence, sample=self.temperature > 0))
        self.stats["unparsed"] += not drafts
        return drafts

    def samples(self, category: str, evidence: list[str], n: int) -> list[list[DraftSentence]]:
        """N sampled summaries for self-consistency (FR-5)."""
        return [parse_sentences(self._generate(category, evidence, sample=True)) for _ in range(n)]
