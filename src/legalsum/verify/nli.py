"""NLI entailment of a summary sentence by its cited evidence (FR-4).

premise = the cited evidence spans; hypothesis = the sentence. Evidence longer than the model's
input is split into sentence-aligned chunks; the sentence's entailment is the maximum over
chunks and its contradiction is also the maximum over chunks (a sentence contradicted by any
cited passage is not supported). Labels are read from the model config, not hard-coded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from legalsum.verify.checks import run_checks

_SENT = re.compile(r"(?<=[.;:])\s+")


@dataclass(frozen=True)
class Verdict:
    entailment: float
    contradiction: float
    flags: list[str]
    supported: bool


@dataclass
class NLIVerifier:
    model_name: str
    revision: str | None = None
    entailment_threshold: float = 0.5
    contradiction_threshold: float = 0.5
    max_premise_tokens: int = 384
    use_checks: bool = True
    batch_size: int = 8
    stats: dict[str, int] = field(default_factory=lambda: {"pairs": 0, "sentences": 0})

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, revision=self.revision
        ).eval()
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = labels["entailment"], labels["contradiction"]

    def _chunks(self, premise: str) -> list[str]:
        sents = _SENT.split(" ".join(premise.split()))
        chunks, cur, cur_len = [], [], 0
        for s in sents:
            n = len(self.tok(s, add_special_tokens=False)["input_ids"])
            if cur and cur_len + n > self.max_premise_tokens:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            cur.append(s)
            cur_len += n
        if cur:
            chunks.append(" ".join(cur))
        return chunks or [premise]

    def scores(self, premise: str, hypothesis: str) -> tuple[float, float]:
        """(max entailment, max contradiction) over premise chunks."""
        torch = self._torch
        chunks = self._chunks(premise)
        ent = con = 0.0
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            enc = self.tok(
                batch,
                [hypothesis] * len(batch),
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                probs = torch.softmax(self.model(**enc).logits.float(), -1).cpu()
            ent = max(ent, float(probs[:, self.i_ent].max()))
            con = max(con, float(probs[:, self.i_con].max()))
            self.stats["pairs"] += len(batch)
        return ent, con

    def verify(self, sentence: str, evidence: list[str]) -> Verdict:
        premise = " ".join(evidence)
        ent, con = self.scores(premise, sentence)
        flags = run_checks(sentence, premise) if self.use_checks else []
        if ent < self.entailment_threshold:
            flags.append(f"entailment_below_threshold:{ent:.2f}")
        if con >= self.contradiction_threshold:
            flags.append(f"contradicted:{con:.2f}")
        self.stats["sentences"] += 1
        return Verdict(ent, con, flags, supported=not flags)
