"""Track A inference: retrieve windows, generate verbatim quotes, map them to offsets, score them.

Confidence of a returned span (needed by CUAD's threshold sweep) is derived from model
probabilities, never from text the model writes:

    score = P(answer is non-empty | prompt, prefix) * exp(mean log-prob of the quote's tokens)

where the first factor is 1 minus the probability that the first generated token closes the
empty list. Quotes that do not occur in the excerpt are dropped and counted in
``stats["unsupported_quotes"]`` (they cannot be cited, so they are never emitted).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

from legalsum.data.store import ContractRecord
from legalsum.models.interface import Predictions, SpanPrediction
from legalsum.models.retrieval import WindowRetriever
from legalsum.models.track_a.prompts import (
    ANSWER_PREFIX,
    category_definition,
    locate,
    messages,
    parse,
)


@dataclass
class DecoderLocalizer:
    model_name: str
    questions: dict[str, str]
    retriever: WindowRetriever
    revision: str | None = None
    adapter_dir: str | None = None
    windows_per_category: int = 3
    max_new_tokens: int = 384
    quantization: dict[str, Any] | None = None
    name: str = "track_a"
    stats: dict[str, float] = field(
        default_factory=lambda: {
            "generations": 0,
            "quotes": 0,
            "unsupported_quotes": 0,
            "parse_ok": 0,
            "parse_recovered": 0,
            "parse_failed": 0,
            "seconds": 0.0,
        }
    )

    def __post_init__(self) -> None:
        import torch

        from legalsum.models.track_a.train import load_base

        self.model, self.tok = load_base(self.model_name, self.revision, self.quantization)
        if self.adapter_dir:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.adapter_dir)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self._torch = torch
        self._empty_ids = {
            ids[0]
            for s in ("]", "]}", " ]", " ]}")
            if (ids := self.tok(s, add_special_tokens=False)["input_ids"])
        }

    def fit(self, train: list[ContractRecord], validation: list[ContractRecord]) -> None:
        """Training is separate (``legalsum.models.track_a.train``)."""

    def _prompt_ids(self, category: str, excerpt: str) -> list[int]:
        text = self.tok.apply_chat_template(
            messages(category, category_definition(self.questions[category]), excerpt),
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tok(text + ANSWER_PREFIX, add_special_tokens=False)["input_ids"]

    def generate(self, category: str, excerpt: str) -> tuple[str, list[float], float]:
        """(continuation text, per-token log-probs, P(non-empty answer))."""
        torch = self._torch
        ids = torch.tensor([self._prompt_ids(category, excerpt)], device=self.device)
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tok.pad_token_id,
            )
        gen = out.sequences[0, ids.shape[1] :].tolist()
        logprobs = [
            float(torch.log_softmax(step[0].float(), -1)[tok_id])
            for step, tok_id in zip(out.scores, gen, strict=False)
        ]
        first = torch.softmax(out.scores[0][0].float(), -1) if out.scores else None
        p_empty = float(sum(first[i] for i in self._empty_ids)) if first is not None else 1.0
        self._last_tokens = gen
        return self.tok.decode(gen, skip_special_tokens=True), logprobs, 1.0 - p_empty

    def _quote_confidence(self, continuation: str, quote: str, logprobs: list[float]) -> float:
        needle = json.dumps(quote, ensure_ascii=False)[1:-1]
        at = continuation.find(needle)
        if at < 0 or not logprobs:
            return math.exp(sum(logprobs) / len(logprobs)) if logprobs else 0.0
        # char offset reached after each generated token, to find the quote's tokens
        ends, covered = [], []
        for k in range(len(self._last_tokens)):
            ends.append(len(self.tok.decode(self._last_tokens[: k + 1], skip_special_tokens=True)))
        prev = 0
        for k, e in enumerate(ends):
            if e > at and prev < at + len(needle):
                covered.append(logprobs[k])
            prev = e
        lp = covered or logprobs
        return math.exp(sum(lp) / len(lp))

    def predict(self, contract: ContractRecord, categories: list[str]) -> Predictions:
        out: Predictions = {}
        norm = contract.norm
        for cat in categories:
            best: dict[tuple[int, int], SpanPrediction] = {}
            for w in self.retriever.rank(contract, cat, self.windows_per_category):
                t0 = time.perf_counter()
                cont, logprobs, p_present = self.generate(cat, w.text)
                self.stats["seconds"] += time.perf_counter() - t0
                self.stats["generations"] += 1
                parsed = parse(cont)
                self.stats[f"parse_{parsed.status}"] += 1
                taken: set[tuple[int, int]] = set()
                for q in parsed.quotes:
                    self.stats["quotes"] += 1
                    loc = locate(q, w.text, taken)
                    if loc is None:
                        self.stats["unsupported_quotes"] += 1
                        continue
                    taken.add(loc)
                    s, e = norm.to_original(w.start + loc[0], w.start + loc[1])
                    score = min(
                        1.0, max(0.0, p_present * self._quote_confidence(cont, q, logprobs))
                    )
                    if score > (best[(s, e)].score if (s, e) in best else -1.0):
                        best[(s, e)] = SpanPrediction(s, e, score, contract.text[s:e])
            out[cat] = sorted(best.values(), key=lambda p: -p.score)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "revision": self.revision,
            "adapter": self.adapter_dir,
            "windows_per_category": self.windows_per_category,
            "max_new_tokens": self.max_new_tokens,
            "retrieval": f"bm25 {self.retriever.size}/{self.retriever.stride} chars",
        }
