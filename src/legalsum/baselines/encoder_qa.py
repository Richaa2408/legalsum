"""Encoder extractive-QA clause localiser (CUAD / SQuAD-v2 formulation).

For each (contract, category) the CUAD question is paired with overlapping token windows of the
NORMALISED contract text. Post-processing mirrors the HF SQuAD-v2 routine CUAD used:

- candidates: top ``n_best`` start x end logits per window, end >= start, both inside the
  context, at most ``max_answer_tokens`` long; score = start_logit + end_logit;
- null score: the minimum over windows of the [CLS] start + end logits;
- the ``n_best`` highest-scoring distinct answers plus the null answer are softmax-normalised,
  and each non-null answer's softmax value is its probability (CUAD's ``nbest`` "probability").

Token offsets index the normalised text and are mapped back with ``to_original``.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from legalsum.data.store import ContractRecord
from legalsum.models.interface import Predictions, SpanPrediction


def truncate_question(tokenizer, question: str, max_tokens: int) -> str:
    """CUAD truncates questions to ``max_query_length`` (64) tokens; reproduce that."""
    ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    return question if len(ids) <= max_tokens else tokenizer.decode(ids[:max_tokens]).strip()


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


@dataclass
class EncoderQALocalizer:
    model_name_or_path: str
    questions: dict[str, str]
    revision: str | None = None
    max_seq_length: int = 512
    doc_stride: int = 256  # token overlap between windows (HF ``stride``)
    max_query_tokens: int = 64  # CUAD's max_query_length
    n_best: int = 20
    max_answer_tokens: int = 512
    batch_size: int = 16
    device: str = "auto"
    num_threads: int | None = None
    name: str = "encoder_qa"
    stats: dict[str, float] = field(default_factory=lambda: {"windows": 0, "seconds": 0.0})

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        if self.num_threads:
            torch.set_num_threads(self.num_threads)
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, revision=self.revision, use_fast=True
        )
        # fp32 weights; fp16 compute comes from autocast on CUDA (see _logits)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            self.model_name_or_path, revision=self.revision, dtype=torch.float32
        ).to(self.device)
        self.model.eval()
        self.queries = {
            cat: truncate_question(self.tokenizer, q, self.max_query_tokens)
            for cat, q in self.questions.items()
        }

    def fit(self, train: list[ContractRecord], validation: list[ContractRecord]) -> None:
        """Inference-only wrapper; training lives in ``legalsum.baselines.train_encoder_qa``."""

    def _features(self, question: str, context: str):
        return self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=self.max_seq_length,
            stride=self.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="np",
        )

    def _logits(self, enc) -> tuple[np.ndarray, np.ndarray]:
        import torch

        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        starts, ends = [], []
        amp = (
            torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else nullcontext()
        )
        with torch.inference_mode(), amp:
            for i in range(0, len(enc["input_ids"]), self.batch_size):
                batch = {
                    k: torch.as_tensor(enc[k][i : i + self.batch_size]).to(self.device)
                    for k in keys
                }
                out = self.model(**batch)
                starts.append(out.start_logits.float().cpu().numpy())
                ends.append(out.end_logits.float().cpu().numpy())
        return np.concatenate(starts), np.concatenate(ends)

    def _category(self, contract: ContractRecord, category: str) -> list[SpanPrediction]:
        norm = contract.norm
        enc = self._features(self.queries[category], norm.text)
        t0 = time.perf_counter()
        start_logits, end_logits = self._logits(enc)
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["windows"] += len(start_logits)

        null_score = np.inf
        cands: dict[tuple[int, int], float] = {}
        for w in range(len(start_logits)):
            seq_ids = enc.sequence_ids(w)
            offsets = enc["offset_mapping"][w]
            s_log, e_log = start_logits[w], end_logits[w]
            null_score = min(null_score, float(s_log[0] + e_log[0]))
            ctx = np.array([sid == 1 for sid in seq_ids])
            top_s = [i for i in np.argsort(-s_log)[: self.n_best] if ctx[i]]
            top_e = [i for i in np.argsort(-e_log)[: self.n_best] if ctx[i]]
            for i in top_s:
                for j in top_e:
                    if j < i or j - i + 1 > self.max_answer_tokens:
                        continue
                    span = (int(offsets[i][0]), int(offsets[j][1]))
                    if span[1] <= span[0]:
                        continue
                    score = float(s_log[i] + e_log[j])
                    if score > cands.get(span, -np.inf):
                        cands[span] = score

        # n-best distinct answer texts, then softmax together with the null answer
        best: list[tuple[float, tuple[int, int], str]] = []
        seen: set[str] = set()
        for span, score in sorted(cands.items(), key=lambda kv: -kv[1]):
            s, e = norm.to_original(*span)
            text = contract.text[s:e]
            if text.strip() and text not in seen:
                seen.add(text)
                best.append((score, (s, e), text))
            if len(best) >= self.n_best:
                break
        if not best:
            return []
        probs = _softmax(np.array([b[0] for b in best] + [null_score]))[:-1]
        return [
            SpanPrediction(s, e, float(p), text)
            for (_, (s, e), text), p in zip(best, probs, strict=True)
        ]

    def predict(self, contract: ContractRecord, categories: list[str]) -> Predictions:
        return {cat: self._category(contract, cat) for cat in categories}

    def describe(self) -> dict[str, Any]:
        from pathlib import Path

        # A model we trained carries a completion marker (final step, loss); including it means
        # a retrained model never reuses predictions cached for an earlier one.
        marker = Path(self.model_name_or_path) / "TRAINING_COMPLETE.json"
        return {
            "model": self.model_name_or_path,
            "trained": marker.read_text("utf-8") if marker.exists() else None,
            "revision": self.revision,
            "max_seq_length": self.max_seq_length,
            "doc_stride": self.doc_stride,
            "max_query_tokens": self.max_query_tokens,
            "n_best": self.n_best,
            "device": self.device,
        }
