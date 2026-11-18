"""Fine-tune an encoder for CUAD extractive QA on the project's TRAIN split.

Features follow CUAD's ``train_separate_questions`` formulation on normalised text: a window
yields one positive feature per gold span of the asked category that it fully contains (so a
window with three party names gives three features); a window containing none is a negative
labelled with [CLS]. Negatives are subsampled to ``negative_ratio`` x the number of positives
(CUAD balanced 1:1).

History: up to commit c198e5f a window was labelled with only its earliest contained span, which
starved multi-answer categories such as Parties (decision D-024).
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from legalsum.baselines.encoder_qa import truncate_question
from legalsum.data.store import ContractRecord


@dataclass
class FeatureStats:
    positives: int = 0
    negatives_total: int = 0
    negatives_kept: int = 0
    gold_spans: int = 0
    gold_spans_in_some_window: int = 0


def _encode(
    tokenizer, question: str, context: str, max_seq_length: int, doc_stride: int, pad: bool
):
    return tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=max_seq_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length" if pad else False,
    )


def _window_labels(
    enc, gold: list[tuple[int, int]]
) -> tuple[list[list[tuple[int, int]]], set[int]]:
    """Token labels per window, one per contained gold span ([] = no answer), and the gold
    indices covered by at least one window."""
    labels, covered = [], set()
    for w in range(len(enc["input_ids"])):
        seq = enc.sequence_ids(w)
        offs = enc["offset_mapping"][w]
        ctx = [i for i, s in enumerate(seq) if s == 1]
        c_lo, c_hi = offs[ctx[0]][0], offs[ctx[-1]][1]
        window = []
        for gi, (gs, ge) in enumerate(gold):
            if c_lo <= gs and ge <= c_hi:
                st = next(i for i in ctx if offs[i][1] > gs)
                en = max(i for i in ctx if offs[i][0] < ge)
                window.append((st, en))
                covered.add(gi)
        labels.append(window)
    return labels, covered


def build_features(
    contracts: list[ContractRecord],
    questions: dict[str, str],
    tokenizer,
    max_seq_length: int,
    doc_stride: int,
    negative_ratio: float,
    seed: int,
    max_query_tokens: int = 64,
) -> tuple[dict[str, np.ndarray], FeatureStats]:
    """Two passes so memory scales with the KEPT features, not all ~1M windows:
    pass 1 computes labels only; negatives are sampled; pass 2 materialises kept windows."""
    rng = random.Random(seed)
    stats = FeatureStats()
    queries = {
        cat: truncate_question(tokenizer, q, max_query_tokens) for cat, q in questions.items()
    }
    golds: dict[tuple[int, str], list[tuple[int, int]]] = {}
    pos: list[tuple[int, str, int, tuple[int, int]]] = []
    neg: list[tuple[int, str, int, tuple[int, int]]] = []
    for ci, c in enumerate(contracts):
        for cat, question in queries.items():
            gold = sorted(c.norm.to_normalised(g.start, g.end) for g in c.gold_for(cat))
            golds[(ci, cat)] = gold
            stats.gold_spans += len(gold)
            enc = _encode(tokenizer, question, c.norm.text, max_seq_length, doc_stride, pad=False)
            labels, covered = _window_labels(enc, gold)
            stats.gold_spans_in_some_window += len(covered)
            for w, window in enumerate(labels):
                if window:
                    pos.extend((ci, cat, w, label) for label in window)
                else:
                    neg.append((ci, cat, w, (0, 0)))
    stats.positives, stats.negatives_total = len(pos), len(neg)
    keep = min(len(neg), int(round(negative_ratio * len(pos))))
    stats.negatives_kept = keep
    chosen = pos + rng.sample(neg, keep)
    rng.shuffle(chosen)

    by_question: dict[tuple[int, str], list[int]] = {}
    for idx, (ci, cat, _, _) in enumerate(chosen):
        by_question.setdefault((ci, cat), []).append(idx)
    columns: dict[str, np.ndarray] = {}
    for (ci, cat), idxs in by_question.items():
        enc = _encode(
            tokenizer, queries[cat], contracts[ci].norm.text, max_seq_length, doc_stride, pad=True
        )
        for idx in idxs:
            _, _, w, (st, en) = chosen[idx]
            row = {
                k: enc[k][w] for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc
            }
            row["start_positions"], row["end_positions"] = st, en
            for k, v in row.items():
                if k not in columns:
                    shape = (
                        (len(chosen), max_seq_length)
                        if k.endswith(("ids", "mask"))
                        else (len(chosen),)
                    )
                    columns[k] = np.zeros(shape, dtype=np.int32)
                columns[k][idx] = v
    return columns, stats


def _cached_features(cfg, train_contracts, questions, tok):
    """Build features once and keep them under checkpoints/ (Drive-backed on Colab), keyed by
    everything that determines them, so a disconnected session does not rebuild them."""
    import hashlib
    import json

    from legalsum.paths import resolve

    m, t = cfg["model"], cfg["training"]
    spec = {
        "model": m["name_or_path"],
        "revision": m["revision"],
        "max_seq": m["max_seq_length"],
        "stride": m["doc_stride"],
        "query": m.get("max_query_tokens", 64),
        "neg": t["negative_ratio"],
        "seed": cfg["seed"],
        "contracts": [c.contract_id for c in train_contracts],
        "categories": sorted(questions),
        "labelling": "one_feature_per_answer",
    }
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    path = resolve(cfg["paths"]["checkpoints_dir"]) / "feature_cache" / f"{key}.npz"
    if path.exists():
        data = np.load(path, allow_pickle=False)
        stats = FeatureStats(**json.loads(str(data["stats"])))
        print(f"features loaded from cache {path.name}: {len(data['input_ids'])}", flush=True)
        return {k: data[k] for k in data.files if k != "stats"}, stats
    print(f"building features for {len(train_contracts)} contracts (cached afterwards)", flush=True)
    columns, stats = build_features(
        train_contracts,
        questions,
        tok,
        m["max_seq_length"],
        m["doc_stride"],
        t["negative_ratio"],
        cfg["seed"],
        m.get("max_query_tokens", 64),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, stats=json.dumps(stats.__dict__), **columns)
    tmp.replace(path)
    print(f"features built and cached: {len(columns['input_ids'])}", flush=True)
    return columns, stats


def load_qa_model(name: str, revision: str | None):
    """Load in fp32. transformers >= 5 defaults to the checkpoint's stored dtype (fp16 for
    DeBERTa-v3), and fp16 master weights make mixed-precision training fail with
    "Attempting to unscale FP16 gradients"."""
    import torch
    from transformers import AutoModelForQuestionAnswering

    return AutoModelForQuestionAnswering.from_pretrained(
        name, revision=revision, dtype=torch.float32
    )


class _ColumnDataset:
    """Minimal map-style dataset over equal-length feature columns."""

    def __init__(self, columns: dict[str, np.ndarray]) -> None:
        self.columns = columns
        self.n = len(next(iter(columns.values()))) if columns else 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, Any]:
        return {k: v[i].astype(np.int64) for k, v in self.columns.items()}


def train(
    cfg: dict[str, Any],
    train_contracts: list[ContractRecord],
    questions: dict[str, str],
    output_dir: str,
    max_steps: int | None = None,
    resume: bool = False,
) -> tuple[str, FeatureStats]:
    """Train and save the final checkpoint to ``output_dir``; returns (path, feature stats)."""
    import torch
    from transformers import (
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        default_data_collator,
    )

    m, t = cfg["model"], cfg["training"]
    out = Path(output_dir)
    tok = AutoTokenizer.from_pretrained(m["name_or_path"], revision=m["revision"], use_fast=True)
    columns, stats = _cached_features(cfg, train_contracts, questions, tok)
    if (out / DONE_MARKER).exists():  # a finished model is never retrained (or overwritten)
        print(f"trained model already in {out}; skipping training", flush=True)
        return output_dir, stats

    # Intermediate checkpoints (~2 GB each incl. optimizer state) stay on local disk when the
    # checkpoints dir is a mounted cloud drive: deleted cloud files go to its bin and keep
    # using quota. Only the final model is written to ``output_dir``.
    work = _work_dir(cfg, out)
    if resume and work != out and not any(work.glob("checkpoint-*")):
        remote = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if remote:
            print(f"resuming from {remote[-1].name} (copied to local disk)", flush=True)
            shutil.copytree(remote[-1], work / remote[-1].name)
    model = load_qa_model(m["name_or_path"], m["revision"])
    ds = _ColumnDataset(columns)
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(work),
        num_train_epochs=t["epochs"],
        max_steps=max_steps if max_steps else -1,
        learning_rate=t["learning_rate"],
        per_device_train_batch_size=t["batch_size"],
        dataloader_pin_memory=cuda,
        gradient_accumulation_steps=t["grad_accumulation"],
        warmup_steps=t.get("warmup_ratio", 0.0),  # transformers>=5: a float < 1 is a ratio
        weight_decay=t.get("weight_decay", 0.0),
        fp16=cuda if t["fp16"] == "auto" else bool(t["fp16"]),
        save_strategy="steps",
        save_steps=t.get("save_steps", 1000),
        save_total_limit=1,
        logging_steps=t.get("logging_steps", 50),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        report_to=[],
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=default_data_collator)
    has_ckpt = any(work.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=True if resume and has_ckpt else None)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # weights only (safetensors), no optimizer state
    tok.save_pretrained(out)
    (out / DONE_MARKER).write_text(
        json.dumps({"global_step": result.global_step, "train_loss": result.training_loss}),
        "utf-8",
    )
    leftovers = sorted(p.name for p in out.glob("checkpoint-*"))
    if leftovers:
        print(f"note: old checkpoints still in {out}: {leftovers} (safe to delete)", flush=True)
    return output_dir, stats


DONE_MARKER = "TRAINING_COMPLETE.json"


def _work_dir(cfg: dict[str, Any], out: Path) -> Path:
    from legalsum.paths import resolve

    if resolve(cfg["paths"]["checkpoints_dir"]).is_symlink():  # e.g. Google Drive in Colab
        work = Path(tempfile.gettempdir()) / "legalsum_checkpoints" / out.name
        work.mkdir(parents=True, exist_ok=True)
        return work
    return out


def feature_stats_dict(stats: FeatureStats) -> dict[str, float]:
    d = dict(stats.__dict__)
    d["gold_coverage"] = stats.gold_spans_in_some_window / max(stats.gold_spans, 1)
    return d
