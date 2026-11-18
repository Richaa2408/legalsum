"""Parse the pinned CUAD archive into contracts and span annotations, with integrity checks.

Source of truth (see docs/decisions.md D-007):

- annotations come from ``CUADv1.json`` (one QA item per contract x category, all answers);
- split membership comes from the official ``train_separate_questions.json`` / ``test.json``
  titles. The train file splits multi-answer questions into one item per answer
  (``Parties_0``, ``Parties_1`` ...), which is why it has 22,450 items rather than 408 x 41;
  regrouped, its answers are identical to ``CUADv1.json`` (checked by ``validate``).
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FULL_FILE = "CUADv1.json"
_CATEGORY_SUFFIX = re.compile(r"_\d+$")


@dataclass(frozen=True)
class Contract:
    contract_id: str
    title: str
    text: str
    split: str  # "train" | "test" (official); "validation" is assigned later from train

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Annotation:
    contract_id: str
    category: str
    start: int  # character offsets into the ORIGINAL contract text, end exclusive
    end: int
    text: str


@dataclass(frozen=True)
class CuadCorpus:
    contracts: list[Contract]
    annotations: list[Annotation]
    categories: list[str]
    questions: dict[str, str]  # category -> CUAD question text (used as BM25 / QA query)


class CuadValidationError(ValueError):
    pass


def _category(qid: str, separated: bool) -> str:
    cat = qid.split("__", 1)[1]
    return _CATEGORY_SUFFIX.sub("", cat) if separated else cat


def _read(z: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    return json.loads(z.read(name))["data"]


def _index(docs: list[dict[str, Any]], separated: bool):
    contexts: dict[str, str] = {}
    answers: dict[tuple[str, str], set[tuple[int, str]]] = defaultdict(set)
    for doc in docs:
        if len(doc["paragraphs"]) != 1:
            raise CuadValidationError(f"{doc['title']}: expected exactly one paragraph")
        para = doc["paragraphs"][0]
        title = doc["title"]
        if title in contexts and contexts[title] != para["context"]:
            raise CuadValidationError(f"{title}: conflicting contexts")
        contexts[title] = para["context"]
        for qa in para["qas"]:
            key = (title, _category(qa["id"], separated))
            answers[key]  # noqa: B018 - register categories with no answers
            for a in qa["answers"]:
                answers[key].add((a["answer_start"], a["text"]))
    return contexts, answers


def load_corpus(archive: Path, dataset_cfg: dict[str, Any]) -> CuadCorpus:
    """Load and validate. Raises ``CuadValidationError`` on any inconsistency."""
    with zipfile.ZipFile(archive) as z:
        full = _read(z, FULL_FILE)
        train = _read(z, dataset_cfg["official_train_file"])
        test = _read(z, dataset_cfg["official_test_file"])

    f_ctx, f_ans = _index(full, separated=False)
    tr_ctx, tr_ans = _index(train, separated=True)
    te_ctx, te_ans = _index(test, separated=False)

    errors: list[str] = []
    if len(tr_ctx) != dataset_cfg["expected_train_contracts"]:
        errors.append(f"train has {len(tr_ctx)} contracts")
    if len(te_ctx) != dataset_cfg["expected_test_contracts"]:
        errors.append(f"test has {len(te_ctx)} contracts")
    if set(tr_ctx) & set(te_ctx):
        errors.append(f"{len(set(tr_ctx) & set(te_ctx))} titles in both train and test")
    if set(tr_ctx) | set(te_ctx) != set(f_ctx):
        errors.append("train + test titles do not equal the full corpus")
    for split_ctx, split_ans, name in ((tr_ctx, tr_ans, "train"), (te_ctx, te_ans, "test")):
        if any(split_ctx[t] != f_ctx.get(t) for t in split_ctx):
            errors.append(f"{name} contexts differ from {FULL_FILE}")
        if any(split_ans[k] != f_ans.get(k) for k in split_ans):
            errors.append(f"{name} answers differ from {FULL_FILE}")
    categories = sorted({c for _, c in f_ans})
    if len(categories) != dataset_cfg["num_categories"]:
        errors.append(f"{len(categories)} categories, expected {dataset_cfg['num_categories']}")
    for (title, cat), spans in f_ans.items():
        for start, text in spans:
            if f_ctx[title][start : start + len(text)] != text:
                errors.append(f"offset mismatch: {title} / {cat} @ {start}")
    if errors:
        raise CuadValidationError("; ".join(errors[:20]))

    questions: dict[str, str] = {}
    for doc in full:
        for qa in doc["paragraphs"][0]["qas"]:
            questions.setdefault(_category(qa["id"], False), qa["question"])

    test_titles = set(te_ctx)
    contracts = [
        Contract(
            contract_id=f"cuad_{i:04d}",
            title=title,
            text=f_ctx[title],
            split="test" if title in test_titles else "train",
        )
        for i, title in enumerate(sorted(f_ctx))
    ]
    ids = {c.title: c.contract_id for c in contracts}
    annotations = sorted(
        (
            Annotation(ids[title], cat, start, start + len(text), text)
            for (title, cat), spans in f_ans.items()
            for start, text in spans
        ),
        key=lambda a: (a.contract_id, a.category, a.start, a.end),
    )
    return CuadCorpus(contracts, annotations, categories, questions)
