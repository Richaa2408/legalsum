"""Read access to the processed corpus produced by ``legalsum.data.prepare``."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from legalsum.data.normalise import NormalisedText, normalise
from legalsum.paths import resolve


@dataclass(frozen=True)
class GoldSpan:
    category: str
    start: int
    end: int
    text: str


@dataclass
class ContractRecord:
    contract_id: str
    title: str
    split: str
    text: str
    norm_sha256: str
    gold: list[GoldSpan] = field(default_factory=list)

    @cached_property
    def norm(self) -> NormalisedText:
        n = normalise(self.text)
        digest = hashlib.sha256(n.text.encode("utf-8")).hexdigest()
        if digest != self.norm_sha256:
            raise RuntimeError(
                f"{self.contract_id}: normalised text changed since prepare (normaliser drift)"
            )
        return n

    def gold_for(self, category: str) -> list[GoldSpan]:
        return [g for g in self.gold if g.category == category]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_split(cfg: dict[str, Any], split: str) -> list[ContractRecord]:
    """Contracts of one split ("train", "validation" or "test"), with their gold spans."""
    processed = resolve(cfg["paths"]["processed_dir"])
    contracts = {
        r["contract_id"]: ContractRecord(
            r["contract_id"], r["title"], r["split"], r["text"], r["norm_sha256"]
        )
        for r in _jsonl(processed / "contracts.jsonl")
        if r["split"] == split
    }
    if not contracts:
        raise ValueError(f"no contracts in split {split!r} (run scripts/prepare_data.py)")
    for a in _jsonl(processed / "annotations.jsonl"):
        c = contracts.get(a["contract_id"])
        if c is not None:
            c.gold.append(GoldSpan(a["category"], a["start"], a["end"], a["text"]))
    return sorted(contracts.values(), key=lambda c: c.contract_id)


def load_categories(cfg: dict[str, Any]) -> tuple[list[str], dict[str, str], list[str]]:
    """(all categories, category -> CUAD question, head-10 categories)."""
    manifests = resolve(cfg["paths"]["manifests_dir"])
    cats = json.loads((manifests / "categories.json").read_text("utf-8"))
    head = json.loads((manifests / "head10.json").read_text("utf-8"))["categories"]
    return cats["categories"], cats["questions"], head
