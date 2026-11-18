"""Config loading: YAML files with single-parent `extends`, deep-merged, then validated.

Only the sections every run depends on are schema-validated here; stage-specific sections
(`bm25`, `model`, `lora`, ...) are validated by the stage that consumes them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from legalsum.paths import resolve


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Strict):
    name: Literal["CUAD"]
    version: Literal["v1"]
    licence: Literal["CC-BY-4.0"]
    source_url: str
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    archive_bytes: int = Field(gt=0)
    official_train_file: str
    official_test_file: str
    expected_train_contracts: int = Field(gt=0)
    expected_test_contracts: int = Field(gt=0)
    num_categories: int = Field(gt=0)

    @model_validator(mode="after")
    def _url_pinned_to_commit(self) -> DatasetConfig:
        if self.source_commit not in self.source_url:
            raise ValueError("dataset.source_url must reference dataset.source_commit")
        return self


class SplitConfig(_Strict):
    validation_fraction: float = Field(gt=0, lt=0.5)
    validation_seed: int


class TrackingConfig(_Strict):
    tracking_uri: str
    artifact_root: str
    experiment: str


class PolicyConfig(_Strict):
    # Literal types make these non-negotiable: a config that relaxes them fails to load.
    require_citation_per_sentence: Literal[True]
    allow_abstention: Literal[True]
    allow_proprietary_inference_api: Literal[False]
    not_legal_advice_notice: str = Field(min_length=40)


class WindowConfig(_Strict):
    unit: Literal["chars"]
    size: int = Field(gt=0)
    stride: int = Field(gt=0)

    @model_validator(mode="after")
    def _overlapping(self) -> WindowConfig:
        if self.stride > self.size:
            raise ValueError("window.stride must be <= window.size (windows must not leave gaps)")
        return self


class CoreConfig(BaseModel):
    """Validated view of the sections shared by every run."""

    model_config = ConfigDict(extra="allow", frozen=True)

    project: str
    seed: int
    paths: dict[str, str]
    dataset: DatasetConfig
    split: SplitConfig
    tracking: TrackingConfig
    policy: PolicyConfig


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_raw(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML config and recursively apply its `extends` parent."""
    path = resolve(path).resolve()
    if path in _seen:
        raise ValueError(f"circular `extends` chain: {' -> '.join(map(str, (*_seen, path)))}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _deep_merge(load_raw(path.parent / parent, (*_seen, path)), data)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, merge and validate a config. Returns the resolved dict (validated, not coerced)."""
    raw = load_raw(path)
    CoreConfig.model_validate(raw)
    window = raw.get("preprocessing", {}).get("window")
    if window is not None:
        WindowConfig.model_validate(window)
    return raw


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable SHA-256 of a resolved config (key order and YAML formatting do not matter)."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
