from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from legalsum.config import config_hash, load_config, load_raw
from legalsum.paths import CONFIGS_DIR

ALL_CONFIGS = sorted(CONFIGS_DIR.rglob("*.yaml"))


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: str(p.relative_to(CONFIGS_DIR)))
def test_every_shipped_config_loads(path: Path) -> None:
    cfg = load_config(path)
    assert cfg["dataset"]["name"] == "CUAD"
    assert "extends" not in cfg


def test_extends_overrides_parent_and_keeps_siblings() -> None:
    cfg = load_config(CONFIGS_DIR / "baselines" / "bm25.yaml")
    assert cfg["run"]["name"] == "bm25"
    assert cfg["preprocessing"]["window"]["stride"] == 3000  # from data.yaml
    assert cfg["seed"] == 13  # from base.yaml


def test_official_split_sizes_match_verified_archive() -> None:
    ds = load_config(CONFIGS_DIR / "base.yaml")["dataset"]
    assert (ds["expected_train_contracts"], ds["expected_test_contracts"]) == (408, 102)
    assert ds["licence"] == "CC-BY-4.0"


def test_config_hash_is_order_independent() -> None:
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash(
        {"b": {"d": 3, "c": 2}, "a": 1}
    )
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def _write_override(tmp_path: Path, override: dict) -> Path:
    path = tmp_path / "override.yaml"
    path.write_text(
        yaml.safe_dump({"extends": str(CONFIGS_DIR / "data.yaml"), **override}), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize(
    "override",
    [
        {"policy": {"require_citation_per_sentence": False}},
        {"policy": {"allow_abstention": False}},
        {"policy": {"allow_proprietary_inference_api": True}},
        {"policy": {"not_legal_advice_notice": "n/a"}},
        {"dataset": {"licence": "Apache-2.0"}},
        {"dataset": {"source_commit": "main"}},
        {"preprocessing": {"window": {"stride": 5000}}},
        {"policy": {"unknown_switch": True}},
    ],
    ids=lambda o: str(o),
)
def test_relaxing_hard_constraints_fails_to_load(tmp_path: Path, override: dict) -> None:
    with pytest.raises(ValidationError):
        load_config(_write_override(tmp_path, override))


def test_circular_extends_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_raw(tmp_path / "a.yaml")
