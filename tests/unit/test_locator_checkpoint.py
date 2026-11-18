"""The Track B locator must be the exact model the config names (D-025)."""

from __future__ import annotations

import hashlib

import pytest

from legalsum.baselines.checkpoints import ensure_locator_checkpoint


def _loc(path, sha):
    return {"source": "trained", "checkpoint": str(path), "model_sha256": sha}


def test_missing_trained_model_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="trained locator not found"):
        ensure_locator_checkpoint(_loc(tmp_path / "absent", "0" * 64))


def test_wrong_weights_are_refused(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"other model")
    with pytest.raises(RuntimeError, match="sha256"):
        ensure_locator_checkpoint(_loc(tmp_path, hashlib.sha256(b"expected").hexdigest()))


def test_matching_weights_are_accepted(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    assert ensure_locator_checkpoint(_loc(tmp_path, sha)) == tmp_path


def test_track_b_config_points_at_the_local_trained_model():
    from legalsum.config import load_config
    from legalsum.paths import CONFIGS_DIR, resolve

    loc = load_config(CONFIGS_DIR / "tracks" / "track_b_hybrid.yaml")["locator"]
    if not (resolve(loc["checkpoint"]) / "model.safetensors").exists():
        pytest.skip("trained model not present on this machine")
    assert ensure_locator_checkpoint(loc) == resolve(loc["checkpoint"])


def test_reviewer_accepts_non_string_model_info():
    from legalsum.models.review import ClauseReviewer, DecisionThresholds

    r = ClauseReviewer(
        localizer=None,
        thresholds=DecisionThresholds(0.5, 0.1, 0.0, 0.0, 0.0, 0.0),
        notice="n",
        model_info={"n_best": 20, "revision": None, "model": "m"},
    )
    assert r.model_info == {"n_best": "20", "revision": "null", "model": "m"}
