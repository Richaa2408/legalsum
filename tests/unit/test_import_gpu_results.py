"""End-to-end test of the GPU results importer against a synthetic notebook archive."""

import importlib.util
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from legalsum.paths import REPO_ROOT

mlflow = pytest.importorskip("mlflow")
pytestmark = pytest.mark.slow  # MLflow builds three SQLite schemas (minutes on Windows)


def _importer():
    spec = importlib.util.spec_from_file_location(
        "import_gpu_results", REPO_ROOT / "scripts" / "import_gpu_results.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _make_archive(tmp: Path, commit: str) -> Path:
    remote = tmp / "remote"
    (remote / "mlruns").mkdir(parents=True)
    uri = "sqlite:///" + (remote / "mlruns" / "mlflow.db").as_posix()
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    art_root = remote / "mlruns" / "artifacts" / "legalsum-baselines"
    exp = client.create_experiment("legalsum-baselines", artifact_location=art_root.as_uri())
    good = client.create_run(exp, run_name="gpu_run", tags={"git_commit": commit})
    client.log_param(good.info.run_id, "model", "x")
    client.log_metric(good.info.run_id, "test.head10.aupr", 0.5)
    client.set_terminated(good.info.run_id)
    (art_root / good.info.run_id / "artifacts").mkdir(parents=True)
    (art_root / good.info.run_id / "artifacts" / "metrics.json").write_text("{}")
    bad = client.create_run(exp, run_name="unknown_commit", tags={"git_commit": "0" * 40})
    client.set_terminated(bad.info.run_id)
    run_dir = remote / "reports" / "results" / "gpu_run"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps({"mlflow_run_id": good.info.run_id}))
    (remote / "HOST.txt").write_text("colab Tesla T4 commit x\n")
    archive = tmp / "gpu_results_test.zip"
    shutil.make_archive(str(archive.with_suffix("")), "zip", remote)
    return archive, good.info.run_id


def test_import_relogs_runs_and_rewrites_ids(tmp_path: Path) -> None:
    archive, remote_id = _make_archive(tmp_path, _head())
    dest = tmp_path / "dest"
    local_uri = "sqlite:///" + (tmp_path / "local.db").as_posix()
    id_map = _importer().import_archive(archive, dest, local_uri, tmp_path / "local_artifacts")

    assert list(id_map) == [remote_id]  # the unknown-commit run is refused
    local = mlflow.tracking.MlflowClient(tracking_uri=local_uri).get_run(id_map[remote_id])
    assert local.data.tags["imported_from_run_id"] == remote_id
    assert local.data.metrics["test.head10.aupr"] == 0.5
    metrics = json.loads((dest / "reports/results/gpu_run/metrics.json").read_text())
    assert metrics["mlflow_run_id"] == id_map[remote_id]
    assert metrics["mlflow_run_id_remote"] == remote_id

    # Second import is idempotent and does not overwrite without --force.
    again = _importer().import_archive(archive, dest, local_uri, tmp_path / "local_artifacts")
    assert again == id_map


def test_unsafe_archive_paths_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        _importer().import_archive(bad, tmp_path, "sqlite:///x.db", tmp_path)


def test_import_kaggle_output_layout(tmp_path: Path) -> None:
    """A full Kaggle output dump: persist/mlruns/ + legalsum/reports/, plus big files to skip."""
    archive, remote_id = _make_archive(tmp_path, _head())
    flat = tmp_path / "flat"
    shutil.unpack_archive(archive, flat)
    kaggle = tmp_path / "kaggle"
    (kaggle / "persist").mkdir(parents=True)
    shutil.copytree(flat / "mlruns", kaggle / "persist" / "mlruns")
    shutil.copytree(flat / "reports", kaggle / "legalsum" / "reports")
    (kaggle / "persist" / "checkpoints" / "big").mkdir(parents=True)
    (kaggle / "persist" / "checkpoints" / "big" / "model.safetensors").write_bytes(b"x" * 10)
    dump = shutil.make_archive(str(tmp_path / "kaggle_output"), "zip", kaggle)

    dest = tmp_path / "dest"
    local_uri = "sqlite:///" + (tmp_path / "local2.db").as_posix()
    id_map = _importer().import_archive(dump, dest, local_uri, tmp_path / "art2")
    assert list(id_map) == [remote_id]
    assert (dest / "reports/results/gpu_run/metrics.json").exists()
    assert not (dest / "checkpoints").exists()
