"""Merge a results archive produced by notebooks/gpu_runs.ipynb into this repository.

The archive holds ``reports/results/<run>/``, ``outputs/<run>/`` and the notebook's MLflow store
(``mlruns/mlflow.db`` + ``mlruns/artifacts/``). For every remote run this script:

1. checks the remote run's git commit exists in this repository (results must come from code
   that is in our history);
2. re-logs the run into the LOCAL MLflow store (params, final metric values, tags, artifacts)
   with tags ``imported_from_run_id`` and ``imported_from_host``;
3. copies ``reports/results/<run>/`` and ``outputs/<run>/``, rewriting ``mlflow_run_id`` in
   ``metrics.json`` to the local id (the remote id is kept as ``mlflow_run_id_remote``).

Existing run directories are never overwritten unless ``--force`` is given.

Usage: python scripts/import_gpu_results.py ARCHIVE [--force]
  ARCHIVE: the notebook's gpu_results_*.zip, a full Kaggle output .zip, or an unzipped folder
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from legalsum.config import load_config
from legalsum.paths import CONFIGS_DIR, REPO_ROOT
from legalsum.tracking import tracking_uri


def _commit_known(sha: str) -> bool:
    r = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=REPO_ROOT, capture_output=True
    )
    return r.returncode == 0


def _wanted(name: str) -> bool:
    parts = Path(name).parts
    if "checkpoints" in parts or "data" in parts:
        return False
    joined = "/".join(parts)
    return (
        "mlruns" in parts
        or "reports/results" in joined
        or "outputs" in parts
        or parts[-1:] == ("HOST.txt",)
    )


def _layout(root: Path) -> tuple[Path, Path]:
    """(MLflow store dir, dir holding reports/ and outputs/) for both supported layouts:
    the notebook's packaged zip (mlruns/, reports/ at the top) and a full Kaggle output dump
    (persist/mlruns/, legalsum/reports/)."""
    dbs = sorted(root.rglob("mlflow.db"), key=lambda p: len(p.parts))
    if not dbs:
        raise FileNotFoundError("no mlruns/mlflow.db found")
    results = sorted(root.rglob("reports/results"), key=lambda p: len(p.parts))
    data_root = results[0].parent.parent if results else root
    return dbs[0].parent, data_root


def _reject_unsafe_members(z: zipfile.ZipFile) -> None:
    for name in z.namelist():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"unsafe path in archive: {name}")


def import_archive(
    archive: str | Path, dest_root: Path, local_uri: str, artifact_root: Path, force: bool = False
) -> dict[str, str]:
    """Import into ``dest_root`` / ``local_uri``; returns {remote run id: local run id}."""
    import mlflow
    from mlflow.tracking import MlflowClient

    # ignore_cleanup_errors: on Windows MLflow keeps the remote SQLite file open
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if Path(archive).is_dir():
            root = Path(archive)
        else:
            with zipfile.ZipFile(archive) as z:
                _reject_unsafe_members(z)
                # only what is imported: skips model checkpoints and data in a full output dump
                z.extractall(tmp, members=[n for n in z.namelist() if _wanted(n)])
            root = Path(tmp)
        mlruns_dir, data_root = _layout(root)
        remote_db = mlruns_dir / "mlflow.db"
        remote = MlflowClient(tracking_uri="sqlite:///" + remote_db.as_posix())
        host = (
            (root / "HOST.txt").read_text("utf-8").strip()
            if (root / "HOST.txt").exists()
            else "unknown"
        )
        mlflow.set_tracking_uri(local_uri)
        local = MlflowClient(tracking_uri=local_uri)

        id_map: dict[str, str] = {}
        for exp in remote.search_experiments():
            for run in remote.search_runs([exp.experiment_id], max_results=10000):
                commit = run.data.tags.get("git_commit", "")
                if not commit or not _commit_known(commit):
                    print(f"skip {run.info.run_name}: commit {commit!r} not in local history")
                    continue
                if run.data.tags.get("git_dirty") == "True":
                    print(f"warning {run.info.run_name}: remote tree was dirty")
                existing = local.search_runs(
                    [e.experiment_id for e in local.search_experiments()],
                    filter_string=f"tags.imported_from_run_id = '{run.info.run_id}'",
                )
                if existing:
                    print(
                        f"skip {run.info.run_name}: already imported as {existing[0].info.run_id}"
                    )
                    id_map[run.info.run_id] = existing[0].info.run_id
                    continue
                if local.get_experiment_by_name(exp.name) is None:
                    art = artifact_root / exp.name
                    local.create_experiment(exp.name, artifact_location=art.as_uri())
                mlflow.set_experiment(exp.name)
                with mlflow.start_run(run_name=run.info.run_name) as new:
                    mlflow.set_tags(
                        dict(run.data.tags)
                        | {"imported_from_run_id": run.info.run_id, "imported_from_host": host}
                    )
                    if run.data.params:
                        mlflow.log_params(run.data.params)
                    if run.data.metrics:
                        mlflow.log_metrics(run.data.metrics)
                    art = mlruns_dir / "artifacts" / exp.name / run.info.run_id / "artifacts"
                    if art.exists():
                        mlflow.log_artifacts(str(art))
                id_map[run.info.run_id] = new.info.run_id
                print(
                    f"imported {exp.name}/{run.info.run_name}: "
                    f"{run.info.run_id} -> {new.info.run_id}"
                )

        for kind in ("reports/results", "outputs"):
            src_root = data_root / kind
            if not src_root.exists():
                continue
            for src in sorted(p for p in src_root.iterdir() if p.is_dir()):
                dst = dest_root / kind / src.name
                if dst.exists() and not force:
                    print(f"skip {kind}/{src.name}: exists (use --force)")
                    continue
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                m = dst / "metrics.json"
                if m.exists():
                    data = json.loads(m.read_text("utf-8"))
                    rid = data.get("mlflow_run_id")
                    if rid in id_map:
                        data["mlflow_run_id_remote"], data["mlflow_run_id"] = rid, id_map[rid]
                        data["imported_from_host"] = host
                        m.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf-8")
                print(f"copied {kind}/{src.name}")
    return id_map


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(CONFIGS_DIR / "base.yaml")
    import_archive(
        args.archive,
        REPO_ROOT,
        tracking_uri(cfg),
        REPO_ROOT / cfg["tracking"]["artifact_root"],
        args.force,
    )
    print("done; now run: python scripts/summarise_results.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
