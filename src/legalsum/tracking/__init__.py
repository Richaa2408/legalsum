"""MLflow run helpers and lineage tags. Tracking is local (SQLite + artifact directory)."""

from __future__ import annotations

from typing import Any

from legalsum.paths import resolve

SQLITE_PREFIX = "sqlite:///"


def tracking_uri(cfg: dict[str, Any]) -> str:
    """Resolve a repo-relative ``sqlite:///path`` URI to an absolute one."""
    uri = cfg["tracking"]["tracking_uri"]
    if uri.startswith(SQLITE_PREFIX):
        db = resolve(uri.removeprefix(SQLITE_PREFIX))
        db.parent.mkdir(parents=True, exist_ok=True)
        return SQLITE_PREFIX + db.as_posix()
    return uri


def manifest_sha256(cfg: dict[str, Any], name: str) -> str:
    """Hash of a committed manifest, read from ``SHA256SUMS``."""
    sums = resolve(cfg["paths"]["manifests_dir"]) / "SHA256SUMS"
    for line in sums.read_text("utf-8").splitlines():
        digest, _, fname = line.partition("  ")
        if fname == name:
            return digest
    raise KeyError(f"{name} not in {sums}")


def start_run(cfg: dict[str, Any], experiment_suffix: str, run_name: str):
    """Configure MLflow from ``cfg`` and return an active-run context manager."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri(cfg))
    name = f"{cfg['tracking']['experiment']}-{experiment_suffix}"
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = resolve(cfg["tracking"]["artifact_root"]) / name
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)
    return mlflow.start_run(run_name=run_name)
