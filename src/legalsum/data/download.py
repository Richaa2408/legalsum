"""Download the pinned CUAD archive and verify it byte-for-byte before anything reads it."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path
from typing import Any

from legalsum.config import load_config
from legalsum.paths import CONFIGS_DIR, resolve

ARCHIVE_NAME = "cuad_v1_data.zip"


class IntegrityError(RuntimeError):
    """The archive on disk does not match the pinned size or SHA-256."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_archive(path: Path, dataset_cfg: dict[str, Any]) -> None:
    size = path.stat().st_size
    if size != dataset_cfg["archive_bytes"]:
        raise IntegrityError(f"{path}: {size} bytes, expected {dataset_cfg['archive_bytes']}")
    digest = sha256_file(path)
    if digest != dataset_cfg["archive_sha256"]:
        raise IntegrityError(f"{path}: sha256 {digest}, expected {dataset_cfg['archive_sha256']}")


def archive_path(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["paths"]["raw_dir"]) / ARCHIVE_NAME


def ensure_archive(cfg: dict[str, Any]) -> Path:
    """Return the verified archive path, downloading it first if absent.

    A file that exists but fails verification is never silently replaced: it is an error
    the user must look at.
    """
    ds = cfg["dataset"]
    path = archive_path(cfg)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(ds["source_url"], timeout=120) as resp, tmp.open("wb") as f:
            while block := resp.read(1 << 20):
                f.write(block)
        verify_archive(tmp, ds)
        tmp.replace(path)
    verify_archive(path, ds)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "data.yaml"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    path = ensure_archive(cfg)
    print(f"verified {path} sha256={cfg['dataset']['archive_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
