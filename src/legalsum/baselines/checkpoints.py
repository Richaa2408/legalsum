"""Fetch released checkpoints: resumable download, md5 verified before the final rename."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from legalsum.paths import resolve


def _download_resumable(url: str, part: Path, attempts: int = 20) -> None:
    """Download to ``part``, resuming with HTTP Range after dropped connections."""
    import time
    import urllib.error
    import urllib.request

    total = None
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have >= total:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                length = r.headers.get("Content-Length")
                if length is not None:
                    total = have + int(length)
                with part.open("ab") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
            if total is None or part.stat().st_size >= total:
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            print(f"download interrupted ({exc}); retry {attempt + 1}/{attempts}")
            time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"download of {url} did not complete")


def fetch_official_checkpoint(ck: dict) -> Path:
    """Download (resumable) + md5-verify + extract the Zenodo archive; return the model dir."""
    target = resolve(ck["dir"])
    if (target / "config.json").exists():
        return target
    archive = target.parent / "roberta-base.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".part")
        _download_resumable(ck["url"], part)
        md5 = hashlib.md5(part.read_bytes()).hexdigest()  # noqa: S324 - Zenodo publishes md5
        if md5 != ck["md5"]:
            raise RuntimeError(f"{part}: md5 {md5} != {ck['md5']} (left in place for inspection)")
        part.replace(archive)  # only a verified archive ever gets the final name
    with zipfile.ZipFile(archive) as z:
        z.extractall(target.parent)
    found = [p.parent for p in target.parent.rglob("config.json")]
    if not found:
        raise RuntimeError("no config.json in checkpoint archive")
    if found[0] != target:
        found[0].rename(target)
    return target


def ensure_locator_checkpoint(loc: dict) -> Path:
    """Return the Track B locator directory, verified.

    ``loc["source"] == "official"``: CUAD's released RoBERTa-base (downloaded, md5-verified).
    ``loc["source"] == "trained"``: one of our own fine-tuned encoders, which must already be in
    ``loc["checkpoint"]`` (trained here, or copied from a GPU run) and whose weights must match
    ``loc["model_sha256"]``, so a stale or different model can never be used silently.
    """
    from legalsum.config import load_config
    from legalsum.paths import CONFIGS_DIR

    if loc.get("source", "official") == "official":
        ck = load_config(CONFIGS_DIR / "baselines" / "cuad_roberta_base.yaml")["checkpoint"]
        return fetch_official_checkpoint(ck)
    path = resolve(loc["checkpoint"])
    weights = path / "model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(
            f"trained locator not found: {weights}. Train it (scripts/run_encoder_qa.py train) or "
            "copy the model folder from a GPU run there."
        )
    digest = hashlib.sha256()
    with weights.open("rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != loc["model_sha256"]:
        raise RuntimeError(f"{weights}: sha256 {digest.hexdigest()} != {loc['model_sha256']}")
    return path
