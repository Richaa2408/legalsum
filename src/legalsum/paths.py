"""Repository-relative paths, resolved independently of the current working directory."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path (as written in configs) to an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
