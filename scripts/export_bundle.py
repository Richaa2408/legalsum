"""Write the repository (all branches) to a single git bundle for the GPU notebook.

The bundle contains committed history only; uncommitted changes are NOT included, so the
script refuses to run on a dirty tree. Raw data is never in git; the notebook re-downloads the
pinned CUAD archive and verifies its hash.

Usage: python scripts/export_bundle.py [--out PATH]   (default dist/legalsum-<short sha>.bundle)
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys

from legalsum.paths import REPO_ROOT


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="default: dist/legalsum-<short sha>.bundle")
    args = parser.parse_args()
    if git("status", "--porcelain", "--untracked-files=no"):
        print("refusing: commit your changes first (the bundle holds committed history only)")
        return 1
    out = REPO_ROOT / (args.out or f"dist/legalsum-{git('rev-parse', '--short=7', 'HEAD')}.bundle")
    out.parent.mkdir(parents=True, exist_ok=True)
    git("bundle", "create", str(out), "--all")
    git("bundle", "verify", str(out))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"bundle: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"HEAD:   {git('rev-parse', 'HEAD')}  ({git('rev-parse', '--abbrev-ref', 'HEAD')})")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
