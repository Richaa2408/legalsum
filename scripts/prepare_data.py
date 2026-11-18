"""Phase 2 end to end: verify/download CUAD, validate, normalise, window, split, EDA.

Usage: python scripts/prepare_data.py [--config configs/data.yaml]
"""

from __future__ import annotations

import argparse
import json

from legalsum.config import load_config
from legalsum.data import eda, prepare
from legalsum.paths import CONFIGS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "data.yaml"))
    cfg = load_config(parser.parse_args().config)
    print(json.dumps({"prepare": prepare.prepare(cfg), "eda": eda.run(cfg)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
