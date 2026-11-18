"""Generate notebooks/gpu_runs.ipynb (Colab / Kaggle, one T4).

The notebook is generated rather than hand-edited so that its code cells can be syntax-checked
(every code cell is plain Python using a small ``sh()`` helper instead of IPython magics).

Usage: python scripts/make_gpu_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from legalsum.paths import REPO_ROOT

INTRO = """
# legalsum - GPU runs (Colab / Kaggle, one T4)

Runs the GPU-only parts of Phase 3 from a **pinned commit** of this repository and packages the
results so they can be merged back with `scripts/import_gpu_results.py`.

| Job | What |
|---|---|
| `official` | CUAD RoBERTa-base weights, **our** inference pipeline, test split |
| `train` | DeBERTa-v3-base on 367 train contracts; select on validation; test |
| `track_b_eval` (optional) | Track B locator on validation (thresholds) + test, decision report |
| `track_a_train` (optional) | Track A QLoRA adapter (Mistral-7B, 4-bit NF4); training only |
| `pipeline_validate` (optional) | Track B + Mistral summaries + NLI verification, validation |

Track A *evaluation* is not in this notebook: one-at-a-time generation over every contract,
category and window is far beyond a single T4 session and needs batched inference first.

The notebook prints real timings; no duration in this repository is assumed.

**Before you start**
- Colab: *Runtime -> Change runtime type -> T4 GPU*. Kaggle: *Accelerator -> GPU T4*,
  *Internet -> On*.
- On the development machine run `python scripts/export_bundle.py` and upload
  `dist/legalsum.bundle` (Colab: anywhere in Google Drive; Kaggle: as a private Dataset).
  Alternatively set `SOURCE = "github"` for a private GitHub repository and store a token as a
  Colab/Kaggle *secret* named `GITHUB_TOKEN` (never paste tokens into the notebook).

The CUAD archive (CC BY 4.0, The Atticus Project) is downloaded from its pinned source and
hash-verified; the official checkpoint is md5-verified. Outputs are research data, not legal
advice.
"""

PARAMS = """
# --- Parameters --------------------------------------------------------------------------
SOURCE = "bundle"             # "bundle" | "github"
BUNDLE = "legalsum*.bundle"   # uploaded bundle; the NEWEST matching file is used
GITHUB_REPO = ""              # e.g. "your-user/legalsum" (private); token from secret GITHUB_TOKEN
EXPECTED_COMMIT = ""          # optional: HEAD printed by export_bundle.py; checked if set
JOBS = ["official", "train"]  # optional: "track_b_eval", "track_a_train", "pipeline_validate"
TRAIN_EPOCHS = None           # None = config value; e.g. 2 to fit a shorter session
"""

SETUP = """
import datetime
import glob
import os
import pathlib
import shutil
import subprocess
import sys
import time


def sh(cmd, check=True):
    \"\"\"Run a shell command, echoing its output into the cell; raise on failure.

    Colab does not show output written by child processes, so it is relayed line by line.
    \"\"\"
    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed ({rc}): {cmd}")
    return rc


# One GPU only (Kaggle offers "T4 x2"): multi-GPU would silently change the effective batch
# size of the documented training configuration. Set before any CUDA library loads.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# Colab images also contain a /kaggle folder, so detect each platform by its own marker.
ON_COLAB = "google.colab" in sys.modules
ON_KAGGLE = not ON_COLAB and "KAGGLE_KERNEL_RUN_TYPE" in os.environ
WORK = pathlib.Path("/kaggle/working" if ON_KAGGLE else "/content")
PERSIST = WORK / "persist"
if ON_COLAB:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        PERSIST = pathlib.Path("/content/drive/MyDrive/legalsum_gpu")
    except Exception as exc:  # popup blocked / dismissed: continue without Drive
        print(f"Google Drive not mounted ({exc}). Upload {BUNDLE} with the Files panel")
        print("(folder icon on the left) into /content; checkpoints will not survive a disconnect.")
PERSIST.mkdir(parents=True, exist_ok=True)
print("colab:", ON_COLAB, "kaggle:", ON_KAGGLE, "persist:", PERSIST)
sh("nvidia-smi")
"""

CLONE = """
# --- Get the repository at the pinned commit ---------------------------------------------
os.chdir(WORK)  # a re-run may have deleted the folder we were in
REPO = WORK / "legalsum"
if not REPO.exists():
    if SOURCE == "bundle":
        roots = ("/content/drive/MyDrive", "/kaggle/input", str(WORK))
        hits = [p for r in roots for p in glob.glob(f"{r}/**/{BUNDLE}", recursive=True)]
        hits.sort(key=os.path.getmtime, reverse=True)  # newest upload first
        print("bundles found (newest first):", hits)
        if not hits:
            seen = sorted(glob.glob("/kaggle/input/**", recursive=True))[:30] if ON_KAGGLE else []
            how = (
                "Kaggle: right panel -> Input -> + Add Input -> Upload, add the bundle as a "
                "private dataset, then Run All again."
                if ON_KAGGLE
                else "Colab: put it in My Drive (or upload it to /content), then Run all again."
            )
            raise FileNotFoundError(f"{BUNDLE} not found. {how} Inputs visible: {seen}")
        sh(f"git clone '{hits[0]}' '{REPO}'")
    else:
        if ON_KAGGLE:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        else:
            from google.colab import userdata

            token = userdata.get("GITHUB_TOKEN")
        url = f"https://x-access-token:{token}@github.com/{GITHUB_REPO}.git"
        subprocess.run(["git", "clone", url, str(REPO)], check=True)  # not echoed: has token
        clean = f"https://github.com/{GITHUB_REPO}.git"
        subprocess.run(["git", "-C", str(REPO), "remote", "set-url", "origin", clean], check=True)
os.chdir(REPO)
HEAD = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("HEAD", HEAD)
if EXPECTED_COMMIT and not HEAD.startswith(EXPECTED_COMMIT):
    raise RuntimeError(f"HEAD {HEAD} != expected {EXPECTED_COMMIT}")
sh("git status --short")
"""

INSTALL = """
# --- Install (keeps the runtime's CUDA build of torch) -----------------------------------
sh('pip install -q -e ".[ml,dev]"')
sh(
    "python -c 'import torch, transformers; "
    "print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))'"
)
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sh("legalsum-env")
"""

DATA = """
# --- Data: download + verify CUAD, rebuild splits; manifests must equal the committed ones -
t0 = time.time()
sh("python scripts/prepare_data.py > prepare.log 2>&1 || (tail -50 prepare.log; false)")
changed = subprocess.run(
    ["git", "status", "--porcelain", "data/manifests"], capture_output=True, text=True
).stdout.strip()
if changed:
    raise RuntimeError("split manifests differ from the committed ones here:\\n" + changed)
print(f"data ready; manifests identical to the commit ({time.time() - t0:.0f}s)")
# EDA figures are re-rendered with the platform's fonts; restore the committed ones so the
# checkout stays clean (the numbers behind them are covered by the manifest check above).
sh("git checkout -- reports/eda")
sh(
    "python -m pytest -q tests/unit/test_cuad_metrics.py tests/unit/test_cuad_data.py "
    "tests/property"
)
"""

PERSIST_CELL = """
# --- Checkpoints and the MLflow store live on persistent storage so a disconnect can resume -
for name in ("checkpoints", "mlruns"):
    target = PERSIST / name
    target.mkdir(parents=True, exist_ok=True)
    link = REPO / name
    if link.exists() and not link.is_symlink():
        shutil.rmtree(link)
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)
print(sorted(p.name for p in PERSIST.iterdir()))
"""

OFFICIAL = """
# --- Job: official CUAD RoBERTa-base weights through our inference pipeline (test split) ---
if "official" in JOBS:
    t0 = time.time()
    sh("python scripts/run_encoder_qa.py official --batch-size 64")
    print(f"official: {(time.time() - t0) / 60:.1f} min")
"""

TRAIN = """
# --- Job: fine-tune DeBERTa-v3-base on train, select on validation, evaluate on test -------
if "train" in JOBS:
    t0 = time.time()
    extra = f" --epochs {TRAIN_EPOCHS}" if TRAIN_EPOCHS else ""
    sh(f"python scripts/run_encoder_qa.py train --resume --batch-size 64{extra}")
    print(f"train + eval: {(time.time() - t0) / 60:.1f} min")
"""

PHASE4 = """
# --- Optional Phase 4/5 jobs ---------------------------------------------------------------
# Track B uses our trained encoder (configs/tracks/track_b_hybrid.yaml). On Kaggle, attach the
# model folder from an earlier run as a Dataset; it is copied to checkpoints/ here and its sha256
# is checked by the run scripts. Colab: keep it in Drive under persist/checkpoints/.
def link_trained_locator():
    import yaml

    loc = yaml.safe_load((REPO / "configs/tracks/track_b_hybrid.yaml").read_text())["locator"]
    if loc.get("source") != "trained":
        return
    dst = REPO / loc["checkpoint"]
    if (dst / "model.safetensors").exists():
        print("trained locator present:", dst)
        return
    found = sorted(
        {p.parent for p in pathlib.Path("/kaggle/input").rglob("TRAINING_COMPLETE.json")}
        if pathlib.Path("/kaggle/input").exists()
        else set()
    )
    found = [d for d in found if (d / "model.safetensors").exists()]
    print("trained models in inputs:", [str(d) for d in found])
    if len(found) != 1:
        raise RuntimeError(f"attach exactly one trained model folder as input (found {len(found)})")
    shutil.copytree(found[0], dst, dirs_exist_ok=True)
    print("copied", found[0], "->", dst)


if "track_b_eval" in JOBS or "pipeline_validate" in JOBS:
    link_trained_locator()
if "track_b_eval" in JOBS:
    t0 = time.time()
    sh("python scripts/run_track.py track_b eval")
    print(f"track_b_eval: {(time.time() - t0) / 60:.1f} min")
if "track_a_train" in JOBS:
    t0 = time.time()
    sh('pip install -q -e ".[train]"')
    sh("python scripts/run_track.py track_a train --resume")
    print(f"track_a_train: {(time.time() - t0) / 60:.1f} min")
if "pipeline_validate" in JOBS:
    t0 = time.time()
    sh('pip install -q -e ".[train]"')  # bitsandbytes: the decoder loads in 4-bit NF4
    sh("python scripts/run_pipeline.py validate --categories head10")
    print(f"pipeline_validate: {(time.time() - t0) / 60:.1f} min")
"""

PACKAGE = """
# --- Package results for scripts/import_gpu_results.py ------------------------------------
sh("python scripts/summarise_results.py > /dev/null")
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
staging = WORK / f"gpu_results_{stamp}"
staging.mkdir()
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
).stdout.strip()
host = "kaggle" if ON_KAGGLE else "colab"
(staging / "HOST.txt").write_text(f"{host} {gpu} commit {HEAD}\\n")
for rel in ("reports/results", "outputs"):
    if (REPO / rel).exists():
        shutil.copytree(REPO / rel, staging / rel)
(staging / "mlruns").mkdir()
shutil.copy2(REPO / "mlruns" / "mlflow.db", staging / "mlruns" / "mlflow.db")
if (REPO / "mlruns" / "artifacts").exists():
    shutil.copytree(REPO / "mlruns" / "artifacts", staging / "mlruns" / "artifacts")
archive = shutil.make_archive(str(PERSIST / staging.name), "zip", staging)
print("results archive:", archive)
if ON_COLAB:
    from google.colab import files

    files.download(archive)
"""

OUTRO = """
## Back on the development machine

```bash
python scripts/import_gpu_results.py gpu_results_YYYYmmdd_HHMM.zip
python scripts/summarise_results.py
```

The importer refuses runs whose git commit is not in the local history and never overwrites
existing result directories without `--force`.
"""


def _cell(kind: str, text: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", help="override the default JOBS list in the notebook")
    parser.add_argument("--out", default=str(REPO_ROOT / "notebooks" / "gpu_runs.ipynb"))
    args = parser.parse_args()
    params = PARAMS
    if args.jobs:
        default = 'JOBS = ["official", "train"]'
        assert default in params
        params = params.replace(default, f"JOBS = {args.jobs!r}")
    code = [params, SETUP, CLONE, INSTALL, DATA, PERSIST_CELL, OFFICIAL, TRAIN, PHASE4, PACKAGE]
    for src in code:
        ast.parse(src)  # every code cell must be valid Python
    cells = [_cell("markdown", INTRO), *(_cell("code", c) for c in code), _cell("markdown", OUTRO)]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"  # stable ids (required by nbformat 4.5)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", "utf-8", newline="\n")
    print(f"wrote {out} ({len(cells)} cells, {len(code)} code cells parse)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
