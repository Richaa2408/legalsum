"""Encoder extractive-QA baselines.

  official   evaluate CUAD's released RoBERTa-base checkpoint on the official TEST split
  train      fine-tune ``model.name_or_path`` on train, select on validation, then test (GPU)
  smoke      tiny random model, a few contracts and steps: exercises the full code path on CPU.
             Smoke numbers are meaningless and are written under a ``smoke_`` run name.

Usage:
  python scripts/run_encoder_qa.py official [--max-contracts N] [--threads N]
  python scripts/run_encoder_qa.py train
  python scripts/run_encoder_qa.py smoke
"""

from __future__ import annotations

import argparse

from legalsum.baselines.checkpoints import fetch_official_checkpoint
from legalsum.baselines.encoder_qa import EncoderQALocalizer
from legalsum.baselines.train_encoder_qa import feature_stats_dict, train
from legalsum.config import load_config
from legalsum.data.store import load_categories, load_split
from legalsum.evaluation.runner import evaluate_model
from legalsum.paths import CONFIGS_DIR, resolve


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["official", "train", "smoke"])
    parser.add_argument("--max-contracts", type=int, default=None, help="timing / partial runs")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume training from checkpoints")
    parser.add_argument("--epochs", type=float, default=None, help="override training.epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="inference batch size")
    args = parser.parse_args()
    n_boot = 0 if args.no_bootstrap else None

    if args.mode == "official":
        cfg = load_config(CONFIGS_DIR / "baselines" / "cuad_roberta_base.yaml")
        categories, questions, head = load_categories(cfg)
        path = fetch_official_checkpoint(cfg["checkpoint"])
        m = cfg["model"]
        model = EncoderQALocalizer(
            str(path),
            questions,
            max_seq_length=m["max_seq_length"],
            doc_stride=m["doc_stride"],
            n_best=m["n_best"],
            max_query_tokens=m["max_query_tokens"],
            batch_size=args.batch_size or m["batch_size"],
            num_threads=args.threads,
            name=cfg["run"]["name"],
        )
        test = load_split(cfg, "test")
        name = cfg["run"]["name"]
        if args.max_contracts:
            test, name = test[: args.max_contracts], f"partial_{name}_{args.max_contracts}"
        res = evaluate_model(
            cfg,
            model,
            name,
            {"test": test},
            categories,
            head,
            threshold_split=None,
            n_boot=n_boot,
            notes="Official CUAD checkpoint (trained on all 408 official-train contracts); "
            "test split only; span-F1 at the pre-declared threshold 0.5 (not tuned).",
        )
        print(name, res["splits"]["test"]["head10"], model.stats)
        return 0

    cfg = load_config(CONFIGS_DIR / "baselines" / "encoder_qa.yaml")
    categories, questions, head = load_categories(cfg)
    train_c, val, test = (load_split(cfg, s) for s in ("train", "validation", "test"))
    max_steps = None
    name = cfg["run"]["name"]
    if args.mode == "smoke":
        s = cfg["smoke"]
        cfg["model"]["name_or_path"] = s["name_or_path"]
        cfg["model"]["revision"] = s.get("revision")  # never the main model's pinned hash
        cfg["model"]["max_seq_length"], cfg["model"]["doc_stride"] = (
            s["max_seq_length"],
            s["doc_stride"],
        )
        train_c, val, test = (
            train_c[: s["train_contracts"]],
            val[: s["eval_contracts"]],
            test[: s["eval_contracts"]],
        )
        max_steps, name = s["max_steps"], f"smoke_{name}"
    out = str(resolve(cfg["paths"]["checkpoints_dir"]) / name)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    ckpt, stats = train(cfg, train_c, questions, out, max_steps=max_steps, resume=args.resume)
    print("features:", feature_stats_dict(stats))
    m = cfg["model"]
    model = EncoderQALocalizer(
        ckpt,
        questions,
        max_seq_length=m["max_seq_length"],
        doc_stride=m["doc_stride"],
        n_best=m["n_best"],
        max_query_tokens=m["max_query_tokens"],
        num_threads=args.threads,
        **({"batch_size": args.batch_size} if args.batch_size else {}),
        name=name,
    )
    res = evaluate_model(
        cfg,
        model,
        name,
        {"validation": val, "test": test},
        categories,
        head,
        n_boot=n_boot,
        notes=(
            "SMOKE TEST - tiny random model, numbers are meaningless. "
            if args.mode == "smoke"
            else ""
        )
        + f"Trained on {len(train_c)} train contracts; threshold on validation.",
    )
    print(name, res["splits"]["test"]["head10"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
