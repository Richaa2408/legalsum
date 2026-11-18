"""Phase 4 model tracks behind one interface.

  track_a smoke    tiny random decoder: build examples, LoRA-train a few steps, evaluate (CPU)
  track_a sanity   real small instruct model, zero-shot, a few windows: checks prompt/parse/offset
                   mapping on real text (qualitative; never reported as a result)
  track_a train    QLoRA fine-tune (CUDA GPU)
  track_a eval     evaluate a trained adapter: validation (thresholds) then test (GPU)
  track_b smoke    CUAD RoBERTa-base locator on one contract, a few categories -> review JSON
  track_b eval     locator on validation (thresholds) then test, with decision report (GPU)

Usage: python scripts/run_track.py {track_a,track_b} {smoke,sanity,train,eval} [--adapter DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from legalsum.baselines.bm25 import BM25Localizer
from legalsum.config import load_config
from legalsum.data.store import load_categories, load_split
from legalsum.evaluation.runner import evaluate_model, predict_split
from legalsum.models.retrieval import WindowRetriever, window_recall
from legalsum.models.review import ClauseReviewer, calibrate, decision_report, thresholds_dict
from legalsum.paths import CONFIGS_DIR, resolve


def build_retriever(cfg: dict[str, Any], train, val, questions) -> WindowRetriever:
    bcfg = load_config(resolve(cfg["retrieval"]["bm25_config"]))["bm25"]
    bm25 = BM25Localizer(
        questions=questions,
        query="expanded",
        k1=bcfg["k1"],
        b=bcfg["b"],
        top_k=bcfg["top_k"],
        expansion_terms=bcfg["expansion_terms"],
    )
    bm25.fit(train, val)
    w = cfg["preprocessing"]["window"]
    return WindowRetriever(
        bm25,
        w["size"],
        w["stride"],
        always_first=cfg["retrieval"].get("always_first_window", False),
    )


def _write(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", "utf-8")


def _decisions(cfg, name, model, val, test, categories) -> dict[str, Any]:
    """Fit found/absent thresholds on validation; report the policy on test."""
    d = cfg["decision"]
    val_preds, _ = predict_split(model, val, categories)
    th = calibrate(val, val_preds, categories, d["target_precision"], d["target_recall"])
    test_preds, _ = predict_split(model, test, categories)
    report = {
        "thresholds": thresholds_dict(th),
        "validation": decision_report(val, val_preds, categories, th),
        "test": decision_report(test, test_preds, categories, th),
    }
    _write(resolve(cfg["paths"]["reports_dir"]) / "results" / name / "decisions.json", report)
    return report


def track_a(mode: str, args) -> int:
    from legalsum.models.track_a.data import build_examples
    from legalsum.models.track_a.decoder import DecoderLocalizer
    from legalsum.models.track_a.train import train

    cfg = load_config(CONFIGS_DIR / "tracks" / "track_a_qlora.yaml")
    categories, questions, head = load_categories(cfg)
    train_c, val, test = (load_split(cfg, s) for s in ("train", "validation", "test"))
    retriever = build_retriever(cfg, train_c, val, questions)
    m, name = cfg["model"], cfg["run"]["name"]
    rcfg = cfg["retrieval"]

    if mode == "sanity":
        s = cfg["dev_sanity"]
        model = DecoderLocalizer(
            s["name_or_path"],
            questions,
            retriever,
            revision=s["revision"],
            windows_per_category=s["windows_per_category"],
            max_new_tokens=s["max_new_tokens"],
        )
        rows = []
        for c in val[: s["contracts"]]:
            t0 = time.perf_counter()
            preds = model.predict(c, s["categories"])
            for cat in s["categories"]:
                gold = [g.text[:120] for g in c.gold_for(cat)]
                rows.append(
                    {
                        "contract_id": c.contract_id,
                        "category": cat,
                        "gold": gold,
                        "predicted": [
                            {"text": p.text[:120], "score": round(p.score, 3)}
                            for p in preds[cat][:3]
                        ],
                    }
                )
            print(f"{c.contract_id}: {time.perf_counter() - t0:.0f}s")
        out = {
            "note": "Zero-shot qualitative sanity check on validation; NOT a result.",
            "model": model.describe(),
            "stats": model.stats,
            "rows": rows,
        }
        _write(resolve("outputs") / "track_a_sanity" / "sanity.json", out)
        print(json.dumps(out, indent=2)[:4000])
        return 0

    cats = (
        head if mode == "smoke" else (head if cfg["data"]["categories"] == "head10" else categories)
    )
    if mode in ("smoke", "train"):
        if mode == "smoke":
            s = cfg["smoke"]
            model_name, revision = s["name_or_path"], s["revision"]
            train_c, val, test = (
                train_c[: s["train_contracts"]],
                val[: s["eval_contracts"]],
                test[: s["eval_contracts"]],
            )
            cfg["training"]["max_seq_length"] = s["max_seq_length"]
            cfg["training"]["grad_accumulation"] = s["grad_accumulation"]
            max_examples, max_steps, name = s["max_examples"], s["max_steps"], f"smoke_{name}"
        else:
            model_name, revision = m["name_or_path"], m["revision"]
            max_examples, max_steps = cfg["data"]["max_examples"], None
        examples, stats = build_examples(
            train_c,
            questions,
            retriever,
            cats,
            cfg["data"]["negative_ratio"],
            cfg["seed"],
            max_examples,
        )
        print("examples:", stats.__dict__, "kept", len(examples))
        out_dir = str(resolve(cfg["paths"]["checkpoints_dir"]) / name)
        adapter, tstats = train(
            cfg, examples, out_dir, model_name, revision, max_steps, resume=args.resume
        )
        _write(
            resolve(cfg["paths"]["reports_dir"]) / "results" / name / "training_data.json",
            {
                "build": stats.__dict__,
                "train": tstats,
                "recall_note": "gold spans in examples / gold spans",
            },
        )
        if mode == "train":
            print("adapter saved to", adapter)
            return 0
        args.adapter = adapter

    if mode in ("smoke", "eval"):
        smoke = mode == "smoke"
        s = cfg["smoke"]
        model = DecoderLocalizer(
            s["name_or_path"] if smoke else m["name_or_path"],
            questions,
            retriever,
            revision=s["revision"] if smoke else m["revision"],
            adapter_dir=args.adapter,
            windows_per_category=s["windows_per_category"]
            if smoke
            else rcfg["windows_per_category"],
            max_new_tokens=s["max_new_tokens"] if smoke else cfg["inference"]["max_new_tokens"],
            quantization=None if smoke else m["quantization"],
            name=name,
        )
        k = model.windows_per_category
        recall = {
            sp: window_recall(retriever, cs, cats, k)
            for sp, cs in (("validation", val), ("test", test))
        }
        res = evaluate_model(
            cfg,
            model,
            name,
            {"validation": val, "test": test},
            cats,
            head,
            n_boot=0 if smoke else None,
            notes=("SMOKE TEST - tiny random model, numbers are meaningless. " if smoke else "")
            + f"Retrieval top-{k} windows; window recall {recall}.",
        )
        dec = _decisions(cfg, name, model, val, test, cats)
        print(
            name,
            json.dumps(
                {
                    "test_head10": res["splits"]["test"]["head10"],
                    "decoder_stats": model.stats,
                    "window_recall": recall,
                    "decisions": dec["test"],
                },
                indent=2,
                default=str,
            ),
        )
        return 0
    raise SystemExit(f"unknown mode {mode} for track_a")


def track_b(mode: str, args) -> int:
    from legalsum.baselines.encoder_qa import EncoderQALocalizer

    cfg = load_config(CONFIGS_DIR / "tracks" / "track_b_hybrid.yaml")
    categories, questions, head = load_categories(cfg)
    loc = cfg["locator"]
    if args.adapter is None:
        from legalsum.baselines.checkpoints import ensure_locator_checkpoint

        ensure_locator_checkpoint(loc)
    model = EncoderQALocalizer(
        str(resolve(args.adapter or loc["checkpoint"])),
        questions,
        max_seq_length=loc["max_seq_length"],
        doc_stride=loc["doc_stride"],
        n_best=loc["n_best"],
        max_query_tokens=loc["max_query_tokens"],
        batch_size=loc["batch_size"],
        name=cfg["run"]["name"],
    )
    val, test = load_split(cfg, "validation"), load_split(cfg, "test")
    if mode == "smoke":
        s = cfg["smoke"]
        from legalsum.models.review import DecisionThresholds

        th = DecisionThresholds(0.5, 0.1, 0.0, 0.0, 0.0, 0.0)  # placeholder for a smoke run
        reviewer = ClauseReviewer(
            model,
            th,
            cfg["policy"]["not_legal_advice_notice"],
            model.describe() | {"thresholds": "smoke placeholder"},
        )
        t0 = time.perf_counter()
        review = reviewer.review(val[0], s["categories"])
        out = resolve("outputs") / "track_b_smoke" / f"{val[0].contract_id}_review.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(review.model_dump_json(indent=2), "utf-8")
        print(f"{time.perf_counter() - t0:.0f}s; windows {model.stats['windows']}; wrote {out}")
        print(review.model_dump_json(indent=2)[:3000])
        return 0
    if mode == "eval":
        name = cfg["run"]["name"]
        res = evaluate_model(
            cfg,
            model,
            name,
            {"validation": val, "test": test},
            categories,
            head,
            notes="Track B locator; thresholds from validation (see D-017).",
        )
        dec = _decisions(cfg, name, model, val, test, categories)
        print(
            json.dumps(
                {"test_head10": res["splits"]["test"]["head10"], "decisions": dec["test"]}, indent=2
            )
        )
        return 0
    raise SystemExit(f"unknown mode {mode} for track_b")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("track", choices=["track_a", "track_b"])
    parser.add_argument("mode", choices=["smoke", "sanity", "train", "eval"])
    parser.add_argument("--adapter", default=None, help="trained adapter / checkpoint directory")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    return (track_a if args.track == "track_a" else track_b)(args.mode, args)


if __name__ == "__main__":
    raise SystemExit(main())
