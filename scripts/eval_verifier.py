"""Measure the verification layer on a labelled set built from VALIDATION gold spans.

Faithful hypotheses (label: supported)
  verbatim   first sentence of the gold span
  templated  "Under this clause, " + that sentence (lower-cased first letter)
Defective hypotheses (label: unsupported), each only if the perturbation changed the text
  number      a number in the sentence changed
  negation    "not" inserted after the first modal / auxiliary verb
  modal       shall/must <-> may
  state       a US state name replaced by another
  citation    the faithful sentence paired with a different contract's span of the same category

Reports false-positive rate (faithful flagged), detection rate per type (= routing recall on
known-bad output, NFR-4), separately for NLI only, deterministic checks only, and combined, and
an entailment-threshold sweep. Caveat recorded with the results: the deterministic checks target
these perturbation types by design, so their detection here is optimistic; NLI-only and the
"citation" type are the less circular numbers. Nothing here uses the test split.

Usage: python scripts/eval_verifier.py [--max-spans 200]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time

import numpy as np
import pandas as pd

from legalsum.config import config_hash, load_config
from legalsum.data.store import load_split
from legalsum.env_report import collect
from legalsum.paths import CONFIGS_DIR, resolve
from legalsum.summarise.generator import ExtractiveSummariser
from legalsum.tracking import manifest_sha256, start_run
from legalsum.verify.checks import run_checks
from legalsum.verify.nli import NLIVerifier

STATES = [
    "New York",
    "Delaware",
    "California",
    "Texas",
    "Ohio",
    "Florida",
    "Illinois",
    "Nevada",
    "Georgia",
    "Washington",
    "Massachusetts",
    "New Jersey",
    "Pennsylvania",
    "Michigan",
]
_AUX = re.compile(r"\b(shall|will|may|must|is|are|does|do)\b", re.I)
_NUMBER = re.compile(r"\b\d+\b")


def perturb(sentence: str, rng: random.Random) -> dict[str, str]:
    out = {}
    m = _NUMBER.search(sentence)
    if m:
        n = int(m.group(0))
        out["number"] = sentence[: m.start()] + str(n * 2 if n else 7) + sentence[m.end() :]
    m = _AUX.search(sentence)
    if m and not re.search(r"\b(not|no)\b", sentence[m.end() : m.end() + 6], re.I):
        out["negation"] = sentence[: m.end()] + " not" + sentence[m.end() :]
    if re.search(r"\b(shall|must)\b", sentence, re.I):
        out["modal"] = re.sub(r"\b(shall|must)\b", "may", sentence, count=1, flags=re.I)
    elif re.search(r"\bmay\b(?!\s+not)", sentence, re.I):
        out["modal"] = re.sub(r"\bmay\b(?!\s+not)", "shall", sentence, count=1, flags=re.I)
    for s in STATES:
        if s in sentence:
            out["state"] = sentence.replace(s, rng.choice([x for x in STATES if x != s]), 1)
            break
    return out


def build_items(contracts, max_spans: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    spans = [(c.contract_id, g) for c in contracts for g in c.gold if 40 <= len(g.text) <= 1500]
    rng.shuffle(spans)
    spans = spans[:max_spans]
    by_cat: dict[str, list] = {}
    for cid, g in spans:
        by_cat.setdefault(g.category, []).append((cid, g))
    extract = ExtractiveSummariser(max_chars=400)
    items = []
    for cid, g in spans:
        sent = extract.summarise(g.category, [g.text])[0].text
        base = {"contract_id": cid, "category": g.category, "evidence": g.text}
        items.append(base | {"type": "verbatim", "hypothesis": sent, "label": 1})
        items.append(
            base
            | {
                "type": "templated",
                "label": 1,
                "hypothesis": "Under this clause, " + sent[:1].lower() + sent[1:],
            }
        )
        for kind, text in perturb(sent, rng).items():
            if text != sent:
                items.append(base | {"type": kind, "hypothesis": text, "label": 0})
        others = [x for x in by_cat[g.category] if x[0] != cid]
        if others:
            ocid, og = rng.choice(others)
            items.append(
                base | {"type": "citation", "hypothesis": sent, "label": 0, "evidence": og.text}
            )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-spans", type=int, default=200)
    args = parser.parse_args()
    cfg = load_config(CONFIGS_DIR / "verify.yaml")
    vcfg = cfg["verifier"]
    val = load_split(cfg, "validation")
    items = build_items(val, args.max_spans, cfg["seed"])
    nli = NLIVerifier(
        vcfg["nli_model"], vcfg["revision"], entailment_threshold=vcfg["entailment_threshold"]
    )
    # Scores are cached per item so an interrupted run resumes instead of starting over.
    cache_path = resolve("outputs") / "verifier_validation" / f"nli_cache_{args.max_spans}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text("utf-8").splitlines():
            row = json.loads(line)
            key = (row["evidence_sha"], row["hypothesis"])
            cache[key] = (row["entailment"], row["contradiction"])
    t0 = time.perf_counter()
    computed = 0
    with cache_path.open("a", encoding="utf-8") as f:
        for k, it in enumerate(items, 1):
            key = (hashlib.sha256(it["evidence"].encode()).hexdigest(), it["hypothesis"])
            if key not in cache:
                cache[key] = nli.scores(it["evidence"], it["hypothesis"])
                row = {
                    "evidence_sha": key[0],
                    "hypothesis": key[1],
                    "entailment": cache[key][0],
                    "contradiction": cache[key][1],
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                computed += 1
            it["entailment"], it["contradiction"] = cache[key]
            it["check_flags"] = run_checks(it["hypothesis"], it["evidence"])
            if k % 25 == 0:
                rate = (time.perf_counter() - t0) / max(computed, 1)
                print(f"{k}/{len(items)} items ({computed} new, {rate:.1f}s each)", flush=True)
    seconds = time.perf_counter() - t0

    df = pd.DataFrame(items)
    t_e, t_c = vcfg["entailment_threshold"], vcfg.get("contradiction_threshold", 0.5)
    df["nli_flag"] = (df.entailment < t_e) | (df.contradiction >= t_c)
    df["check_flag"] = df.check_flags.str.len() > 0
    df["combined_flag"] = df.nli_flag | df.check_flag
    faithful, defective = df[df.label == 1], df[df.label == 0]

    def rates(flag: str) -> dict:
        return {
            "false_positive_rate": float(faithful[flag].mean()),
            "fpr_verbatim": float(faithful[faithful.type == "verbatim"][flag].mean()),
            "fpr_templated": float(faithful[faithful.type == "templated"][flag].mean()),
            "detection_rate": float(defective[flag].mean()),
            "detection_by_type": defective.groupby("type")[flag].mean().round(4).to_dict(),
        }

    sweep = []
    for t in np.round(np.arange(0.1, 1.0, 0.1), 2):
        fl = (df.entailment < t) | (df.contradiction >= t_c)
        sweep.append(
            {
                "entailment_threshold": float(t),
                "fpr": float(fl[df.label == 1].mean()),
                "detection": float(fl[df.label == 0].mean()),
            }
        )
    env = collect()
    results = {
        "split": "validation",
        "n_items": len(df),
        "n_faithful": len(faithful),
        "n_defective": len(defective),
        "items_by_type": df.type.value_counts().to_dict(),
        "thresholds": {"entailment": t_e, "contradiction": t_c},
        "nli_only": rates("nli_flag"),
        "checks_only": rates("check_flag"),
        "combined": rates("combined_flag"),
        "entailment_sweep_nli_only": sweep,
        "seconds_per_pair": seconds / max(nli.stats["pairs"], 1) if nli.stats["pairs"] else None,
        "max_spans": args.max_spans,
        "caveat": "Perturbations are synthetic and the deterministic checks target these types by "
        "design, so checks-only/combined detection is optimistic. Faithful hypotheses are "
        "verbatim or "
        "lightly templated, so false-positive rates are a lower bound for real paraphrases.",
        "lineage": {
            "git_commit": env["git_commit"],
            "git_dirty": env["git_dirty"],
            "config_sha256": config_hash(cfg),
            "split_manifest_sha256": manifest_sha256(cfg, "split_manifest.json"),
            "nli_model": vcfg["nli_model"],
            "nli_revision": vcfg["revision"],
        },
    }
    out = resolve(cfg["paths"]["reports_dir"]) / "results" / "verifier_validation"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["evidence"]).to_csv(out / "items.csv", index=False, lineterminator="\n")
    with start_run(cfg, "verification", "verifier_validation") as run:
        import mlflow

        results["mlflow_run_id"] = run.info.run_id
        mlflow.set_tags({k: str(v) for k, v in results["lineage"].items()})
        for scope in ("nli_only", "checks_only", "combined"):
            for m in ("false_positive_rate", "detection_rate"):
                mlflow.log_metric(f"{scope}.{m}", results[scope][m])
        (out / "metrics.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", "utf-8"
        )
        mlflow.log_artifacts(str(out))
    print(
        json.dumps(
            {
                k: results[k]
                for k in ("n_items", "items_by_type", "nli_only", "checks_only", "combined")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
