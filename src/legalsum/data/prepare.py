"""Phase 2 data preparation: archive -> validated corpus -> normalised, windowed, split.

Outputs
- ``data/processed/{contracts,annotations,windows}.jsonl`` (git-ignored; contain contract text)
- ``data/manifests/{split_manifest,near_duplicates,categories}.json`` + ``SHA256SUMS``
  (committed; titles, hashes and counts only)
- one MLflow run in experiment ``<tracking.experiment>-data``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from legalsum.config import config_hash, load_config
from legalsum.data.cuad import CuadCorpus, load_corpus
from legalsum.data.download import ensure_archive
from legalsum.data.normalise import NORMALISER_VERSION, normalise
from legalsum.data.splits import cross_split_pairs, near_duplicate_pairs, validation_split
from legalsum.data.windows import containing_windows, make_windows
from legalsum.paths import CONFIGS_DIR, resolve


class AlignmentError(RuntimeError):
    pass


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def _dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checksums(manifests: Path) -> dict[str, str]:
    """(Re)write ``SHA256SUMS`` over every JSON manifest in the directory."""
    sums = {p.name: _sha256(p) for p in sorted(manifests.glob("*.json"))}
    with (manifests / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{h}  {name}\n" for name, h in sums.items())
    return sums


def prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    ds, pre = cfg["dataset"], cfg["preprocessing"]
    corpus: CuadCorpus = load_corpus(ensure_archive(cfg), ds)

    # --- normalise + align every gold span, asserting the exact round trip ---------------
    norms = {c.contract_id: normalise(c.text) for c in corpus.contracts}
    win_cfg = pre["window"]
    windows = {
        cid: make_windows(len(n.text), win_cfg["size"], win_cfg["stride"])
        for cid, n in norms.items()
    }
    ann_rows, failures, uncontained = [], [], 0
    for i, a in enumerate(corpus.annotations):
        n = norms[a.contract_id]
        ns, ne = n.to_normalised(a.start, a.end)
        if n.to_original(ns, ne) != (a.start, a.end):
            failures.append(f"{a.contract_id}/{a.category}@{a.start}")
        inside = containing_windows(windows[a.contract_id], ns, ne)
        uncontained += not inside
        ann_rows.append(
            {
                "annotation_id": f"{a.contract_id}_a{i:05d}",
                "contract_id": a.contract_id,
                "category": a.category,
                "start": a.start,
                "end": a.end,
                "norm_start": ns,
                "norm_end": ne,
                "text": a.text,
                "windows": inside,
            }
        )
    if failures:
        raise AlignmentError(f"{len(failures)} spans fail the offset round trip: {failures[:10]}")

    # --- leakage check and derived validation split ----------------------------------------
    nd = pre["near_duplicate"]
    pairs = near_duplicate_pairs(
        {cid: n.text for cid, n in norms.items()},
        shingle_words=nd["shingle_words"],
        num_perm=nd["num_perm"],
        candidate_threshold=nd["candidate_threshold"],
    )
    official = {c.contract_id: c.split for c in corpus.contracts}
    leaks = cross_split_pairs(pairs, official, nd["jaccard_threshold"])
    train_ids = [cid for cid, s in official.items() if s == "train"]
    val_ids = validation_split(
        train_ids,
        pairs,
        nd["jaccard_threshold"],
        cfg["split"]["validation_fraction"],
        cfg["split"]["validation_seed"],
    )
    split = {cid: ("validation" if cid in val_ids else s) for cid, s in official.items()}
    leaky_test = sorted({x for p in leaks for x in (p.a, p.b) if official[x] == "test"})
    # Below the leakage threshold but still similar: excluded in a sensitivity analysis.
    borderline_test = sorted(
        {x for p in cross_split_pairs(pairs, official, 0.0) for x in (p.a, p.b)}
        - set(train_ids)
        - set(leaky_test)
    )

    # --- write processed data (git-ignored) ----------------------------------------------
    processed = resolve(cfg["paths"]["processed_dir"])
    _dump_jsonl(
        processed / "contracts.jsonl",
        [
            {
                "contract_id": c.contract_id,
                "title": c.title,
                "official_split": c.split,
                "split": split[c.contract_id],
                "text": c.text,
                "sha256": c.sha256,
                "norm_sha256": hashlib.sha256(
                    norms[c.contract_id].text.encode("utf-8")
                ).hexdigest(),
                "norm_chars": len(norms[c.contract_id].text),
            }
            for c in corpus.contracts
        ],
    )
    _dump_jsonl(processed / "annotations.jsonl", ann_rows)
    _dump_jsonl(
        processed / "windows.jsonl",
        [
            {"contract_id": cid, "window": k, "norm_start": s, "norm_end": e}
            for cid, ws in windows.items()
            for k, (s, e) in enumerate(ws)
        ],
    )

    # --- write manifests (committed) ---------------------------------------------------------
    manifests = resolve(cfg["paths"]["manifests_dir"])
    counts = Counter(split.values())
    _dump_json(
        manifests / "split_manifest.json",
        {
            "dataset": {k: ds[k] for k in ("name", "version", "licence", "source_commit")},
            "archive_sha256": ds["archive_sha256"],
            "normaliser_version": NORMALISER_VERSION,
            "validation": {
                "fraction": cfg["split"]["validation_fraction"],
                "seed": cfg["split"]["validation_seed"],
                "grouping": f"near-duplicate clusters, jaccard >= {nd['jaccard_threshold']}",
            },
            "counts": dict(sorted(counts.items())),
            "contracts": [
                {
                    "contract_id": c.contract_id,
                    "title": c.title,
                    "official_split": c.split,
                    "split": split[c.contract_id],
                    "sha256": c.sha256,
                    "chars": len(c.text),
                }
                for c in corpus.contracts
            ],
        },
    )
    _dump_json(
        manifests / "near_duplicates.json",
        {
            "method": f"MinHash-LSH candidates, exact Jaccard on word {nd['shingle_words']}-grams",
            "reported_threshold": nd["candidate_threshold"],
            "leakage_threshold": nd["jaccard_threshold"],
            "pairs": [
                {
                    "a": p.a,
                    "b": p.b,
                    "jaccard": round(p.jaccard, 4),
                    "splits": [split[p.a], split[p.b]],
                }
                for p in sorted(pairs, key=lambda p: (-p.jaccard, p.a, p.b))
            ],
            "cross_official_split_pairs": len(leaks),
            "test_contracts_with_train_near_duplicate": leaky_test,
            "test_contracts_with_train_neighbour_below_leakage_threshold": borderline_test,
        },
    )
    _dump_json(
        manifests / "categories.json",
        {"categories": corpus.categories, "questions": corpus.questions},
    )
    sums = write_checksums(manifests)

    summary = {
        "contracts": len(corpus.contracts),
        "annotations": len(ann_rows),
        "categories": len(corpus.categories),
        "split_counts": dict(sorted(counts.items())),
        "roundtrip_failures": len(failures),
        "annotations_not_in_any_window": uncontained,
        "near_duplicate_pairs_reported": len(pairs),
        "cross_split_leak_pairs": len(leaks),
        "leaky_test_contracts": len(leaky_test),
        "split_manifest_sha256": sums["split_manifest.json"],
        "config_sha256": config_hash(cfg),
    }
    _log_mlflow(cfg, summary)
    return summary


def _log_mlflow(cfg: dict[str, Any], summary: dict[str, Any]) -> None:
    import mlflow

    from legalsum.env_report import collect
    from legalsum.tracking import start_run

    env = collect()
    with start_run(cfg, "data", "prepare_cuad"):
        mlflow.set_tags(
            {
                "stage": "data_prep",
                "git_commit": env["git_commit"] or "none",
                "git_dirty": str(env["git_dirty"]),
                "archive_sha256": cfg["dataset"]["archive_sha256"],
                "split_manifest_sha256": summary["split_manifest_sha256"],
                "normaliser_version": NORMALISER_VERSION,
            }
        )
        mlflow.log_params(
            {
                "config_sha256": summary["config_sha256"],
                "window_size": cfg["preprocessing"]["window"]["size"],
                "window_stride": cfg["preprocessing"]["window"]["stride"],
                "validation_seed": cfg["split"]["validation_seed"],
            }
        )
        mlflow.log_metrics(
            {
                k: v
                for k, v in summary.items()
                if isinstance(v, int | float) and k != "config_sha256"
            }
        )
        mlflow.log_dict(cfg, "resolved_config.json")
        mlflow.log_dict(env, "environment.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "data.yaml"))
    args = parser.parse_args(argv)
    summary = prepare(load_config(args.config))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
