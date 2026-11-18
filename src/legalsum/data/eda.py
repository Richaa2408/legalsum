"""Exploratory data analysis and head-10 category selection.

Head-10 selection uses OFFICIAL TRAIN contracts only (train + derived validation); the test
partition is counted for reporting but never influences the choice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from legalsum.config import load_config
from legalsum.data.prepare import _dump_json, write_checksums
from legalsum.paths import CONFIGS_DIR, resolve

# Light-mode reference palette (dataviz skill): one accent for the gated set, neutral otherwise.
ACCENT, NEUTRAL, INK, INK_2, SURFACE, GRID = (
    "#2a78d6",
    "#b9b8b3",
    "#0b0b0b",
    "#52514e",
    "#fcfcfb",
    "#e6e5e1",
)
APPROX_CHARS_PER_TOKEN = 4  # rough English BPE ratio, used only for a truncation estimate
TRUNCATION_TOKENS = 4096


def load_processed(processed: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    contracts = pd.read_json(processed / "contracts.jsonl", lines=True)
    anns = pd.read_json(processed / "annotations.jsonl", lines=True)
    anns = anns.merge(
        contracts[["contract_id", "official_split", "split", "norm_chars"]], on="contract_id"
    )
    anns["norm_len"] = anns["norm_end"] - anns["norm_start"]
    anns["rel_position"] = anns["norm_start"] / anns["norm_chars"]
    return contracts, anns


def category_table(contracts: pd.DataFrame, anns: pd.DataFrame, categories: list[str]):
    n = contracts["official_split"].value_counts()
    rows = []
    for cat in categories:
        a = anns[anns["category"] == cat]
        tr, te = a[a["official_split"] == "train"], a[a["official_split"] == "test"]
        rows.append(
            {
                "category": cat,
                "train_contracts": tr["contract_id"].nunique(),
                "train_contract_rate": round(tr["contract_id"].nunique() / n["train"], 4),
                "train_annotations": len(tr),
                "test_contracts": te["contract_id"].nunique(),
                "test_annotations": len(te),
                "median_span_chars": int(a["norm_len"].median()) if len(a) else 0,
                "p90_span_chars": int(a["norm_len"].quantile(0.9)) if len(a) else 0,
                "median_rel_position": round(float(a["rel_position"].median()), 3)
                if len(a)
                else None,
                "share_beyond_4096_tokens": round(
                    float((a["norm_start"] > TRUNCATION_TOKENS * APPROX_CHARS_PER_TOKEN).mean()),
                    3,
                )
                if len(a)
                else None,
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["train_contracts", "train_annotations", "category"], ascending=[False, False, True]
    )
    table.insert(0, "rank", range(1, len(table) + 1))
    return table.reset_index(drop=True)


def select_head(table: pd.DataFrame, k: int, min_test: int) -> dict[str, Any]:
    head = table.head(k)
    return {
        "k": k,
        "selection": "top-k categories by number of official-train contracts with >= 1 span; "
        "ties by train span count then name. Test counts not used.",
        "categories": head["category"].tolist(),
        "train_contracts": head["train_contracts"].tolist(),
        "boundary": {
            "rank_k_train_contracts": int(table.iloc[k - 1]["train_contracts"]),
            "rank_k_plus_1": table.iloc[k]["category"],
            "rank_k_plus_1_train_contracts": int(table.iloc[k]["train_contracts"]),
        },
        "min_test_contracts_for_gating": min_test,
        "below_min_test_contracts": head.loc[
            head["test_contracts"] < min_test, "category"
        ].tolist(),
    }


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_all(table: pd.DataFrame, contracts: pd.DataFrame, anns: pd.DataFrame, head, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2})
    in_head = table["category"].isin(head["categories"])
    order = table["category"][::-1]
    colours = [ACCENT if c in head["categories"] else NEUTRAL for c in order]
    legend = [Patch(color=ACCENT, label="Head-10 (gated)"), Patch(color=NEUTRAL, label="Other")]

    # 1. Category frequency
    fig, ax = plt.subplots(figsize=(7.5, 9), facecolor=SURFACE)
    ax.barh(order, table["train_contract_rate"][::-1] * 100, color=colours, height=0.7)
    _style(ax)
    ax.set_xlabel("Official-train contracts containing the category (%)")
    ax.set_title("CUAD category frequency (official train, n=408)", loc="left", color=INK)
    ax.legend(handles=legend, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "category_frequency.png", dpi=150)
    plt.close(fig)

    # 2. Contract length
    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=SURFACE)
    ax.hist(contracts["norm_chars"] / 1000, bins=50, color=ACCENT, edgecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    limit = TRUNCATION_TOKENS * APPROX_CHARS_PER_TOKEN / 1000
    ax.axvline(limit, color=INK_2, linestyle="--", linewidth=1)
    ax.text(limit, ax.get_ylim()[1] * 0.92, "  ~4,096 tokens", color=INK_2, fontsize=8)
    ax.set_xlabel("Normalised contract length (thousand characters)")
    ax.set_ylabel("Contracts")
    ax.set_title("Contract length, all 510 contracts", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "contract_length.png", dpi=150)
    plt.close(fig)

    # 3/4. Span length and position per category (box plots, ranked like figure 1)
    for col, fname, xlabel, title, logx in (
        (
            "norm_len",
            "span_length.png",
            "Span length (characters, log scale)",
            "Annotated span length by category",
            True,
        ),
        (
            "rel_position",
            "clause_position.png",
            "Relative start position in contract (0 = start)",
            "Where annotated spans start, by category",
            False,
        ),
    ):
        fig, ax = plt.subplots(figsize=(7.5, 9), facecolor=SURFACE)
        data = [anns.loc[anns["category"] == c, col].to_numpy() for c in order]
        bp = ax.boxplot(
            data,
            orientation="horizontal",
            tick_labels=list(order),
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 1.2},
            whiskerprops={"color": INK_2},
            capprops={"color": INK_2},
        )
        for patch, colour in zip(bp["boxes"], colours, strict=True):
            patch.set(facecolor=colour, edgecolor=SURFACE)
        _style(ax)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", color=INK)
        ax.legend(
            handles=legend,
            frameon=True,
            facecolor=SURFACE,
            edgecolor=SURFACE,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.0),
        )
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
    return int(in_head.sum())


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_report(summary: dict[str, Any], table: pd.DataFrame, head, out: Path) -> None:
    s = summary
    md = f"""# CUAD v1 — exploratory data analysis

Generated by `python -m legalsum.data.eda` from `data/processed/` (normaliser v{s["normaliser_version"]},
split manifest `{s["split_manifest_sha256"][:12]}…`). Every number below is computed by that
script; nothing is hand-entered.

## Corpus

| | value |
|---|---|
| Contracts | {s["contracts"]} (train {s["split_counts"]["train"]}, validation {s["split_counts"]["validation"]}, test {s["split_counts"]["test"]}) |
| Annotated spans | {s["annotations"]} |
| Categories | {s["categories"]} |
| Contracts with no annotation in a category (contract x category cells empty) | {s["empty_cell_rate"]:.1%} |
| Normalised contract length, median / p90 / max (chars) | {s["len_median"]:,} / {s["len_p90"]:,} / {s["len_max"]:,} |
| Contracts longer than ~4,096 tokens (≈{TRUNCATION_TOKENS * APPROX_CHARS_PER_TOKEN:,} chars) | {s["share_contracts_over_4096"]:.1%} |
| Spans starting beyond ~4,096 tokens | {s["share_spans_over_4096"]:.1%} |
| Spans longer than the window overlap ({s["window_overlap"]} chars) | {s["spans_longer_than_overlap"]} |
| Spans not fully inside any window | {s["spans_not_in_any_window"]} |

The 4,096-token figures use an approximate {APPROX_CHARS_PER_TOKEN} characters per token; they
size the truncation problem, they are not tokenizer-exact.

## Head-10 (gated) categories

Selected by {head["selection"]}

{_md_table(table.head(head["k"])[["rank", "category", "train_contracts", "train_contract_rate", "test_contracts", "test_annotations"]])}

Boundary: rank {head["k"]} has {head["boundary"]["rank_k_train_contracts"]} train contracts;
rank {head["k"] + 1} (*{head["boundary"]["rank_k_plus_1"]}*) has
{head["boundary"]["rank_k_plus_1_train_contracts"]}. Head-10 categories with fewer than
{head["min_test_contracts_for_gating"]} test contracts: {head["below_min_test_contracts"] or "none"}.

## All categories

{_md_table(table)}

## Figures

- `category_frequency.png` — share of train contracts containing each category
- `contract_length.png` — length distribution with the ~4,096-token mark
- `span_length.png` — span length per category (log scale, outliers hidden)
- `clause_position.png` — relative start position per category (outliers hidden)

## Observations to carry forward

These are read from the tables above and should be re-checked if the data or normaliser change.

1. Frequency is highly skewed: see the gap between the head-10 and the tail in
   `category_frequency.png`. Tail categories are reported descriptively, not gated.
2. Long contracts are common, so truncation would systematically miss late spans; windowing
   with overlap is required (see the per-category `share_beyond_4096_tokens` column).
3. Some spans exceed the window overlap and are cut by every window; Phase 3 evaluation must
   merge predictions across adjacent windows rather than score windows independently.
"""
    (out / "README.md").write_text(md, encoding="utf-8", newline="\n")


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    processed = resolve(cfg["paths"]["processed_dir"])
    manifests = resolve(cfg["paths"]["manifests_dir"])
    out = resolve(cfg["paths"]["reports_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    categories = json.loads((manifests / "categories.json").read_text("utf-8"))["categories"]
    split_manifest = json.loads((manifests / "split_manifest.json").read_text("utf-8"))

    contracts, anns = load_processed(processed)
    table = category_table(contracts, anns, categories)
    eda_cfg = cfg["eda"]
    head = select_head(table, eda_cfg["head_k"], eda_cfg["min_instances_for_gating"])
    table.to_csv(out / "category_frequency.csv", index=False, lineterminator="\n")
    _dump_json(manifests / "head10.json", head)
    write_checksums(manifests)

    win = cfg["preprocessing"]["window"]
    limit = TRUNCATION_TOKENS * APPROX_CHARS_PER_TOKEN
    cells = len(contracts) * len(categories)
    summary = {
        "normaliser_version": split_manifest["normaliser_version"],
        "split_manifest_sha256": next(
            line.split()[0]
            for line in (manifests / "SHA256SUMS").read_text("utf-8").splitlines()
            if line.endswith("split_manifest.json")
        ),
        "contracts": len(contracts),
        "split_counts": contracts["split"].value_counts().sort_index().to_dict(),
        "annotations": len(anns),
        "categories": len(categories),
        "empty_cell_rate": 1 - anns[["contract_id", "category"]].drop_duplicates().shape[0] / cells,
        "len_median": int(contracts["norm_chars"].median()),
        "len_p90": int(contracts["norm_chars"].quantile(0.9)),
        "len_max": int(contracts["norm_chars"].max()),
        "share_contracts_over_4096": float((contracts["norm_chars"] > limit).mean()),
        "share_spans_over_4096": float((anns["norm_start"] > limit).mean()),
        "window_overlap": win["size"] - win["stride"],
        "spans_longer_than_overlap": int((anns["norm_len"] > win["size"] - win["stride"]).sum()),
        "spans_not_in_any_window": int((anns["windows"].str.len() == 0).sum()),
        "head10": head["categories"],
    }
    plot_all(table, contracts, anns, head, out)
    write_report(summary, table, head, out)
    _dump_json(out / "eda_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIGS_DIR / "data.yaml"))
    args = parser.parse_args(argv)
    print(json.dumps(run(load_config(args.config)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
