"""Fill the generated blocks of the pages from the report tables.

A block looks like ``<!-- generated: name -->`` ... ``<!-- end -->``; ``name`` is a key of BLOCKS.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PAGES = ["README.md", "docs/results.md", "MODEL_CARD.md"]
MODELS = {
    "popularity": "Popularity",
    "covisitation": "Co-visitation",
    "als": "ALS",
    "two_tower": "Two-tower (mean of 3 seeds)",
}


def _markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _headline(reports: Path) -> str:
    table = pd.read_csv(reports / "intervals.csv").set_index(["model", "metric"])

    def cell(model: str, metric: str) -> str:
        row = table.loc[(model, metric)]
        return f"{row['value']:.4f} [{row['low']:.4f}, {row['high']:.4f}]"

    def difference(model: str) -> str:
        if model == "two_tower":
            return "—"
        row = table.loc[(model, "recall@100")]
        low, high = row["difference low"], row["difference high"]
        return f"{row['two_tower minus model']:+.4f} [{low:+.4f}, {high:+.4f}]"

    rows = [
        [label, cell(model, "recall@100"), cell(model, "ndcg@10"), difference(model)]
        for model, label in MODELS.items()
    ]
    return _markdown(["Model", "Recall@100", "NDCG@10", "Two-tower minus model, Recall@100"], rows)


def _comparison(reports: Path) -> str:
    table = pd.read_csv(reports / "comparison.csv", index_col="model")
    columns = ["recall@10", "recall@20", "recall@50", "recall@100", "ndcg@10", "mrr@10"]
    lists = {"coverage@100": ".3f", "gini@100": ".3f", "popularity@10": ".0f"}
    lists["categories@10"] = ".2f"
    formats = dict.fromkeys(columns, ".4f") | lists
    titles = {c: c.capitalize() for c in formats} | {"ndcg@10": "NDCG@10", "mrr@10": "MRR@10"}
    rows = [
        [label, *(format(table.loc[model, c], f) for c, f in formats.items())]
        for model, label in MODELS.items()
    ]
    return _markdown(["Model", *titles.values()], rows)


def _slices(reports: Path) -> str:
    table = pd.read_csv(reports / "slices.csv")
    rows = [
        [r["grouping"], r["slice"], f"{r['sessions']:,}", *(f"{r[m]:.4f}" for m in MODELS)]
        for _, r in table.iterrows()
    ]
    headers = ["Grouping", "Slice", "Sessions", "Popularity", "Co-visitation", "ALS", "Two-tower"]
    return _markdown(headers, rows)


def _differences(reports: Path) -> str:
    table = pd.read_csv(reports / "slice_differences.csv", keep_default_na=False)
    titles = {"recall@100": "Recall@100", "ndcg@10": "NDCG@10"}
    rows = [
        [
            f"{MODELS[r['model']].partition(' (')[0]} minus {MODELS[r['minus']]}",
            titles[r["metric"]],
            f"{r['grouping']}: {r['slice']}".removesuffix(": "),
            f"{r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]",
        ]
        for _, r in table.iterrows()
    ]
    return _markdown(["Difference", "Metric", "Sessions", "Value"], rows)


def _overlap(reports: Path) -> str:
    table = pd.read_csv(reports / "overlap.csv", index_col="model")
    rows = [
        [MODELS[model], *(f"{share:.1%}" for share in row)]
        for model, row in zip(table.index, table.to_numpy(), strict=True)
    ]
    headers = ["Two-tower against", "Both", "Only two-tower", "Only this model", "Neither"]
    return _markdown(headers, rows)


def _seeds(reports: Path) -> str:
    table = pd.read_csv(reports / "seeds.csv")
    rows = [
        [str(r["seed"]), f"{r['recall@100']:.4f}", f"{r['ndcg@10']:.4f}"]
        for _, r in table.iterrows()
    ]
    return _markdown(["Seed", "Recall@100", "NDCG@10"], rows)


def _data(reports: Path) -> str:
    table = pd.read_csv(reports / "data_summary.csv")
    rows = [
        [name, f"{int(value):,}" if value.isdigit() else value]
        for name, value in zip(table["quantity"], table["value"].astype(str), strict=True)
    ]
    return _markdown(["Quantity", "Value"], rows)


def _tuning(family: str):
    def block(reports: Path) -> str:
        table = pd.read_csv(reports / f"tuning_{family}.csv", keep_default_na=False)
        rows = []
        for _, r in table.iterrows():
            cells = [
                f"{float(r[c]):.4f}" if c in ("recall@100", "ndcg@10") else str(r[c]) or "all"
                for c in table.columns[:-1]
            ]
            rows.append([f"**{c}**" if str(r["selected"]) == "True" else c for c in cells])
        titles = {"recall@100": "Recall@100", "ndcg@10": "NDCG@10"}
        return _markdown([titles.get(c, c) for c in table.columns[:-1]], rows)

    return block


BLOCKS = {
    "headline": _headline,
    "comparison": _comparison,
    "slices": _slices,
    "differences": _differences,
    "overlap": _overlap,
    "seeds": _seeds,
    "data": _data,
    **{f"tuning {f}": _tuning(f) for f in ("popularity", "covisitation", "als", "two_tower")},
}


def render(text: str, reports: Path) -> str:
    """Return ``text`` with every generated block rebuilt from the files in ``reports``."""

    def fill(match: re.Match) -> str:
        return f"{match[1]}\n{BLOCKS[match[2]](reports)}\n<!-- end -->"

    return re.sub(r"(<!-- generated: ([\w ]+) -->).*?<!-- end -->", fill, text, flags=re.S)
