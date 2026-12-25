"""Fill the generated blocks of the pages from the report tables.

The first reading of the test period (version 1) is in ``retailrocket``, everything of version 2 in
``retailrocket_v2`` next to it; the blocks of version 2 have names that start with ``v2``.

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


MODELS_V2 = MODELS | {
    "two_tower": "Two-tower v1 (mean of 3 seeds)",
    "two_tower_v2": "Two-tower v2 (mean of 3 seeds)",
    "hybrid": "Hybrid: two-tower v2 + ALS",
}
METRICS = {"recall@100": "Recall@100", "ndcg@10": "NDCG@10"}


def _short(model: str) -> str:
    return MODELS_V2[model].partition(" (")[0].partition(":")[0]


def _v2(reports: Path) -> Path:
    return reports.with_name(reports.name + "_v2")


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


def _comparison(reports: Path, models: dict[str, str] = MODELS) -> str:
    table = pd.read_csv(reports / "comparison.csv", index_col="model")
    columns = ["recall@10", "recall@20", "recall@50", "recall@100", "ndcg@10", "mrr@10"]
    lists = {"coverage@100": ".3f", "gini@100": ".3f", "popularity@10": ".0f"}
    lists["categories@10"] = ".2f"
    formats = dict.fromkeys(columns, ".4f") | lists
    titles = {c: c.capitalize() for c in formats} | {"ndcg@10": "NDCG@10", "mrr@10": "MRR@10"}
    rows = [
        [label, *(format(table.loc[model, c], f) for c, f in formats.items())]
        for model, label in models.items()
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


def _signed(value: float, low: float, high: float) -> str:
    return f"{value:+.4f} [{low:+.4f}, {high:+.4f}]"


def _v2_headline(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "intervals.csv").set_index(["model", "metric"])
    rows = []
    for model, label in MODELS_V2.items():
        cells = [table.loc[(model, metric)] for metric in METRICS]
        values = [f"{c['value']:.4f} [{c['low']:.4f}, {c['high']:.4f}]" for c in cells]
        columns = ["two_tower_v2 minus model", "difference low", "difference high"]
        difference = "—" if model == "two_tower_v2" else _signed(*cells[0][columns])
        rows.append([label, *values, difference])
    return _markdown(["Model", *METRICS.values(), "Two-tower v2 minus model, Recall@100"], rows)


def _v2_comparison(reports: Path) -> str:
    return _comparison(_v2(reports), MODELS_V2)


def _v2_differences(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "differences.csv", keep_default_na=False)
    rows = [
        [
            f"{_short(r['model'])} minus {_short(r['minus'])}",
            METRICS[r["metric"]],
            f"{r['grouping']}: {r['slice']}".removesuffix(": "),
            _signed(r["difference"], r["low"], r["high"]),
        ]
        for _, r in table.iterrows()
    ]
    return _markdown(["Difference", "Metric", "Sessions", "Value"], rows)


def _v2_slices(file: str):
    def block(reports: Path) -> str:
        table = pd.read_csv(_v2(reports) / file)
        models = [m for m in MODELS_V2 if m in table.columns and m != "popularity"]
        rows = [
            [r["grouping"], r["slice"], f"{r['sessions']:,}", *(f"{r[m]:.4f}" for m in models)]
            for _, r in table.iterrows()
        ]
        return _markdown(["Grouping", "Slice", "Sessions", *map(_short, models)], rows)

    return block


def _v2_overlap(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "overlap.csv", index_col="model")
    rows = [
        [_short(model), *(f"{share:.1%}" for share in row)]
        for model, row in zip(table.index, table.to_numpy(), strict=True)
    ]
    return _markdown(
        ["Two-tower v2 against", "Both", "Only v2", "Only this model", "Neither"], rows
    )


def _v2_seeds(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "seeds.csv")
    rows = [
        [_short(r["model"]), str(r["seed"]), f"{r['recall@100']:.4f}", f"{r['ndcg@10']:.4f}"]
        for _, r in table.iterrows()
    ]
    return _markdown(["Model", "Seed", *METRICS.values()], rows)


def _v2_tuning(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "tuning_two_tower.csv", keep_default_na=False)
    scores = [*METRICS, "rare", "middle", "frequent", "one item"]
    rows = []
    for _, r in table.iterrows():
        change = r["change"] or (f"seed {r['seed']}" if r["from"] else "version 1 as chosen")
        values = [f"{float(r[c]):.4f}" if r[c] != "" else r["status"] for c in scores]
        epoch = str(r["best_epoch"]).removesuffix(".0")
        rows.append([r["group"], r["run"], r["from"] or "—", change, epoch, *values])
    headers = ["Group", "Run", "Starts from", "Change", "Best epoch", *METRICS.values()]
    return _markdown([*headers, "5-19 events", "20-99", "100+", "One-item context"], rows)


def _v2_diagnosis(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "tuning_diagnosis.csv")
    rows = [
        [name, f"{value:,.0f}" if value > 1 else f"{value:.1%}"]
        for name, value in zip(table["quantity"], table["value"], strict=True)
    ]
    return _markdown(["Quantity", "Value"], rows)


def _v2_finalists(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "tuning_seeds.csv")
    rows = []
    for _, r in table.iterrows():
        cells = [r["candidate"], str(r["epoch"]), f"{r['recall@100']:.4f}"]
        cells += [f"{r['lowest']:.4f} to {r['highest']:.4f}", f"{r['ndcg@10']:.4f}"]
        rows.append([f"**{c}**" if r["best epoch"] else c for c in cells])
    return _markdown(["Finalist", "Epoch", "Recall@100", "Range over seeds", "NDCG@10"], rows)


def _v2_hybrid(reports: Path) -> str:
    table = pd.read_csv(_v2(reports) / "tuning_hybrid.csv")
    rows = []
    for _, r in table.iterrows():
        cells = [_short(r["partner"]), str(r["weight"]), *(f"{r[m]:.4f}" for m in METRICS)]
        rows.append([f"**{c}**" if r["selected"] else c for c in cells])
    return _markdown(["Partner", "Weight of the two-tower model", *METRICS.values()], rows)


BLOCKS = {
    "v2 headline": _v2_headline,
    "v2 comparison": _v2_comparison,
    "v2 differences": _v2_differences,
    "v2 slices": _v2_slices("slices.csv"),
    "v2 tuning slices": _v2_slices("tuning_slices.csv"),
    "v2 overlap": _v2_overlap,
    "v2 seeds": _v2_seeds,
    "v2 tuning": _v2_tuning,
    "v2 diagnosis": _v2_diagnosis,
    "v2 finalists": _v2_finalists,
    "v2 hybrid": _v2_hybrid,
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
