"""Numbers on the pages come from the committed report files."""

import re
from pathlib import Path

import pandas as pd
import pytest

from twotower.docs import PAGES, render

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports" / "retailrocket"
LABELS = {
    "Popularity": "popularity",
    "Co-visitation": "covisitation",
    "ALS": "als",
    "Two-tower (mean of 3 seeds)": "two_tower",
}


def _table(page: str, first_header: str) -> dict[str, dict[str, str]]:
    """Parse the first markdown table whose header starts with ``first_header``."""
    lines = (ROOT / page).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_header} |"))
    split = [[c.strip(" *") for c in line.strip("|").split("|")] for line in lines[start:]]
    header, rows = split[0], split[2:]
    return {row[0]: dict(zip(header, row, strict=True)) for row in rows[: len(LABELS)]}


@pytest.mark.parametrize("page", ["README.md", "docs/results.md"])
def test_model_table_equals_comparison_csv(page):
    report = pd.read_csv(REPORTS / "comparison.csv", index_col="model")
    table = _table(page, "Model")
    assert set(table) == set(LABELS)
    for label, model in LABELS.items():
        for header, column in (("Recall@100", "recall@100"), ("NDCG@10", "ndcg@10")):
            assert table[label][header].split()[0] == f"{report.loc[model, column]:.4f}"


@pytest.mark.parametrize("page", PAGES)
def test_generated_blocks_are_up_to_date(page):
    text = (ROOT / page).read_text()
    assert render(text, REPORTS) == text, "run `make docs`"


def _report_values() -> list[float]:
    values = []
    for path in REPORTS.glob("*.csv"):
        cells = pd.read_csv(path).to_numpy().ravel()
        values += list(pd.to_numeric(pd.Series(cells), errors="coerce").dropna())
    return values


@pytest.mark.parametrize("page", PAGES)
def test_measured_numbers_in_the_text_are_in_the_report(page):
    """Decimals, percentages and thousands outside the generated blocks."""
    text = (ROOT / page).read_text()
    text = re.sub(r"<!-- generated.*?<!-- end -->", "", text, flags=re.S)
    text = re.sub(r"\(https?://[^)]*\)|```.*?```|`[^`]*`|CC BY\S* [\d.]+", "", text, flags=re.S)
    text = re.sub(r"95%(?= (bootstrap )?intervals?)", "", text)  # a confidence level, not a result
    values = _report_values()
    for number, percent in re.findall(r"(?<![\w.])(\d+(?:,\d{3})+|\d+\.\d+|\d+(?=%))(%?)", text):
        digits = len(number.partition(".")[2])
        scale = 100 if percent else 1
        found = any(round(abs(v) * scale, digits) == float(number.replace(",", "")) for v in values)
        assert found, f"{number}{percent} in {page} is not in any report file"
