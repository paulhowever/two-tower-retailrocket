"""Render protocol reports to markdown / CSV for docs and MLflow artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def comparison_to_markdown(table: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Render the model-comparison DataFrame as a markdown table."""
    formatted = table.copy()
    for col in formatted.columns:
        formatted[col] = formatted[col].map(lambda v: float_fmt.format(v) if pd.notna(v) else "—")
    return formatted.to_markdown()


def save_comparison(
    table: pd.DataFrame, reports_dir: str | Path, stem: str = "comparison"
) -> dict[str, Path]:
    """Persist the comparison table as both CSV and markdown; return the written paths."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"{stem}.csv"
    md_path = reports_dir / f"{stem}.md"
    table.to_csv(csv_path)
    md_path.write_text(comparison_to_markdown(table) + "\n")
    return {"csv": csv_path, "markdown": md_path}


def per_slice_frame(per_slice: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Turn a report's per-slice dict into a tidy DataFrame indexed by slice name."""
    return pd.DataFrame(per_slice).T
