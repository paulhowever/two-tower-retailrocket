"""Rewrite the generated blocks of the pages from artifacts/reports/retailrocket."""

from pathlib import Path

from twotower.docs import PAGES, render

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for page in PAGES:
        path = ROOT / page
        path.write_text(render(path.read_text(), ROOT / "artifacts" / "reports" / "retailrocket"))
        print(f"[docs] {page}")
