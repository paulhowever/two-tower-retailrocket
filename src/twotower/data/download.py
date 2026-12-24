"""RetailRocket download + normalization to the common event schema.

The dataset (``retailrocket/ecommerce-dataset`` on Kaggle) ships three files:
``events.csv`` (timestamp, visitorid, event, itemid, transactionid),
``item_properties_part{1,2}.csv`` (timestamp, itemid, property, value), and
``category_tree.csv`` (not used here). Events become ``[user_id, item_id, ts, event]``; item
categories come from the ``categoryid`` property.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd


def ensure_retailrocket(raw_dir: str | Path, kaggle_dataset: str) -> Path:
    """Download + unzip the dataset into ``raw_dir`` unless ``events.csv`` is already there.

    Requires Kaggle API credentials (``~/.kaggle/kaggle.json`` or ``KAGGLE_*`` env vars).
    Raises a clear, actionable error if credentials or the CLI are missing.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if (raw_dir / "events.csv").exists():
        return raw_dir
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", kaggle_dataset, "-p", str(raw_dir), "--unzip"],
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Could not download RetailRocket via the Kaggle CLI. Install `kaggle`, place "
            "your API token at ~/.kaggle/kaggle.json, or run `make smoke` to use synthetic "
            f"data instead. Original error: {exc}"
        ) from exc
    return raw_dir


def load_events(raw_dir: str | Path) -> pd.DataFrame:
    """Load and normalize RetailRocket events to ``[user_id, item_id, ts, event]``."""
    raw_dir = Path(raw_dir)
    events = pd.read_csv(raw_dir / "events.csv")
    return events.rename(columns={"visitorid": "user_id", "itemid": "item_id", "timestamp": "ts"})[
        ["user_id", "item_id", "ts", "event"]
    ]


def load_item_categories(raw_dir: str | Path) -> pd.DataFrame:
    """Return every ``categoryid`` record as ``[item_id, ts, category_id]``.

    The files hold weekly snapshots, so an item can change category; the caller decides up to which
    moment the records may be used. Read in chunks: the two files are about 900 MB.
    """
    frames = []
    for part in ("item_properties_part1.csv", "item_properties_part2.csv"):
        for chunk in pd.read_csv(Path(raw_dir) / part, chunksize=1_000_000):
            frames.append(chunk[chunk["property"] == "categoryid"])
    records = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        {
            "item_id": records["itemid"].astype("int64"),
            "ts": records["timestamp"].astype("int64"),
            "category_id": records["value"].astype("int64"),
        }
    )
