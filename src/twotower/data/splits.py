"""Global temporal split + the ``UnifiedSplits`` contract.

The whole project is built around a single, frozen split artifact that every model
(baselines and the two-tower alike) is scored against — this is what makes the
"single comparison protocol" claim true in code rather than in prose.

Splitting follows current sequential-recommendation best practice (a *global temporal*
split on a wall-clock cutoff, not per-user leave-one-out, which leaks the future).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from twotower.data.vocab import PAD_IDX, Vocab


@dataclass
class UnifiedSplits:
    """Frozen train/val/test sessions over a shared vocabulary.

    Every session's ``item_seq`` / ``cat_seq`` are *encoded* item / category indices.
    For val and test the last item of each session is the held-out retrieval target;
    the preceding items are the query context.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    vocab: Vocab
    user_activity: dict[int, int]  # user_id -> number of train interactions (for cold-start slices)

    def save(self, processed_dir: str | Path) -> None:
        processed_dir = Path(processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        self.train.to_parquet(processed_dir / "train.parquet")
        self.val.to_parquet(processed_dir / "val.parquet")
        self.test.to_parquet(processed_dir / "test.parquet")
        self.vocab.save(processed_dir / "vocab")
        pd.Series(self.user_activity, name="train_interactions").to_frame().to_parquet(
            processed_dir / "user_activity.parquet"
        )

    @classmethod
    def load(cls, processed_dir: str | Path) -> UnifiedSplits:
        processed_dir = Path(processed_dir)
        activity = pd.read_parquet(processed_dir / "user_activity.parquet")["train_interactions"]
        return cls(
            train=pd.read_parquet(processed_dir / "train.parquet"),
            val=pd.read_parquet(processed_dir / "val.parquet"),
            test=pd.read_parquet(processed_dir / "test.parquet"),
            vocab=Vocab.load(processed_dir / "vocab"),
            user_activity={int(k): int(v) for k, v in activity.items()},
        )


def _assign_temporal_split(
    sessions: pd.DataFrame, val_fraction: float, test_fraction: float
) -> pd.DataFrame:
    """Label each session train/val/test by global ``last_ts`` quantile cutoffs."""
    sessions = sessions.sort_values("last_ts", kind="stable").reset_index(drop=True)
    val_cut = sessions["last_ts"].quantile(1.0 - val_fraction - test_fraction)
    test_cut = sessions["last_ts"].quantile(1.0 - test_fraction)
    split = np.where(
        sessions["last_ts"] <= val_cut,
        "train",
        np.where(sessions["last_ts"] <= test_cut, "val", "test"),
    )
    sessions = sessions.copy()
    sessions["split"] = split
    return sessions


def build_unified_splits(
    sessions: pd.DataFrame,
    item_categories: dict[int, int],
    *,
    val_fraction: float = 0.10,
    test_fraction: float = 0.10,
    min_item_freq: int = 5,
    min_session_len: int = 2,
    top_n_items: int | None = None,
) -> UnifiedSplits:
    """Build the frozen split artifact from sessionized (raw-id) data.

    Steps: temporal split -> vocabulary from *train only* (p-core + optional top-N) ->
    encode every session -> drop out-of-vocab items and too-short sessions.
    """
    sessions = _assign_temporal_split(sessions, val_fraction, test_fraction)
    train_mask = sessions["split"] == "train"

    # Item frequencies from TRAIN sessions only (no leakage into the vocabulary).
    train_counts: Counter = Counter()
    for seq in sessions.loc[train_mask, "item_seq"]:
        train_counts.update(int(i) for i in seq)

    kept = {i for i, c in train_counts.items() if c >= min_item_freq}
    if top_n_items is not None:
        kept = set(sorted(kept, key=lambda i: (-train_counts[i], i))[:top_n_items])
    if not kept:
        raise ValueError("No items survived p-core filtering; lower min_item_freq.")

    vocab = Vocab.build(
        item_ids=np.array(sorted(kept)),
        item_categories=item_categories,
        train_counts={i: train_counts[i] for i in kept},
    )

    def _encode_row(seq: list) -> tuple[list[int], list[int]]:
        idxs = [vocab.encode(i) for i in seq]
        idxs = [i for i in idxs if i != PAD_IDX]  # drop out-of-vocab items, preserving order
        cats = [int(vocab.idx2category[i]) for i in idxs]
        return idxs, cats

    encoded = sessions["item_seq"].map(_encode_row)
    sessions = sessions.copy()
    sessions["item_seq"] = encoded.map(lambda t: t[0])
    sessions["cat_seq"] = encoded.map(lambda t: t[1])
    sessions["length"] = sessions["item_seq"].map(len)
    sessions = sessions[sessions["length"] >= min_session_len].reset_index(drop=True)

    # user_activity = number of encoded train interactions per user (drives cold-start slices).
    activity: Counter = Counter()
    for _, row in sessions[sessions["split"] == "train"].iterrows():
        activity[int(row["user_id"])] += int(row["length"])

    cols = ["session_id", "user_id", "item_seq", "cat_seq", "length", "last_ts"]
    return UnifiedSplits(
        train=sessions[sessions["split"] == "train"][cols].reset_index(drop=True),
        val=sessions[sessions["split"] == "val"][cols].reset_index(drop=True),
        test=sessions[sessions["split"] == "test"][cols].reset_index(drop=True),
        vocab=vocab,
        user_activity=dict(activity),
    )
