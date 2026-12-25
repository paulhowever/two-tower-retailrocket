"""Global temporal folds + the ``UnifiedSplits`` contract.

The timeline is cut twice at fixed moments:

    |------------ train ------------|---- val ----|---- test ----|
    fold "tune":  fit on train          score val    (test is not in this artifact)
    fold "final": fit on train + val                 score test

Every choice (baseline parameters, encoder, loss, number of epochs) is made on fold ``tune``.
Fold ``final`` is used to refit the chosen configurations and to score them once.
Catalogue, item frequencies, item categories and user activity are taken from the fit part of the
same fold only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from twotower.data.vocab import PAD_IDX, Vocab

COLUMNS = ["session_id", "user_id", "item_seq", "cat_seq", "length", "start_ts", "last_ts"]


@dataclass
class UnifiedSplits:
    """One fold: sessions to fit on and held-out sessions, over a shared vocabulary.

    ``item_seq`` / ``cat_seq`` are encoded indices. In ``holdout`` the last item of each session is
    the target and never occurs earlier in that session; the items before it are the context.
    """

    train: pd.DataFrame
    holdout: pd.DataFrame
    vocab: Vocab
    user_activity: dict[int, int]  # user_id -> number of interactions in the fit part
    # held-out sessions with a new item before the catalogue filter; for the summary, not saved
    n_raw_holdout: int = 0

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.train.to_parquet(directory / "train.parquet")
        self.holdout.to_parquet(directory / "holdout.parquet")
        self.vocab.save(directory / "vocab")
        pd.Series(self.user_activity, name="fit_interactions").to_frame().to_parquet(
            directory / "user_activity.parquet"
        )

    @classmethod
    def load(cls, directory: str | Path, with_holdout: bool = True) -> UnifiedSplits:
        """``with_holdout=False`` does not open the held-out sessions (``holdout`` is empty)."""
        directory = Path(directory)
        activity = pd.read_parquet(directory / "user_activity.parquet")["fit_interactions"]
        return cls(
            train=pd.read_parquet(directory / "train.parquet"),
            holdout=pd.read_parquet(directory / "holdout.parquet")
            if with_holdout
            else pd.DataFrame(columns=COLUMNS),
            vocab=Vocab.load(directory / "vocab"),
            user_activity={int(k): int(v) for k, v in activity.items()},
        )


def cut_at_last_new_item(seq: list[int]) -> list[int]:
    """Return the session up to and including its last first-time item, or [] if there is none.

    Seen items are masked at evaluation, so a target the user has already opened in this session
    could not be hit by any model. The last *new* item is the target instead.
    """
    seen: set[int] = set()
    last_new = 0
    for pos, item in enumerate(seq):
        if item not in seen:
            seen.add(item)
            last_new = pos
    return list(seq[: last_new + 1]) if last_new > 0 else []


def categories_as_of(categories: pd.DataFrame, ts: float) -> dict[int, int]:
    """``item_id -> category_id`` using only property records made at or before ``ts``."""
    known = categories[categories["ts"] <= ts].sort_values("ts", kind="stable")
    known = known.drop_duplicates("item_id", keep="last")
    return dict(zip(known["item_id"].tolist(), known["category_id"].tolist(), strict=True))


def _build_fold(
    fit: pd.DataFrame,
    holdout: pd.DataFrame,
    categories: dict[int, int],
    min_item_freq: int,
    top_n_items: int | None,
) -> UnifiedSplits:
    counts: Counter = Counter()
    for seq in fit["item_seq"]:
        counts.update(seq)
    kept = {i for i, c in counts.items() if c >= min_item_freq}
    if top_n_items is not None:
        kept = set(sorted(kept, key=lambda i: (-counts[i], i))[:top_n_items])
    if not kept:
        raise ValueError("No items left after frequency filtering; lower min_item_freq.")

    def encode(df: pd.DataFrame, vocab: Vocab, is_holdout: bool) -> pd.DataFrame:
        df = df.copy()
        seqs = [[i for i in map(vocab.encode, seq) if i != PAD_IDX] for seq in df["item_seq"]]
        if is_holdout:
            seqs = [cut_at_last_new_item(seq) for seq in seqs]
        df["item_seq"] = seqs
        df["cat_seq"] = [vocab.idx2category[seq].tolist() if seq else [] for seq in seqs]
        df["length"] = [len(seq) for seq in seqs]
        return df[df["length"] >= (2 if is_holdout else 1)][COLUMNS].reset_index(drop=True)

    vocab = Vocab.build(
        item_ids=np.array(sorted(kept)),
        item_categories=categories,
        train_counts={i: counts[i] for i in kept},
    )
    train = encode(fit, vocab, is_holdout=False)
    activity: Counter = Counter()
    for user, length in zip(train["user_id"], train["length"], strict=True):
        activity[int(user)] += int(length)
    return UnifiedSplits(
        train=train,
        holdout=encode(holdout, vocab, is_holdout=True),
        vocab=vocab,
        user_activity=dict(activity),
        n_raw_holdout=int(sum(len(set(seq)) > 1 for seq in holdout["item_seq"])),
    )


def build_folds(
    sessions: pd.DataFrame,
    categories: pd.DataFrame,
    *,
    val_fraction: float = 0.10,
    test_fraction: float = 0.10,
    min_item_freq: int = 5,
    top_n_items: int | None = None,
) -> dict[str, UnifiedSplits]:
    """Build the ``tune`` and ``final`` folds from sessionized raw-id data.

    ``categories`` has one row per property record: ``[item_id, ts, category_id]``. Sessions that
    are running at the moment of a cut are not used as held-out sessions.
    """
    sessions = sessions.sort_values("last_ts", kind="stable").reset_index(drop=True)
    last, start = sessions["last_ts"], sessions["start_ts"]
    val_cut = last.quantile(1.0 - val_fraction - test_fraction)
    test_cut = last.quantile(1.0 - test_fraction)
    folds = {}
    for name, cut, end in (("tune", val_cut, test_cut), ("final", test_cut, last.max())):
        folds[name] = _build_fold(
            fit=sessions[last <= cut],
            holdout=sessions[(start > cut) & (last <= end)],
            categories=categories_as_of(categories, cut),
            min_item_freq=min_item_freq,
            top_n_items=top_n_items,
        )
    return folds
