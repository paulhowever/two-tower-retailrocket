"""Torch datasets and padded collation for two-tower training and evaluation.

Training expands every session into autoregressive next-item pairs
``(prefix = items[:t], target = items[t])``; evaluation uses a single leave-last-out
pair per session ``(prefix = items[:-1], target = items[-1])``.
"""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from twotower.data.vocab import PAD_IDX


class SessionDataset(Dataset):
    """Session dataset yielding (context prefix, next-item target) samples."""

    def __init__(self, sessions: pd.DataFrame, mode: str = "train", max_len: int = 50):
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")
        self.mode = mode
        self.max_len = max_len
        self.item_seqs = [list(s) for s in sessions["item_seq"].tolist()]
        self.cat_seqs = [list(s) for s in sessions["cat_seq"].tolist()]
        self.user_ids = sessions["user_id"].to_numpy()
        self._index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for s, seq in enumerate(self.item_seqs):
            if self.mode == "train":
                # next-item pairs at every cut position within the session
                for cut in range(1, len(seq)):
                    pairs.append((s, cut))
            else:
                pairs.append((s, len(seq) - 1))  # leave-last-out
        return pairs

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> dict:
        s, cut = self._index[i]
        prefix_items = self.item_seqs[s][max(0, cut - self.max_len) : cut]
        prefix_cats = self.cat_seqs[s][max(0, cut - self.max_len) : cut]
        return {
            "item_seq": prefix_items,
            "cat_seq": prefix_cats,
            "target": self.item_seqs[s][cut],
            "target_cat": self.cat_seqs[s][cut],
            "user_id": int(self.user_ids[s]),
        }


def collate_sessions(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Right-pad variable-length prefixes to a common length with a boolean mask."""
    max_len = max(len(b["item_seq"]) for b in batch)
    b = len(batch)
    item_seq = torch.full((b, max_len), PAD_IDX, dtype=torch.long)
    cat_seq = torch.full((b, max_len), PAD_IDX, dtype=torch.long)
    mask = torch.zeros((b, max_len), dtype=torch.bool)
    lengths = torch.zeros(b, dtype=torch.long)
    for i, sample in enumerate(batch):
        n = len(sample["item_seq"])
        item_seq[i, :n] = torch.tensor(sample["item_seq"], dtype=torch.long)
        cat_seq[i, :n] = torch.tensor(sample["cat_seq"], dtype=torch.long)
        mask[i, :n] = True
        lengths[i] = n
    return {
        "item_seq": item_seq,
        "cat_seq": cat_seq,
        "mask": mask,
        "lengths": lengths,
        "target": torch.tensor([s["target"] for s in batch], dtype=torch.long),
        "target_cat": torch.tensor([s["target_cat"] for s in batch], dtype=torch.long),
        "user_id": torch.tensor([s["user_id"] for s in batch], dtype=torch.long),
    }
