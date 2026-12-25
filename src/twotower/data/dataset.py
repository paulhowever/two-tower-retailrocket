"""Padded arrays for training and evaluation.

Training turns a session into next-item pairs ``(items before position t, item t)`` for every
position whose item is new to the session. That is the same task as the evaluation, where items
already in the context are masked. With ``both_directions`` the session read backwards gives more
pairs, so an item that opens a session is a target too. Everything is kept in memory as arrays, so
a batch is one indexing operation.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from twotower.data.vocab import PAD_IDX


def pad_sequences(seqs: Sequence[Sequence[int]], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad to ``[N, max_len]``, keeping the last ``max_len`` items; also return lengths."""
    out = np.full((len(seqs), max_len), PAD_IDX, dtype=np.int32)
    lengths = np.zeros(len(seqs), dtype=np.int64)
    for row, seq in enumerate(seqs):
        tail = seq[-max_len:]
        out[row, : len(tail)] = tail
        lengths[row] = len(tail)
    return out, lengths


@dataclass
class NextItemPairs:
    """Context/target pairs as arrays."""

    context: np.ndarray  # [N, max_len], right-padded with PAD_IDX
    lengths: np.ndarray  # [N]
    target: np.ndarray  # [N]

    @classmethod
    def from_sessions(
        cls, sessions: pd.DataFrame, max_len: int, both_directions: bool = False
    ) -> NextItemPairs:
        contexts, targets = [], []
        seqs = [list(seq) for seq in sessions["item_seq"]]
        if both_directions:
            seqs += [seq[::-1] for seq in seqs]
        for seq in seqs:
            seen = {seq[0]} if seq else set()
            for pos in range(1, len(seq)):
                if seq[pos] not in seen:
                    seen.add(seq[pos])
                    contexts.append(seq[max(0, pos - max_len) : pos])
                    targets.append(seq[pos])
        context, lengths = pad_sequences(contexts, max_len)
        return cls(context, lengths, np.array(targets, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.target)

    def batches(self, batch_size: int, rng: np.random.Generator) -> Iterator[dict]:
        """Yield shuffled batches, dropping the incomplete last one (unless it is the only one)."""
        order = rng.permutation(len(self))
        n_batches = max(len(self) // batch_size, 1)
        for b in range(n_batches):
            rows = order[b * batch_size : (b + 1) * batch_size]
            yield {
                **to_model_input(self.context[rows], self.lengths[rows]),
                "target": torch.from_numpy(self.target[rows]),
            }


def to_model_input(context: np.ndarray, lengths: np.ndarray) -> dict[str, torch.Tensor]:
    """Trim a padded block to its longest row and build the mask."""
    longest = int(lengths.max(initial=1))
    return {
        "item_seq": torch.from_numpy(context[:, :longest].astype(np.int64)),
        "mask": torch.from_numpy(np.arange(longest)[None, :] < lengths[:, None]),
    }
