"""Negative sampling and streaming frequency estimation.

- ``UniformNegativeSampler`` draws extra catalog negatives for Mixed Negative Sampling (MNS),
  which fixes in-batch negatives' blind spot (items never clicked in training never appear
  as negatives otherwise).
- ``CountMinSketch`` is a streaming estimator of item frequencies for the logQ
  correction (Yi et al., RecSys 2019) without a global counting pass.
"""

from __future__ import annotations

import numpy as np
import torch

from twotower.data.vocab import PAD_IDX


class UniformNegativeSampler:
    """Sample item indices uniformly from the catalog (excluding PAD)."""

    def __init__(self, n_items: int, seed: int = 0):
        self.n_items = n_items
        self._rng = np.random.default_rng(seed)

    def sample(self, n: int) -> torch.Tensor:
        # indices in [1, n_items) so PAD (0) is never drawn
        return torch.from_numpy(self._rng.integers(1, self.n_items, size=n)).long()


class CountMinSketch:
    """Streaming count-min sketch for approximate item frequency estimation.

    A hash-based sketch with ``depth`` rows and ``width`` columns. Point queries return the
    minimum over rows, which upper-bounds the true count with bounded error — the standard
    trick for estimating Q(item) online in large-corpus two-tower training.
    """

    def __init__(self, width: int = 1 << 16, depth: int = 4, seed: int = 0):
        self.width = width
        self.depth = depth
        self.table = np.zeros((depth, width), dtype=np.int64)
        rng = np.random.default_rng(seed)
        # random odd multipliers/offsets for independent hash functions
        self._a = rng.integers(1, 1 << 31, size=depth) * 2 + 1
        self._b = rng.integers(0, 1 << 31, size=depth)
        self.total = 0

    def _hashes(self, key: int) -> np.ndarray:
        return ((self._a * key + self._b) % 2147483647) % self.width

    def update(self, key: int, count: int = 1) -> None:
        if key == PAD_IDX:
            return
        cols = self._hashes(key)
        self.table[np.arange(self.depth), cols] += count
        self.total += count

    def update_batch(self, keys: np.ndarray) -> None:
        for k in keys:
            self.update(int(k))

    def query(self, key: int) -> int:
        cols = self._hashes(key)
        return int(self.table[np.arange(self.depth), cols].min())

    def probability(self, key: int) -> float:
        if self.total == 0:
            return 0.0
        return self.query(key) / self.total
