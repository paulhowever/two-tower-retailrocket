"""Uniform catalogue negatives for Mixed Negative Sampling (Yang et al., WWW 2020).

In-batch negatives are other sessions' targets, so an item that is rarely a target is rarely a
negative. Uniform draws from the whole catalogue cover the rest.
"""

from __future__ import annotations

import numpy as np
import torch


class UniformNegativeSampler:
    """Sample item indices uniformly from the catalogue (excluding PAD)."""

    def __init__(self, n_items: int, seed: int = 0):
        self.n_items = n_items
        self._rng = np.random.default_rng(seed)

    def sample(self, n: int) -> torch.Tensor:
        # indices in [1, n_items) so PAD (0) is never drawn
        return torch.from_numpy(self._rng.integers(1, self.n_items, size=n)).long()
