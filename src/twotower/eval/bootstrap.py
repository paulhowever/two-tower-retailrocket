"""Percentile bootstrap over visitors.

Sessions of one visitor are not independent, so whole visitors are resampled, not sessions.
"""

from __future__ import annotations

import numpy as np


def user_bootstrap(
    values: np.ndarray, user_ids: np.ndarray, n_resamples: int = 1000, seed: int = 0
) -> np.ndarray:
    """Bootstrap means ``[n_resamples, n_columns]`` of per-session ``values [N, n_columns]``.

    The same seed gives the same resamples, so differences between columns are paired.
    """
    _, group = np.unique(user_ids, return_inverse=True)
    n_users = group.max() + 1
    sums = np.zeros((n_users, values.shape[1]))
    np.add.at(sums, group, values)
    sizes = np.bincount(group).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = np.empty((n_resamples, values.shape[1]))
    for b in range(n_resamples):
        weight = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
        out[b] = weight @ sums / (weight @ sizes)
    return out


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)
