"""What the lists consist of: coverage, exposure concentration, popularity, category variety.

PAD entries (an unfilled slot) are never counted as items.
"""

from __future__ import annotations

import numpy as np

from twotower.data.vocab import PAD_IDX


def catalog_coverage(recommended: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalogue that appears in at least one top-K list (``n_items`` includes PAD)."""
    unique = np.unique(recommended[:, :k])
    return float((unique != PAD_IDX).sum() / max(n_items - 1, 1))


def gini_coefficient(recommended: np.ndarray, n_items: int, k: int) -> float:
    """Gini of item exposure: 0 = every item shown equally often, near 1 = a few items take all."""
    counts = np.bincount(recommended[:, :k].reshape(-1), minlength=n_items).astype(np.float64)
    counts = np.sort(counts[1:])  # drop PAD
    n, total = len(counts), counts.sum()
    if total == 0:
        return 0.0
    return float(np.sum((2 * np.arange(1, n + 1) - n - 1) * counts) / (n * total))


def mean_popularity(recommended: np.ndarray, item_freq: np.ndarray, k: int) -> float:
    """Mean number of fit-period interactions of the recommended items."""
    top = recommended[:, :k]
    return float(item_freq[top[top != PAD_IDX]].mean())


def distinct_categories(recommended: np.ndarray, idx2category: np.ndarray, k: int) -> float:
    """Mean number of different categories in a top-K list."""
    cats = np.sort(idx2category[recommended[:, :k]], axis=1)
    return float((1 + (cats[:, 1:] != cats[:, :-1]).sum(axis=1)).mean())
