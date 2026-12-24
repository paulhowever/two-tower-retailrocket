"""Assign evaluation instances to user-activity and category-popularity slices.

Slicing turns a single aggregate number into the per-segment breakdown that error analysis
needs (cold-start gap, head/tail behaviour). Because metrics are per-instance, a slice is just
a boolean mask.
"""

from __future__ import annotations

import numpy as np

from twotower.data.vocab import Vocab


def user_activity_slices(
    user_ids: np.ndarray, user_activity: dict[int, int], thresholds: dict
) -> dict[str, np.ndarray]:
    """Boolean masks for cold / warm / hot users by their train interaction count."""
    activity = np.array([user_activity.get(int(u), 0) for u in user_ids])
    masks: dict[str, np.ndarray] = {}
    for name, (lo, hi) in thresholds.items():
        masks[name] = (activity >= lo) & (activity <= hi)
    return masks


def category_popularity(vocab: Vocab) -> np.ndarray:
    """Total train interactions per category index (index 0 = unknown)."""
    pop = np.zeros(vocab.n_categories, dtype=np.float64)
    np.add.at(pop, vocab.idx2category, vocab.item_freq)
    return pop


def category_slices(
    target_categories: np.ndarray, vocab: Vocab, head_quantile: float, tail_quantile: float
) -> dict[str, np.ndarray]:
    """Boolean masks for head / mid / tail categories by the target category's train popularity."""
    pop = category_popularity(vocab)
    non_zero = pop[pop > 0]
    if len(non_zero) == 0:
        n = len(target_categories)
        return {"head": np.zeros(n, bool), "mid": np.zeros(n, bool), "tail": np.zeros(n, bool)}
    head_cut = np.quantile(non_zero, head_quantile)
    tail_cut = np.quantile(non_zero, tail_quantile)
    cat_pop = pop[target_categories]
    return {
        "head": cat_pop >= head_cut,
        "tail": cat_pop <= tail_cut,
        "mid": (cat_pop < head_cut) & (cat_pop > tail_cut),
    }
