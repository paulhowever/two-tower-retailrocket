"""Groups of held-out sessions for the error analysis. Limits are fixed in the config."""

from __future__ import annotations

import numpy as np

from twotower.baselines import cooccurrence
from twotower.data.splits import UnifiedSplits
from twotower.eval.protocol import EvalSet


def _ranges(values: np.ndarray, limits: dict) -> dict[str, np.ndarray]:
    return {name: (values >= lo) & (values <= hi) for name, (lo, hi) in limits.items()}


def seen_together(splits: UnifiedSplits, eval_set: EvalSet) -> np.ndarray:
    """True where the target shares at least one fit session with an item of the context."""
    pairs = cooccurrence(splits.train["item_seq"], splits.vocab.n_items)
    return np.array(
        [
            pairs[context, target].sum() > 0
            for context, target in zip(eval_set.contexts, eval_set.targets, strict=True)
        ]
    )


def build_slices(splits: UnifiedSplits, eval_set: EvalSet, cfg) -> dict[str, dict[str, np.ndarray]]:
    """``{grouping: {slice: boolean mask}}``; every grouping is a partition of the sessions."""
    activity = np.array([splits.user_activity.get(int(u), 0) for u in eval_set.user_ids])
    distinct = np.array([len(set(c)) for c in eval_set.contexts])
    together = seen_together(splits, eval_set)
    return {
        "target seen with context in fit data": {"yes": together, "no": ~together},
        "distinct items in context": _ranges(distinct, cfg.context_items),
        "visitor's events in fit data": _ranges(activity, cfg.user_activity),
        "target's events in fit data": _ranges(
            splits.vocab.item_freq[eval_set.targets], cfg.target_frequency
        ),
    }
