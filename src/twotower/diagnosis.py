"""What version 1 could learn from: counts on the tuning fold, no model involved."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from twotower import pipeline
from twotower.data.dataset import NextItemPairs
from twotower.data.splits import UnifiedSplits
from twotower.eval.protocol import EvalSet
from twotower.eval.report import write_table

MAX_LEN = 20  # context length of both versions


def _target_shares(pairs: NextItemPairs, items: np.ndarray, n_items: int) -> tuple[float, float]:
    times = np.bincount(pairs.target, minlength=n_items)[items]
    return float((times == 0).mean()), float((times < 3).mean())


def content_hits(content: np.ndarray, eval_set: EvalSet, k: int = 100) -> np.ndarray:
    """Is the target among the ``k`` items closest to the last context item by content alone?"""
    last = np.array([context[-1] for context in eval_set.contexts])
    hits = np.zeros(len(last), dtype=bool)
    for start in range(0, len(last), 1000):
        rows = slice(start, start + 1000)
        scores = content[last[rows]] @ content.T
        scores[:, 0] = scores[np.arange(len(scores)), last[rows]] = -np.inf
        target = scores[np.arange(len(scores)), eval_set.targets[rows]]
        hits[rows] = (scores > target[:, None]).sum(axis=1) < k
    return hits


def diagnose(cfg) -> pd.DataFrame:
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "tune"))
    eval_set, n_items = EvalSet.from_splits(splits), splits.vocab.n_items
    rare = np.flatnonzero((splits.vocab.item_freq >= 5) & (splits.vocab.item_freq < 20))
    forward = NextItemPairs.from_sessions(splits.train, MAX_LEN)
    both = NextItemPairs.from_sessions(splits.train, MAX_LEN, both_directions=True)
    rows: dict[str, float] = {"items with 5-19 fit events": len(rare)}
    for name, pairs in (("one direction", forward), ("both directions", both)):
        never, few = _target_shares(pairs, rare, n_items)
        rows |= {
            f"training pairs, {name}": len(pairs),
            f"items with 5-19 events that are never a target, {name}": never,
            f"items with 5-19 events that are a target less than 3 times, {name}": few,
        }

    context = forward.context  # [N, MAX_LEN], 0 = padding
    row, _ = np.nonzero(context)
    links = (np.ones(len(row), dtype=np.float32), (context[context > 0], forward.target[row]))
    earlier_later = sparse.csr_matrix(links, shape=(n_items, n_items))
    ordered, reverse = [], []
    for items, target in zip(eval_set.contexts, eval_set.targets, strict=True):
        ordered.append(earlier_later[items, target].sum() > 0)
        reverse.append(earlier_later[target, items].sum() > 0)
    ordered, reverse = np.array(ordered), np.array(reverse)
    rows |= {
        "held-out sessions with the pair (context item, target) in fit data": ordered.mean(),
        "held-out sessions with that pair only in the opposite order": (reverse & ~ordered).mean(),
    }
    content = pipeline.fold_features(cfg, "tune", splits).content
    if content.any():
        hits = content_hits(content, eval_set)
        few_events = np.isin(eval_set.targets, rare)
        rows |= {
            "target among the 100 items closest by content to the last one": hits.mean(),
            "the same for targets with 5-19 events": hits[few_events].mean(),
        }
    table = pd.DataFrame({"value": rows}).rename_axis("quantity")
    write_table(table, pipeline.v2_reports_dir(cfg) / "tuning_diagnosis.csv")
    return table
