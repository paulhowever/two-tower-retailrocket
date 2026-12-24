"""Non-neural retrieval baselines: popularity (floor) and co-visitation (strong classic).

Both emit a :class:`~twotower.eval.protocol.RetrievalOutput` over the shared splits, so they go
through the *exact same* metric/slicing code as the two-tower model. The headline delta in the
comparison table is measured against co-visitation, a genuinely competitive session baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from twotower.data.splits import UnifiedSplits
from twotower.data.vocab import PAD_IDX
from twotower.eval.protocol import RetrievalOutput


def _eval_context(sessions: pd.DataFrame) -> dict:
    """Extract leave-last-out prefixes, targets and metadata from eval sessions."""
    prefixes = [list(s)[:-1] for s in sessions["item_seq"]]
    targets = [int(list(s)[-1]) for s in sessions["item_seq"]]
    target_cats = np.array([int(list(s)[-1]) for s in sessions["cat_seq"]], dtype=np.int64)
    return {
        "prefixes": prefixes,
        "targets": targets,
        "target_categories": target_cats,
        "user_ids": sessions["user_id"].to_numpy(),
    }


class PopularityBaseline:
    """Recommend the globally most popular train items (minus items seen in the session)."""

    def __init__(self, splits: UnifiedSplits):
        freq = splits.vocab.item_freq.copy()
        freq[PAD_IDX] = -1
        self.pop_order = np.argsort(-freq)  # item indices, most popular first

    def recommend(self, sessions: pd.DataFrame, k: int) -> RetrievalOutput:
        ctx = _eval_context(sessions)
        recommended = np.zeros((len(ctx["prefixes"]), k), dtype=np.int64)
        for i, prefix in enumerate(ctx["prefixes"]):
            seen = set(prefix)
            row = [it for it in self.pop_order if it != PAD_IDX and it not in seen][:k]
            recommended[i, : len(row)] = row
        return RetrievalOutput(
            "popularity",
            ctx["user_ids"],
            recommended,
            [{t} for t in ctx["targets"]],
            ctx["target_categories"],
        )


class CoVisitationBaseline:
    """Session item-kNN: score candidates by recency-weighted co-visitation with context items."""

    def __init__(self, splits: UnifiedSplits, max_neighbors: int = 200, time_decay: bool = True):
        self.max_neighbors = max_neighbors
        self.time_decay = time_decay
        self.covis: dict[int, Counter] = defaultdict(Counter)
        self._fit(splits.train)

    def _fit(self, train: pd.DataFrame) -> None:
        for seq in train["item_seq"]:
            seq = list(seq)
            for a in range(len(seq)):
                for b in range(a + 1, len(seq)):
                    w = 1.0 / (b - a) if self.time_decay else 1.0  # closer items co-visit stronger
                    self.covis[seq[a]][seq[b]] += w
                    self.covis[seq[b]][seq[a]] += w
        # prune to top neighbors per item to bound memory
        self.covis = {
            i: Counter(dict(c.most_common(self.max_neighbors))) for i, c in self.covis.items()
        }

    def recommend(self, sessions: pd.DataFrame, k: int, context_window: int = 5) -> RetrievalOutput:
        ctx = _eval_context(sessions)
        recommended = np.zeros((len(ctx["prefixes"]), k), dtype=np.int64)
        for i, prefix in enumerate(ctx["prefixes"]):
            scores: Counter = Counter()
            window = prefix[-context_window:]
            for rank, item in enumerate(reversed(window)):
                weight = 1.0 / (rank + 1)  # more recent context item -> higher weight
                for cand, w in self.covis.get(item, {}).items():
                    scores[cand] += weight * w
            seen = set(prefix)
            ranked = [c for c, _ in scores.most_common() if c != PAD_IDX and c not in seen][:k]
            recommended[i, : len(ranked)] = ranked
        return RetrievalOutput(
            "covisitation",
            ctx["user_ids"],
            recommended,
            [{t} for t in ctx["targets"]],
            ctx["target_categories"],
        )
