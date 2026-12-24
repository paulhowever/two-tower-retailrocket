"""One evaluation for every model.

``EvalSet`` fixes the sessions, contexts and targets of a fold. A model is a function from the
contexts to ``[N, K]`` item indices over the fold's catalogue; ``EvaluationProtocol`` checks those
lists and computes everything else, so no model brings its own scoring code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from twotower.data.splits import UnifiedSplits
from twotower.data.vocab import PAD_IDX
from twotower.eval import catalog_metrics as cm
from twotower.eval.metrics import ACCURACY_METRICS, target_ranks


@dataclass(frozen=True)
class EvalSet:
    """Held-out sessions of a fold: context, one target that is not in the context, visitor."""

    contexts: list[list[int]]
    targets: np.ndarray
    user_ids: np.ndarray

    @classmethod
    def from_splits(cls, splits: UnifiedSplits) -> EvalSet:
        seqs = [list(map(int, seq)) for seq in splits.holdout["item_seq"]]
        return cls(
            contexts=[seq[:-1] for seq in seqs],
            targets=np.array([seq[-1] for seq in seqs], dtype=np.int64),
            user_ids=splits.holdout["user_id"].to_numpy(),
        )


class EvaluationProtocol:
    def __init__(self, splits: UnifiedSplits, cfg):
        self.vocab = splits.vocab
        self.eval_set = EvalSet.from_splits(splits)
        self.cfg = cfg
        self.k_max = max(cfg.k_values)

    def check(self, recommended: np.ndarray) -> None:
        """Raise if a list has the wrong shape, repeats an item or contains a context item."""
        if recommended.shape != (len(self.eval_set.targets), self.k_max):
            raise ValueError(f"expected {self.k_max} items per session, got {recommended.shape}")
        ordered = np.sort(recommended, axis=1)
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != PAD_IDX)).any():
            raise ValueError("an item is recommended twice in one list")
        for row, context in zip(recommended, self.eval_set.contexts, strict=True):
            if np.isin(row, context).any():
                raise ValueError("an item of the session context is recommended")

    def per_session(self, recommended: np.ndarray) -> pd.DataFrame:
        """One row per held-out session, one column per metric@K."""
        self.check(recommended)
        ranks = target_ranks(recommended, self.eval_set.targets)
        return pd.DataFrame(
            {
                f"{name}@{k}": fn(ranks, k)
                for k in self.cfg.k_values
                for name, fn in ACCURACY_METRICS.items()
            }
        )

    def list_statistics(self, recommended: np.ndarray) -> dict[str, float]:
        k, n_items = self.cfg.primary_k_recall, self.vocab.n_items
        return {
            f"coverage@{k}": cm.catalog_coverage(recommended, n_items, k),
            f"gini@{k}": cm.gini_coefficient(recommended, n_items, k),
            "popularity@10": cm.mean_popularity(recommended, self.vocab.item_freq, 10),
            "categories@10": cm.distinct_categories(recommended, self.vocab.idx2category, 10),
        }

    def primary(self, recommended: np.ndarray) -> dict[str, float]:
        """The two headline numbers, used for every choice made on the tuning fold."""
        scores = self.per_session(recommended)
        names = [f"recall@{self.cfg.primary_k_recall}", f"ndcg@{self.cfg.primary_k_ndcg}"]
        return {name: float(scores[name].mean()) for name in names}
