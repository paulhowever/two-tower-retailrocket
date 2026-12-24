"""Baselines: popularity, item-to-item co-visitation, ALS.

Each has ``fit(splits, **params)`` and ``recommend(contexts, k) -> [N, k]`` item indices without
the items of the context. Lists that come out short are filled up with popular items, so no
baseline loses points for empty slots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from twotower.data.dataset import pad_sequences
from twotower.data.splits import UnifiedSplits
from twotower.data.vocab import PAD_IDX

_DAY_MS = 24 * 60 * 60 * 1000


def popularity_order(
    train: pd.DataFrame, n_items: int, window_days: float | None = None
) -> np.ndarray:
    """Item indices by interaction count, optionally over the last days of the fit period only."""
    if window_days is not None:
        train = train[train["last_ts"] > train["last_ts"].max() - window_days * _DAY_MS]
    counts = np.bincount(np.concatenate(train["item_seq"].to_list()), minlength=n_items)
    order = np.argsort(-counts, kind="stable")
    return order[order != PAD_IDX]


def fill_up(ranked: list[np.ndarray], contexts: list[list[int]], k: int, order: np.ndarray):
    """Cut each ranked list to ``k``, continuing with popular items the list does not have yet."""
    out = np.full((len(contexts), k), PAD_IDX, dtype=np.int64)
    for row, (items, context) in enumerate(zip(ranked, contexts, strict=True)):
        items = items[~np.isin(items, context)][:k]
        if len(items) < k:
            used = np.concatenate([items, context])
            popular = order[: k + len(used)]
            items = np.concatenate([items, popular[~np.isin(popular, used)]])[:k]
        out[row, : len(items)] = items
    return out


def cooccurrence(item_seqs, n_items: int, max_len: int = 50) -> sparse.csr_matrix:
    """Symmetric item-item matrix; a pair at distance ``d`` in a session adds ``1 / d``."""
    seqs = [list(s) for s in item_seqs if len(s) > 1]
    padded, _ = pad_sequences(seqs, max_len)
    rows, cols, weights = [], [], []
    for d in range(1, max_len):
        a, b = padded[:, :-d].ravel(), padded[:, d:].ravel()
        keep = (b != PAD_IDX) & (a != b)
        rows.append(a[keep])
        cols.append(b[keep])
        weights.append(np.full(keep.sum(), 1.0 / d, dtype=np.float32))
    row, col, w = map(np.concatenate, (rows, cols, weights))
    upper = sparse.csr_matrix((w, (row, col)), shape=(n_items, n_items))
    return (upper + upper.T).tocsr()


class Popularity:
    name = "popularity"

    def fit(self, splits: UnifiedSplits, window_days: float | None = None) -> Popularity:
        self.order = popularity_order(splits.train, splits.vocab.n_items, window_days)
        return self

    def recommend(self, contexts: list[list[int]], k: int) -> np.ndarray:
        nothing = np.empty(0, dtype=np.int64)
        return fill_up([nothing] * len(contexts), contexts, k, self.order)


class CoVisitation:
    """Sum of co-visitation weights between a candidate and the recent items of the context.

    ``context_window``: how many last items vote, the n-th from the end with weight ``1 / n``.
    ``popularity_exponent``: divide a pair's weight by ``(freq_i * freq_j) ** exponent``;
    0 keeps raw counts, 0.5 is close to cosine similarity.
    """

    name = "covisitation"

    def fit(
        self, splits: UnifiedSplits, context_window: int = 5, popularity_exponent: float = 0.0
    ) -> CoVisitation:
        freq = np.maximum(splits.vocab.item_freq, 1.0)
        scale = sparse.diags((freq**-popularity_exponent).astype(np.float32))
        pairs = cooccurrence(splits.train["item_seq"], splits.vocab.n_items)
        self.neighbours = (scale @ pairs @ scale).tocsr()
        self.context_window = context_window
        self.order = popularity_order(splits.train, splits.vocab.n_items)
        return self

    def recommend(self, contexts: list[list[int]], k: int) -> np.ndarray:
        rows, cols, votes = [], [], []
        for row, context in enumerate(contexts):
            for n, item in enumerate(reversed(context[-self.context_window :]), start=1):
                rows.append(row)
                cols.append(item)
                votes.append(1.0 / n)
        shape = (len(contexts), self.neighbours.shape[0])
        query = sparse.csr_matrix((np.array(votes, np.float32), (rows, cols)), shape=shape)
        scores = (query @ self.neighbours).tocsr()
        ranked = []
        for row in range(len(contexts)):
            part = slice(scores.indptr[row], scores.indptr[row + 1])
            ranked.append(scores.indices[part][np.argsort(-scores.data[part], kind="stable")])
        return fill_up(ranked, contexts, k, self.order)


class ALS:
    """Implicit-feedback ALS (Hu et al., 2008) with sessions as users.

    A held-out session is folded in: its vector is solved from the context items with the item
    factors fixed. The order of the items is not used.
    """

    name = "als"

    def fit(
        self,
        splits: UnifiedSplits,
        factors: int = 128,
        regularization: float = 0.01,
        alpha: float = 1.0,
        iterations: int = 15,
        seed: int = 42,
    ) -> ALS:
        from implicit.als import AlternatingLeastSquares

        self.n_items = splits.vocab.n_items
        self.order = popularity_order(splits.train, self.n_items)
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            alpha=alpha,
            iterations=iterations,
            random_state=seed,
            num_threads=4,
        )
        self.model.fit(self._matrix(splits.train["item_seq"]), show_progress=False)
        return self

    def _matrix(self, seqs) -> sparse.csr_matrix:
        """Binary session x item matrix; column ``j`` is item index ``j + 1`` (no PAD column)."""
        distinct = [np.unique(np.asarray(s)) for s in seqs]
        cols = np.concatenate(distinct) - 1
        indptr = np.r_[0, np.cumsum([len(d) for d in distinct])]
        data = np.ones(len(cols), dtype=np.float32)
        return sparse.csr_matrix((data, cols, indptr), shape=(len(distinct), self.n_items - 1))

    def recommend(self, contexts: list[list[int]], k: int) -> np.ndarray:
        items, _ = self.model.recommend(
            np.arange(len(contexts)),
            self._matrix(contexts),
            N=min(k, self.n_items - 1),
            filter_already_liked_items=True,
            recalculate_user=True,
        )
        ranked = [row[row >= 0].astype(np.int64) + 1 for row in items]
        return fill_up(ranked, contexts, k, self.order)


BASELINES = {cls.name: cls for cls in (Popularity, CoVisitation, ALS)}
