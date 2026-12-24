"""Vectorized top-K accuracy metrics.

All functions take ``recommended`` (``[N, K]`` rank-ordered item indices) and ``ground_truth``
(a list of ``N`` sets of relevant item indices) and return **per-instance** arrays, so slicing
is just a boolean mask + mean. Ranking is assumed to be against the full catalog with seen
items already masked out (sampled metrics are provably inconsistent; we avoid them).

NDCG uses the correct implicit-feedback ideal DCG over ``min(K, |G|)`` relevant items — the
single most commonly mis-implemented detail.
"""

from __future__ import annotations

import numpy as np


def _relevance_matrix(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    """Boolean ``[N, k]`` matrix: is the item at each rank relevant for that instance?"""
    topk = recommended[:, :k]
    rel = np.zeros(topk.shape, dtype=np.float64)
    for i, gt in enumerate(ground_truth):
        if not gt:
            continue
        for j in range(topk.shape[1]):
            if int(topk[i, j]) in gt:
                rel[i, j] = 1.0
    return rel


def _gt_sizes(ground_truth: list[set[int]]) -> np.ndarray:
    return np.array([max(len(gt), 1) for gt in ground_truth], dtype=np.float64)


def recall_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    denom = np.minimum(_gt_sizes(ground_truth), k)
    return rel.sum(axis=1) / denom


def precision_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    return rel.sum(axis=1) / k


def hit_rate_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    return (rel.sum(axis=1) > 0).astype(np.float64)


def ndcg_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (rel * discounts).sum(axis=1)
    gt_sizes = np.minimum(_gt_sizes(ground_truth), k).astype(int)
    idcg = np.array([discounts[:n].sum() for n in gt_sizes])
    return np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)


def average_precision_at_k(
    recommended: np.ndarray, ground_truth: list[set[int]], k: int
) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    cum_hits = np.cumsum(rel, axis=1)
    ranks = np.arange(1, k + 1)
    precision_at_i = cum_hits / ranks
    denom = np.minimum(_gt_sizes(ground_truth), k)
    return (precision_at_i * rel).sum(axis=1) / denom


def mrr_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int) -> np.ndarray:
    rel = _relevance_matrix(recommended, ground_truth, k)
    reciprocals = 1.0 / np.arange(1, k + 1)
    first_hit = (rel * reciprocals) * (np.cumsum(rel, axis=1) == 1)
    return first_hit.max(axis=1)


ACCURACY_METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "hit_rate": hit_rate_at_k,
    "ndcg": ndcg_at_k,
    "map": average_precision_at_k,
    "mrr": mrr_at_k,
}
