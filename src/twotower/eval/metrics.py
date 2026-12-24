"""Top-K accuracy with one held-out target per session.

With a single target, Recall@K equals HitRate@K, MAP@K equals MRR@K and Precision@K is Recall@K / K,
so only Recall, NDCG and MRR are computed. All functions return per-session arrays.
"""

from __future__ import annotations

import numpy as np

MISS = np.iinfo(np.int64).max


def target_ranks(recommended: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """0-based position of each target in its row of ``recommended [N, K]``, or ``MISS``."""
    hit = recommended == targets[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1), MISS)


def recall_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    return (ranks < k).astype(np.float64)


def ndcg_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    # one relevant item: the ideal DCG is 1
    return np.where(ranks < k, 1.0 / np.log2(np.minimum(ranks, k) + 2.0), 0.0)


def mrr_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    return np.where(ranks < k, 1.0 / (np.minimum(ranks, k) + 1.0), 0.0)


ACCURACY_METRICS = {"recall": recall_at_k, "ndcg": ndcg_at_k, "mrr": mrr_at_k}
