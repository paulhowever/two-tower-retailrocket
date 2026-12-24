"""Beyond-accuracy metrics: coverage, Gini, novelty, intra-list diversity, ARP.

These expose the degeneracy that pure-NDCG optimization hides — a recommender can score well
while collapsing to a handful of popular head items. Formulas follow Kaminskas & Bridge and
the popularity-bias literature.
"""

from __future__ import annotations

import numpy as np


def catalog_coverage(recommended: np.ndarray, n_catalog_items: int, k: int) -> float:
    """Fraction of the catalog that appears in *any* instance's top-K."""
    unique = np.unique(recommended[:, :k])
    unique = unique[unique > 0]  # exclude PAD
    return len(unique) / max(n_catalog_items, 1)


def gini_coefficient(recommended: np.ndarray, n_items: int, k: int) -> float:
    """Gini of item exposure over recommendations. 0 = uniform, ->1 = concentrated on few items."""
    counts = np.bincount(recommended[:, :k].reshape(-1), minlength=n_items).astype(np.float64)
    counts = counts[1:]  # drop PAD
    counts = np.sort(counts)
    n = len(counts)
    total = counts.sum()
    if total == 0 or n == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * counts)) / (n * total))


def shannon_entropy(recommended: np.ndarray, n_items: int, k: int) -> float:
    """Shannon entropy (bits) of the recommendation-frequency distribution."""
    counts = np.bincount(recommended[:, :k].reshape(-1), minlength=n_items).astype(np.float64)
    counts = counts[1:]
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def novelty_at_k(
    recommended: np.ndarray, item_freq: np.ndarray, n_interactions: float, k: int
) -> np.ndarray:
    """Per-instance mean self-information ``-log2 p(i)`` of recommended items (higher = novel)."""
    p = np.clip(item_freq / max(n_interactions, 1.0), 1e-12, None)
    self_info = -np.log2(p)  # indexed by item idx
    topk = recommended[:, :k]
    return self_info[topk].mean(axis=1)


def average_recommendation_popularity(
    recommended: np.ndarray, item_freq: np.ndarray, k: int
) -> np.ndarray:
    """Per-instance mean train popularity of recommended items (the popularity-bias number)."""
    topk = recommended[:, :k]
    return item_freq[topk].mean(axis=1)


def intra_list_diversity(
    recommended: np.ndarray, item_embeddings: np.ndarray, k: int
) -> np.ndarray:
    """Per-instance ``1 - mean pairwise cosine`` over the top-K item embeddings.

    Embeddings are assumed L2-normalized, so cosine is a dot product. Requires ``k >= 2``.
    """
    if k < 2:
        raise ValueError("intra-list diversity needs k >= 2")
    topk = recommended[:, :k]
    emb = item_embeddings[topk]  # [N, k, d]
    sim = np.einsum("nkd,nld->nkl", emb, emb)  # [N, k, k]
    iu = np.triu_indices(k, k=1)
    pair_sim = sim[:, iu[0], iu[1]]  # [N, n_pairs]
    return 1.0 - pair_sim.mean(axis=1)
