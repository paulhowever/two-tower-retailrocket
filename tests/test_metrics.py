"""Accuracy metrics against hand-computed values."""

import numpy as np

from twotower.eval.metrics import MISS, mrr_at_k, ndcg_at_k, recall_at_k, target_ranks

RANKS = target_ranks(np.array([[7, 10, 3], [1, 2, 3], [4, 5, 6]]), np.array([10, 99, 4]))


def test_target_ranks():
    assert RANKS.tolist() == [1, MISS, 0]


def test_recall_respects_the_cutoff():
    assert recall_at_k(RANKS, 3).tolist() == [1, 0, 1]
    assert recall_at_k(RANKS, 1).tolist() == [0, 0, 1]


def test_ndcg_and_mrr_discount_the_position():
    assert np.allclose(ndcg_at_k(RANKS, 3), [1 / np.log2(3), 0, 1])
    assert np.allclose(mrr_at_k(RANKS, 3), [1 / 2, 0, 1])
    assert ndcg_at_k(RANKS, 1)[0] == mrr_at_k(RANKS, 1)[0] == 0
