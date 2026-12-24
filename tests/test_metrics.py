"""Accuracy metrics against hand-computed values."""

import numpy as np

from twotower.eval.metrics import (
    average_precision_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# row 0: relevant item {10} is at rank 2 (0-indexed 1)
# row 1: relevant item {99} not in the top-3 list
REC = np.array([[7, 10, 3], [1, 2, 3]])
GT = [{10}, {99}]


def test_recall_hit_and_miss():
    r = recall_at_k(REC, GT, 3)
    assert r[0] == 1.0  # single relevant item retrieved
    assert r[1] == 0.0


def test_precision():
    p = precision_at_k(REC, GT, 3)
    assert np.isclose(p[0], 1 / 3)
    assert p[1] == 0.0


def test_ndcg_position_discount():
    # relevant at rank 2 -> DCG = 1/log2(3); IDCG = 1/log2(2) = 1
    n = ndcg_at_k(REC, GT, 3)
    assert np.isclose(n[0], (1 / np.log2(3)) / 1.0)
    assert n[1] == 0.0


def test_ndcg_ideal_uses_min_k_gt():
    # two relevant items, one hit at rank 1 -> IDCG over min(K,|G|)=2 positions
    rec = np.array([[5, 8, 2]])
    gt = [{5, 42}]
    idcg = 1 / np.log2(2) + 1 / np.log2(3)
    assert np.isclose(ndcg_at_k(rec, gt, 3)[0], (1 / np.log2(2)) / idcg)


def test_map_and_mrr():
    assert np.isclose(average_precision_at_k(REC, GT, 3)[0], 0.5)  # precision@2 = 1/2 at the hit
    assert np.isclose(mrr_at_k(REC, GT, 3)[0], 0.5)  # first hit at rank 2
    assert mrr_at_k(REC, GT, 3)[1] == 0.0
