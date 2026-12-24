"""Beyond-accuracy metrics on known inputs."""

import numpy as np

from twotower.eval.catalog_metrics import (
    catalog_coverage,
    gini_coefficient,
    intra_list_diversity,
    novelty_at_k,
)


def test_gini_uniform_is_zero():
    # every item recommended exactly once -> perfectly uniform exposure -> Gini 0
    rec = np.array([[1, 2, 3, 4]])
    assert np.isclose(gini_coefficient(rec, n_items=5, k=4), 0.0, atol=1e-9)


def test_gini_concentrated_is_high():
    # all exposure on a single item -> Gini reaches its maximum (n-1)/n for n catalog items
    rec = np.array([[1, 1, 1, 1], [1, 1, 1, 1]])
    n_items = 101  # 100 real items -> max Gini = 0.99
    assert gini_coefficient(rec, n_items=n_items, k=4) > 0.95


def test_catalog_coverage():
    rec = np.array([[1, 2], [2, 3]])  # unique items {1,2,3} out of 10
    assert np.isclose(catalog_coverage(rec, n_catalog_items=10, k=2), 0.3)


def test_novelty_rare_items_more_novel():
    item_freq = np.array([0.0, 100.0, 1.0])  # index 1 popular, index 2 rare
    pop = novelty_at_k(np.array([[1]]), item_freq, n_interactions=101, k=1)[0]
    rare = novelty_at_k(np.array([[2]]), item_freq, n_interactions=101, k=1)[0]
    assert rare > pop


def test_intra_list_diversity_identical_items_zero():
    emb = np.zeros((3, 4), dtype=np.float32)
    emb[1] = emb[2] = np.array([1, 0, 0, 0])  # two identical normalized vectors
    ild = intra_list_diversity(np.array([[1, 2]]), emb, k=2)[0]
    assert np.isclose(ild, 0.0, atol=1e-6)
