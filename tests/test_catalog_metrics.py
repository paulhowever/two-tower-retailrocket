"""List statistics on known inputs."""

import numpy as np

from twotower.eval.catalog_metrics import (
    catalog_coverage,
    distinct_categories,
    gini_coefficient,
    mean_popularity,
)


def test_gini_is_zero_when_every_item_is_shown_once():
    assert np.isclose(gini_coefficient(np.array([[1, 2, 3, 4]]), n_items=5, k=4), 0.0)


def test_gini_is_near_one_when_one_item_takes_everything():
    assert gini_coefficient(np.array([[1], [1], [1]]), n_items=101, k=1) > 0.95


def test_coverage_counts_real_items_only():
    recommended = np.array([[1, 2], [2, 0]])  # 0 is an empty slot
    assert np.isclose(catalog_coverage(recommended, n_items=11, k=2), 0.2)


def test_mean_popularity_ignores_empty_slots():
    assert mean_popularity(np.array([[1, 2, 0]]), np.array([0.0, 100.0, 2.0]), k=3) == 51.0


def test_distinct_categories():
    idx2category = np.array([0, 5, 5, 6])
    assert distinct_categories(np.array([[1, 2, 3], [1, 2, 1]]), idx2category, k=3) == 1.5
