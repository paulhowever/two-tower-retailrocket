"""Baselines: hand-checked scores, no seen items, full lists."""

import numpy as np
import pandas as pd
import pytest

from twotower.baselines import BASELINES, CoVisitation, cooccurrence, popularity_order
from twotower.data.vocab import PAD_IDX
from twotower.eval.protocol import EvalSet


def test_cooccurrence_weights_by_distance_and_skips_repeats():
    pairs = cooccurrence([[1, 2, 1, 3]], n_items=4).toarray()
    # 1-2 at distance 1 twice; 1-3 at distances 3 and 1; 2-3 at distance 2; 1-1 is not a pair
    assert np.allclose(pairs[1], [0, 0, 2.0, 1 / 3 + 1])
    assert np.isclose(pairs[2, 3], 0.5)
    assert np.allclose(pairs, pairs.T)


def test_popularity_window_uses_only_recent_sessions():
    day = 24 * 60 * 60 * 1000
    train = pd.DataFrame({"item_seq": [[1, 1, 1], [2]], "last_ts": [0, 10 * day]})
    assert popularity_order(train, n_items=3)[0] == 1
    assert popularity_order(train, n_items=3, window_days=7)[0] == 2


@pytest.mark.parametrize("name", list(BASELINES))
def test_lists_are_full_unique_and_without_context_items(mini_splits, name):
    contexts = EvalSet.from_splits(mini_splits).contexts
    lists = BASELINES[name]().fit(mini_splits).recommend(contexts, k=100)
    assert lists.shape == (len(contexts), 100)
    for row, context in zip(lists, contexts, strict=True):
        assert PAD_IDX not in row
        assert len(set(row)) == 100
        assert not set(row) & set(context)


def test_covisitation_puts_neighbours_before_the_popular_fill(mini_splits):
    model = CoVisitation().fit(mini_splits)
    context = EvalSet.from_splits(mini_splits).contexts[0]
    top = model.recommend([context], k=1)[0, 0]
    assert model.neighbours[context, top].sum() > 0
