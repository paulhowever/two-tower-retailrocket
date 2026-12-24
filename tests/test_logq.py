"""logQ correction: exact estimator math + streaming sketch approximation."""

import numpy as np

from twotower.data.negatives import CountMinSketch
from twotower.training.logq import build_log_q, exact_log_q


def test_exact_log_q_matches_definition(mini_splits):
    log_q = exact_log_q(mini_splits.vocab).numpy()
    probs = mini_splits.vocab.item_probability()
    # for real items, log_q == log(prob); PAD is forced to a very low value
    idx = np.arange(1, mini_splits.vocab.n_items)
    assert np.allclose(log_q[idx], np.log(np.clip(probs[idx], 1e-12, None)), atol=1e-5)
    assert log_q[0] < -1e6


def test_count_min_sketch_upper_bounds_true_count():
    sketch = CountMinSketch(width=4096, depth=4, seed=1)
    truth = {5: 10, 9: 3, 21: 100}
    for key, c in truth.items():
        sketch.update(key, c)
    for key, c in truth.items():
        assert sketch.query(key) >= c  # count-min never underestimates


def test_sketch_log_q_close_to_exact(mini_splits):
    exact = build_log_q(mini_splits.vocab, "exact").numpy()
    sketch = build_log_q(mini_splits.vocab, "count_min_sketch").numpy()
    idx = np.arange(1, mini_splits.vocab.n_items)
    # sketch overestimates counts slightly -> correlated but not identical
    corr = np.corrcoef(exact[idx], sketch[idx])[0, 1]
    assert corr > 0.95
