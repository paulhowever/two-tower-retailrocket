"""logQ correction: the candidate distribution of in-batch targets mixed with uniform draws."""

import numpy as np

from twotower.training.logq import candidate_log_q

TARGETS = np.array([1] * 8 + [2] * 2)  # item 3 is never a target
N_ITEMS = 4  # PAD + 3 items


def test_without_uniform_negatives_q_is_the_target_frequency():
    q = np.exp(candidate_log_q(TARGETS, N_ITEMS, mns_ratio=0.0).numpy())
    assert np.allclose(q[1:3], [0.8, 0.2], atol=1e-6)


def test_mixture_matches_empirical_candidate_frequency():
    q = np.exp(candidate_log_q(TARGETS, N_ITEMS, mns_ratio=1.0).numpy())
    rng = np.random.default_rng(0)
    draws = np.r_[rng.choice(TARGETS, 200_000), rng.integers(1, N_ITEMS, 200_000)]
    empirical = np.bincount(draws, minlength=N_ITEMS) / len(draws)
    assert np.allclose(q[1:], empirical[1:], atol=5e-3)
    assert np.isclose(q[1:].sum(), 1.0, atol=1e-5)
