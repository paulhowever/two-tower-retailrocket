"""Shared fixtures: a tiny deterministic synthetic dataset and eval config."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from twotower.data.sessionize import sessionize
from twotower.data.splits import build_folds
from twotower.data.synthetic import generate_events


@pytest.fixture(scope="session")
def mini_events():
    return generate_events(n_items=300, n_categories=10, n_users=800, horizon_days=30, seed=7)


@pytest.fixture(scope="session")
def mini_folds(mini_events):
    events, categories = mini_events
    sessions = sessionize(events, session_gap_minutes=30, min_session_len=2, max_session_len=20)
    return build_folds(sessions, categories, min_item_freq=2)


@pytest.fixture(scope="session")
def mini_splits(mini_folds):
    return mini_folds["final"]


@pytest.fixture(scope="session")
def eval_cfg():
    return OmegaConf.create(
        {
            "k_values": [10, 100],
            "primary_k_recall": 100,
            "primary_k_ndcg": 10,
            "reference_model": "covisitation",
            "bootstrap_resamples": 50,
            "slices": {
                "context_items": {"1": [1, 1], "2+": [2, 10**6]},
                "user_activity": {"new": [0, 0], "known": [1, 10**9]},
                "target_frequency": {"rare": [0, 19], "frequent": [20, 10**9]},
            },
        }
    )
