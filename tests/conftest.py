"""Shared fixtures: a tiny deterministic synthetic dataset and eval config."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from twotower.data.sessionize import sessionize
from twotower.data.splits import build_unified_splits
from twotower.data.synthetic import generate_events


@pytest.fixture(scope="session")
def mini_events():
    return generate_events(n_items=300, n_categories=10, n_users=800, horizon_days=30, seed=7)


@pytest.fixture(scope="session")
def mini_splits(mini_events):
    events, categories = mini_events
    sessions = sessionize(events, session_gap_minutes=30, min_session_len=2, max_session_len=20)
    return build_unified_splits(
        sessions, categories, val_fraction=0.1, test_fraction=0.1, min_item_freq=2, top_n_items=None
    )


@pytest.fixture(scope="session")
def eval_cfg():
    return OmegaConf.create(
        {
            "k_values": [10, 20, 50, 100],
            "primary_k_recall": 100,
            "primary_k_ndcg": 10,
            "baseline_model": "covisitation",
            "mask_seen": True,
            "full_catalog_ranking": True,
            "slices": {
                "user_activity": {"cold": [0, 2], "warm": [3, 20], "hot": [21, 100000000]},
                "category_popularity": {"head_quantile": 0.8, "tail_quantile": 0.5},
            },
            "seeds": [42],
        }
    )
