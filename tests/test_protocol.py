"""The protocol: same sessions for everyone, bad lists refused, report tables consistent."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from twotower.baselines import BASELINES
from twotower.eval.bootstrap import interval, user_bootstrap
from twotower.eval.protocol import EvaluationProtocol
from twotower.eval.report import comparison_tables, overlap_table, slice_table
from twotower.eval.slicing import build_slices


@pytest.fixture(scope="module")
def protocol(mini_splits, eval_cfg):
    return EvaluationProtocol(mini_splits, eval_cfg)


@pytest.fixture(scope="module")
def lists(mini_splits, protocol):
    contexts = protocol.eval_set.contexts
    return {n: [b().fit(mini_splits).recommend(contexts, 100)] for n, b in BASELINES.items()}


def test_lists_with_a_context_item_are_refused(protocol, lists):
    bad = lists["popularity"][0].copy()
    bad[0, 5] = protocol.eval_set.contexts[0][0]
    with pytest.raises(ValueError, match="context"):
        protocol.per_session(bad)


def test_lists_with_a_repeated_item_are_refused(protocol, lists):
    bad = lists["popularity"][0].copy()
    bad[0, 5] = bad[0, 4]
    with pytest.raises(ValueError, match="twice"):
        protocol.per_session(bad)


def test_report_tables(mini_splits, protocol, lists, eval_cfg):
    cfg = OmegaConf.create({"eval": eval_cfg, "final_seeds": [1, 2], "seed": 0})
    runs = {**lists, "two_tower": [lists["popularity"][0], lists["covisitation"][0]]}
    comparison, intervals, seeds, per_session = comparison_tables(protocol, runs, cfg)
    recall = comparison["recall@100"]
    # the row of a seeded model is the mean over its seeds
    assert np.isclose(recall["two_tower"], (recall["popularity"] + recall["covisitation"]) / 2)
    assert seeds["seed"].tolist() == [1, 2]
    own = intervals.loc["two_tower"]
    assert (own[["two_tower minus model", "difference low", "difference high"]] == 0).all().all()
    row = intervals.set_index("metric", append=True).loc[("popularity", "recall@100")]
    assert np.isclose(row["two_tower minus model"], recall["two_tower"] - recall["popularity"])
    assert np.allclose(overlap_table(per_session, cfg).sum(axis=1), 1)
    assert (intervals["low"] <= intervals["value"]).all()
    assert (intervals["value"] <= intervals["high"]).all()

    slices = slice_table(
        per_session, build_slices(mini_splits, protocol.eval_set, eval_cfg.slices), cfg
    )
    n = len(protocol.eval_set.targets)
    assert (slices.groupby(level=0)["sessions"].sum() == n).all()  # each grouping is a partition
    weighted = (slices["covisitation"].fillna(0) * slices["sessions"]).groupby(level=0).sum() / n
    assert np.allclose(weighted, recall["covisitation"], atol=1e-6)


def test_covisitation_beats_popularity_on_category_coherent_sessions(protocol, lists):
    scores = {name: protocol.primary(runs[0])["recall@100"] for name, runs in lists.items()}
    assert scores["covisitation"] > scores["popularity"]


def test_bootstrap_resamples_visitors_not_sessions():
    # 2 visitors, one with 99 identical sessions: treating sessions as independent would be narrow
    values = np.r_[np.ones(99), np.zeros(1)][:, None]
    samples = user_bootstrap(values, np.r_[np.zeros(99), 1], n_resamples=500)
    assert interval(samples[:, 0]) == (0.0, 1.0)
