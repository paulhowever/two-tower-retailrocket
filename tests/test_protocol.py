"""Integration: baselines flow through the shared protocol and produce a comparison table."""

import numpy as np

from twotower.baselines import CoVisitationBaseline, PopularityBaseline
from twotower.eval.protocol import EvaluationProtocol


def test_comparison_table_has_metrics_and_deltas(mini_splits, eval_cfg):
    pop = PopularityBaseline(mini_splits).recommend(mini_splits.test, k=100)
    covis = CoVisitationBaseline(mini_splits).recommend(mini_splits.test, k=100)
    protocol = EvaluationProtocol(mini_splits, eval_cfg)
    table = protocol.compare([pop, covis])

    assert {"recall@100", "ndcg@10", "coverage@100", "gini@100"} <= set(table.columns)
    assert "Δ% recall@100" in table.columns
    # baseline row's delta vs itself is exactly zero
    assert np.isclose(table.loc["covisitation", "Δ% recall@100"], 0.0)


def test_per_slice_report_partitions_instances(mini_splits, eval_cfg):
    covis = CoVisitationBaseline(mini_splits).recommend(mini_splits.test, k=100)
    protocol = EvaluationProtocol(mini_splits, eval_cfg)
    report = protocol.evaluate(covis)
    activity_slices = {k: v for k, v in report.per_slice.items() if k.startswith("user_activity")}
    total = sum(s["n"] for s in activity_slices.values())
    assert total == len(covis.ground_truth)  # every instance lands in exactly one activity slice


def test_covisitation_beats_popularity(mini_splits, eval_cfg):
    pop = PopularityBaseline(mini_splits).recommend(mini_splits.test, k=100)
    covis = CoVisitationBaseline(mini_splits).recommend(mini_splits.test, k=100)
    protocol = EvaluationProtocol(mini_splits, eval_cfg)
    table = protocol.compare([pop, covis])
    assert table.loc["covisitation", "recall@100"] > table.loc["popularity", "recall@100"]
