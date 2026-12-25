"""Version 2: the search sees the tuning fold only, item content respects the cut."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from twotower import pipeline, search, version2
from twotower.data.dataset import NextItemPairs
from twotower.data.features import build_item_features, properties_as_of
from twotower.data.splits import UnifiedSplits
from twotower.data.synthetic import generate_properties
from twotower.diagnosis import diagnose
from twotower.training.loss import full_catalogue_softmax

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("search")
    overrides = ["data=synthetic", "training=cpu_smoke", "tuning=smoke", "search=smoke"]
    overrides += ["device=cpu", "data.n_users=600", "data.n_items=300", "mlflow.enabled=false"]
    overrides += [
        f"paths.{k}={root}/{k}" for k in ("processed_dir", "artifacts_dir", "reports_dir")
    ]
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose("config", overrides=overrides)
    pipeline.prepare(cfg)
    pipeline.tune_baselines(cfg)
    return cfg


def test_search_never_opens_the_final_fold_and_skips_finished_runs(cfg, monkeypatch):
    opened = []
    read = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path: opened.append(Path(path)) or read(path))
    search.search(cfg)
    assert opened and {path.parent.name for path in opened} == {"tune"}
    table = search.table_path(cfg).read_text()
    assert table.count("\n") == 3  # header and two runs
    search.search(cfg)
    assert search.table_path(cfg).read_text() == table


def test_fit_part_can_be_loaded_without_the_holdout(cfg, monkeypatch):
    opened = []
    read = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path: opened.append(Path(path)) or read(path))
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "final"), with_holdout=False)
    assert len(splits.train) and splits.holdout.empty
    assert "holdout.parquet" not in {path.name for path in opened}


def _records(mini_events):
    _, categories = mini_events
    return generate_properties(categories)


def test_property_records_after_the_cut_do_not_reach_the_features(mini_events, mini_folds):
    records, tree = _records(mini_events)
    vocab = mini_folds["tune"].vocab
    cut = int(mini_folds["tune"].train["last_ts"].max())
    late = records.assign(timestamp=cut + 1, value="7")
    late_new = records.assign(timestamp=cut + 1, property="999", value="late words")
    built = [
        build_item_features(properties_as_of(chunks, set(vocab.item2idx), cut), tree, vocab, 8)
        for chunks in ([records], [late, records, late_new])
    ]
    assert np.array_equal(built[0].parents, built[1].parents)
    assert np.array_equal(built[0].content, built[1].content)
    assert built[0].content[1:].any() and not built[0].content[0].any()
    on_time = properties_as_of([records, late.assign(timestamp=cut)], set(vocab.item2idx), cut)
    assert (on_time["value"] == "7").all()  # the last record before the cut wins


def test_both_directions_make_the_first_item_a_target():
    sessions = pd.DataFrame({"item_seq": [[1, 2, 2, 3]]})
    forward = NextItemPairs.from_sessions(sessions, 5)
    both = NextItemPairs.from_sessions(sessions, 5, both_directions=True)
    assert forward.target.tolist() == [2, 3]
    assert both.target.tolist() == [2, 3, 2, 1]
    assert both.context[3, : both.lengths[3]].tolist() == [3, 2, 2]


def test_full_catalogue_softmax_leaves_out_context_and_pad():
    query, items = torch.randn(2, 4), torch.randn(6, 4)
    context, target = torch.tensor([[1, 0], [2, 3]]), torch.tensor([2, 5])
    loss = full_catalogue_softmax(query, items, context, target, temperature=0.5)
    logits = query @ items.T / 0.5
    rows = [([2, 3, 4, 5], 2), ([1, 4, 5], 5)]
    expected = [
        logits[row, allowed].logsumexp(0) - logits[row, hit]
        for row, (allowed, hit) in enumerate(rows)
    ]
    assert loss.item() == pytest.approx(torch.stack(expected).mean().item(), abs=1e-5)


def test_plan_of_the_search_is_valid():
    plan = OmegaConf.to_container(OmegaConf.load(CONFIGS / "search" / "v2.yaml"))
    runs = search.resolve_runs(plan)
    assert len(runs) == len(plan["runs"])
    v1 = OmegaConf.load(CONFIGS / "tuning" / "default.yaml").two_tower.defaults
    chosen = {**v1, "encoder": "gru", "lr": 0.003}  # what version 1 selected
    assert {key: plan["start"][key] for key in chosen} == chosen


def test_fusion_adds_votes_and_keeps_items_unique():
    first, second = np.array([[1, 2, 3]]), np.array([[4, 2, 0]])
    assert version2.fuse(first, second, 0.5, 4)[0].tolist()[:1] == [2]  # in both lists
    assert sorted(version2.fuse(first, second, 0.5, 4)[0].tolist()) == [1, 2, 3, 4]
    assert version2.fuse(first, second, 0.9, 3)[0].tolist() == [2, 1, 3]
    assert version2.fuse(first, second, 0.5, 6)[0].tolist().count(0) == 2


def test_second_reading(cfg, monkeypatch):
    search.search(cfg)
    chosen = version2.choose(cfg)
    assert chosen["run"] == "all-options" and chosen["epochs"] == 1
    opened = []
    read = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path: opened.append(Path(path)) or read(path))
    pipeline.tune_two_tower(cfg)
    pipeline.train_final(cfg)
    version2.train(cfg)
    for version in (1, 2):
        pipeline.build_indexes(cfg, version)
    held_out = [p for p in opened if p.name == "holdout.parquet"]
    assert {p.parent.name for p in held_out} == {"tune"}  # refits do not open the test sessions

    pipeline.evaluate(cfg)
    version2.evaluate(cfg)
    first = pd.read_csv(pipeline.reports_dir(cfg) / "comparison.csv", index_col="model")
    second = pd.read_csv(pipeline.v2_reports_dir(cfg) / "comparison.csv", index_col="model")
    assert list(second.index) == [*first.index, "two_tower_v2", "hybrid"]
    pd.testing.assert_frame_equal(first, second.loc[first.index])
    differences = pd.read_csv(pipeline.v2_reports_dir(cfg) / "differences.csv")
    overall = differences[differences["grouping"] == "all sessions"]
    for _, row in overall.iterrows():
        expected = second.loc[row["model"], row["metric"]] - second.loc[row["minus"], row["metric"]]
        assert row["difference"] == pytest.approx(expected, abs=2e-6)


def test_second_reading_is_refused_when_there_is_one(cfg, tmp_path):
    real = OmegaConf.merge(cfg, {"data": {"source": "kaggle"}, "paths": {"reports_dir": tmp_path}})
    out = pipeline.v2_reports_dir(real)
    out.mkdir(parents=True)
    (out / "lists.npz").touch()
    with pytest.raises(RuntimeError, match="already read"):
        version2.evaluate(real)


def test_final_choice_follows_the_rule_of_the_protocol():
    """The committed choice is the best finalist by the committed table of seeds."""
    plan = OmegaConf.to_container(OmegaConf.load(CONFIGS / "search" / "v2.yaml"))
    reports = CONFIGS.parent / "artifacts" / "reports" / "retailrocket_v2"
    table = pd.read_csv(reports / "tuning_seeds.csv")
    best = table[table["best epoch"]]
    close = best[best["recall@100"] > best["recall@100"].max() - version2.MARGIN]
    winner = close.loc[close["ndcg@10"].idxmax()]
    assert plan["final"]["run"] == plan["finalists"][winner["candidate"]][0]
    assert plan["final"]["epochs"] == winner["epoch"]
    hybrid = pd.read_csv(reports / "tuning_hybrid.csv").query("selected").iloc[0]
    assert plan["final"]["hybrid"] == {"partner": hybrid["partner"], "weight": hybrid["weight"]}


def test_diagnosis_counts_pairs_in_both_directions(cfg):
    table = diagnose(cfg)["value"]
    assert table["training pairs, both directions"] == 2 * table["training pairs, one direction"]
    never = "items with 5-19 events that are never a target, "
    assert table[never + "both directions"] <= table[never + "one direction"]
