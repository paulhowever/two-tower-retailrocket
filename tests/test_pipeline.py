"""The stages end to end on a tiny synthetic set, and the guards between them."""

import json
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from twotower import pipeline
from twotower.data.splits import UnifiedSplits


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    configs = str(Path(__file__).resolve().parents[1] / "configs")
    overrides = ["data=synthetic", "training=cpu_smoke", "tuning=smoke", "device=cpu"]
    overrides += ["data.n_users=600", "data.n_items=300", "final_seeds=[1,2]"]
    overrides += ["mlflow.enabled=false", "eval.bootstrap_resamples=20"]
    overrides += [
        f"paths.{k}={root}/{k}" for k in ("processed_dir", "artifacts_dir", "reports_dir")
    ]
    with initialize_config_dir(configs, version_base=None):
        cfg = compose("config", overrides=overrides)
    pipeline.prepare(cfg)
    pipeline.tune_baselines(cfg)
    pipeline.tune_two_tower(cfg)
    pipeline.train_final(cfg)
    pipeline.build_indexes(cfg)
    return cfg


def test_report_has_every_model(cfg):
    pipeline.evaluate(cfg)
    table = pd.read_csv(pipeline.reports_dir(cfg) / "comparison.csv", index_col="model")
    assert list(table.index) == ["popularity", "covisitation", "als", "two_tower"]
    assert table.notna().all().all()


def test_slice_differences_agree_with_the_report(cfg):
    pipeline.evaluate(cfg)
    pipeline.compare_slices(cfg)
    reports = pipeline.reports_dir(cfg)
    differences = pd.read_csv(reports / "slice_differences.csv")
    comparison = pd.read_csv(reports / "comparison.csv", index_col="model")
    overall = differences[differences["grouping"] == "all sessions"]
    for _, row in overall.iterrows():
        expected = (
            comparison.loc["als", row["metric"]] - comparison.loc["covisitation", row["metric"]]
        )
        assert row["difference"] == pytest.approx(expected, abs=2e-6)
    assert (differences["low"] <= differences["high"]).all()


def test_exactly_one_configuration_is_selected_per_family(cfg):
    for family in ("popularity", "covisitation", "als", "two_tower"):
        tried = pd.read_csv(pipeline.reports_dir(cfg) / f"tuning_{family}.csv")
        assert tried["selected"].sum() == 1
        assert tried.loc[tried["selected"], "recall@100"].item() == tried["recall@100"].max()


def test_tuning_never_opens_the_final_fold(cfg, monkeypatch):
    opened = []
    load = UnifiedSplits.load
    monkeypatch.setattr(
        UnifiedSplits, "load", lambda path: opened.append(Path(path).name) or load(path)
    )
    pipeline.tune_baselines(cfg)
    pipeline.tune_two_tower(cfg)
    assert set(opened) == {"tune"}


def test_index_of_other_weights_is_refused(cfg):
    weights = pipeline.model_dir(cfg, 1) / "model_state.pt"
    original = weights.read_bytes()
    try:
        weights.write_bytes((pipeline.model_dir(cfg, 2) / "model_state.pt").read_bytes())
        with pytest.raises(RuntimeError, match="other weights"):
            pipeline.load_index(cfg, 1)
    finally:
        weights.write_bytes(original)


def test_selected_two_tower_keeps_the_number_of_epochs(cfg):
    path = Path(cfg.paths.artifacts_dir) / "selected" / cfg.data.name / "two_tower.json"
    assert json.loads(path.read_text())["best_epoch"] >= 1
