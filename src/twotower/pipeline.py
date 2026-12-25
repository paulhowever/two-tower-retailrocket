"""The stages of the project. Scripts are thin wrappers over these functions.

prepare -> tune_baselines -> tune_two_tower -> train_final -> build_indexes -> evaluate

Only ``evaluate`` reads the held-out sessions of the ``final`` fold (the test period).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from twotower.baselines import BASELINES
from twotower.data.download import ensure_retailrocket, load_events, load_item_categories
from twotower.data.features import (
    ItemFeatures,
    build_item_features,
    properties_as_of,
    read_property_chunks,
)
from twotower.data.sessionize import sessionize
from twotower.data.splits import UnifiedSplits, build_folds
from twotower.data.synthetic import generate_events, generate_properties
from twotower.eval.protocol import EvaluationProtocol
from twotower.eval.report import (
    comparison_tables,
    overlap_table,
    slice_differences,
    slice_table,
    write_table,
)
from twotower.eval.slicing import build_slices
from twotower.index.build import build_item_index
from twotower.index.faiss_index import FaissIndex
from twotower.index.retrieve import retrieve
from twotower.models.two_tower import TwoTowerModel
from twotower.training.loop import train_two_tower
from twotower.training.mlflow_utils import log_run
from twotower.training.seed import resolve_device, seed_everything

MODEL_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"


def fold_dir(cfg, fold: str) -> Path:
    return Path(cfg.paths.processed_dir) / cfg.data.name / fold


def model_dir(cfg, seed: int, version: int = 1) -> Path:
    name = cfg.data.name if version == 1 else f"{cfg.data.name}_v{version}"
    return Path(cfg.paths.artifacts_dir) / "model" / name / f"seed_{seed}"


def reports_dir(cfg) -> Path:
    return Path(cfg.paths.reports_dir) / cfg.data.name


def v2_reports_dir(cfg) -> Path:
    """Tables of version 2; the folder without a suffix keeps the first test reading."""
    return Path(cfg.paths.reports_dir) / f"{cfg.data.name}_v2"


def _selected_path(cfg, family: str) -> Path:
    return Path(cfg.paths.artifacts_dir) / "selected" / cfg.data.name / f"{family}.json"


def _save_selected(cfg, family: str, params: dict) -> None:
    path = _selected_path(cfg, family)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2) + "\n")


def load_selected(cfg, family: str) -> dict:
    return json.loads(_selected_path(cfg, family).read_text())


# --------------------------------------------------------------------------- data


def prepare(cfg) -> dict[str, UnifiedSplits]:
    seed_everything(cfg.seed)
    if cfg.data.source == "synthetic":
        keys = ("n_items", "n_categories", "n_users", "avg_sessions_per_user", "zipf_alpha")
        keys += ("category_stickiness", "horizon_days")
        events, categories = generate_events(**{k: cfg.data[k] for k in keys}, seed=cfg.seed)
    else:
        ensure_retailrocket(cfg.paths.raw_dir, cfg.data.kaggle_dataset)
        events = load_events(cfg.paths.raw_dir)
        categories = load_item_categories(cfg.paths.raw_dir)

    sessions = sessionize(
        events,
        session_gap_minutes=cfg.data.session_gap_minutes,
        min_session_len=cfg.data.min_session_len,
        max_session_len=cfg.data.max_session_len,
    )
    folds = build_folds(
        sessions,
        categories,
        val_fraction=cfg.data.val_fraction,
        test_fraction=cfg.data.test_fraction,
        min_item_freq=cfg.data.min_item_freq,
        top_n_items=cfg.data.top_n_items,
    )
    ends_on_seen = np.mean([seq[-1] in seq[:-1] for seq in sessions["item_seq"]])
    rows = {
        "events": len(events),
        "visitors": events["user_id"].nunique(),
        "items": events["item_id"].nunique(),
        "sessions with 2+ events": len(sessions),
        "share of them ending on an item already seen": round(float(ends_on_seen), 3),
    }
    for name, splits in folds.items():
        splits.save(fold_dir(cfg, name))
        rows |= {
            f"{name}: fit sessions": len(splits.train),
            f"{name}: fit period ends": _date(splits.train["last_ts"].max()),
            f"{name}: catalogue items": splits.vocab.n_items - 1,
            f"{name}: held-out sessions before the catalogue filter": splits.n_raw_holdout,
            f"{name}: held-out sessions": len(splits.holdout),
            f"{name}: held-out visitors": splits.holdout["user_id"].nunique(),
            f"{name}: held-out period ends": _date(splits.holdout["last_ts"].max()),
        }
    table = pd.DataFrame({"value": rows}).rename_axis("quantity")
    write_table(table, reports_dir(cfg) / "data_summary.csv")
    print(table.to_string())
    return folds


def _date(ms: int) -> str:
    return str(pd.to_datetime(ms, unit="ms").date())


# --------------------------------------------------------------------------- choices on fold "tune"


def _record_choices(cfg, family: str, rows: list[dict]) -> int:
    """Write everything that was tried; return the position of the best row by primary recall."""
    table = pd.DataFrame(rows)
    best = int(table[f"recall@{cfg.eval.primary_k_recall}"].idxmax())
    table["selected"] = table.index == best
    write_table(table.set_index(table.columns[0]), reports_dir(cfg) / f"tuning_{family}.csv")
    return best


def tune_baselines(cfg) -> None:
    splits = UnifiedSplits.load(fold_dir(cfg, "tune"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    for name, grid in cfg.tuning.baselines.items():
        tried = [
            dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())
        ]
        rows = []
        for params in tried:
            started = time.perf_counter()
            model = BASELINES[name]().fit(splits, **params)
            scores = protocol.primary(model.recommend(protocol.eval_set.contexts, protocol.k_max))
            rows.append({**params, **scores})
            seconds = time.perf_counter() - started
            print(f"[tune] {name} {params} {scores} {seconds:.0f}s", flush=True)
            log_run(cfg, f"tune-{name}", params, scores)
        _save_selected(cfg, name, tried[_record_choices(cfg, name, rows)])


# settings of a two-tower run by the config they belong to; the encoder picks the model file
MODEL_KEYS = ("embedding_dim", "category_dim", "content_dim", "head", "last_item_skip")
MODEL_KEYS += ("mlp_hidden", "gru_hidden", "dropout", "input_dropout", "cosine")
TRAINING_KEYS = ("lr", "batch_size", "epochs", "warmup_steps", "weight_decay", "both_directions")
TRAINING_KEYS += ("early_stopping_patience", "half_life_days")
LOSS_KEYS = ("temperature", "logq_correction", "mns_ratio", "full_catalogue")


def split_choice(cfg, choice: dict):
    """Model, training and loss configs for one set of settings; missing ones keep defaults."""

    def pick(keys):
        return {key: choice[key] for key in keys if choice.get(key) is not None}

    model_cfg = OmegaConf.load(MODEL_CONFIGS / f"{choice['encoder']}.yaml")
    return (
        OmegaConf.merge(model_cfg, pick(MODEL_KEYS)),
        OmegaConf.merge(
            OmegaConf.create(OmegaConf.to_container(cfg.training)), pick(TRAINING_KEYS)
        ),
        OmegaConf.create(pick(LOSS_KEYS)),
    )


def training_inputs(cfg, fold: str, splits: UnifiedSplits, choice: dict) -> dict:
    """Item content and starting vectors for a run, both from the fit part of ``fold`` only."""
    inputs = {}
    if choice.get("content_dim"):
        inputs["features"] = fold_features(cfg, fold, splits)
    if choice.get("item_init") == "als":
        inputs["item_init"] = als_item_vectors(cfg, fold, splits, choice["embedding_dim"])
    return inputs


def fold_features(cfg, fold: str, splits: UnifiedSplits) -> ItemFeatures:
    """Item content as of the last fit event of the fold; built once, then read from disk."""
    path = fold_dir(cfg, fold) / "item_features.npz"
    if not path.exists():
        if cfg.data.source == "synthetic":
            keys = ("n_items", "n_categories", "n_users", "avg_sessions_per_user", "zipf_alpha")
            keys += ("category_stickiness", "horizon_days")
            _, categories = generate_events(**{k: cfg.data[k] for k in keys}, seed=cfg.seed)
            records, tree = generate_properties(categories)
            chunks = [records]
        else:
            chunks = read_property_chunks(cfg.paths.raw_dir)
            tree = pd.read_csv(Path(cfg.paths.raw_dir) / "category_tree.csv")
        cut = int(splits.train["last_ts"].max())
        latest = properties_as_of(chunks, set(splits.vocab.item2idx), cut)
        build_item_features(latest, tree, splits.vocab, cfg.data.content_size).save(path)
    return ItemFeatures.load(path)


def als_item_vectors(cfg, fold: str, splits: UnifiedSplits, factors: int) -> np.ndarray:
    """ALS item factors fitted on the fit part of the fold, scaled like a random start."""
    params = {k: v for k, v in load_selected(cfg, "als").items() if k != "factors"}
    path = fold_dir(cfg, fold) / f"als_items_{factors}.npy"
    if not path.exists():
        model = BASELINES["als"]().fit(splits, factors=factors, **params).model
        vectors = np.zeros((splits.vocab.n_items, factors), dtype=np.float32)
        vectors[1:] = model.item_factors
        np.save(path, vectors * (cfg.data.init_std / vectors[1:].std()))
    return np.load(path)


def tune_two_tower(cfg) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(fold_dir(cfg, "tune"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    recall = f"recall@{cfg.eval.primary_k_recall}"
    grid = OmegaConf.to_container(cfg.tuning.two_tower)
    rows: list[dict] = []

    def validate(model):
        contexts = protocol.eval_set.contexts
        lists = retrieve(model, contexts, build_item_index(model), protocol.k_max, device)
        return protocol.primary(lists)

    def run(stage: int, choice: dict) -> None:
        print(f"[tune] two_tower stage {stage} {choice}", flush=True)
        started = time.perf_counter()
        _, history = train_two_tower(
            splits,
            *split_choice(cfg, choice),
            seed=cfg.seed,
            device=device,
            validate=validate,
        )
        best = max(history, key=lambda record: record[recall])
        scores = {k: v for k, v in best.items() if k not in ("epoch", "train_loss")}
        rows.append({"stage": stage, **choice, "best_epoch": best["epoch"], **scores})
        print(f"[tune] {scores} {time.perf_counter() - started:.0f}s", flush=True)
        log_run(cfg, "tune-two_tower", choice, scores)
        _record_choices(cfg, "two_tower", rows)

    for change in grid["stage1"]:
        run(1, {**grid["defaults"], **change})
    stage1_best = max(rows, key=lambda row: row[recall])
    for change in grid["stage2"]:
        run(2, {**{key: stage1_best[key] for key in grid["defaults"]}, **change})

    best = rows[_record_choices(cfg, "two_tower", rows)]
    _save_selected(cfg, "two_tower", {key: best[key] for key in (*grid["defaults"], "best_epoch")})


# --------------------------------------------------------------------------- refit on fold "final"


def train_final(cfg, choice: dict | None = None, version: int = 1) -> None:
    """Refit the selected two-tower configuration on train + val, once per seed."""
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(fold_dir(cfg, "final"), with_holdout=False)
    choice = choice or load_selected(cfg, "two_tower")
    configs = split_choice(cfg, choice)
    inputs = training_inputs(cfg, "final", splits, choice)
    for seed in cfg.final_seeds:
        print(f"[train] seed {seed} {choice}", flush=True)
        model, _ = train_two_tower(
            splits, *configs, seed=seed, device=device, stop_after=choice["best_epoch"], **inputs
        )
        out = model_dir(cfg, seed, version)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model_state.pt")
        OmegaConf.save(configs[0], out / "model_cfg.yaml")


def load_trained_model(
    cfg, splits: UnifiedSplits, seed: int, device: str, version: int = 1
) -> TwoTowerModel:
    out = model_dir(cfg, seed, version)
    state = torch.load(out / "model_state.pt", map_location="cpu")
    model_cfg = OmegaConf.load(out / "model_cfg.yaml")
    return TwoTowerModel.from_state(model_cfg, splits.vocab, state).to(device)


def _weights_hash(cfg, seed: int, version: int) -> str:
    weights = model_dir(cfg, seed, version) / "model_state.pt"
    return hashlib.sha256(weights.read_bytes()).hexdigest()


def build_indexes(cfg, version: int = 1) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(fold_dir(cfg, "final"), with_holdout=False)
    for seed in cfg.final_seeds:
        model = load_trained_model(cfg, splits, seed, device, version)
        index = build_item_index(model, cfg.index)
        path = model_dir(cfg, seed, version) / "item.index"
        index.save(path)
        path.with_suffix(".sha256").write_text(_weights_hash(cfg, seed, version))
        print(f"[index] {cfg.index.factory} over {index.item_ids.size} items -> {path}")


def load_index(cfg, seed: int, version: int = 1) -> FaissIndex:
    """Load the index of a seed; refuse one that was built from other weights."""
    path = model_dir(cfg, seed, version) / "item.index"
    if path.with_suffix(".sha256").read_text() != _weights_hash(cfg, seed, version):
        raise RuntimeError(f"{path} was built from other weights; run `make index` again")
    return FaissIndex.load(path)


# --------------------------------------------------------------------------- the one test reading


def evaluate(cfg) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(fold_dir(cfg, "final"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    contexts, k = protocol.eval_set.contexts, protocol.k_max

    lists: dict[str, list[np.ndarray]] = {}
    for name in cfg.tuning.baselines:
        baseline = BASELINES[name]().fit(splits, **load_selected(cfg, name))
        lists[name] = [baseline.recommend(contexts, k)]
    lists["two_tower"] = []
    for seed in cfg.final_seeds:
        model = load_trained_model(cfg, splits, seed, device)
        lists["two_tower"].append(retrieve(model, contexts, load_index(cfg, seed), k, device))

    out = reports_dir(cfg)
    comparison, intervals, seeds, per_session = comparison_tables(protocol, lists, cfg)
    slices = slice_table(per_session, build_slices(splits, protocol.eval_set, cfg.eval.slices), cfg)
    write_table(comparison, out / "comparison.csv", markdown=True)
    write_table(intervals, out / "intervals.csv")
    write_table(seeds, out / "seeds.csv")
    write_table(slices, out / "slices.csv")
    write_table(overlap_table(per_session, cfg), out / "overlap.csv")
    np.savez_compressed(
        out / "lists.npz",
        targets=protocol.eval_set.targets,
        user_ids=protocol.eval_set.user_ids,
        **{name: runs[0] for name, runs in lists.items()},
    )
    for name, row in comparison.iterrows():
        log_run(cfg, f"test-{name}", {}, row.to_dict())
    print(comparison.T.to_string(), intervals.to_string(), slices.to_string(), sep="\n\n")


def compare_slices(cfg) -> None:
    """Intervals for differences on slices, from the lists that ``evaluate`` has saved."""
    splits = UnifiedSplits.load(fold_dir(cfg, "final"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    with np.load(reports_dir(cfg) / "lists.npz") as saved:
        lists = {name: saved[name] for name in (*cfg.tuning.baselines, "two_tower")}
        if not np.array_equal(saved["targets"], protocol.eval_set.targets):
            raise RuntimeError("lists.npz was written for another fold; run `make eval` again")
    slices = build_slices(splits, protocol.eval_set, cfg.eval.slices)
    table = slice_differences(protocol, lists, slices, cfg)
    write_table(table, reports_dir(cfg) / "slice_differences.csv")
    print(table.to_string())
