"""End-to-end pipeline orchestration tying the modules together.

Each function takes the composed Hydra config and runs one stage. Scripts
are thin wrappers over these; keeping the logic here makes it importable and testable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from twotower.baselines import CoVisitationBaseline, PopularityBaseline
from twotower.data.download import ensure_retailrocket, load_events, load_item_categories
from twotower.data.sessionize import sessionize
from twotower.data.splits import UnifiedSplits, build_unified_splits
from twotower.data.synthetic import generate_events
from twotower.eval.protocol import EvaluationProtocol, RetrievalOutput
from twotower.eval.report import per_slice_frame, save_comparison
from twotower.index.build import build_item_index
from twotower.index.faiss_index import FaissIndex
from twotower.index.retrieve import retrieve
from twotower.models.two_tower import TwoTowerModel
from twotower.training.loop import train_two_tower
from twotower.training.seed import resolve_device, seed_everything


def _processed_dir(cfg) -> Path:
    return Path(cfg.paths.processed_dir) / cfg.data.name


def _model_dir(cfg) -> Path:
    return Path(cfg.paths.artifacts_dir) / "model" / cfg.data.name


def _index_path(cfg) -> Path:
    return Path(cfg.paths.artifacts_dir) / "index" / cfg.data.name / "item.index"


def _reports_dir(cfg) -> Path:
    return Path(cfg.paths.reports_dir) / cfg.data.name


# --------------------------------------------------------------------------- data


def prepare(cfg) -> UnifiedSplits:
    seed_everything(cfg.seed)
    if cfg.data.source == "synthetic":
        events, categories = generate_events(
            n_items=cfg.data.n_items,
            n_categories=cfg.data.n_categories,
            n_users=cfg.data.n_users,
            avg_sessions_per_user=cfg.data.avg_sessions_per_user,
            zipf_alpha=cfg.data.zipf_alpha,
            category_stickiness=cfg.data.category_stickiness,
            horizon_days=cfg.data.horizon_days,
            seed=cfg.seed,
        )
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
    splits = build_unified_splits(
        sessions,
        categories,
        val_fraction=cfg.data.val_fraction,
        test_fraction=cfg.data.test_fraction,
        min_item_freq=cfg.data.min_item_freq,
        min_session_len=cfg.data.min_session_len,
        top_n_items=cfg.data.get("top_n_items"),
    )
    splits.save(_processed_dir(cfg))
    print(
        f"[prepare] items={splits.vocab.n_items - 1} categories={splits.vocab.n_categories - 1} "
        f"train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}"
    )
    return splits


# --------------------------------------------------------------------------- baselines


def baseline_outputs(cfg, splits: UnifiedSplits, k: int) -> list[RetrievalOutput]:
    pop = PopularityBaseline(splits).recommend(splits.test, k)
    covis = CoVisitationBaseline(splits).recommend(splits.test, k)
    return [pop, covis]


def run_baselines(cfg) -> None:
    splits = UnifiedSplits.load(_processed_dir(cfg))
    k = max(cfg.eval.k_values)
    outputs = baseline_outputs(cfg, splits, k)
    protocol = EvaluationProtocol(splits, cfg.eval)
    table = protocol.compare(outputs)
    print(table.to_string())


# --------------------------------------------------------------------------- train


def train(cfg) -> TwoTowerModel:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(_processed_dir(cfg))
    model, history = train_two_tower(
        splits,
        cfg.model,
        cfg.training,
        cfg.loss,
        cfg.eval,
        device=device,
        logger=lambda e, m: print(f"[epoch {e}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items())),
    )
    out = _model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model_state.pt")
    OmegaConf.save(cfg.model, out / "model_cfg.yaml")
    (out / "meta.json").write_text(json.dumps({"temperature": cfg.loss.temperature}))
    best = max(history.val_recall, default=0)
    print(f"[train] best val recall@{cfg.eval.primary_k_recall}={best:.4f}")
    return model


def load_trained_model(cfg, splits: UnifiedSplits, device: str) -> TwoTowerModel:
    out = _model_dir(cfg)
    model_cfg = OmegaConf.load(out / "model_cfg.yaml")
    temperature = json.loads((out / "meta.json").read_text())["temperature"]
    model = TwoTowerModel(model_cfg, splits.vocab.n_items, splits.vocab.n_categories, temperature)
    model.load_state_dict(torch.load(out / "model_state.pt", map_location=device))
    return model.to(device).eval()


# --------------------------------------------------------------------------- index


def build_index(cfg) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(_processed_dir(cfg))
    model = load_trained_model(cfg, splits, device)
    index, _ = build_item_index(model, splits.vocab, factory=cfg.index.factory, device=device)
    index.save(_index_path(cfg))
    print(
        f"[index] built {cfg.index.factory} over {index.item_ids.size} items -> {_index_path(cfg)}"
    )


# --------------------------------------------------------------------------- evaluate


def evaluate(cfg) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(_processed_dir(cfg))
    k = max(cfg.eval.k_values)
    model = load_trained_model(cfg, splits, device)

    if _index_path(cfg).exists():
        index = FaissIndex.load(_index_path(cfg))
    else:
        index, _ = build_item_index(model, splits.vocab, factory=cfg.index.factory, device=device)

    item_emb = model.encode_all_items(splits.vocab, device=device)
    two_tower = retrieve(
        model,
        splits.test,
        index,
        k=k,
        model_name=f"two_tower_{cfg.model.name}",
        mask_seen=cfg.eval.mask_seen,
        device=device,
    )
    outputs = [*baseline_outputs(cfg, splits, k), two_tower]

    protocol = EvaluationProtocol(splits, cfg.eval, item_embeddings=item_emb)
    table = protocol.compare(outputs)
    reports = _reports_dir(cfg)
    paths = save_comparison(table, reports, stem="comparison")

    # persist the two-tower output + report for the error-analysis notebook
    report = protocol.evaluate(two_tower)
    per_slice_frame(report.per_slice).to_csv(reports / "two_tower_slices.csv")
    np.savez(
        reports / "two_tower_output.npz",
        recommended=two_tower.recommended,
        user_ids=two_tower.user_ids,
        target_categories=two_tower.target_categories,
        targets=np.array([next(iter(g)) for g in two_tower.ground_truth]),
    )
    print(table.to_string())
    print(f"[evaluate] wrote {paths['markdown']}")
