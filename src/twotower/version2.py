"""Version 2 after the search: the hybrid, the refit and the second reading of the test period.

What is refitted and scored stands in ``configs/search/v2.yaml`` under ``final`` and is committed
before the reading. The baselines and version 1 are not fitted again: their lists and weights are
those of the first reading, so their numbers are the same.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from twotower import pipeline
from twotower.baselines import BASELINES
from twotower.data.splits import UnifiedSplits
from twotower.data.vocab import PAD_IDX
from twotower.eval.protocol import EvaluationProtocol
from twotower.eval.report import (
    comparison_tables,
    difference_table,
    overlap_table,
    slice_table,
    write_table,
)
from twotower.eval.slicing import build_slices
from twotower.index.retrieve import retrieve
from twotower.search import baseline_lists, resolve_runs, work_dir
from twotower.training.seed import resolve_device

RRF_K = 60  # the usual constant of reciprocal rank fusion, not tuned
MARGIN = 0.003  # a smaller difference in Recall@100 on the tuning fold is a tie
WEIGHTS = [round(0.1 * step, 1) for step in range(1, 10)]


def fuse(first: np.ndarray, second: np.ndarray, weight: float, k: int) -> np.ndarray:
    """Weighted reciprocal rank fusion of two list arrays ``[N, K]``; ``weight`` is of ``first``."""
    n, width = first.shape
    items = np.concatenate([first, second], axis=1)
    gain = 1.0 / (RRF_K + 1 + np.arange(width))
    votes = np.tile(np.concatenate([weight * gain, (1 - weight) * gain]), (n, 1))
    votes[items == PAD_IDX] = 0.0
    # an item of both lists: add the vote of the second copy to the first and drop the copy
    order = np.argsort(items, axis=1, kind="stable")
    items, votes = np.take_along_axis(items, order, 1), np.take_along_axis(votes, order, 1)
    twin = (items[:, 1:] == items[:, :-1]) & (items[:, 1:] != PAD_IDX)
    votes[:, :-1] += votes[:, 1:] * twin
    votes[:, 1:][twin] = 0.0
    items[:, 1:][twin] = PAD_IDX
    best = np.argsort(-votes, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(items, best, 1)


def final_choice(cfg) -> tuple[dict, dict]:
    """Settings of the chosen run with its number of epochs, and the hybrid."""
    plan = OmegaConf.to_container(cfg.search, resolve=True)
    final = plan["final"]
    settings = resolve_runs(plan)[final["run"]]["settings"]
    return {**settings, "best_epoch": final["epochs"]}, final["hybrid"]


# --------------------------------------------------------------------------- tuning fold


def tuning_lists(cfg, run: str) -> np.ndarray:
    with np.load(work_dir(cfg) / run / "lists.npz") as saved:
        return saved["lists"].astype(np.int64)


def compare_seeds(cfg, candidates: dict[str, list[str]]) -> pd.DataFrame:
    """Mean scores per epoch over the runs of each candidate that differ only in the seed.

    The epoch is the same for all seeds of a candidate, as it is in the refit.
    """
    recall, ndcg = f"recall@{cfg.eval.primary_k_recall}", f"ndcg@{cfg.eval.primary_k_ndcg}"
    rows = []
    for name, runs in candidates.items():
        histories = [
            json.loads((work_dir(cfg) / run / "run.json").read_text())["history"] for run in runs
        ]
        for records in zip(*histories, strict=False):  # up to the shortest run
            scores = [record[recall] for record in records]
            row = {"candidate": name, "epoch": records[0]["epoch"], "seeds": len(runs)}
            row |= {recall: np.mean(scores), "lowest": min(scores), "highest": max(scores)}
            rows.append(row | {ndcg: np.mean([record[ndcg] for record in records])})
    table = pd.DataFrame(rows)
    best = table.groupby("candidate")[recall].transform("max")
    table["best epoch"] = table[recall] == best
    write_table(table.set_index("candidate"), pipeline.v2_reports_dir(cfg) / "tuning_seeds.csv")
    return table


def choose(cfg) -> dict:
    """Apply the rule of the protocol to the finalists, then choose the hybrid of the winner.

    Highest mean Recall@100; among finalists closer to it than ``MARGIN``, the highest NDCG@10.
    """
    finalists = OmegaConf.to_container(cfg.search.finalists)
    table = compare_seeds(cfg, finalists)
    recall, ndcg = f"recall@{cfg.eval.primary_k_recall}", f"ndcg@{cfg.eval.primary_k_ndcg}"
    best = table[table["best epoch"]].drop_duplicates("candidate")
    close = best[best[recall] > best[recall].max() - MARGIN]
    winner = close.loc[close[ndcg].idxmax()]
    runs = finalists[winner["candidate"]]
    hybrid = tune_hybrid(cfg, runs)
    hybrid = hybrid[hybrid["selected"]].iloc[0]
    tuning_slices(cfg, {**cfg.search.get("reference_runs", {}), "two_tower_v2": runs})
    return {
        "run": runs[0],
        "epochs": int(winner["epoch"]),
        "hybrid": {"partner": hybrid["partner"], "weight": float(hybrid["weight"])},
    }


def tune_hybrid(cfg, runs: list[str]) -> pd.DataFrame:
    """Every weight and partner for the hybrid, on the tuning fold; mean over ``runs`` (seeds)."""
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "tune"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    baselines = baseline_lists(cfg, splits, protocol)
    ours = [tuning_lists(cfg, run) for run in runs]
    rows = []
    for partner in ("als", "covisitation"):
        for weight in WEIGHTS:
            scores = [
                protocol.primary(fuse(lists, baselines[partner], weight, protocol.k_max))
                for lists in ours
            ]
            means = pd.DataFrame(scores).mean().to_dict()
            rows.append({"partner": partner, "weight": weight, **means})
    table = pd.DataFrame(rows)
    table["selected"] = table.index == table[f"recall@{cfg.eval.primary_k_recall}"].idxmax()
    write_table(table.set_index("partner"), pipeline.v2_reports_dir(cfg) / "tuning_hybrid.csv")
    return table


def tuning_slices(cfg, runs: dict[str, list[str]]) -> pd.DataFrame:
    """Slices of the tuning fold for the baselines and for saved runs ``{column: runs}`` (means)."""
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "tune"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    lists = {name: [rows] for name, rows in baseline_lists(cfg, splits, protocol).items()}
    lists |= {column: [tuning_lists(cfg, run) for run in names] for column, names in runs.items()}
    per_session = {
        name: sum(protocol.per_session(rows) for rows in seeds) / len(seeds)
        for name, seeds in lists.items()
    }
    table = slice_table(per_session, build_slices(splits, protocol.eval_set, cfg.eval.slices), cfg)
    write_table(table, pipeline.v2_reports_dir(cfg) / "tuning_slices.csv")
    return table


# --------------------------------------------------------------------------- final fold


def train(cfg) -> None:
    pipeline.train_final(cfg, final_choice(cfg)[0], version=2)


def build(cfg) -> None:
    pipeline.build_indexes(cfg, version=2)


def _first_reading(cfg, splits, protocol) -> dict[str, list[np.ndarray]]:
    """Lists of the baselines: those saved by the first reading, or fitted if there are none."""
    path = pipeline.reports_dir(cfg) / "lists.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["targets"], protocol.eval_set.targets):
                raise RuntimeError(f"{path} was written for another fold")
            return {name: [saved[name]] for name in cfg.tuning.baselines}
    contexts, k = protocol.eval_set.contexts, protocol.k_max
    fitted = {
        name: BASELINES[name]().fit(splits, **pipeline.load_selected(cfg, name))
        for name in cfg.tuning.baselines
    }
    return {name: [model.recommend(contexts, k)] for name, model in fitted.items()}


def evaluate(cfg) -> None:
    """The second and last reading of the test period; refuses to run twice on real data."""
    out = pipeline.v2_reports_dir(cfg)
    if cfg.data.source != "synthetic" and (out / "lists.npz").exists():
        raise RuntimeError("the test period was already read for version 2; its results stand")
    _, hybrid = final_choice(cfg)
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "final"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    contexts, k = protocol.eval_set.contexts, protocol.k_max

    lists = _first_reading(cfg, splits, protocol)
    for name, version in (("two_tower", 1), ("two_tower_v2", 2)):
        lists[name] = []
        for seed in cfg.final_seeds:
            model = pipeline.load_trained_model(cfg, splits, seed, device, version)
            index = pipeline.load_index(cfg, seed, version)
            lists[name].append(retrieve(model, contexts, index, k, device))
    partner = lists[hybrid["partner"]][0]
    lists["hybrid"] = [fuse(run, partner, hybrid["weight"], k) for run in lists["two_tower_v2"]]

    np.savez_compressed(  # first, so that a crash in the tables below cannot lead to a new reading
        pipeline.v2_reports_dir(cfg) / "lists.npz",
        targets=protocol.eval_set.targets,
        user_ids=protocol.eval_set.user_ids,
        **{f"{name}__{i}": rows for name, runs in lists.items() for i, rows in enumerate(runs)},
    )
    report(cfg)


def report(cfg) -> None:
    """All tables of the second reading, from the lists that it has saved."""
    out = pipeline.v2_reports_dir(cfg)
    splits = UnifiedSplits.load(pipeline.fold_dir(cfg, "final"))
    protocol = EvaluationProtocol(splits, cfg.eval)
    lists: dict[str, list[np.ndarray]] = {}
    with np.load(out / "lists.npz") as saved:
        if not np.array_equal(saved["targets"], protocol.eval_set.targets):
            raise RuntimeError("lists.npz was written for another fold")
        for key in saved.files:
            if "__" in key:
                lists.setdefault(key.partition("__")[0], []).append(saved[key])
    cfg = OmegaConf.merge(cfg, {"eval": {"reference_model": "two_tower_v2"}})
    comparison, intervals, seeds, per_session = comparison_tables(protocol, lists, cfg)
    slices = build_slices(splits, protocol.eval_set, cfg.eval.slices)
    pairs = [("two_tower_v2", "als"), ("two_tower_v2", "two_tower"), ("hybrid", "als")]
    pairs += [("hybrid", "two_tower_v2")]
    write_table(comparison, out / "comparison.csv", markdown=True)
    write_table(intervals, out / "intervals.csv")
    write_table(seeds, out / "seeds.csv")
    write_table(slice_table(per_session, slices, cfg), out / "slices.csv")
    write_table(overlap_table(per_session, cfg, "two_tower_v2"), out / "overlap.csv")
    differences = difference_table(protocol, per_session, slices, pairs, cfg)
    write_table(differences, out / "differences.csv")
    print(comparison.T.to_string(), differences.to_string(), sep="\n\n")
