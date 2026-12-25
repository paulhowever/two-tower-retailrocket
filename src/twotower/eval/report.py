"""Build the report tables and write them as CSV (and markdown for the comparison)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from twotower.eval.bootstrap import interval, user_bootstrap
from twotower.eval.protocol import EvaluationProtocol


def write_table(table: pd.DataFrame, path: str | Path, markdown: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table.round(6)
    table.to_csv(path)
    if markdown:
        path.with_suffix(".md").write_text(table.to_markdown(floatfmt=".4f") + "\n")


def comparison_tables(protocol: EvaluationProtocol, lists: dict[str, list[np.ndarray]], cfg):
    """Score every model.

    ``lists[name]`` holds one ``[N, K]`` array per training seed (one for a baseline). A model's
    per-session score is its mean over seeds. Returns the metric table, bootstrap intervals for the
    two headline metrics, per-seed values and per-session scores.
    """
    primary = [f"recall@{cfg.eval.primary_k_recall}", f"ndcg@{cfg.eval.primary_k_ndcg}"]
    reference = cfg.eval.reference_model
    rows, seed_rows, per_session = {}, [], {}
    for name, runs in lists.items():
        scored = [protocol.per_session(run) for run in runs]
        per_session[name] = sum(scored) / len(scored)
        statistics = pd.DataFrame([protocol.list_statistics(run) for run in runs]).mean()
        rows[name] = {**per_session[name].mean(), **statistics}
        if len(runs) > 1:
            for seed, scores in zip(cfg.final_seeds, scored, strict=True):
                seed_rows.append({"model": name, "seed": seed, **scores[primary].mean()})
    comparison = pd.DataFrame(rows).T.rename_axis("model")

    interval_rows = []
    ref = list(lists).index(reference)
    for metric in primary:
        values = np.column_stack([per_session[name][metric] for name in lists])
        samples = user_bootstrap(
            values, protocol.eval_set.user_ids, cfg.eval.bootstrap_resamples, seed=cfg.seed
        )
        for column, name in enumerate(lists):
            low, high = interval(samples[:, column])
            diff_low, diff_high = interval(samples[:, ref] - samples[:, column])
            interval_rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "value": values[:, column].mean(),
                    "low": low,
                    "high": high,
                    f"{reference} minus model": values[:, ref].mean() - values[:, column].mean(),
                    "difference low": diff_low,
                    "difference high": diff_high,
                }
            )
    intervals = pd.DataFrame(interval_rows).set_index("model")
    return comparison, intervals, pd.DataFrame(seed_rows).set_index("model"), per_session


def slice_table(per_session: dict[str, pd.DataFrame], slices: dict, cfg) -> pd.DataFrame:
    """Primary recall of every model on every slice."""
    recall = f"recall@{cfg.eval.primary_k_recall}"
    rows = []
    for grouping, masks in slices.items():
        for name, mask in masks.items():
            row = {"grouping": grouping, "slice": name, "sessions": int(mask.sum())}
            row["share"] = float(mask.mean())
            for model, scores in per_session.items():
                row[model] = float(scores[recall][mask].mean()) if mask.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index("grouping")


def overlap_table(
    per_session: dict[str, pd.DataFrame], cfg, model: str = "two_tower"
) -> pd.DataFrame:
    """Shares of sessions found by ``model`` and by each other model.

    With several seeds a model counts as finding a target when most seeds do.
    """
    found = {
        name: scores[f"recall@{cfg.eval.primary_k_recall}"].to_numpy() > 0.5
        for name, scores in per_session.items()
    }
    ours = found.pop(model)
    rows = [
        {
            "model": other,
            "both": float((ours & theirs).mean()),
            f"only {model}": float((ours & ~theirs).mean()),
            "only this model": float((~ours & theirs).mean()),
            "neither": float((~ours & ~theirs).mean()),
        }
        for other, theirs in found.items()
    ]
    return pd.DataFrame(rows).set_index("model")


def slice_differences(
    protocol: EvaluationProtocol, lists: dict[str, np.ndarray], slices: dict, cfg
) -> pd.DataFrame:
    """Paired bootstrap differences between saved lists: overall and on every slice.

    ``lists`` holds one ``[N, K]`` array per model. ALS is compared with co-visitation on both
    headline metrics, the two-tower model with ALS on the primary recall of every slice.
    """
    recall, ndcg = f"recall@{cfg.eval.primary_k_recall}", f"ndcg@{cfg.eval.primary_k_ndcg}"
    scores = {name: protocol.per_session(lists[name]) for name in cfg.tuning.baselines}
    scores["two_tower"] = protocol.per_session(lists["two_tower"])
    everything = np.ones(len(protocol.eval_set.targets), dtype=bool)
    jobs = [("als", "covisitation", m, "all sessions", "", everything) for m in (recall, ndcg)]
    jobs += [
        ("two_tower", "als", recall, grouping, name, mask)
        for grouping, masks in slices.items()
        for name, mask in masks.items()
        if mask.any()
    ]
    rows = []
    for model, other, metric, grouping, name, mask in jobs:
        values = np.column_stack([scores[model][metric][mask], scores[other][metric][mask]])
        samples = user_bootstrap(
            values,
            protocol.eval_set.user_ids[mask],
            cfg.eval.bootstrap_resamples,
            seed=cfg.seed,
        )
        low, high = interval(samples[:, 0] - samples[:, 1])
        difference = float((values[:, 0] - values[:, 1]).mean())
        rows.append(
            {
                "model": model,
                "minus": other,
                "metric": metric,
                "grouping": grouping,
                "slice": name,
                "difference": difference,
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def difference_table(
    protocol: EvaluationProtocol,
    per_session: dict[str, pd.DataFrame],
    slices: dict,
    pairs: list[tuple[str, str]],
    cfg,
) -> pd.DataFrame:
    """Paired bootstrap differences of the per-session scores (means over seeds).

    Both headline metrics on all sessions for every pair, the primary recall of the slices for the
    first pair only.
    """
    recall, ndcg = f"recall@{cfg.eval.primary_k_recall}", f"ndcg@{cfg.eval.primary_k_ndcg}"
    everything = np.ones(len(protocol.eval_set.targets), dtype=bool)
    jobs = [(*pair, m, "all sessions", "", everything) for pair in pairs for m in (recall, ndcg)]
    jobs += [
        (*pairs[0], recall, grouping, name, mask)
        for grouping, masks in slices.items()
        for name, mask in masks.items()
        if mask.any()
    ]
    rows = []
    for model, other, metric, grouping, name, mask in jobs:
        values = np.column_stack([per_session[m][metric][mask] for m in (model, other)])
        users = protocol.eval_set.user_ids[mask]
        samples = user_bootstrap(values, users, cfg.eval.bootstrap_resamples, seed=cfg.seed)
        low, high = interval(samples[:, 0] - samples[:, 1])
        row = {"model": model, "minus": other, "metric": metric, "grouping": grouping}
        row |= {"slice": name, "difference": float((values[:, 0] - values[:, 1]).mean())}
        rows.append(row | {"low": low, "high": high})
    return pd.DataFrame(rows).set_index("model")
