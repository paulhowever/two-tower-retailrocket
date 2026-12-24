"""The evaluation protocol: one contract every model plugs into.

A model produces a :class:`RetrievalOutput` over the shared :class:`~twotower.data.UnifiedSplits`;
the protocol owns metrics, slicing and reporting. This is what makes offline comparison fair —
identical splits, identical seen-item masking, identical full-catalog ranking for every model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from twotower.data.splits import UnifiedSplits
from twotower.eval import catalog_metrics as cm
from twotower.eval.metrics import ACCURACY_METRICS
from twotower.eval.slicing import category_slices, user_activity_slices


@dataclass
class RetrievalOutput:
    """A model's top-K predictions over the evaluation split."""

    model_name: str
    user_ids: np.ndarray  # [N]
    recommended: np.ndarray  # [N, Kmax] rank-ordered item indices
    ground_truth: list[set[int]]  # [N] held-out relevant items per instance
    target_categories: np.ndarray  # [N] category index of each instance's target


@dataclass
class ProtocolReport:
    model_name: str
    overall: dict[str, float]
    catalog: dict[str, float]
    per_slice: dict[str, dict[str, float]] = field(default_factory=dict)


class EvaluationProtocol:
    """Run the metric suite over retrieval outputs."""

    def __init__(self, splits: UnifiedSplits, cfg, item_embeddings: np.ndarray | None = None):
        self.splits = splits
        self.vocab = splits.vocab
        self.cfg = cfg
        self.item_embeddings = item_embeddings
        self.k_values = list(cfg.k_values)
        self.primary_k_recall = cfg.primary_k_recall
        self.primary_k_ndcg = cfg.primary_k_ndcg
        self.item_freq = splits.vocab.item_freq
        self.n_interactions = float(splits.vocab.item_freq.sum())

    def evaluate(self, output: RetrievalOutput) -> ProtocolReport:
        gt = output.ground_truth
        rec = output.recommended

        overall: dict[str, float] = {}
        # cache per-instance arrays for the two headline metrics (reused by slicing)
        recall_primary = ACCURACY_METRICS["recall"](rec, gt, self.primary_k_recall)
        ndcg_primary = ACCURACY_METRICS["ndcg"](rec, gt, self.primary_k_ndcg)
        for k in self.k_values:
            for name, fn in ACCURACY_METRICS.items():
                overall[f"{name}@{k}"] = float(fn(rec, gt, k).mean())

        catalog = self._catalog_metrics(rec)
        per_slice = self._slice_metrics(output, recall_primary, ndcg_primary)
        return ProtocolReport(output.model_name, overall, catalog, per_slice)

    def _catalog_metrics(self, rec: np.ndarray) -> dict[str, float]:
        kc = self.primary_k_recall
        kd = min(self.primary_k_ndcg, rec.shape[1])
        n_items = self.vocab.n_items
        catalog = {
            f"coverage@{kc}": cm.catalog_coverage(rec, n_items - 1, kc),
            f"gini@{kc}": cm.gini_coefficient(rec, n_items, kc),
            f"entropy@{kc}": cm.shannon_entropy(rec, n_items, kc),
            f"novelty@{kd}": float(
                cm.novelty_at_k(rec, self.item_freq, self.n_interactions, kd).mean()
            ),
            f"arp@{kd}": float(
                cm.average_recommendation_popularity(rec, self.item_freq, kd).mean()
            ),
        }
        if self.item_embeddings is not None and kd >= 2:
            catalog[f"ild@{kd}"] = float(
                cm.intra_list_diversity(rec, self.item_embeddings, kd).mean()
            )
        return catalog

    def _slice_metrics(
        self, output: RetrievalOutput, recall_primary: np.ndarray, ndcg_primary: np.ndarray
    ) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        ua = user_activity_slices(
            output.user_ids, self.splits.user_activity, dict(self.cfg.slices.user_activity)
        )
        cat = category_slices(
            output.target_categories,
            self.vocab,
            self.cfg.slices.category_popularity.head_quantile,
            self.cfg.slices.category_popularity.tail_quantile,
        )
        rk, nk = self.primary_k_recall, self.primary_k_ndcg
        for group, masks in {"user_activity": ua, "category_popularity": cat}.items():
            for slice_name, mask in masks.items():
                key = f"{group}:{slice_name}"
                if mask.sum() == 0:
                    result[key] = {f"recall@{rk}": float("nan"), f"ndcg@{nk}": float("nan"), "n": 0}
                    continue
                result[key] = {
                    f"recall@{rk}": float(recall_primary[mask].mean()),
                    f"ndcg@{nk}": float(ndcg_primary[mask].mean()),
                    "n": int(mask.sum()),
                }
        return result

    def compare(self, outputs: list[RetrievalOutput]) -> pd.DataFrame:
        """Build the unified comparison table with relative deltas vs the configured baseline."""
        reports = {o.model_name: self.evaluate(o) for o in outputs}
        rows = {name: {**r.overall, **r.catalog} for name, r in reports.items()}
        table = pd.DataFrame(rows).T
        baseline = self.cfg.baseline_model
        if baseline in table.index:
            rk, nk = self.primary_k_recall, self.primary_k_ndcg
            for col in [f"recall@{rk}", f"ndcg@{nk}"]:
                base = table.loc[baseline, col]
                table[f"Δ% {col}"] = (table[col] - base) / base * 100.0 if base else np.nan
        return table
