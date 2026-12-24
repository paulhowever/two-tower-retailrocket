# Evaluation protocol

This is the single, reusable harness every model is scored through. A model plugs in by producing a
`RetrievalOutput`; the protocol owns metrics, slicing, and reporting. Because every model consumes
the same frozen [`UnifiedSplits`](../src/twotower/data/splits.py), comparisons are apples-to-apples
by construction.

## The contract

```python
from twotower.eval import EvaluationProtocol, RetrievalOutput

output = RetrievalOutput(
    model_name="two_tower_sasrec",
    user_ids=...,  # (N,)
    recommended=...,  # (N, Kmax) rank-ordered item indices
    ground_truth=[...],  # (N,) sets of held-out relevant items
    target_categories=...,  # (N,) category index of each target
)
protocol = EvaluationProtocol(splits, cfg.eval, item_embeddings=item_emb)  # item_emb enables ILD
report = protocol.evaluate(output)  # overall + per-slice + catalog metrics
table = protocol.compare([base_a, base_b, output])  # unified comparison + Δ% vs baseline
```

## Metrics

**Accuracy** (`src/twotower/eval/metrics.py`), per-instance and averaged, at K ∈ {10, 20, 50, 100}:

| Metric | Notes |
|---|---|
| Recall@K | hits / min(K, \|G\|) |
| Precision@K | hits / K |
| HitRate@K | 1 if any hit |
| NDCG@K | ideal DCG over **min(K, \|G\|)** relevant items (correct implicit-feedback IDCG) |
| MAP@K | mean average precision |
| MRR@K | reciprocal rank of first hit |

**Beyond-accuracy** (`src/twotower/eval/catalog_metrics.py`):

| Metric | What it exposes |
|---|---|
| Catalog coverage@K | fraction of catalog ever recommended |
| Gini@K | concentration of exposure (popularity bias); compare to catalog Gini to see *amplification* |
| Shannon entropy@K | complementary diversity of exposure |
| Novelty@K | mean self-information `-log2 p(i)` (low = popular-biased) |
| ARP@K | average recommendation popularity (the direct bias number) |
| Intra-list diversity@K | `1 - mean pairwise cosine` of recommended item embeddings |

## Rules that keep it honest

- **Full-catalog ranking** — no sampled negatives at eval time (sampled metrics are inconsistent,
  Krichene & Rendle KDD'20).
- **Seen-item masking** — items in the session prefix are never re-recommended.
- **Correct IDCG** — normalized over `min(K, |G|)`, not a fixed 1 or K.

## Slicing

Every instance is assigned to exactly one bucket per grouping (`src/twotower/eval/slicing.py`):

- **User activity:** `cold` (0–2 train interactions), `warm` (3–20), `hot` (21+).
- **Category popularity:** `head` / `mid` / `tail` by the target category's train popularity.

Because metrics are per-instance, a slice is a boolean mask + mean — cheap and composable. Slice
thresholds live in `configs/eval/protocol.yaml`.

## Reporting

`compare()` returns a DataFrame with all metrics plus a `Δ% vs baseline` column for the two headline
metrics. `src/twotower/eval/report.py` renders it to CSV + markdown (written to
`artifacts/reports/<dataset>/`). Report **mean ± std across seeds** and a paired Wilcoxon test vs the
best baseline for a publication-grade claim.
