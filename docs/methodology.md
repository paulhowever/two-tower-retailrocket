# Methodology

## Problem

Retrieve a small set of candidate products a user is likely to interact with next, given the
**history and context of their current session**. This is the *candidate generation* (retrieval)
stage of a recommender — optimized for high Recall@100 rather than final ranking precision.

## Hypothesis

A learned **two-tower bi-encoder** that encodes the whole session (order + context) into a dense
query vector will retrieve better candidates than a **co-visitation** session baseline, because it
generalizes across items via a shared embedding space instead of relying only on observed item-item
co-occurrence.

## Data & splitting

- **Dataset:** [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) —
  ~2.76M events (view / add-to-cart / transaction), item category tree, 4.5 months.
- **Sessionization:** a visitor's event stream is cut on 30-minute inactivity gaps
  (`src/twotower/data/sessionize.py`).
- **Split:** a **global temporal split** on a wall-clock cutoff (most recent 10% of sessions →
  test, preceding 10% → validation), *not* per-user leave-one-out. Per-user LOO leaks the future
  and inflates sequential metrics; a global temporal split is the current best practice
  ([Kucharuk et al., "Time to Split", RecSys'25](https://arxiv.org/abs/2507.16289)).
- **Unified splits:** the split is frozen into one [`UnifiedSplits`](../src/twotower/data/splits.py)
  artifact loaded identically by every model. This is what makes the offline comparison fair.
- **Preprocessing:** p-core filtering (drop items with < `min_item_freq` train interactions),
  optional top-N item cap to keep training laptop-tractable.

## Model & training

- **Two towers, shared item-embedding table, separate MLP heads.** The query tower runs a swappable
  session encoder (`mean` / `attention` / `gru` / `sasrec`); the item tower embeds a single
  candidate. Outputs are L2-normalized and scored by temperature-scaled cosine similarity.
- **Loss:** in-batch **sampled-softmax cross-entropy** with **logQ correction** (debiases popular
  in-batch negatives; Yi et al., RecSys 2019) and **Mixed Negative Sampling** (adds uniform catalog
  negatives). Accidental in-batch hits are masked.
- **Retrieval:** the item tower is precomputed into a FAISS index (`normalize_L2` + inner product);
  only the query tower runs online.

## Evaluation

Full-catalog ranking (no sampled metrics — those are provably inconsistent, Krichene & Rendle
KDD'20), seen items masked. We report Recall@K, Precision@K, NDCG@K, MAP@K, MRR@K and beyond-accuracy
metrics (coverage, Gini, novelty, intra-list diversity, ARP), sliced by user activity and category
popularity. See [`evaluation_protocol.md`](evaluation_protocol.md).
