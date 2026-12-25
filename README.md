# Two-tower retrieval on RetailRocket

![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![license](https://img.shields.io/badge/code-MIT-green)

A visitor has opened a few items of an online shop. Which new item will they open last in this
session? The task is to put it into a list of 100 out of the whole catalogue. Does a learned
**two-tower model** (session encoder + item encoder + FAISS) do this better than counting which items
are opened together?

**Version 1 lost to ALS, version 2 beats it by a small margin.** The two-tower model of version 2 puts the
target into the list of 100 in 75.3% of the test sessions, matrix factorization (ALS) in 74.0%, version 1
in 69.1%. The lead of version 2 over ALS is 0.0129 in Recall@100, 95% interval [0.0095, 0.0168], and it also
orders the top of the list better: NDCG@10 is higher by 0.0252 [0.0221, 0.0283].

**The lead in Recall@100 rests on item properties**, which ALS does not use. On the tuning data the same
model without them has 0.7432 against 0.7473 for ALS; with them 0.7577. So this shows what a two-tower
model gains from a source that plain ALS cannot take in, not that its way of learning is better.

<!-- generated: v2 headline -->
| Model | Recall@100 | NDCG@10 | Two-tower v2 minus model, Recall@100 |
| --- | --- | --- | --- |
| Popularity | 0.0585 [0.0551, 0.0623] | 0.0061 [0.0052, 0.0072] | +0.6941 [+0.6843, +0.7036] |
| Co-visitation | 0.6147 [0.6051, 0.6241] | 0.2534 [0.2473, 0.2595] | +0.1379 [+0.1322, +0.1436] |
| ALS | 0.7397 [0.7292, 0.7495] | 0.2489 [0.2429, 0.2552] | +0.0129 [+0.0095, +0.0168] |
| Two-tower v1 (mean of 3 seeds) | 0.6911 [0.6816, 0.7002] | 0.2032 [0.1984, 0.2081] | +0.0615 [+0.0577, +0.0654] |
| Two-tower v2 (mean of 3 seeds) | 0.7526 [0.7432, 0.7619] | 0.2740 [0.2684, 0.2801] | — |
| Hybrid: two-tower v2 + ALS | 0.7597 [0.7504, 0.7685] | 0.2702 [0.2643, 0.2764] | -0.0071 [-0.0092, -0.0049] |
<!-- end -->

**Where the lead comes from:** targets with 100 or more earlier events (Recall@100 of 0.8531 against
0.8037 for ALS) and targets that were never seen together with an item of the context (0.4073 against
0.3760). For rare targets, the weak spot of version 1, version 2 has only caught up with ALS: 0.6402 against
0.6364, and the interval of the difference includes zero.

**What I would ship** is the hybrid of both lists: it finds the most targets, 0.7597, and is ahead of ALS
by 0.0200 [0.0173, 0.0229]. Its NDCG@10 is slightly below that of version 2 alone.

**The test period has been read twice.** It is the last 10% of sessions. The first reading scored
version 1 and the baselines; version 1 clearly lost to ALS. Version 2 was then developed on earlier data
only, by [rules](docs/v2_protocol.md) committed before its first run and amended three times during the
search, each time after tuning scores had been seen. Then the test period was read one more time, for one
fixed configuration. So no setting of version 2 was fitted to the test period. One
reservation remains: the decision to work on rare items came after the first test results had been seen.
The tuning data show the same weakness of version 1. There is no fresh test period to confirm the result
on.

In brackets: 95% bootstrap intervals over visitors. All models rank the same catalogue for the same
sessions. More: [results, error analysis and every run](docs/results.md),
[evaluation protocol](docs/evaluation_protocol.md).

A personal project. Code first written in July 2026, first run on real data in December 2026.

## What changed from version 1 to version 2

All on the tuning fold, Recall@100, where ALS has 0.7473 and version 1 has 0.6903:

| Change, one after the other | Recall@100 |
| --- | --- |
| Training pairs in both directions, not only "earlier item, then later item" | 0.7246 |
| Linear heads instead of an MLP in both towers | 0.7349 |
| Item content: parent categories and hashed properties, as known at the cut | 0.7501 |
| Dropout on the item vectors | 0.7573 |
| Softmax over the whole catalogue instead of sampled negatives | 0.7577 |

The last step also halved the batch, to save memory; its gain is in NDCG@10. These scores are optimistic,
because runs were compared on the same data. What did not help is in the [results](docs/results.md#every-run-of-version-2).

## What is inside

- **Two-tower model** in PyTorch: mean, attention, GRU or SASRec-style session encoder, item content
  from hashed properties and the category tree, sampled softmax with a logQ correction or a softmax over
  the whole catalogue, exact FAISS search.
- **Baselines** tuned on the same data by the same metric: popularity, item-to-item co-visitation,
  ALS (`implicit`).
- **One evaluation** for all of them: temporal folds, targets that are new to the session, paired
  bootstrap over visitors, error analysis by slices.
- A small FastAPI service that answers from an exported model, covered by tests. It has never served
  real traffic and its speed was not measured. The Docker image was built and called once, with a
  version 1 model trained on synthetic data; it was not rebuilt after later changes.

```
context items ─► embeddings ─► session encoder ─► head ─► unit vector ─┐
                  (shared)                                             ├─► cosine ─► top 100
candidate item ─► embeddings ───────────────────► head ─► unit vector ─┘   (FAISS)
```

## Run it

Needs [uv](https://docs.astral.sh/uv/). Without a Kaggle account, on a small synthetic set (about a
minute on a laptop CPU; its numbers mean nothing):

```bash
make setup
make smoke
```

On RetailRocket (needs a Kaggle API token, downloads 291 MB):

```bash
make setup && make data && make baselines
make train && make index && make eval   # version 1 and the first reading
make v2 && make v2-eval                 # version 2: search, choice, refit, second reading
```

`make v2` runs the search on the tuning fold, applies the rule for the choice and refits what stands
under `final` in `configs/search/v2.yaml` with 3 seeds. The tables on the pages are written from
the CSV files in `artifacts/reports/`; `tests/test_readme_numbers.py` checks that pages and files agree.

| Folder | Content |
|---|---|
| `src/twotower/data` | download, sessions, temporal folds, training pairs, item content |
| `src/twotower/models`, `training` | towers, encoders, losses, training loop |
| `src/twotower/search.py`, `version2.py` | search on the tuning fold; hybrid, refit, second reading |
| `src/twotower/baselines.py` | popularity, co-visitation, ALS |
| `src/twotower/index`, `eval`, `serving` | FAISS, evaluation, FastAPI service |
| `configs` | Hydra configs, including everything that was tried (`tuning/default.yaml`, `search/v2.yaml`) |
| `docs` | [methodology](docs/methodology.md), [evaluation protocol](docs/evaluation_protocol.md), [protocol of version 2](docs/v2_protocol.md), [architecture](docs/architecture.md), [results](docs/results.md) |

## Limits

- Items with fewer than 5 events before the cut are not in the catalogue, so new items are not tested.
- One shop, one test period of about two weeks, offline data only.
- ALS does not see item properties, version 2 does. A matrix factorization that uses them was not tried.
- Results on MPS or CUDA are not bit-for-bit repeatable, so a rerun will differ slightly.

## Data and licence

The code is under the [MIT licence](LICENSE). The dataset is
[RetailRocket on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), licensed
CC BY-NC-SA 4.0 (Kaggle dataset metadata, checked on 2026-12-25). Neither the data nor trained
weights are in this repository, only tables of aggregate metrics.
