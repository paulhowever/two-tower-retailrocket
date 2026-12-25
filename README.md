# Two-tower retrieval on RetailRocket

![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![license](https://img.shields.io/badge/code-MIT-green)

A visitor has opened a few items of an online shop. Which new item will they open last in this
session? The task is to put it into a list of 100 out of the whole catalogue. Does a learned
**two-tower model** (session encoder + item encoder + FAISS) do this better than counting which items
are opened together?

**ALS wins, not the two-tower model.** Matrix factorization puts the target into the list of 100 in
74.0% of the test sessions, the two-tower model in 69.1%. The two-tower model is behind by 0.0486 in
Recall@100, 95% interval [0.0436, 0.0534]. It does find more targets than counting (co-visitation,
61.5%), but it orders the top of the list worse than both: see NDCG@10.

<!-- generated: headline -->
| Model | Recall@100 | NDCG@10 | Two-tower minus model, Recall@100 |
| --- | --- | --- | --- |
| Popularity | 0.0585 [0.0551, 0.0623] | 0.0061 [0.0052, 0.0072] | +0.6325 [+0.6223, +0.6425] |
| Co-visitation | 0.6147 [0.6051, 0.6241] | 0.2534 [0.2473, 0.2595] | +0.0764 [+0.0699, +0.0825] |
| ALS | 0.7397 [0.7292, 0.7495] | 0.2489 [0.2429, 0.2552] | -0.0486 [-0.0534, -0.0436] |
| Two-tower (mean of 3 seeds) | 0.6911 [0.6816, 0.7002] | 0.2032 [0.1984, 0.2081] | — |
<!-- end -->

**Where it loses:** mostly on rare targets. For items with 5 to 19 earlier events its Recall@100 is
0.5059 against 0.6364 for ALS. For items with 100 or more events the order is reversed, 0.8420
against 0.8037. This fits the explanation that the learned encoder needs more examples per item than
ALS does, but no experiment here tests that directly. The search was also small: 11 two-tower
configurations.

Test period: the last 10% of sessions, scored once after all choices were made on earlier data. In
brackets: 95% bootstrap intervals over visitors. All models rank the same catalogue for the same
sessions. More: [results and error analysis](docs/results.md),
[evaluation protocol](docs/evaluation_protocol.md).

A personal project. Code first written in July 2026, first run on real data in December 2026.

## What is inside

- **Two-tower model** in PyTorch: mean, attention, GRU or SASRec-style session encoder, sampled
  softmax with in-batch and uniform negatives and a logQ correction, exact FAISS search.
- **Baselines** tuned on the same data by the same metric: popularity, item-to-item co-visitation,
  ALS (`implicit`).
- **One evaluation** for all of them: temporal folds, targets that are new to the session, paired
  bootstrap over visitors, error analysis by slices.
- A small FastAPI service that answers from an exported model, covered by tests. It has never served
  real traffic and its speed was not measured. The Docker image was built and called once, with a
  model trained on synthetic data; it was not rebuilt after later changes of the GRU encoder and the
  FAISS wrapper.

```
context items ─► embeddings ─► session encoder ─► MLP ─► unit vector ─┐
                    (shared)                                          ├─► cosine ─► top 100
candidate item ─► embeddings ───────────────────► MLP ─► unit vector ─┘   (FAISS)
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
make setup && make data && make baselines && make train && make index && make eval
```

`make train` first tunes the two-tower model on earlier data, then refits the chosen configuration
with 3 seeds. `make eval` writes the CSV files in `artifacts/reports/retailrocket` and refreshes the
tables on the pages; `tests/test_readme_numbers.py` checks that pages and files agree.

| Folder | Content |
|---|---|
| `src/twotower/data` | download, sessions, temporal folds, training pairs |
| `src/twotower/models`, `training` | towers, encoders, loss, training loop |
| `src/twotower/baselines.py` | popularity, co-visitation, ALS |
| `src/twotower/index`, `eval`, `serving` | FAISS, evaluation, FastAPI service |
| `configs` | Hydra configs, including everything that was tried (`tuning/default.yaml`) |
| `docs` | [methodology](docs/methodology.md), [protocol](docs/evaluation_protocol.md), [architecture](docs/architecture.md), [results](docs/results.md) |

## Limits

- Items with fewer than 5 events before the cut are not in the catalogue, so new items are not tested.
- One shop, one test period of about two weeks, offline data only.
- A small search over configurations: the list is in [results](docs/results.md#what-was-tried-on-the-tuning-fold).
- Results on MPS or CUDA are not bit-for-bit repeatable, so a rerun will differ slightly.

## Data and licence

The code is under the [MIT licence](LICENSE). The dataset is
[RetailRocket on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), licensed
CC BY-NC-SA 4.0 (Kaggle dataset metadata, checked on 2026-12-25). Neither the data nor trained
weights are in this repository, only tables of aggregate metrics.
