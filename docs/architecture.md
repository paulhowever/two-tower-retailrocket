# Architecture

## Two-tower retrieval

```
   SESSION (history + context)                         CANDIDATE ITEM
   item ids  [i1 i2 … iL]                               item id  j
   categories[c1 c2 … cL]                               category cj
        │                                                    │
   ┌────▼─────────── shared item-embedding table ────────────▼────┐
   │        nn.Embedding(item)  +  nn.Embedding(category)          │
   └────┬─────────────────────────────────────────────────────┬───┘
        │  [L, D_in]                                           │ [D_in]
   ┌────▼──────────────┐                               ┌───────▼───────┐
   │  Session encoder  │  mean | attention | gru       │   MLP head    │
   │  (masked pooling) │      | sasrec (transformer)   │  (item tower) │
   └────┬──────────────┘                               └───────┬───────┘
        │  MLP head (query tower)                              │
   ┌────▼──────┐                                          ┌────▼──────┐
   │  L2-norm  │                                          │  L2-norm  │
   └────┬──────┘                                          └────┬──────┘
        └──────────── score = <q, i> / temperature ────────────┘
                      trained with in-batch sampled softmax
                      + logQ correction + Mixed Negative Sampling
```

The picture shows version 1. Version 2 replaces both MLP heads by one linear layer each and adds item
content to the shared embedding: the parent categories and a vector made from the item's property words,
both as known at the cut of the fold. The rest is the same.

- **One embedding table, two heads.** Items of the context and candidates share item and category
  embeddings; the heads differ because a session and an item are different things.
- **The encoder is a config** (`configs/model/*.yaml`): from an order-agnostic mean to a small
  transformer. Padding is masked in all of them.
- **L2-normalized outputs and a temperature.** The score is a cosine, so an inner-product index
  returns the same order as the model.

## Offline vs. online split

```
OFFLINE (batch)                              ONLINE (per request)
─────────────────                            ─────────────────────
item tower ─► embed whole catalog            session ─► query tower ─► q
          ─► FAISS index (normalize+IP)      q ─► FAISS top-K search ─► candidates
          ─► artifacts/model/…               (only the query tower runs online)
```

The item side is computed once, so answering a request takes one pass of the query tower and one index
search. The FastAPI service in `src/twotower/serving/` does this. All reported numbers use the exact
`Flat` index; `configs/index/` also has `IVF` and `HNSW`. Their recall and the latency of the service
were not measured.

## Code map

| Concern | Module |
|---|---|
| Data → sessions → folds | `src/twotower/data/` |
| Model (embeddings, encoders, towers) | `src/twotower/models/` |
| Training (loss, logQ, MNS, loop) | `src/twotower/training/` |
| Index + retrieval | `src/twotower/index/` |
| Evaluation protocol | `src/twotower/eval/` |
| Baselines | `src/twotower/baselines.py` |
| Version 2: search on the tuning fold | `src/twotower/search.py`, `configs/search/v2.yaml` |
| Version 2: item content, hybrid, refit, second reading | `src/twotower/data/features.py`, `version2.py` |
| Serving | `src/twotower/serving/` |
| Orchestration | `src/twotower/pipeline.py`, `scripts/` |
