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

Design choices and why:

- **Shared item-embedding table, separate MLP heads.** Ties both towers to one semantic space and
  helps colder items; the heads stay separate because query and item distributions differ.
- **Swappable session encoder** (`configs/model/*.yaml`) — the single knob that turns the query
  tower from an order-agnostic mean-pool baseline into a SASRec-style transformer. Padding is masked
  in every encoder.
- **L2-norm + temperature.** Retrieval quality is materially better with normalized embeddings and a
  tuned temperature; scoring is then plain cosine.

## Offline vs. online split

```
OFFLINE (batch)                              ONLINE (per request)
─────────────────                            ─────────────────────
item tower ─► embed whole catalog            session ─► query tower ─► q
          ─► FAISS index (normalize+IP)      q ─► FAISS top-K search ─► candidates
          ─► artifacts/index/…               (only the query tower runs online)
```

This is the entire point of a two-tower model: the expensive item side is precomputed into an ANN
index, so serving is one query-tower forward pass plus a vector search. The FastAPI service in
`src/twotower/serving/` implements exactly this path; `configs/index/*.yaml` switches the index
between exact `Flat` and ANN (`IVF`, `HNSW`) via the FAISS index factory.

## Code map

| Concern | Module |
|---|---|
| Data → sessions → unified splits | `src/twotower/data/` |
| Model (embeddings, encoders, towers) | `src/twotower/models/` |
| Training (loss, logQ, MNS, loop) | `src/twotower/training/` |
| Index + retrieval | `src/twotower/index/` |
| Evaluation protocol | `src/twotower/eval/` |
| Baselines | `src/twotower/baselines.py` |
| Serving | `src/twotower/serving/` |
| Orchestration | `src/twotower/pipeline.py`, `scripts/` |
