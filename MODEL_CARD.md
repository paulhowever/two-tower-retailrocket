# Model Card — Two-Tower Session Retriever

## Model details

- **Type:** two-tower (bi-encoder) retrieval model for session-based product recommendation.
- **Query tower:** session encoder (`mean` / `attention` / `gru` / `sasrec`) over item + category
  embeddings, MLP head, L2-normalized.
- **Item tower:** item + category embedding, MLP head, L2-normalized. Shares the item-embedding table
  with the query tower.
- **Scoring:** temperature-scaled cosine similarity; retrieval via FAISS inner-product index.
- **Training:** in-batch sampled-softmax cross-entropy + logQ correction + Mixed Negative Sampling.
- **Version:** 0.1.0 · **License:** MIT.

## Intended use

- **In scope:** candidate generation (retrieval) for e-commerce session recommendation; offline
  experimentation and as a baseline/component in a larger ranking stack.
- **Out of scope:** final ranking without a downstream ranker; high-stakes or fairness-sensitive
  decisioning; domains without session structure.

## Training data

- [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset): ~2.76M
  view/cart/transaction events, item category tree, 4.5 months.
- Sessionized on 30-minute gaps; global temporal split (see [methodology](docs/methodology.md)); item
  properties beyond category are hashed in the source data.

## Evaluation

- Full-catalog ranking, seen items masked. Metrics: Recall@K, Precision@K, NDCG@K, MAP@K, MRR@K plus
  coverage, Gini, novelty, intra-list diversity, ARP. Sliced by user activity and category
  popularity. See [`docs/results.md`](docs/results.md).

## Limitations & ethical considerations

- **Cold start:** items/users with little training signal are served worse; the item tower's use of
  category partially mitigates cold items but hashed properties cap content richness.
- **Popularity bias:** like most retrieval models it can over-expose head items; we *measure*
  amplification (Gini/ARP vs. catalog).
- **Diversity:** retrieval optimized purely for Recall can reduce list diversity; intra-list
  diversity is tracked and a diversity re-rank is a documented next step.
- **Data provenance:** RetailRocket is anonymized behavioral data; no PII is used. Behavioral
  recommenders can create feedback loops.

## How to reproduce

```bash
make setup && make data && make baselines && make train && make index && make eval
```
