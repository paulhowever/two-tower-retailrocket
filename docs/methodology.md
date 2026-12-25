# Methodology

## Question

Given the items a visitor has opened in a session, which new item will they open last? This is the
candidate-generation stage of a recommender: 100 items out of the whole catalogue. Does a learned
two-tower model find the target more often than counting which items are opened together?

## Data

[RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset): views, add-to-cart
events and transactions of one shop from May to September 2015. A visitor's stream is cut into
sessions at gaps longer than 30 minutes; a session keeps its last 50 events. Sizes are in
[results.md](results.md#data), folds and task in [evaluation_protocol.md](evaluation_protocol.md).

Of the item properties only the category is used. The others are hashed values and were not tried.

## Baselines

All three are tuned on the same fold and by the same metric as the two-tower model. Lists that come
out short are filled up with popular items.

- **Popularity**: items by number of events, over all days or only the last ones.
- **Co-visitation**: two items of one session at distance `d` add `1 / d` to their pair weight. A
  candidate's score is the sum of its weights with the last items of the context, the n-th from the
  end counting `1 / n`.
- **ALS** (Hu et al., 2008, [`implicit`](https://github.com/benfred/implicit)): sessions as users.
  A held-out session is folded in from its context.

## Two-tower model

- The query tower encodes the last 20 items of the context (item and category embeddings) with one
  of four encoders: mean, attention pooling, GRU, SASRec-style transformer. The item tower encodes a
  candidate. Both share the embedding tables and have their own MLP head.
- Training pairs are built like the evaluation: every item that is new to its session is a target,
  the items before it are the context.
- Loss: sampled softmax over the in-batch targets plus uniformly drawn catalogue items (mixed
  negative sampling). The logQ correction (Yi et al., RecSys 2019) uses the probability of an item
  under this mixture, not only its in-batch frequency.
- Tuning has two stages: the encoders with fixed loss settings, then single changes to the winner.
  The best epoch of the winner is kept as the number of epochs for the refit on 90% of the sessions.

This is a small search. A wider one could find a better two-tower model; what was tried is in
[results.md](results.md#what-was-tried-on-the-tuning-fold).

## What was wrong in the first version

The code was written in July 2026 and run only on synthetic data. The first run on RetailRocket in
December 2026 needed these corrections:

- The target could be an item of the context, which is masked: a guaranteed miss.
- The option "retrain on train + validation" existed in the config but not in the code.
- Categories were taken from the whole period, including records made after the cut.
- The logQ correction ignored that half of the candidates are drawn uniformly.
- Baselines had fixed parameters, and co-visitation lists could be shorter than 100.
- The per-epoch check used the first 5000 validation sessions, i.e. the earliest days.
- An index built from older weights could be used with a newer model without a warning.
- The GRU used packed sequences, which on Apple GPUs filled the memory and slowed training down.
- On macOS the service crashed on requests: the limit of one FAISS thread, which keeps the OpenMP
  libraries of FAISS and PyTorch apart, was set only in the main thread. This was found after the test
  period had been scored. The evaluation searches in the main thread; its lists for the first seed were
  compared with an exact search without FAISS, and every session had the same hit or miss.
