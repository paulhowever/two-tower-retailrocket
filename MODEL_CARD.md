# Model card: two-tower session retriever

- **Task:** 100 candidate items for the next new item of a shopping session.
- **Query tower:** encoder over the last 20 items of the session (item and category embeddings) and an
  MLP head. **Item tower:** the same embeddings and its own MLP head. The score is the cosine.
- **Chosen configuration, number of epochs and everything else tried:**
  [results](docs/results.md#what-was-tried-on-the-tuning-fold).
- **Training data:** RetailRocket sessions up to 2 September 2015. Licence of the data:
  CC BY-NC-SA 4.0. Trained weights are not published.

## Quality on the test period

<!-- generated: headline -->
| Model | Recall@100 | NDCG@10 | Two-tower minus model, Recall@100 |
| --- | --- | --- | --- |
| Popularity | 0.0585 [0.0551, 0.0623] | 0.0061 [0.0052, 0.0072] | +0.6325 [+0.6223, +0.6425] |
| Co-visitation | 0.6147 [0.6051, 0.6241] | 0.2534 [0.2473, 0.2595] | +0.0764 [+0.0699, +0.0825] |
| ALS | 0.7397 [0.7292, 0.7495] | 0.2489 [0.2429, 0.2552] | -0.0486 [-0.0534, -0.0436] |
| Two-tower (mean of 3 seeds) | 0.6911 [0.6816, 0.7002] | 0.2032 [0.1984, 0.2081] | — |
<!-- end -->

ALS finds more targets than this model; it is the better choice for this dataset. Where the model is
behind and where it is ahead: [error analysis](docs/results.md#error-analysis).

## Use

For experiments with candidate generation and as an example of an evaluation. Not for ranking the
final list, and not for a shop as it is: it was trained on one shop's data of 2015 and never tried on
users.

## Limits

- It knows only items with at least 5 events before the cut. For a new item it has no embedding.
- A session of unknown items gets no answer from the service.
- It shows some items far more often than others; coverage and Gini are in
  [results](docs/results.md#test-period).
- Response time was not measured.
- Visitors are anonymous ids in the source data; no personal data is used.
