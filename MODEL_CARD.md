# Model card: two-tower session retriever, version 2

- **Task:** 100 candidate items for the next new item of a shopping session.
- **Query tower:** a GRU over the last 20 items of the session and one linear layer. **Item tower:** one
  linear layer. Both use the same item vector: id, category, parent categories and a projection of the
  item's property words. The score is the cosine.
- **Chosen configuration and everything else tried:**
  [results](docs/results.md#every-run-of-version-2). Rules of the choice:
  [protocol](docs/v2_protocol.md).
- **Training data:** RetailRocket sessions up to 2 September 2015 and item properties recorded up to the
  same moment. Licence of the data: CC BY-NC-SA 4.0. Trained weights are not published.

## Quality on the test period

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

This model finds more targets than ALS, by a small margin, and orders the top of the list better. A hybrid
of the two lists finds more than either. Where the model is ahead and where it is not:
[error analysis](docs/results.md#error-analysis).

The test period was read twice, once for version 1 and once for version 2:
[what that means](docs/evaluation_protocol.md#two-readings-of-the-test-period).

## Use

For experiments with candidate generation and as an example of an evaluation. Not for ranking the
final list, and not for a shop as it is: it was trained on one shop's data of 2015 and never tried on
users.

## Limits

- It knows only items with at least 5 events before the cut. A new item has content but no trained id
  vector; how the model would do on new items was not tested.
- A session of unknown items gets no answer from the service.
- It shows some items far more often than others; coverage and Gini are in
  [results](docs/results.md#second-reading-of-the-test-period).
- Response time was not measured.
- Visitors are anonymous ids in the source data; no personal data is used.
