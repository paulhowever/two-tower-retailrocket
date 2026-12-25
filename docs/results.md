# Results

The tables on this page are written by `make docs` from the CSV files in
[`artifacts/reports/retailrocket`](../artifacts/reports/retailrocket); a test compares them.
How the numbers are obtained: [evaluation_protocol.md](evaluation_protocol.md).

## Test period

<!-- generated: headline -->
| Model | Recall@100 | NDCG@10 | Two-tower minus model, Recall@100 |
| --- | --- | --- | --- |
| Popularity | 0.0585 [0.0551, 0.0623] | 0.0061 [0.0052, 0.0072] | +0.6325 [+0.6223, +0.6425] |
| Co-visitation | 0.6147 [0.6051, 0.6241] | 0.2534 [0.2473, 0.2595] | +0.0764 [+0.0699, +0.0825] |
| ALS | 0.7397 [0.7292, 0.7495] | 0.2489 [0.2429, 0.2552] | -0.0486 [-0.0534, -0.0436] |
| Two-tower (mean of 3 seeds) | 0.6911 [0.6816, 0.7002] | 0.2032 [0.1984, 0.2081] | — |
<!-- end -->

In brackets: 95% bootstrap intervals over visitors.

<!-- generated: comparison -->
| Model | Recall@10 | Recall@20 | Recall@50 | Recall@100 | NDCG@10 | mrr@10 | coverage@100 | gini@100 | popularity@10 | categories@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.0130 | 0.0170 | 0.0353 | 0.0585 | 0.0061 | 0.0040 | 0.002 | 0.998 | 748 | 6.99 |
| Co-visitation | 0.4050 | 0.4874 | 0.5710 | 0.6147 | 0.2534 | 0.2064 | 0.883 | 0.762 | 148 | 3.33 |
| ALS | 0.4131 | 0.5213 | 0.6621 | 0.7397 | 0.2489 | 0.1983 | 0.925 | 0.567 | 90 | 1.90 |
| Two-tower (mean of 3 seeds) | 0.3467 | 0.4516 | 0.5955 | 0.6911 | 0.2032 | 0.1592 | 0.843 | 0.658 | 111 | 1.97 |
<!-- end -->

## Error analysis

Recall@100 on groups of test sessions. The limits of the groups were fixed before the test period was
scored.

<!-- generated: slices -->
| Grouping | Slice | Sessions | Popularity | Co-visitation | ALS | Two-tower |
| --- | --- | --- | --- | --- | --- | --- |
| target seen with context in fit data | yes | 12,353 | 0.0725 | 0.9346 | 0.9312 | 0.8692 |
| target seen with context in fit data | no | 6,503 | 0.0321 | 0.0071 | 0.3760 | 0.3528 |
| distinct items in context | 1 | 11,922 | 0.0641 | 0.6185 | 0.7713 | 0.7257 |
| distinct items in context | 2-3 | 4,863 | 0.0510 | 0.6307 | 0.7242 | 0.6608 |
| distinct items in context | 4+ | 2,071 | 0.0444 | 0.5553 | 0.5939 | 0.5625 |
| visitor's events in fit data | 0 (new visitor) | 16,522 | 0.0603 | 0.6321 | 0.7635 | 0.7146 |
| visitor's events in fit data | 1-20 | 1,368 | 0.0431 | 0.5782 | 0.6944 | 0.6294 |
| visitor's events in fit data | 21+ | 966 | 0.0497 | 0.3685 | 0.3975 | 0.3754 |
| target's events in fit data | 5-19 | 5,610 | 0.0000 | 0.4494 | 0.6364 | 0.5059 |
| target's events in fit data | 20-99 | 9,038 | 0.0147 | 0.6317 | 0.7741 | 0.7357 |
| target's events in fit data | 100+ | 4,208 | 0.2308 | 0.7987 | 0.8037 | 0.8420 |
<!-- end -->

Do the models find the same targets? For the two-tower model a target counts as found when at
least 2 of the 3 seeds find it.

<!-- generated: overlap -->
| Two-tower against | Both | Only two-tower | Only this model | Neither |
| --- | --- | --- | --- | --- |
| Popularity | 4.7% | 64.6% | 1.1% | 29.6% |
| Co-visitation | 55.6% | 13.7% | 5.9% | 24.8% |
| ALS | 65.2% | 4.2% | 8.8% | 21.9% |
<!-- end -->

## Seeds

The two-tower refits on the test period:

<!-- generated: seeds -->
| Seed | Recall@100 | NDCG@10 |
| --- | --- | --- |
| 42 | 0.6915 | 0.2051 |
| 1337 | 0.6903 | 0.2001 |
| 2024 | 0.6915 | 0.2044 |
<!-- end -->

## What was tried on the tuning fold

The selected row is in bold; the choice is by Recall@100.

Two-tower (stage 2 changes one setting of the stage-1 winner):

<!-- generated: tuning two_tower -->
| stage | encoder | embedding_dim | logq_correction | mns_ratio | temperature | lr | best_epoch | Recall@100 | NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mean | 128 | False | 0.0 | 0.07 | 0.001 | 10 | 0.5888 | 0.1419 |
| 1 | mean | 128 | True | 1.0 | 0.07 | 0.001 | 8 | 0.6399 | 0.1796 |
| 1 | attention | 128 | True | 1.0 | 0.07 | 0.001 | 7 | 0.6363 | 0.1731 |
| 1 | gru | 128 | True | 1.0 | 0.07 | 0.001 | 9 | 0.6716 | 0.1939 |
| 1 | sasrec | 128 | True | 1.0 | 0.07 | 0.001 | 20 | 0.6198 | 0.1505 |
| 2 | gru | 128 | False | 1.0 | 0.07 | 0.001 | 8 | 0.6697 | 0.1722 |
| 2 | gru | 128 | True | 0.0 | 0.07 | 0.001 | 8 | 0.6534 | 0.1842 |
| 2 | gru | 128 | True | 1.0 | 0.05 | 0.001 | 7 | 0.6633 | 0.1848 |
| 2 | gru | 128 | True | 1.0 | 0.1 | 0.001 | 13 | 0.6715 | 0.1960 |
| **2** | **gru** | **128** | **True** | **1.0** | **0.07** | **0.003** | **6** | **0.6898** | **0.1959** |
| 2 | gru | 256 | True | 1.0 | 0.07 | 0.001 | 8 | 0.6703 | 0.1899 |
<!-- end -->

Co-visitation:

<!-- generated: tuning covisitation -->
| context_window | popularity_exponent | Recall@100 | NDCG@10 |
| --- | --- | --- | --- |
| 1 | 0.0 | 0.5719 | 0.2467 |
| 1 | 0.25 | 0.5700 | 0.2415 |
| 1 | 0.5 | 0.5672 | 0.2251 |
| 3 | 0.0 | 0.6091 | 0.2505 |
| 3 | 0.25 | 0.6080 | 0.2472 |
| 3 | 0.5 | 0.6050 | 0.2316 |
| **10** | **0.0** | **0.6119** | **0.2501** |
| 10 | 0.25 | 0.6109 | 0.2474 |
| 10 | 0.5 | 0.6075 | 0.2322 |
| 50 | 0.0 | 0.6117 | 0.2500 |
| 50 | 0.25 | 0.6108 | 0.2473 |
| 50 | 0.5 | 0.6075 | 0.2322 |
<!-- end -->

ALS:

<!-- generated: tuning als -->
| factors | regularization | alpha | Recall@100 | NDCG@10 |
| --- | --- | --- | --- | --- |
| 128 | 0.1 | 30.0 | 0.6059 | 0.1599 |
| 128 | 0.1 | 100.0 | 0.6814 | 0.1882 |
| 128 | 0.1 | 300.0 | 0.7181 | 0.2124 |
| 128 | 0.1 | 1000.0 | 0.7280 | 0.2372 |
| 256 | 0.1 | 30.0 | 0.6895 | 0.1979 |
| 256 | 0.1 | 100.0 | 0.7368 | 0.2228 |
| 256 | 0.1 | 300.0 | 0.7449 | 0.2404 |
| 256 | 0.1 | 1000.0 | 0.7379 | 0.2517 |
| 512 | 0.1 | 30.0 | 0.7303 | 0.2302 |
| **512** | **0.1** | **100.0** | **0.7473** | **0.2504** |
| 512 | 0.1 | 300.0 | 0.7431 | 0.2568 |
| 512 | 0.1 | 1000.0 | 0.7297 | 0.2553 |
<!-- end -->

The best ALS value has the most factors that were tried, so it sits on the edge of the grid. Going from
256 to 512 factors moved the best Recall@100 from 0.7449 to 0.7473, so more factors might add a little;
they were not tried. The best learning rate of the two-tower model is also the highest one tried.

Popularity:

<!-- generated: tuning popularity -->
| window_days | Recall@100 | NDCG@10 |
| --- | --- | --- |
| all | 0.0443 | 0.0038 |
| 30.0 | 0.0492 | 0.0064 |
| **7.0** | **0.0515** | **0.0051** |
| 3.0 | 0.0474 | 0.0037 |
| 1.0 | 0.0381 | 0.0042 |
<!-- end -->

## Data

<!-- generated: data -->
| Quantity | Value |
| --- | --- |
| events | 2,756,101 |
| visitors | 1,407,580 |
| items | 235,061 |
| sessions with 2+ events | 382,780 |
| share of them ending on an item already seen | 0.478 |
| tune: fit sessions | 277,037 |
| tune: fit period ends | 2015-08-18 |
| tune: catalogue items | 42,777 |
| tune: held-out sessions before the catalogue filter | 25,511 |
| tune: held-out sessions | 18,225 |
| tune: held-out visitors | 15,861 |
| tune: held-out period ends | 2015-09-02 |
| final: fit sessions | 313,449 |
| final: fit period ends | 2015-09-02 |
| final: catalogue items | 46,318 |
| final: held-out sessions before the catalogue filter | 26,248 |
| final: held-out sessions | 18,856 |
| final: held-out visitors | 16,458 |
| final: held-out period ends | 2015-09-18 |
<!-- end -->

## Not measured

- Response time of the model, the index or the service.
- Recall of the approximate indexes (`IVF`, `HNSW`) against the exact one.
- New items: anything with fewer than 5 events before the cut is outside the catalogue.
- Stability over time: there is one test period.
- Any effect on users. This is an offline comparison on logged data.
