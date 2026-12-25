# Results

The tables on this page are written by `make docs` from the CSV files in
[`artifacts/reports/retailrocket`](../artifacts/reports/retailrocket) (first reading of the test period,
version 1) and [`artifacts/reports/retailrocket_v2`](../artifacts/reports/retailrocket_v2) (version 2);
a test compares them. How the numbers are obtained: [evaluation_protocol.md](evaluation_protocol.md),
rules of version 2: [v2_protocol.md](v2_protocol.md).

## Second reading of the test period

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

In brackets: 95% bootstrap intervals over visitors.

- **Recall@100:** version 2 is ahead of ALS by 0.0129 [0.0095, 0.0168] and of version 1 by 0.0615
  [0.0577, 0.0654]. The hybrid is ahead of ALS by 0.0200 [0.0173, 0.0229] and of version 2 alone by 0.0071
  [0.0049, 0.0092].
- **NDCG@10:** version 2 is first, ahead of ALS by 0.0252 [0.0221, 0.0283] and of co-visitation by 0.0206
  [0.0177, 0.0237]. The hybrid is behind version 2 by 0.0038 [0.0018, 0.0059].
- Each of the three seeds of version 2 is ahead of ALS. The intervals do not include the spread between
  seeds or the choice of the configuration.
- On the tuning fold the finalists had shown 0.7560 for version 2 and 0.7638 for the hybrid. Both are a
  little lower here, and so is ALS.
- **This is not a comparison of methods alone.** Version 2 sees item properties, ALS does not. On the
  tuning fold the chosen model without them is behind ALS in Recall@100, 0.7432 against 0.7473, and ahead
  in NDCG@10, 0.2632 against 0.2504 (one seed, run after the test reading as an explanation). ALS with item
  content was not tried.

The evaluation ran once, without errors, on 2026-12-25 at 15:17. The configuration, the number of epochs
and the hybrid had been fixed in commit `c9fa291` at 15:03. The baselines and version 1 were not fitted
again; a test checks that their numbers equal those of the first reading.

<!-- generated: v2 comparison -->
| Model | Recall@10 | Recall@20 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 | Coverage@100 | Gini@100 | Popularity@10 | Categories@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.0130 | 0.0170 | 0.0353 | 0.0585 | 0.0061 | 0.0040 | 0.002 | 0.998 | 748 | 6.99 |
| Co-visitation | 0.4050 | 0.4874 | 0.5710 | 0.6147 | 0.2534 | 0.2064 | 0.883 | 0.762 | 148 | 3.33 |
| ALS | 0.4131 | 0.5213 | 0.6621 | 0.7397 | 0.2489 | 0.1983 | 0.925 | 0.567 | 90 | 1.90 |
| Two-tower v1 (mean of 3 seeds) | 0.3467 | 0.4516 | 0.5955 | 0.6911 | 0.2032 | 0.1592 | 0.843 | 0.658 | 111 | 1.97 |
| Two-tower v2 (mean of 3 seeds) | 0.4446 | 0.5477 | 0.6727 | 0.7526 | 0.2740 | 0.2213 | 0.937 | 0.587 | 88 | 1.75 |
| Hybrid: two-tower v2 + ALS | 0.4404 | 0.5532 | 0.6826 | 0.7597 | 0.2702 | 0.2176 | 0.938 | 0.579 | 88 | 1.77 |
<!-- end -->

### Differences

Paired bootstrap over visitors, scores per session averaged over the seeds. The slices compare version 2
with ALS.

<!-- generated: v2 differences -->
| Difference | Metric | Sessions | Value |
| --- | --- | --- | --- |
| Two-tower v2 minus ALS | Recall@100 | all sessions | +0.0129 [+0.0095, +0.0168] |
| Two-tower v2 minus ALS | NDCG@10 | all sessions | +0.0252 [+0.0221, +0.0283] |
| Two-tower v2 minus Two-tower v1 | Recall@100 | all sessions | +0.0615 [+0.0577, +0.0654] |
| Two-tower v2 minus Two-tower v1 | NDCG@10 | all sessions | +0.0708 [+0.0674, +0.0745] |
| Hybrid minus ALS | Recall@100 | all sessions | +0.0200 [+0.0173, +0.0229] |
| Hybrid minus ALS | NDCG@10 | all sessions | +0.0213 [+0.0196, +0.0231] |
| Hybrid minus Two-tower v2 | Recall@100 | all sessions | +0.0071 [+0.0049, +0.0092] |
| Hybrid minus Two-tower v2 | NDCG@10 | all sessions | -0.0038 [-0.0059, -0.0018] |
| Two-tower v2 minus ALS | Recall@100 | target seen with context in fit data: yes | +0.0032 [-0.0007, +0.0072] |
| Two-tower v2 minus ALS | Recall@100 | target seen with context in fit data: no | +0.0314 [+0.0231, +0.0402] |
| Two-tower v2 minus ALS | Recall@100 | distinct items in context: 1 | +0.0117 [+0.0069, +0.0167] |
| Two-tower v2 minus ALS | Recall@100 | distinct items in context: 2-3 | +0.0049 [-0.0022, +0.0122] |
| Two-tower v2 minus ALS | Recall@100 | distinct items in context: 4+ | +0.0388 [+0.0231, +0.0538] |
| Two-tower v2 minus ALS | Recall@100 | visitor's events in fit data: 0 (new visitor) | +0.0123 [+0.0084, +0.0164] |
| Two-tower v2 minus ALS | Recall@100 | visitor's events in fit data: 1-20 | +0.0073 [-0.0055, +0.0198] |
| Two-tower v2 minus ALS | Recall@100 | visitor's events in fit data: 21+ | +0.0311 [+0.0051, +0.0561] |
| Two-tower v2 minus ALS | Recall@100 | target's events in fit data: 5-19 | +0.0039 [-0.0039, +0.0127] |
| Two-tower v2 minus ALS | Recall@100 | target's events in fit data: 20-99 | +0.0015 [-0.0032, +0.0064] |
| Two-tower v2 minus ALS | Recall@100 | target's events in fit data: 100+ | +0.0493 [+0.0415, +0.0571] |
<!-- end -->

### Error analysis

Recall@100 on groups of test sessions, the same groups as in version 1.

<!-- generated: v2 slices -->
| Grouping | Slice | Sessions | Co-visitation | ALS | Two-tower v1 | Two-tower v2 | Hybrid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target seen with context in fit data | yes | 12,353 | 0.9346 | 0.9312 | 0.8692 | 0.9344 | 0.9446 |
| target seen with context in fit data | no | 6,503 | 0.0071 | 0.3760 | 0.3528 | 0.4073 | 0.4085 |
| distinct items in context | 1 | 11,922 | 0.6185 | 0.7713 | 0.7257 | 0.7830 | 0.7893 |
| distinct items in context | 2-3 | 4,863 | 0.6307 | 0.7242 | 0.6608 | 0.7291 | 0.7395 |
| distinct items in context | 4+ | 2,071 | 0.5553 | 0.5939 | 0.5625 | 0.6327 | 0.6369 |
| visitor's events in fit data | 0 (new visitor) | 16,522 | 0.6321 | 0.7635 | 0.7146 | 0.7758 | 0.7829 |
| visitor's events in fit data | 1-20 | 1,368 | 0.5782 | 0.6944 | 0.6294 | 0.7018 | 0.7096 |
| visitor's events in fit data | 21+ | 966 | 0.3685 | 0.3975 | 0.3754 | 0.4286 | 0.4341 |
| target's events in fit data | 5-19 | 5,610 | 0.4494 | 0.6364 | 0.5059 | 0.6402 | 0.6474 |
| target's events in fit data | 20-99 | 9,038 | 0.6317 | 0.7741 | 0.7357 | 0.7756 | 0.7886 |
| target's events in fit data | 100+ | 4,208 | 0.7987 | 0.8037 | 0.8420 | 0.8531 | 0.8474 |
<!-- end -->

- **Rare targets: caught up, not ahead.** Version 1 had 0.5059 for targets with 5 to 19 events, version 2
  has 0.6402, ALS 0.6364. The interval of the difference to ALS includes zero. The same holds for 20 to 99
  events.
- **Frequent targets:** version 2 is ahead of ALS by 0.0493 for targets with 100 or more events.
- **New pairs:** where the target never met the context in the fit data, version 2 finds 40.7% and ALS
  37.6%. For known pairs the two are equal within the interval.
- **Contexts:** ahead for one item and most of all for four or more; for two or three items the interval
  includes zero.

The slices were compared one by one, without a correction for their number, so a single narrow result
among them should not be read as proof.

Shared targets; a model with several seeds finds a target when at least 2 of 3 seeds do.

<!-- generated: v2 overlap -->
| Two-tower v2 against | Both | Only v2 | Only this model | Neither |
| --- | --- | --- | --- | --- |
| Popularity | 4.8% | 70.7% | 1.0% | 23.5% |
| Co-visitation | 59.4% | 16.1% | 2.0% | 22.5% |
| ALS | 71.0% | 4.5% | 3.0% | 21.5% |
| Two-tower v1 | 66.8% | 8.7% | 2.5% | 22.0% |
| Hybrid | 73.9% | 1.6% | 1.9% | 22.6% |
<!-- end -->

### Seeds

<!-- generated: v2 seeds -->
| Model | Seed | Recall@100 | NDCG@10 |
| --- | --- | --- | --- |
| Two-tower v1 | 42 | 0.6915 | 0.2051 |
| Two-tower v1 | 1337 | 0.6903 | 0.2001 |
| Two-tower v1 | 2024 | 0.6915 | 0.2044 |
| Two-tower v2 | 42 | 0.7540 | 0.2747 |
| Two-tower v2 | 1337 | 0.7530 | 0.2744 |
| Two-tower v2 | 2024 | 0.7509 | 0.2730 |
| Hybrid | 42 | 0.7606 | 0.2703 |
| Hybrid | 1337 | 0.7582 | 0.2703 |
| Hybrid | 2024 | 0.7604 | 0.2700 |
<!-- end -->

## How version 2 was found

Everything in this section is measured on the tuning fold.

The rules were committed before the first run and amended three times during the search, at 13:21, 13:40
and 14:26, each time after some tuning scores had been seen and always before the second test reading. What
was changed and what had been seen by then is in [the protocol](v2_protocol.md). The tables below were
committed only after that reading, because the ignore rules had hidden their folder; the final choice was
committed before it.

### What held version 1 back

<!-- generated: v2 tuning slices -->
| Grouping | Slice | Sessions | Co-visitation | ALS | Two-tower v1 | Two-tower v2 |
| --- | --- | --- | --- | --- | --- | --- |
| target seen with context in fit data | yes | 11,834 | 0.9384 | 0.9409 | 0.8692 | 0.9381 |
| target seen with context in fit data | no | 6,391 | 0.0072 | 0.3887 | 0.3589 | 0.4189 |
| distinct items in context | 1 | 11,621 | 0.6066 | 0.7709 | 0.7195 | 0.7809 |
| distinct items in context | 2-3 | 4,571 | 0.6541 | 0.7517 | 0.6770 | 0.7486 |
| distinct items in context | 4+ | 2,033 | 0.5470 | 0.6021 | 0.5529 | 0.6309 |
| visitor's events in fit data | 0 (new visitor) | 16,023 | 0.6281 | 0.7688 | 0.7126 | 0.7776 |
| visitor's events in fit data | 1-20 | 1,314 | 0.5852 | 0.7207 | 0.6377 | 0.7177 |
| visitor's events in fit data | 21+ | 888 | 0.3581 | 0.3986 | 0.3649 | 0.4234 |
| target's events in fit data | 5-19 | 5,785 | 0.4467 | 0.6474 | 0.5175 | 0.6468 |
| target's events in fit data | 20-99 | 8,718 | 0.6388 | 0.7806 | 0.7394 | 0.7827 |
| target's events in fit data | 100+ | 3,722 | 0.8055 | 0.8246 | 0.8435 | 0.8634 |
<!-- end -->

The columns of the two-tower models are means over their seeds, each seed at its own best epoch.

The pattern is the same as on the test period: version 1 is far behind ALS for rare targets and for
contexts of one item, and ahead of it for frequent targets. So the direction of version 2 could have been
found without the test period. In fact it was found on the test period first, see
[the protocol](v2_protocol.md#where-version-1-stands).

<!-- generated: v2 diagnosis -->
| Quantity | Value |
| --- | --- |
| items with 5-19 fit events | 30,009 |
| training pairs, one direction | 379,615 |
| items with 5-19 events that are never a target, one direction | 18.0% |
| items with 5-19 events that are a target less than 3 times, one direction | 42.2% |
| training pairs, both directions | 759,230 |
| items with 5-19 events that are never a target, both directions | 6.8% |
| items with 5-19 events that are a target less than 3 times, both directions | 20.8% |
| held-out sessions with the pair (context item, target) in fit data | 54.7% |
| held-out sessions with that pair only in the opposite order | 10.1% |
| target among the 100 items closest by content to the last one | 50.8% |
| the same for targets with 5-19 events | 54.0% |
<!-- end -->

- **One direction only.** Version 1 was trained on "earlier item, then later item". 18.0% of the rare
  items were never a target, 42.2% fewer than three times. In 10.1% of the held-out sessions the known
  pair occurs in the fit data only in the opposite order. ALS and co-visitation do not depend on order.
- **The MLP heads were a bottleneck.** With linear heads and nothing else changed, Recall@100 went from
  0.6903 to 0.7326, and training needed 3 epochs instead of 6.
- **The cosine was not.** A plain inner product was worse than the cosine: 0.7357 against 0.7573.
- **Training was not too short.** Recall@100 of version 1 fell after its best epoch while the training
  loss went on falling. The model learns pairs by heart; input dropout helps against that.
- **Item properties say a lot.** For about half of the held-out sessions the target is among the 100
  items closest by property words alone, without any training.

### Every run of version 2

One row per run, in the order in which they were made; the order of the search is in
[`configs/search/v2.yaml`](../configs/search/v2.yaml). The slices are Recall@100 by the number of fit
events of the target and for contexts with one distinct item. Each score is the best epoch of its run,
picked on this same fold, so all of them are optimistic.

<!-- generated: v2 tuning -->
| Group | Run | Starts from | Change | Best epoch | Recall@100 | NDCG@10 | 5-19 events | 20-99 | 100+ | One-item context |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diagnosis | v1 | — | version 1 as chosen | 6 | 0.6903 | 0.1960 | 0.5163 | 0.7380 | 0.8490 | 0.7180 |
| diagnosis | v1-seed2 | v1 | seed 1337 | 6 | 0.6902 | 0.1973 | 0.5188 | 0.7409 | 0.8380 | 0.7210 |
| A | both-directions | v1 | both_directions=True | 6 | 0.7246 | 0.2374 | 0.5907 | 0.7591 | 0.8517 | 0.7544 |
| B | residual-heads | v1 | head=residual | 3 | 0.7317 | 0.2491 | 0.5971 | 0.7624 | 0.8689 | 0.7554 |
| B | linear-heads | v1 | head=linear | 3 | 0.7326 | 0.2488 | 0.6033 | 0.7623 | 0.8641 | 0.7549 |
| B | both+linear | both-directions | head=linear | 2 | 0.7349 | 0.2578 | 0.6086 | 0.7645 | 0.8616 | 0.7603 |
| C | content | both+linear | content_dim=64 | 2 | 0.7501 | 0.2628 | 0.6399 | 0.7748 | 0.8632 | 0.7727 |
| D | input-dropout (stopped) | both+linear | input_dropout=0.2 |  | stopped, no score | stopped, no score | stopped, no score | stopped, no score | stopped, no score | stopped, no score |
| D | input-dropout | content | input_dropout=0.2 | 2 | 0.7573 | 0.2652 | 0.6519 | 0.7819 | 0.8635 | 0.7829 |
| D | full-softmax | content | full_catalogue=True | 2 | 0.7546 | 0.2695 | 0.6496 | 0.7786 | 0.8614 | 0.7800 |
| G | half-life-30 | content | half_life_days=30 | 2 | 0.7498 | 0.2620 | 0.6358 | 0.7762 | 0.8651 | 0.7734 |
| D | lr-0.001 | content | lr=0.001 | 2 | 0.7512 | 0.2653 | 0.6453 | 0.7737 | 0.8630 | 0.7754 |
| D | 5-epochs | content | epochs=5 | 2 | 0.7497 | 0.2658 | 0.6370 | 0.7758 | 0.8638 | 0.7732 |
| B | dim-256 | content | embedding_dim=256 | 2 | 0.7453 | 0.2610 | 0.6318 | 0.7689 | 0.8667 | 0.7698 |
| D | dropout-0.4 | input-dropout | input_dropout=0.4 | 3 | 0.7596 | 0.2631 | 0.6481 | 0.7883 | 0.8659 | 0.7831 |
| H | inner-product | input-dropout | cosine=False temperature=1.0 | 4 | 0.7357 | 0.2512 | 0.6080 | 0.7660 | 0.8632 | 0.7621 |
| D | dropout+full-softmax | input-dropout | full_catalogue=True batch_size=1024 | 2 | 0.7577 | 0.2719 | 0.6475 | 0.7845 | 0.8662 | 0.7825 |
| E | als-start | input-dropout | item_init=als | 2 | 0.7575 | 0.2681 | 0.6427 | 0.7841 | 0.8735 | 0.7817 |
| D | dropout-0.4+full-softmax | dropout+full-softmax | input_dropout=0.4 | 5 | 0.7583 | 0.2735 | 0.6491 | 0.7863 | 0.8624 | 0.7817 |
| seeds | dropout+full-softmax-seed2 | dropout+full-softmax | seed 1337 | 2 | 0.7546 | 0.2729 | 0.6458 | 0.7810 | 0.8619 | 0.7804 |
| seeds | dropout-0.4-seed2 | dropout-0.4 | seed 1337 | 3 | 0.7590 | 0.2636 | 0.6508 | 0.7862 | 0.8632 | 0.7832 |
| seeds | dropout+full-softmax-seed3 | dropout+full-softmax | seed 2024 | 2 | 0.7558 | 0.2709 | 0.6470 | 0.7826 | 0.8622 | 0.7798 |
| seeds | dropout-0.4-seed3 | dropout-0.4 | seed 2024 | 5 | 0.7567 | 0.2711 | 0.6441 | 0.7857 | 0.8638 | 0.7808 |
| explanation | without-content | dropout+full-softmax | content_dim=0 | 2 | 0.7432 | 0.2632 | 0.6237 | 0.7721 | 0.8611 | 0.7673 |
<!-- end -->

What helped, in the order of the search:

| Step | Recall@100 | NDCG@10 |
| --- | --- | --- |
| version 1 | 0.6903 | 0.1960 |
| pairs in both directions | 0.7246 | 0.2374 |
| + linear heads | 0.7349 | 0.2578 |
| + item content | 0.7501 | 0.2628 |
| + input dropout | 0.7573 | 0.2652 |
| + softmax over the whole catalogue | 0.7577 | 0.2719 |

ALS has 0.7473 and 0.2504 on this fold. The last step does not change Recall@100, only the order at the
top of the list; it also halved the batch, to save memory, so two settings changed at once. The run
`without-content` is the chosen model without item properties: 0.7432, behind ALS. It was made after the
second test reading, to explain the result, and nothing was chosen by it.

What did not help (less than 0.003, or worse): a weight for recent sessions, a learning rate of 0.001, a
shorter schedule, wider id embeddings, inner product instead of cosine, id vectors that start from ALS.
Since the start from ALS did not help, no vector of the chosen model comes from ALS.

One run was stopped a few seconds after its start, before any score, to start it again from a better
base; the table names it. The rows of the group "seeds" check the two finalists.

### Choice between the finalists

Mean over three seeds, all seeds of a finalist at the same epoch, as in the refit.

<!-- generated: v2 finalists -->
| Finalist | Epoch | Recall@100 | Range over seeds | NDCG@10 |
| --- | --- | --- | --- | --- |
| dropout+full-softmax | 1 | 0.7488 | 0.7456 to 0.7528 | 0.2548 |
| **dropout+full-softmax** | **2** | **0.7560** | **0.7546 to 0.7577** | **0.2719** |
| dropout+full-softmax | 3 | 0.7543 | 0.7530 to 0.7561 | 0.2772 |
| dropout+full-softmax | 4 | 0.7529 | 0.7521 to 0.7537 | 0.2759 |
| dropout+full-softmax | 5 | 0.7505 | 0.7485 to 0.7530 | 0.2763 |
| dropout-0.4 | 1 | 0.7276 | 0.7241 to 0.7296 | 0.2160 |
| dropout-0.4 | 2 | 0.7545 | 0.7525 to 0.7575 | 0.2542 |
| **dropout-0.4** | **3** | **0.7583** | **0.7563 to 0.7596** | **0.2637** |
| dropout-0.4 | 4 | 0.7572 | 0.7558 to 0.7586 | 0.2682 |
| dropout-0.4 | 5 | 0.7569 | 0.7551 to 0.7590 | 0.2697 |
| dropout-0.4 | 6 | 0.7565 | 0.7540 to 0.7587 | 0.2704 |
<!-- end -->

The rule was set before the seeds were run: the highest mean Recall@100 wins, but a difference below 0.003
is a tie and NDCG@10 decides. `dropout-0.4` has 0.7583 and `dropout+full-softmax` 0.7560, a tie; the
second one has the higher NDCG@10, 0.2719 against 0.2637. It was refitted for 2 epochs.

### Hybrid

Reciprocal rank fusion of the version 2 list with the list of a baseline, 100 items each. Mean over the
three seeds.

<!-- generated: v2 hybrid -->
| Partner | Weight of the two-tower model | Recall@100 | NDCG@10 |
| --- | --- | --- | --- |
| ALS | 0.1 | 0.7473 | 0.2547 |
| ALS | 0.2 | 0.7473 | 0.2597 |
| ALS | 0.3 | 0.7496 | 0.2646 |
| ALS | 0.4 | 0.7594 | 0.2680 |
| **ALS** | **0.5** | **0.7638** | **0.2707** |
| ALS | 0.6 | 0.7608 | 0.2727 |
| ALS | 0.7 | 0.7569 | 0.2735 |
| ALS | 0.8 | 0.7560 | 0.2737 |
| ALS | 0.9 | 0.7560 | 0.2734 |
| Co-visitation | 0.1 | 0.6119 | 0.2597 |
| Co-visitation | 0.2 | 0.6119 | 0.2651 |
| Co-visitation | 0.3 | 0.6299 | 0.2681 |
| Co-visitation | 0.4 | 0.6959 | 0.2707 |
| Co-visitation | 0.5 | 0.7319 | 0.2748 |
| Co-visitation | 0.6 | 0.7508 | 0.2769 |
| Co-visitation | 0.7 | 0.7568 | 0.2772 |
| Co-visitation | 0.8 | 0.7560 | 0.2771 |
| Co-visitation | 0.9 | 0.7560 | 0.2757 |
<!-- end -->

The best partner is ALS with equal weights. Its Recall@100 of 0.7638 is above both parts, 0.7560 for the
two-tower model and 0.7473 for ALS.

## First reading of the test period: version 1

These are the results as they were written after the first reading. A test checks that their files have
not changed. The test period was read a second time later, for version 2 only.

<!-- generated: headline -->
| Model | Recall@100 | NDCG@10 | Two-tower minus model, Recall@100 |
| --- | --- | --- | --- |
| Popularity | 0.0585 [0.0551, 0.0623] | 0.0061 [0.0052, 0.0072] | +0.6325 [+0.6223, +0.6425] |
| Co-visitation | 0.6147 [0.6051, 0.6241] | 0.2534 [0.2473, 0.2595] | +0.0764 [+0.0699, +0.0825] |
| ALS | 0.7397 [0.7292, 0.7495] | 0.2489 [0.2429, 0.2552] | -0.0486 [-0.0534, -0.0436] |
| Two-tower (mean of 3 seeds) | 0.6911 [0.6816, 0.7002] | 0.2032 [0.1984, 0.2081] | — |
<!-- end -->

In brackets: 95% bootstrap intervals over visitors.

- **Recall@100: ALS is first**, then the two-tower model, then co-visitation. All intervals of the
  differences exclude zero.
- **NDCG@10: co-visitation and ALS are close**, with co-visitation ahead by 0.0045 [0.0009, 0.0083].
  The two-tower model is clearly behind both.
- ALS also shows more of the catalogue (coverage) and spreads its lists more evenly (Gini).
- The order of the models by Recall@100 is the same as on the tuning fold.

<!-- generated: comparison -->
| Model | Recall@10 | Recall@20 | Recall@50 | Recall@100 | NDCG@10 | MRR@10 | Coverage@100 | Gini@100 | Popularity@10 | Categories@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.0130 | 0.0170 | 0.0353 | 0.0585 | 0.0061 | 0.0040 | 0.002 | 0.998 | 748 | 6.99 |
| Co-visitation | 0.4050 | 0.4874 | 0.5710 | 0.6147 | 0.2534 | 0.2064 | 0.883 | 0.762 | 148 | 3.33 |
| ALS | 0.4131 | 0.5213 | 0.6621 | 0.7397 | 0.2489 | 0.1983 | 0.925 | 0.567 | 90 | 1.90 |
| Two-tower (mean of 3 seeds) | 0.3467 | 0.4516 | 0.5955 | 0.6911 | 0.2032 | 0.1592 | 0.843 | 0.658 | 111 | 1.97 |
<!-- end -->

### Error analysis of version 1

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

### Why version 1 is behind ALS

What the tables above and below show:

- **Rare targets.** The gap to ALS is largest for targets with 5 to 19 events in the fit data and
  smaller for 20 to 99. For targets with 100 or more events the two-tower model is ahead.
- **Known pairs.** In about two thirds of the sessions the target was already opened together with an
  item of the context in the fit data. Most of the gap comes from these sessions. Co-visitation and ALS
  find over 93% of these targets, the two-tower model 86.9%.
- **No advantage on new pairs.** Where the target never met the context in the fit data, co-visitation
  has almost nothing to offer, and one could hope for the learned model. It is behind ALS there too.
- **Little sequence to encode.** 63% of the contexts hold a single distinct item.

A likely reading: most answers here are pairs of items already seen together. ALS and co-visitation
are fitted to such co-occurrences directly, while the two-tower model learns them by sampled training
steps and does it worse when an item has few examples. This was written before version 2, which tested
some of it: see [above](#what-held-version-1-back). ALS uses vectors of 512 numbers and the two-tower model 128; on the tuning fold a
two-tower model with 256 did not do better than the same one with 128.

Differences with 95% intervals. They were added after the test period had been scored, from the lists
saved by that run; for the two-tower model these are the lists of the first seed, so they differ a
little from the table of slices. Nothing was chosen by them.

<!-- generated: differences -->
| Difference | Metric | Sessions | Value |
| --- | --- | --- | --- |
| ALS minus Co-visitation | Recall@100 | all sessions | +0.1250 [+0.1190, +0.1308] |
| ALS minus Co-visitation | NDCG@10 | all sessions | -0.0045 [-0.0083, -0.0009] |
| Two-tower minus ALS | Recall@100 | target seen with context in fit data: yes | -0.0597 [-0.0657, -0.0533] |
| Two-tower minus ALS | Recall@100 | target seen with context in fit data: no | -0.0264 [-0.0365, -0.0163] |
| Two-tower minus ALS | Recall@100 | distinct items in context: 1 | -0.0467 [-0.0531, -0.0404] |
| Two-tower minus ALS | Recall@100 | distinct items in context: 2-3 | -0.0609 [-0.0721, -0.0501] |
| Two-tower minus ALS | Recall@100 | distinct items in context: 4+ | -0.0275 [-0.0484, -0.0075] |
| Two-tower minus ALS | Recall@100 | visitor's events in fit data: 0 (new visitor) | -0.0492 [-0.0549, -0.0435] |
| Two-tower minus ALS | Recall@100 | visitor's events in fit data: 1-20 | -0.0563 [-0.0790, -0.0346] |
| Two-tower minus ALS | Recall@100 | visitor's events in fit data: 21+ | -0.0207 [-0.0552, +0.0124] |
| Two-tower minus ALS | Recall@100 | target's events in fit data: 5-19 | -0.1262 [-0.1380, -0.1156] |
| Two-tower minus ALS | Recall@100 | target's events in fit data: 20-99 | -0.0391 [-0.0461, -0.0318] |
| Two-tower minus ALS | Recall@100 | target's events in fit data: 100+ | +0.0359 [+0.0269, +0.0452] |
<!-- end -->

### Seeds of version 1

The two-tower refits on the test period. The spread between seeds is far smaller than the gap to ALS.

<!-- generated: seeds -->
| Seed | Recall@100 | NDCG@10 |
| --- | --- | --- |
| 42 | 0.6915 | 0.2051 |
| 1337 | 0.6903 | 0.2001 |
| 2024 | 0.6915 | 0.2044 |
<!-- end -->

### What was tried on the tuning fold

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
- Stability over time: the test period is one stretch of about two weeks, read twice.
- ALS with item content, and the share of each change of version 2 on the test period.
- Any effect on users. This is an offline comparison on logged data.
