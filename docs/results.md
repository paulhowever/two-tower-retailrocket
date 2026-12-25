# Results

The tables on this page are written by `make docs` from the CSV files in
[`artifacts/reports/retailrocket`](../artifacts/reports/retailrocket); a test compares them.
How the numbers are obtained: [evaluation_protocol.md](evaluation_protocol.md).

## Test period

<!-- generated: headline -->
<!-- end -->

In brackets: 95% bootstrap intervals over visitors.

<!-- generated: comparison -->
<!-- end -->

## Error analysis

Recall@100 on groups of test sessions. The limits of the groups were fixed before the test period was
scored.

<!-- generated: slices -->
<!-- end -->

Do the models find the same targets? For the two-tower model a target counts as found when at
least 2 of the 3 seeds find it.

<!-- generated: overlap -->
<!-- end -->

## Seeds

The two-tower refits on the test period:

<!-- generated: seeds -->
<!-- end -->

## What was tried on the tuning fold

The selected row is in bold; the choice is by Recall@100.

Two-tower (stage 2 changes one setting of the stage-1 winner):

<!-- generated: tuning two_tower -->
<!-- end -->

Co-visitation:

<!-- generated: tuning covisitation -->
<!-- end -->

ALS:

<!-- generated: tuning als -->
<!-- end -->

The best ALS value has the most factors that were tried, so it sits on the edge of the grid. Going from
256 to 512 factors moved the best Recall@100 from 0.7449 to 0.7473, so more factors might add a little;
they were not tried. The best learning rate of the two-tower model is also the highest one tried.

Popularity:

<!-- generated: tuning popularity -->
<!-- end -->

## Data

<!-- generated: data -->
<!-- end -->

## Not measured

- Response time of the model, the index or the service.
- Recall of the approximate indexes (`IVF`, `HNSW`) against the exact one.
- New items: anything with fewer than 5 events before the cut is outside the catalogue.
- Stability over time: there is one test period.
- Any effect on users. This is an offline comparison on logged data.
