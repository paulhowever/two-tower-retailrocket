# Protocol of version 2

Written on 2026-12-25, before any run of version 2. The commit that adds this file is older than every
row of the version 2 tuning table. Later changes to this file are listed at its end.

## Where version 1 stands

The test period was read once, for version 1. ALS found the target in more sessions than the two-tower
model, and those numbers stay as they are in `artifacts/reports/retailrocket`. Version 2 is an attempt
to improve the two-tower model.

**What is already known about the test period.** The idea to work on rare items and on one-item
contexts came from version 1's error analysis, and that analysis was made on the test period. So the
direction of version 2 is not independent of the test period, even though none of its settings are
chosen there. The first step below checks whether the tuning fold shows the same pattern.

## The rule

1. Everything is chosen on the `tune` fold: fit on the first 80% of sessions, scored on the next 10%.
2. The test period is read **exactly one more time**, at the very end, for one two-tower configuration
   refitted with 3 seeds (42, 1337, 2024) and at most one hybrid. Both are fixed in a commit before
   that reading, with the number of epochs and the weight of the hybrid.
3. If that evaluation stops with an error before it has written results, it is repaired, run again,
   and the results page says so. If it has written results, they stand, whatever they are.
4. The baselines keep the parameters of version 1. If a baseline gets anything new, it is tuned by the
   same rule and shown as a separate row.
5. Every run of version 2 is written to `artifacts/reports/retailrocket_v2/tuning_two_tower.csv`, the
   failed ones too.

## Selection

- First metric: Recall@100 on the tuning fold. Second: NDCG@10, used only when two candidates are
  closer than 0.003 in Recall@100.
- Refits of version 1 with different seeds differed by about 0.001 in Recall@100. A gain below 0.003 is
  not counted as a finding; the simpler setting is kept.
- Changes are tried one at a time against the best configuration so far.
- Slices are read to understand a result, not to choose by them.
- Early stopping looks at the same fold, so the tuning score of the winner is too optimistic. Only the
  test reading is an estimate of quality.

## Diagnosis first (tuning fold only)

- Retrain version 1's chosen configuration and compare it with ALS slice by slice.
- Count what version 1 trained on: pairs per session, pairs per target item, directions of a pair.
- See whether the training loss and Recall@100 were still moving at the last epoch.
- Check whether the MLP head of the item tower or the cosine score limits rare items.

## Candidates

In the order of the expected gain. The order may change after the diagnosis; a change is noted below.

| | Change | Why |
|---|---|---|
| A | Training pairs: besides "earlier items → next new item", also the opposite direction or any other item of the session as the target | ALS and co-visitation use a pair of items in both directions, version 1 only in the order it happened. Most contexts hold one item, so this matters most for rare items |
| B | Item tower: a direct path from the id embedding to the output next to the MLP, or no MLP; larger embeddings (256, 512), each with its own learning rate | The MLP squeezes every item through shared weights; ALS has a free vector of 512 numbers per item |
| C | Item content in both towers: parent categories from the category tree and frequent hashed item properties, as known at the cut of the fold | ALS cannot use it, and it can help items with few events |
| D | Search: learning rate above 0.003 until the score falls, temperature, batch size, number of negatives up to the whole catalogue, dropout, weight decay, more epochs | Version 1 tried 11 configurations and its best learning rate was the highest one |
| E | Item embeddings that start from ALS vectors fitted on the fit part of the same fold, then trained further | A better start for rare items. Such a model is still a two-tower model, and the page says where its vectors started |
| F | Hybrid list: reciprocal rank fusion of the chosen two-tower model and ALS, one weight chosen on the tuning fold | Answers "what would I ship", not "is the encoder better". Never shown under the name of the two-tower model |

Item properties change over time. A feature may only use records with a time stamp at or before the cut
of its fold; a test checks this. Availability of an item is used only in the same way: its last known
value before the cut.

## Budget and stop rule

- At most 45 training runs on the tuning fold and about three hours, whichever ends first.
- If two groups of candidates (A to E) in a row bring less than 0.003, the search stops.
- A candidate that fails for the same technical reason three times is dropped and named as failed.
- If version 2 still loses to ALS, the page says so.

## Changes to this protocol

Times are Moscow time on 2026-12-25; each change was made before the runs it is about.

- **13:21** (commit `7041b68`). Seen by then: the retrained version 1 (seed 42) was finished, its second
  seed was running, nothing else.
  - Candidate G added: older sessions count less in the loss (a half-life in days). The fit part covers
    about 107 days and the shop's offer changes; ALS and co-visitation treat all days alike.
  - C is tried before D and E. Without any training, the 100 items closest to the last context item by
    property words hold the target in about half of the tuning sessions, most often for rare targets.
- **13:40** (commit `94e651d`). Seen by then: the runs from `v1` to `content` in the tuning table and the
  first two epochs of `input-dropout`.
  - Candidate H added: plain inner product instead of the cosine, so that the length of an item vector
    counts. The diagnosis above asks whether the cosine limits rare items; this run answers it.
  - Before the final choice, the best one or two configurations are trained with a second and a third
    seed on the tuning fold, and the choice is made by the mean over seeds. These runs are in the table.
  - The hybrid is built from the 100-item lists of both models, because the first reading saved the ALS
    lists at that depth and the baselines are not fitted again. Its partner and weight are chosen on
    lists of models fitted on the fit part of the tuning fold, and are fixed in the same commit as the
    two-tower configuration.
  - One run (`input-dropout` on top of `both+linear`) was stopped a few seconds after its start, before
    any score, to start it from the better base `content`. It is in the table as "stopped, no score".
  - The table names the commit that each run used. The commits of the runs `both+linear` and `content`
    and of the first runs after them were pushed only after those runs had started; they were not
    changed in between. From now on a commit is pushed before a run starts.
- **14:26** (commit `a3f261a`). Seen by then: every run from `v1` to `dropout-0.4+full-softmax`; the last was in its fifth
  epoch.
  - The search stops: on top of `input-dropout`, the groups E (start from ALS vectors) and H (inner
    product) and the further changes of D moved Recall@100 by less than 0.003.
  - Two finalists get a second and a third seed (1337, 2024): `dropout-0.4`, which has the highest
    Recall@100, and `dropout+full-softmax`, which is within 0.003 of it with a higher NDCG@10. Between
    them the rule above decides on the means over three seeds, with one common epoch per finalist.

## Final choice

Fixed on 2026-12-25 at 15:03, before the second reading of the test period:

- **Two-tower model:** the settings of the run `dropout+full-softmax`, 2 epochs, refitted on the first
  90% of sessions with the seeds 42, 1337 and 2024. By the means over three seeds the other finalist,
  `dropout-0.4`, has a Recall@100 higher by 0.0022 and an NDCG@10 lower by 0.0082. The first difference
  is below 0.003, so the second metric decides.
- **Hybrid:** reciprocal rank fusion with ALS, weight 0.5 for each, lists of 100 items.
- Both stand under `final` in `configs/search/v2.yaml`.

## After the second reading

The test period was read at 15:17 and nothing was chosen after it. One run was added on the tuning fold to
explain the result, not to choose anything: the chosen configuration without item content
(`without-content`). It is a row of the tuning table like all the others.

**A mistake to know about:** the tables of version 2 were first committed after the second reading. The
ignore rules of the repository covered their folder, and this was noticed only then. The plan of the runs,
the rule and the final choice were pushed before the reading (`c9fa291`), so Git shows that the choice came
first. For the tuning scores behind it there is only the time and commit in each row of the table, not an
earlier commit of the table itself.
