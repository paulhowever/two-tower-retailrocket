# Evaluation protocol

Every model is scored by the same code on the same sessions, over the same catalogue, at the same
cutoffs. A model only supplies lists: for each context, 100 catalogue items.

## Folds

Sessions are ordered by their last event and cut at two moments (`src/twotower/data/splits.py`).

| Fold | Fit on | Score on | Used for |
|---|---|---|---|
| `tune` | first 80% of sessions | next 10% | every choice: baseline parameters, encoder, loss, learning rate, number of epochs |
| `final` | first 90% of sessions | last 10% | refit of the chosen configurations; read once for version 1 and once more for version 2 |

- The `tune` files do not contain the test sessions. Only `scripts/evaluate.py` (version 1) and
  `scripts/v2_evaluate.py` (version 2) score models on the held-out part of `final`;
  `scripts/compare_slices.py` adds intervals from the lists saved by the first. Tests check that the
  tuning and the search do not open this fold, and that the refits do not open its held-out sessions.
- Every fit event is earlier than every held-out event. Sessions running at the moment of a cut are
  dropped from the held-out part.
- Catalogue, item frequencies and visitor activity come from the fit part of the same fold. Item
  categories and, in version 2, item properties use only the records made before the cut; a test adds
  later records and checks that nothing changes.

### Two readings of the test period

The test period was read for version 1, then version 2 was developed on the tuning fold under a
[protocol](v2_protocol.md) committed before its first run and amended three times during the search, then the test period was read a second and
last time. This keeps the second number usable, with one reservation:

- No setting, epoch count or weight of version 2 was chosen on the test period, so it was not fitted to
  it.
- But the decision to work on rare items and one-item contexts came after version 1's test slices had
  been seen. The tuning fold shows the same pattern, so the same decision could have been made there.
- The tuning scores of version 2 are optimistic because of the selection: many runs were compared on that
  fold and the epoch was picked on it. Only the test numbers estimate quality.
- `scripts/v2_evaluate.py` refuses to run when the results of the second reading exist. The baselines
  and version 1 are not fitted again for it; their lists and weights are those of the first reading.

## Task

For a held-out session the target is its **last item that is new to the session**; the context is
everything before it. The alternative, "the last item", does not work here: the lists never contain
items of the context, and in this dataset about half of the sessions end on an item that was already
opened. Those sessions could not be hit by any model.

Two consequences:

- Going back to an item seen earlier in the session is neither rewarded nor penalized.
- Views, add-to-cart events and transactions are treated alike: an event is a visit to an item.

A list may not contain an item of the context or the same item twice; `EvaluationProtocol.check`
raises otherwise. All items of the catalogue are ranked, no negatives are sampled.

## What the protocol leaves out

- Items with fewer than 5 events in the fit period are not in the catalogue. Events on them are
  removed from held-out sessions, and a session left without a target is dropped. The counts are in
  [results.md](results.md#data). New items are therefore not tested at all.
- Sessions with one event have no target.
- Offline only: the lists were never shown to anyone.

## Metrics

One target per session, so Recall@K is the share of sessions whose target is in the top K. It equals
HitRate@K; Precision@K and MAP@K would add nothing. NDCG@K and MRR@K also use the position.

List statistics: coverage@100 (share of the catalogue shown at least once), Gini@100 (concentration
of exposure), popularity@10 (mean number of fit events of a recommended item), categories@10
(different categories in a top 10).

## Uncertainty

- Intervals are 95% percentile bootstrap intervals over visitors, 1000 resamples. Whole visitors are
  resampled because one visitor can have several sessions. Differences are paired.
- The two-tower model is trained with 3 seeds on the final fold. Its score per session is the mean
  over seeds, so its interval does not include the spread between seeds; that is listed separately.
- The test period is a single stretch of about two weeks. How much the result moves from month to month was not measured.
