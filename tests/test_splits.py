"""Temporal folds: no leakage, new-item targets, fit-only vocabulary, categories as of the cut."""

import numpy as np
import pandas as pd
import pytest

from twotower.data.sessionize import sessionize
from twotower.data.splits import UnifiedSplits, build_folds, cut_at_last_new_item


@pytest.mark.parametrize("fold", ["tune", "final"])
def test_every_fit_event_precedes_every_holdout_event(mini_folds, fold):
    splits = mini_folds[fold]
    assert len(splits.train) > 0 and len(splits.holdout) > 0
    assert splits.train["last_ts"].max() < splits.holdout["start_ts"].min()


def test_final_fold_refits_on_train_plus_val_and_holds_out_later_sessions(mini_folds):
    tune, final = mini_folds["tune"], mini_folds["final"]
    assert len(final.train) > len(tune.train)
    # the tuning artifact holds no session of the test period
    assert tune.holdout["last_ts"].max() < final.holdout["start_ts"].min()


def test_cut_at_last_new_item():
    assert cut_at_last_new_item([1, 2, 1]) == [1, 2]  # going back to 1 is not a target
    assert cut_at_last_new_item([1, 1, 2, 3]) == [1, 1, 2, 3]
    assert cut_at_last_new_item([1, 1, 1]) == []  # nothing new to predict


def test_holdout_target_is_never_in_its_own_context(mini_folds):
    for splits in mini_folds.values():
        for seq in splits.holdout["item_seq"]:
            assert seq[-1] not in list(seq)[:-1]


def test_vocab_is_fit_on_the_fold_only(mini_folds):
    for splits in mini_folds.values():
        counts = np.bincount(
            np.concatenate([np.asarray(s) for s in splits.train["item_seq"]]),
            minlength=splits.vocab.n_items,
        )
        assert np.array_equal(counts, splits.vocab.item_freq)
        for seq in splits.holdout["item_seq"]:
            assert all(0 < i < splits.vocab.n_items for i in seq)


def test_min_item_freq_respected(mini_events):
    events, categories = mini_events
    folds = build_folds(sessionize(events), categories, min_item_freq=5)
    assert np.all(folds["tune"].vocab.item_freq[1:] >= 5)


def test_category_changes_after_the_cut_are_not_used(mini_events):
    events, categories = mini_events
    sessions = sessionize(events)
    later = categories.assign(ts=events["ts"].max() + 1, category_id=999)
    clean = build_folds(sessions, categories, min_item_freq=2)["tune"].vocab
    mixed = build_folds(sessions, pd.concat([categories, later]), min_item_freq=2)["tune"].vocab
    assert np.array_equal(clean.idx2category, mixed.idx2category)


def test_item_without_category_gets_index_zero(mini_events):
    events, categories = mini_events
    no_cat = int(events["item_id"].mode()[0])
    folds = build_folds(
        sessionize(events), categories[categories["item_id"] != no_cat], min_item_freq=2
    )
    vocab = folds["tune"].vocab
    assert vocab.idx2category[vocab.encode(no_cat)] == 0


def test_save_load_roundtrip(mini_splits, tmp_path):
    mini_splits.save(tmp_path)
    loaded = UnifiedSplits.load(tmp_path)
    assert loaded.vocab.n_items == mini_splits.vocab.n_items
    assert len(loaded.holdout) == len(mini_splits.holdout)
    assert loaded.user_activity == mini_splits.user_activity
