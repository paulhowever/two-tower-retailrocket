"""Unified temporal splits: no leakage, train-only vocabulary, p-core filtering."""

import numpy as np


def test_temporal_ordering_no_leakage(mini_splits):
    # every train session must end no later than every val session, and val before test
    train_max = mini_splits.train["last_ts"].max()
    val_min, val_max = mini_splits.val["last_ts"].min(), mini_splits.val["last_ts"].max()
    test_min = mini_splits.test["last_ts"].min()
    assert train_max <= val_min
    assert val_max <= test_min


def test_vocab_covers_all_encoded_items(mini_splits):
    n_items = mini_splits.vocab.n_items
    for df in (mini_splits.train, mini_splits.val, mini_splits.test):
        for seq in df["item_seq"]:
            assert all(0 < i < n_items for i in seq)


def test_pcore_filter_respected(mini_events):
    from twotower.data.sessionize import sessionize
    from twotower.data.splits import build_unified_splits

    events, categories = mini_events
    sessions = sessionize(events, min_session_len=2, max_session_len=20)
    splits = build_unified_splits(sessions, categories, min_item_freq=5)
    # every kept item has train frequency >= threshold
    freq = splits.vocab.item_freq
    assert np.all(freq[1:] >= 5)


def test_save_load_roundtrip(mini_splits, tmp_path):
    from twotower.data.splits import UnifiedSplits

    mini_splits.save(tmp_path)
    loaded = UnifiedSplits.load(tmp_path)
    assert loaded.vocab.n_items == mini_splits.vocab.n_items
    assert len(loaded.test) == len(mini_splits.test)
    assert loaded.user_activity == mini_splits.user_activity
