"""Sessionization: gap splitting, min-length filter, per-user boundaries."""

import pandas as pd

from twotower.data.sessionize import sessionize

_MIN = 60 * 1000  # one minute in ms


def _events(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "event"])


def test_gap_splits_sessions():
    # two events 5 min apart, then a 40-min gap, then two more -> two sessions
    rows = [
        (1, 10, 0, "view"),
        (1, 11, 5 * _MIN, "view"),
        (1, 12, 45 * _MIN, "view"),
        (1, 13, 46 * _MIN, "view"),
    ]
    sessions = sessionize(_events(rows), session_gap_minutes=30, min_session_len=2)
    assert len(sessions) == 2
    assert sessions.iloc[0]["item_seq"] == [10, 11]
    assert sessions.iloc[1]["item_seq"] == [12, 13]


def test_min_length_filter_drops_singletons():
    rows = [(1, 10, 0, "view"), (2, 20, 0, "view"), (2, 21, _MIN, "view")]
    sessions = sessionize(_events(rows), min_session_len=2)
    assert len(sessions) == 1  # user 1's single-event session is dropped
    assert sessions.iloc[0]["user_id"] == 2


def test_different_users_never_share_a_session():
    rows = [(1, 10, 0, "view"), (2, 11, 1000, "view"), (1, 12, 2000, "view"), (1, 13, 3000, "view")]
    sessions = sessionize(_events(rows), session_gap_minutes=30, min_session_len=2)
    assert len(sessions) == 1
    assert sessions.iloc[0]["user_id"] == 1


def test_max_session_len_keeps_recent():
    rows = [(1, i, i * 1000, "view") for i in range(10)]
    sessions = sessionize(
        _events(rows), session_gap_minutes=30, min_session_len=2, max_session_len=3
    )
    assert sessions.iloc[0]["item_seq"] == [7, 8, 9]
