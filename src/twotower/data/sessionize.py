"""Turn a flat event log into ordered sessions.

Input: a normalized event DataFrame with columns ``[user_id, item_id, ts, event]`` where
``ts`` is an integer millisecond timestamp. A visitor's stream is cut into sessions on
inactivity gaps larger than ``session_gap_minutes``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("user_id", "item_id", "ts", "event")


def sessionize(
    events: pd.DataFrame,
    session_gap_minutes: int = 30,
    min_session_len: int = 2,
    max_session_len: int = 50,
) -> pd.DataFrame:
    """Group events into sessions.

    Returns one row per session: ``session_id, user_id, item_seq, ts_seq, start_ts, last_ts,
    length``, where ``item_seq`` is the ordered list of raw item ids. Sessions with fewer than
    ``min_session_len`` events are dropped; longer sessions keep their most recent
    ``max_session_len`` events.
    """
    missing = set(REQUIRED_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"events is missing required columns: {sorted(missing)}")

    df = events.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    gap_ms = session_gap_minutes * 60 * 1000

    ts = df["ts"].to_numpy()
    user = df["user_id"].to_numpy()
    new_user = np.empty(len(df), dtype=bool)
    new_user[0] = True
    new_user[1:] = user[1:] != user[:-1]
    gap_break = np.empty(len(df), dtype=bool)
    gap_break[0] = True
    gap_break[1:] = (ts[1:] - ts[:-1]) > gap_ms
    session_start = new_user | gap_break
    df["session_id"] = np.cumsum(session_start) - 1

    grouped = df.groupby("session_id", sort=False)
    sessions = grouped.agg(
        user_id=("user_id", "first"),
        item_seq=("item_id", list),
        ts_seq=("ts", list),
        start_ts=("ts", "min"),
        last_ts=("ts", "max"),
    ).reset_index()

    # Truncate to the most recent max_session_len events.
    def _truncate(seq: list) -> list:
        return seq[-max_session_len:]

    sessions["item_seq"] = sessions["item_seq"].map(_truncate)
    sessions["ts_seq"] = sessions["ts_seq"].map(_truncate)
    sessions["length"] = sessions["item_seq"].map(len)
    sessions = sessions[sessions["length"] >= min_session_len].reset_index(drop=True)
    return sessions
