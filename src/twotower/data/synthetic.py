"""Synthetic session generator — a self-contained fallback for CI, smoke runs and tests.

Produces a power-law item catalog with category-coherent sessions so the entire pipeline
(sessionize -> split -> train -> index -> evaluate) runs without downloading RetailRocket.
It deliberately reproduces the phenomena the error analysis studies: popularity skew,
category stickiness, and a cold-item long tail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_DAY_MS = 24 * 60 * 60 * 1000


def generate_events(
    n_items: int = 2000,
    n_categories: int = 40,
    n_users: int = 5000,
    avg_sessions_per_user: int = 3,
    zipf_alpha: float = 1.1,
    category_stickiness: float = 0.7,
    horizon_days: int = 60,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a normalized event log and item categories ``[item_id, ts, category_id]``.

    The event DataFrame has columns ``[user_id, item_id, ts, event]`` matching the schema
    expected by :func:`twotower.data.sessionize.sessionize`.
    """
    rng = np.random.default_rng(seed)

    item_ids = np.arange(1, n_items + 1)
    item_category = rng.integers(1, n_categories + 1, size=n_items)
    cat_map = {int(i): int(c) for i, c in zip(item_ids, item_category, strict=True)}

    # Zipf popularity over items; items grouped by category for stickiness sampling.
    ranks = np.arange(1, n_items + 1)
    pop = 1.0 / np.power(ranks, zipf_alpha)
    pop /= pop.sum()
    items_by_cat: dict[int, np.ndarray] = {
        c: item_ids[item_category == c] for c in range(1, n_categories + 1)
    }
    cat_pop: dict[int, np.ndarray] = {}
    for c, arr in items_by_cat.items():
        w = pop[arr - 1]
        cat_pop[c] = w / w.sum() if w.sum() > 0 else np.ones(len(arr)) / max(len(arr), 1)

    rows_user: list[int] = []
    rows_item: list[int] = []
    rows_ts: list[int] = []
    horizon_ms = horizon_days * _DAY_MS

    for user in range(1, n_users + 1):
        n_sessions = 1 + rng.poisson(max(avg_sessions_per_user - 1, 0))
        for _ in range(n_sessions):
            start = int(rng.integers(0, horizon_ms))
            session_len = 2 + rng.poisson(2)
            # first item by global popularity, then stick to its category
            first = int(rng.choice(item_ids, p=pop))
            cur_cat = cat_map[first]
            t = start
            for j in range(session_len):
                if j == 0:
                    item = first
                elif rng.random() < category_stickiness and len(items_by_cat[cur_cat]) > 0:
                    item = int(rng.choice(items_by_cat[cur_cat], p=cat_pop[cur_cat]))
                else:
                    item = int(rng.choice(item_ids, p=pop))
                    cur_cat = cat_map[item]
                rows_user.append(user)
                rows_item.append(item)
                rows_ts.append(t)
                t += int(rng.integers(30_000, 5 * 60_000))  # 0.5-5 min between events

    events = pd.DataFrame(
        {
            "user_id": rows_user,
            "item_id": rows_item,
            "ts": rows_ts,
            "event": "view",
        }
    )
    categories = pd.DataFrame(
        {"item_id": list(cat_map), "ts": 0, "category_id": list(cat_map.values())}
    )
    return events, categories


def generate_properties(categories: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Property records and a category tree in the format of the RetailRocket files."""
    category = categories["category_id"]
    leaf = pd.DataFrame(
        {
            "timestamp": 0,
            "itemid": categories["item_id"],
            "property": "categoryid",
            "value": category.astype(str),
        }
    )
    text = [
        f"{c} {100 + c % 7} {200 + i % 11}" for c, i in zip(category, leaf["itemid"], strict=True)
    ]
    words = leaf.assign(property="888", value=text)
    leaves = sorted(category.unique())
    parents = [1000 + c // 5 for c in leaves]
    roots = sorted(set(parents))
    tree = pd.DataFrame({"categoryid": leaves + roots, "parentid": parents + [None] * len(roots)})
    return pd.concat([leaf, words], ignore_index=True), tree
