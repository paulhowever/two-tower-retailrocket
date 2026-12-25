"""Item content as of the cut of a fold: parent categories and hashed item properties.

Every record of ``item_properties`` has a time stamp. Only records made at or before the end of the
fit period are used, and of those the last one per item and property. ``category_tree.csv`` has no
time stamps; it only says which category is the parent of which.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from twotower.data.vocab import Vocab

PROPERTY_FILES = ("item_properties_part1.csv", "item_properties_part2.csv")
SEPARATE = ("categoryid", "available")  # not turned into words


@dataclass
class ItemFeatures:
    """Arrays with one row per item index; row 0 (PAD) is zeros."""

    parents: (
        np.ndarray
    )  # [n_items, depth] category indices from the parent up to the root, 0 = none
    n_parents: int  # number of distinct parent indices including 0
    content: np.ndarray  # [n_items, d] unit vectors made from the property words

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, parents=self.parents, n_parents=self.n_parents, content=self.content
        )

    @classmethod
    def load(cls, path: str | Path) -> ItemFeatures:
        with np.load(path) as saved:
            return cls(saved["parents"], int(saved["n_parents"]), saved["content"])


def read_property_chunks(raw_dir: str | Path) -> Iterable[pd.DataFrame]:
    for part in PROPERTY_FILES:
        yield from pd.read_csv(
            Path(raw_dir) / part,
            chunksize=1_000_000,
            dtype={"timestamp": "int64", "itemid": "int64", "property": str, "value": str},
        )


def properties_as_of(chunks: Iterable[pd.DataFrame], item_ids, cut_ts: int) -> pd.DataFrame:
    """Last value of every property of the given items, from records made up to ``cut_ts``."""
    latest = None
    for chunk in chunks:
        chunk = chunk[(chunk["timestamp"] <= cut_ts) & chunk["itemid"].isin(item_ids)]
        latest = chunk if latest is None else pd.concat([latest, chunk], ignore_index=True)
        latest = latest.sort_values("timestamp", kind="stable")
        latest = latest.drop_duplicates(["itemid", "property"], keep="last")
    return latest.reset_index(drop=True)


def property_words(latest: pd.DataFrame) -> pd.DataFrame:
    """``[itemid, word]``: hashed words as they are, numbers together with their property."""
    text = latest[~latest["property"].isin(SEPARATE)]
    words = text.assign(word=text["value"].str.split()).explode("word").dropna(subset=["word"])
    is_number = words["word"].str.startswith("n")
    words["word"] = words["word"].where(~is_number, words["property"] + ":" + words["word"])
    return words[["itemid", "word"]].drop_duplicates()


def content_vectors(
    words: pd.DataFrame, vocab: Vocab, dim: int, min_items: int = 5, max_share: float = 0.2
) -> np.ndarray:
    """TF-IDF over the property words, reduced to ``dim`` numbers by a truncated SVD."""
    out = np.zeros((vocab.n_items, dim), dtype=np.float32)
    counts = words["word"].value_counts()
    kept = counts[(counts >= min_items) & (counts <= max_share * vocab.n_items)]
    words = words[words["word"].isin(kept.index)]
    if min(vocab.n_items, len(kept)) <= dim + 1:
        return out  # too little to reduce, e.g. a tiny synthetic catalogue
    rows = words["itemid"].map(vocab.item2idx).to_numpy()
    cols = kept.index.get_indexer(words["word"])
    idf = np.log(vocab.n_items / kept.to_numpy())[cols].astype(np.float32)
    matrix = sparse.csr_matrix((idf, (rows, cols)), shape=(vocab.n_items, len(kept)))
    lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = sparse.diags(1.0 / np.maximum(lengths, 1e-12)).astype(np.float32) @ matrix
    start = np.random.default_rng(0).standard_normal(min(matrix.shape)).astype(np.float32)
    u, s, _ = sparse.linalg.svds(matrix, k=dim, v0=start)
    reduced = u * s
    reduced[lengths == 0] = 0.0  # PAD and items without words, instead of rounding noise
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    return (reduced / np.maximum(norms, 1e-12)).astype(np.float32)


def parent_paths(
    leaf: dict[int, int], tree: pd.DataFrame, vocab: Vocab, depth: int = 4
) -> tuple[np.ndarray, int]:
    """Indices of the parent, its parent and so on for every item; 0 where the path has ended."""
    parent = {
        int(c): int(p)
        for c, p in zip(tree["categoryid"], tree["parentid"], strict=True)
        if pd.notna(p)
    }
    index: dict[int, int] = {}
    out = np.zeros((vocab.n_items, depth), dtype=np.int64)
    for raw, row in vocab.item2idx.items():
        category = parent.get(leaf.get(raw, -1))
        for level in range(depth):
            if category is None:
                break
            out[row, level] = index.setdefault(category, len(index) + 1)
            category = parent.get(category)
    return out, len(index) + 1


def build_item_features(
    latest: pd.DataFrame, tree: pd.DataFrame, vocab: Vocab, dim: int
) -> ItemFeatures:
    """``latest`` comes from :func:`properties_as_of`, so nothing here is newer than the cut."""
    is_leaf = latest["property"] == "categoryid"
    leaf = dict(
        zip(latest.loc[is_leaf, "itemid"], latest.loc[is_leaf, "value"].astype(int), strict=True)
    )
    parents, n_parents = parent_paths(leaf, tree, vocab)
    return ItemFeatures(parents, n_parents, content_vectors(property_words(latest), vocab, dim))
