"""Item vocabulary: contiguous id remapping, category map, and train frequencies.

Index convention: item indices are 1-based; index ``0`` is the reserved PAD token so
that ``nn.Embedding(padding_idx=0)`` and sequence padding line up. Category index ``0``
denotes an unknown/missing category.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PAD_IDX = 0
UNKNOWN_CATEGORY = 0


@dataclass
class Vocab:
    """Bidirectional item/category maps plus train-set item frequencies."""

    item2idx: dict[int, int]
    idx2category: np.ndarray  # shape (n_items,), category index per item idx (0 == PAD/unknown)
    item_freq: np.ndarray  # shape (n_items,), train interaction count per item idx (0 for PAD)
    n_categories: int

    @property
    def n_items(self) -> int:
        """Number of item indices including the reserved PAD index at 0."""
        return len(self.idx2category)

    def encode(self, raw_item_id: int) -> int:
        """Map a raw item id to its index, or PAD if it is out of vocabulary."""
        return self.item2idx.get(int(raw_item_id), PAD_IDX)

    def item_probability(self) -> np.ndarray:
        """Normalized item sampling distribution Q(i) from train frequencies (PAD excluded)."""
        freq = self.item_freq.astype(np.float64).copy()
        freq[PAD_IDX] = 0.0
        total = freq.sum()
        if total <= 0:
            # Degenerate corpus (e.g. empty smoke fixture): fall back to uniform.
            probs = np.ones_like(freq) / max(len(freq) - 1, 1)
            probs[PAD_IDX] = 0.0
            return probs
        return freq / total

    @classmethod
    def build(
        cls,
        item_ids: np.ndarray,
        item_categories: dict[int, int],
        train_counts: dict[int, int],
    ) -> Vocab:
        """Build a vocab from the set of kept item ids, their categories and train counts.

        ``item_ids`` are raw ids (already p-core / top-N filtered). Indices are assigned by
        descending train frequency so that popular items get small, cache-friendly indices.
        """
        ordered = sorted(item_ids, key=lambda i: (-train_counts.get(int(i), 0), int(i)))
        item2idx = {int(raw): idx for idx, raw in enumerate(ordered, start=1)}
        n_items = len(item2idx) + 1  # +1 for PAD

        # items without a known category keep index 0 instead of forming a category of their own
        raw_categories = sorted({int(item_categories[r]) for r in item2idx if r in item_categories})
        cat2idx = {c: i for i, c in enumerate(raw_categories, start=1)}

        idx2category = np.zeros(n_items, dtype=np.int64)
        item_freq = np.zeros(n_items, dtype=np.float64)
        for raw, idx in item2idx.items():
            idx2category[idx] = cat2idx.get(item_categories.get(raw), UNKNOWN_CATEGORY)
            item_freq[idx] = float(train_counts.get(raw, 0))

        return cls(
            item2idx=item2idx,
            idx2category=idx2category,
            item_freq=item_freq,
            n_categories=len(cat2idx) + 1,  # +1 for unknown
        )

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "item2idx.json").write_text(json.dumps(self.item2idx))
        np.savez(
            directory / "vocab_arrays.npz",
            idx2category=self.idx2category,
            item_freq=self.item_freq,
            n_categories=np.array([self.n_categories]),
        )

    @classmethod
    def load(cls, directory: str | Path) -> Vocab:
        directory = Path(directory)
        item2idx = {
            int(k): int(v) for k, v in json.loads((directory / "item2idx.json").read_text()).items()
        }
        arrays = np.load(directory / "vocab_arrays.npz")
        return cls(
            item2idx=item2idx,
            idx2category=arrays["idx2category"],
            item_freq=arrays["item_freq"],
            n_categories=int(arrays["n_categories"][0]),
        )
