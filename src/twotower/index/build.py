"""Embed the catalog with the item tower and build the FAISS retrieval index."""

from __future__ import annotations

import numpy as np

from twotower.data.vocab import Vocab
from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


def build_item_index(
    model: TwoTowerModel, vocab: Vocab, factory: str = "Flat", nprobe: int = 32, device: str = "cpu"
) -> tuple[FaissIndex, np.ndarray]:
    """Return the FAISS index and the raw item-embedding matrix (rows = item indices)."""
    embeddings = model.encode_all_items(vocab, device=device)  # [n_items, d], row 0 == PAD
    item_ids = np.arange(1, vocab.n_items)  # skip PAD
    index = FaissIndex.build(embeddings[1:], item_ids, factory=factory, nprobe=nprobe)
    return index, embeddings
