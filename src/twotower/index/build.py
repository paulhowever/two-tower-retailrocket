"""Embed the catalogue with the item tower and build the FAISS retrieval index."""

from __future__ import annotations

import numpy as np

from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


def build_item_index(model: TwoTowerModel, index_cfg=None) -> FaissIndex:
    """Index every catalogue item; exact search unless ``index_cfg`` says otherwise."""
    embeddings = model.encode_all_items()
    cfg = index_cfg or {"factory": "Flat"}
    return FaissIndex.build(
        embeddings[1:],  # row 0 is PAD
        np.arange(1, len(embeddings)),
        factory=cfg["factory"],
        nprobe=cfg.get("nprobe"),
        ef_search=cfg.get("ef_search"),
        normalize=model.cosine,
    )
