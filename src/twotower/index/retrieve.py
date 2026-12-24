"""Query-side retrieval: encode held-out contexts, search the index, drop items already seen."""

from __future__ import annotations

import numpy as np
import torch

from twotower.data.dataset import pad_sequences, to_model_input
from twotower.data.vocab import PAD_IDX
from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


@torch.no_grad()
def encode_contexts(
    model: TwoTowerModel, contexts: list[list[int]], device: str = "cpu", batch_size: int = 4096
) -> np.ndarray:
    """Query embeddings ``[N, d]``; each context is cut to the length the model was trained on."""
    model.eval()
    padded, lengths = pad_sequences(contexts, model.max_len)
    out = np.zeros((len(contexts), model.embedding_dim), dtype=np.float32)
    for start in range(0, len(contexts), batch_size):
        rows = slice(start, start + batch_size)
        batch = to_model_input(padded[rows], lengths[rows])
        query = model.encode_query(batch["item_seq"].to(device), batch["mask"].to(device))
        out[rows] = query.cpu().numpy()
    return out


def drop_seen(items: np.ndarray, contexts: list[list[int]], k: int) -> np.ndarray:
    """First ``k`` items per row that are neither PAD nor in the full session context."""
    out = np.full((len(items), k), PAD_IDX, dtype=np.int64)
    for row, context in enumerate(contexts):
        keep = items[row][(items[row] != PAD_IDX) & ~np.isin(items[row], context)][:k]
        out[row, : len(keep)] = keep
    return out


def retrieve(
    model: TwoTowerModel,
    contexts: list[list[int]],
    index: FaissIndex,
    k: int,
    device: str = "cpu",
) -> np.ndarray:
    """Top-``k`` new items for every context, ``[N, k]``."""
    longest = max(len(set(c)) for c in contexts)
    _, items = index.search(
        encode_contexts(model, contexts, device), min(k + longest, index.item_ids.size)
    )
    return drop_seen(items, contexts, k)
