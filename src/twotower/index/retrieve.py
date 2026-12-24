"""Query-side retrieval: encode eval sessions and produce a ``RetrievalOutput``.

Handles seen-item masking (never re-recommend an item from the session prefix) and builds the
ground-truth sets for the leave-last-out targets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from twotower.data.vocab import PAD_IDX, Vocab
from twotower.eval.protocol import RetrievalOutput
from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


def encode_queries(
    model: TwoTowerModel,
    sessions: pd.DataFrame,
    device: str = "cpu",
    batch_size: int = 1024,
    max_len: int = 50,
) -> dict:
    """Encode leave-last-out query prefixes; return embeddings + metadata for retrieval."""
    model.eval()
    item_seqs = [list(s)[:-1][-max_len:] for s in sessions["item_seq"]]
    cat_seqs = [list(s)[:-1][-max_len:] for s in sessions["cat_seq"]]
    targets = [int(list(s)[-1]) for s in sessions["item_seq"]]
    target_cats = np.array([int(list(s)[-1]) for s in sessions["cat_seq"]], dtype=np.int64)
    user_ids = sessions["user_id"].to_numpy()

    embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(item_seqs), batch_size):
            chunk_items = item_seqs[start : start + batch_size]
            chunk_cats = cat_seqs[start : start + batch_size]
            max_l = max((len(s) for s in chunk_items), default=1)
            b = len(chunk_items)
            it = torch.full((b, max_l), PAD_IDX, dtype=torch.long)
            ct = torch.full((b, max_l), PAD_IDX, dtype=torch.long)
            mask = torch.zeros((b, max_l), dtype=torch.bool)
            for i, (items, cats) in enumerate(zip(chunk_items, chunk_cats, strict=True)):
                n = len(items)
                if n == 0:
                    continue
                it[i, :n] = torch.tensor(items, dtype=torch.long)
                ct[i, :n] = torch.tensor(cats, dtype=torch.long)
                mask[i, :n] = True
            q = model.encode_query(it.to(device), ct.to(device), mask.to(device))
            embs.append(q.cpu().numpy().astype(np.float32))

    return {
        "query_emb": np.concatenate(embs, axis=0)
        if embs
        else np.zeros((0, model.embedding_dim), np.float32),
        "user_ids": user_ids,
        "ground_truth": [{t} for t in targets],
        "target_categories": target_cats,
        "seen": [set(s) for s in item_seqs],
    }


def _mask_seen(items_row: np.ndarray, seen: set[int], k: int) -> np.ndarray:
    out = [it for it in items_row if it != PAD_IDX and it not in seen]
    return np.array(out[:k], dtype=np.int64)


def retrieve(
    model: TwoTowerModel,
    sessions: pd.DataFrame,
    index: FaissIndex,
    k: int,
    model_name: str,
    mask_seen: bool = True,
    device: str = "cpu",
    max_len: int = 50,
) -> RetrievalOutput:
    """Run retrieval for every eval session and package a ``RetrievalOutput``."""
    enc = encode_queries(model, sessions, device=device, max_len=max_len)
    search_k = min(k + max_len + 16 if mask_seen else k, index.item_ids.size)
    _, items = index.search(enc["query_emb"], search_k)

    recommended = np.zeros((items.shape[0], k), dtype=np.int64)
    for i in range(items.shape[0]):
        seen = enc["seen"][i] if mask_seen else set()
        row = _mask_seen(items[i], seen, k)
        recommended[i, : len(row)] = row
    return RetrievalOutput(
        model_name=model_name,
        user_ids=enc["user_ids"],
        recommended=recommended,
        ground_truth=enc["ground_truth"],
        target_categories=enc["target_categories"],
    )


def item_embeddings_for_ild(model: TwoTowerModel, vocab: Vocab, device: str = "cpu") -> np.ndarray:
    """Normalized catalog item embeddings (row = item index) for intra-list diversity."""
    return model.encode_all_items(vocab, device=device)
