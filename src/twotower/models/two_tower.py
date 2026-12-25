"""The two-tower model: shared embedding, query/item towers, temperature-scaled scoring."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from twotower.data.features import ItemFeatures
from twotower.data.vocab import Vocab
from twotower.models.embeddings import ItemEmbedding
from twotower.models.towers import ItemTower, QueryTower


class TwoTowerModel(nn.Module):
    """Retrieval model scoring query-item pairs by temperature-scaled cosine similarity.

    With ``cosine: false`` the score is the plain inner product.

    ``item_categories`` (category index per item index) is a buffer, so callers pass item ids only.
    """

    def __init__(self, model_cfg, vocab: Vocab, features: ItemFeatures | None = None):
        super().__init__()
        self.embedding = ItemEmbedding(
            n_items=vocab.n_items,
            n_categories=vocab.n_categories,
            embedding_dim=model_cfg.embedding_dim,
            category_dim=model_cfg.get("category_dim", 32),
            use_category=model_cfg.get("use_category", True),
            content_dim=model_cfg.get("content_dim", 0),
            features=features,
        )
        self.query_tower = QueryTower(self.embedding, model_cfg)
        self.item_tower = ItemTower(self.embedding, model_cfg)
        self.embedding_dim = model_cfg.embedding_dim
        self.max_len = model_cfg.max_len
        self.cosine = model_cfg.get("cosine", True)
        self.register_buffer("item_categories", torch.from_numpy(vocab.idx2category).long())

    def encode_query(self, item_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.query_tower(item_seq, self.item_categories[item_seq], mask)

    def encode_item(self, item_idx: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_idx, self.item_categories[item_idx])

    @classmethod
    def from_state(cls, model_cfg, vocab: Vocab, state: dict) -> TwoTowerModel:
        """Rebuild a saved model; its item content, if any, is part of the saved state."""
        features = None
        if model_cfg.get("content_dim", 0):
            features = ItemFeatures(
                parents=state["embedding.parents"].cpu().numpy(),
                n_parents=len(state["embedding.parent_emb.weight"]),
                content=state["embedding.content"].cpu().numpy(),
            )
        model = cls(model_cfg, vocab, features)
        model.load_state_dict(state)
        return model.eval()

    @torch.no_grad()
    def encode_all_items(self, batch_size: int = 8192) -> np.ndarray:
        """Catalogue embeddings ``[n_items, d]``; row ``i`` is item index ``i``, row 0 is zeros."""
        self.eval()
        n = len(self.item_categories)
        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        for start in range(1, n, batch_size):
            end = min(start + batch_size, n)
            idx = torch.arange(start, end, device=self.item_categories.device)
            out[start:end] = self.encode_item(idx).cpu().numpy()
        return out
