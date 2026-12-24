"""The two-tower model: shared embedding, query/item towers, temperature-scaled scoring."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from twotower.data.vocab import Vocab
from twotower.models.embeddings import ItemEmbedding
from twotower.models.towers import ItemTower, QueryTower


class TwoTowerModel(nn.Module):
    """Retrieval model scoring query-item pairs by temperature-scaled cosine similarity."""

    def __init__(self, model_cfg, n_items: int, n_categories: int, temperature: float = 0.07):
        super().__init__()
        self.embedding = ItemEmbedding(
            n_items=n_items,
            n_categories=n_categories,
            embedding_dim=model_cfg.embedding_dim,
            category_dim=model_cfg.get("category_dim", 32),
            use_category=model_cfg.get("use_category", True),
        )
        self.query_tower = QueryTower(self.embedding, model_cfg)
        self.item_tower = ItemTower(self.embedding, model_cfg)
        self.temperature = temperature
        self.embedding_dim = model_cfg.embedding_dim

    def encode_query(
        self, item_seq: torch.Tensor, cat_seq: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return self.query_tower(item_seq, cat_seq, mask)

    def encode_item(self, item_idx: torch.Tensor, cat_idx: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_idx, cat_idx)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.encode_query(batch["item_seq"], batch["cat_seq"], batch["mask"])
        pos_item = self.encode_item(batch["target"], batch["target_cat"])
        return query, pos_item

    @torch.no_grad()
    def encode_all_items(
        self, vocab: Vocab, device: str = "cpu", batch_size: int = 8192
    ) -> np.ndarray:
        """Embed the whole catalog with the item tower (for building the retrieval index).

        Returns an array of shape ``(n_items, embedding_dim)`` where row ``i`` is item index
        ``i``; row 0 (PAD) is zeros.
        """
        self.eval()
        n = vocab.n_items
        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        cats = torch.from_numpy(vocab.idx2category).long()
        for start in range(1, n, batch_size):
            end = min(start + batch_size, n)
            idx = torch.arange(start, end, device=device)
            emb = self.encode_item(idx, cats[start:end].to(device))
            out[start:end] = emb.cpu().numpy()
        return out
