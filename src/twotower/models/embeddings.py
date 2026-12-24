"""Shared item/category embedding table.

The *same* ``ItemEmbedding`` instance is used to embed the session items in the query tower
and the candidate items in the item tower. Sharing the item-id table ties the two towers to
one semantic space, cuts parameters, and helps colder items — the standard two-tower choice.
Only the towers' projection heads are separate.
"""

from __future__ import annotations

import torch
from torch import nn

from twotower.data.vocab import PAD_IDX


class ItemEmbedding(nn.Module):
    """Embed item indices (and optionally their categories) into a per-item vector."""

    def __init__(
        self,
        n_items: int,
        n_categories: int,
        embedding_dim: int = 128,
        category_dim: int = 32,
        use_category: bool = True,
    ):
        super().__init__()
        self.use_category = use_category
        self.item_emb = nn.Embedding(n_items, embedding_dim, padding_idx=PAD_IDX)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[PAD_IDX].zero_()
        if use_category:
            self.category_emb = nn.Embedding(n_categories, category_dim, padding_idx=PAD_IDX)
            nn.init.normal_(self.category_emb.weight, std=0.02)
            self.output_dim = embedding_dim + category_dim
        else:
            self.output_dim = embedding_dim

    def forward(self, item_idx: torch.Tensor, cat_idx: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.item_emb(item_idx)
        if not self.use_category:
            return emb
        if cat_idx is None:
            raise ValueError("category indices required when use_category=True")
        return torch.cat([emb, self.category_emb(cat_idx)], dim=-1)
