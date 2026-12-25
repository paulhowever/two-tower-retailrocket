"""Shared item table: id embedding, category embedding and, if asked for, item content.

The *same* ``ItemEmbedding`` instance is used to embed the session items in the query tower
and the candidate items in the item tower. Sharing the item-id table ties the two towers to
one semantic space, cuts parameters, and helps colder items — the standard two-tower choice.
Only the towers' projection heads are separate.
"""

from __future__ import annotations

import torch
from torch import nn

from twotower.data.features import ItemFeatures
from twotower.data.vocab import PAD_IDX


class ItemEmbedding(nn.Module):
    """Embed item indices (and optionally their categories and content) into a per-item vector."""

    def __init__(
        self,
        n_items: int,
        n_categories: int,
        embedding_dim: int = 128,
        category_dim: int = 32,
        use_category: bool = True,
        content_dim: int = 0,
        features: ItemFeatures | None = None,
    ):
        super().__init__()
        self.use_category = use_category
        self.item_emb = nn.Embedding(n_items, embedding_dim, padding_idx=PAD_IDX)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[PAD_IDX].zero_()
        self.output_dim = embedding_dim
        if use_category:
            self.category_emb = nn.Embedding(n_categories, category_dim, padding_idx=PAD_IDX)
            nn.init.normal_(self.category_emb.weight, std=0.02)
            self.output_dim += category_dim
        self.content_dim = content_dim
        if content_dim:
            if features is None:
                raise ValueError("content_dim > 0 needs the item features of the fold")
            # buffers, so a saved model carries the features it was trained with
            self.register_buffer("parents", torch.from_numpy(features.parents).long())
            self.register_buffer("content", torch.from_numpy(features.content).float())
            self.parent_emb = nn.Embedding(features.n_parents, content_dim, padding_idx=PAD_IDX)
            nn.init.normal_(self.parent_emb.weight, std=0.02)
            self.content_proj = nn.Linear(features.content.shape[1], content_dim)
            self.output_dim += content_dim

    def forward(self, item_idx: torch.Tensor, cat_idx: torch.Tensor | None = None) -> torch.Tensor:
        parts = [self.item_emb(item_idx)]
        if self.use_category:
            if cat_idx is None:
                raise ValueError("category indices required when use_category=True")
            parts.append(self.category_emb(cat_idx))
        if self.content_dim:
            described = self.content_proj(self.content[item_idx])
            parts.append(described + self.parent_emb(self.parents[item_idx]).sum(dim=-2))
        return torch.cat(parts, dim=-1)
