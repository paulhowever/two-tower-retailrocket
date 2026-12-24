"""Query and item towers with separate projection heads and L2-normalized outputs."""

from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

from twotower.models.embeddings import ItemEmbedding
from twotower.models.encoders import build_encoder


def _mlp(in_dim: int, hidden: list[int], out_dim: int, dropout: float) -> nn.Sequential:
    dims = [in_dim, *hidden]
    layers: list[nn.Module] = []
    for a, b in pairwise(dims):
        layers += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class QueryTower(nn.Module):
    """Encode a session (history + context) into a normalized query embedding."""

    def __init__(self, embedding: ItemEmbedding, cfg):
        super().__init__()
        self.embedding = embedding
        self.encoder = build_encoder(cfg, embedding.output_dim)
        self.head = _mlp(
            self.encoder.output_dim,
            list(cfg.get("mlp_hidden", [256, 128])),
            cfg.embedding_dim,
            cfg.get("dropout", 0.1),
        )

    def forward(
        self, item_seq: torch.Tensor, cat_seq: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.embedding(item_seq, cat_seq)  # [B, L, D_in]
        pooled = self.encoder(x, mask)  # [B, enc_out]
        return F.normalize(self.head(pooled), dim=-1)


class ItemTower(nn.Module):
    """Encode a single candidate item into a normalized item embedding."""

    def __init__(self, embedding: ItemEmbedding, cfg):
        super().__init__()
        self.embedding = embedding
        self.head = _mlp(
            embedding.output_dim,
            list(cfg.get("mlp_hidden", [256, 128])),
            cfg.embedding_dim,
            cfg.get("dropout", 0.1),
        )

    def forward(self, item_idx: torch.Tensor, cat_idx: torch.Tensor) -> torch.Tensor:
        x = self.embedding(item_idx, cat_idx)  # [B, D_in]
        return F.normalize(self.head(x), dim=-1)
