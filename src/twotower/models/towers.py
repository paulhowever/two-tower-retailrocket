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


class ResidualHead(nn.Module):
    """A linear path next to the MLP: an item keeps its own vector, the MLP corrects it."""

    def __init__(self, in_dim: int, hidden: list[int], out_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.mlp = _mlp(in_dim, hidden, out_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.mlp(x)


def build_head(kind: str, in_dim: int, cfg) -> nn.Module:
    """``mlp`` (version 1), ``residual`` (linear path + MLP) or ``linear``."""
    if kind == "linear":
        return nn.Linear(in_dim, cfg.embedding_dim)
    head = {"mlp": _mlp, "residual": ResidualHead}[kind]
    hidden = list(cfg.get("mlp_hidden", [256, 128]))
    return head(in_dim, hidden, cfg.embedding_dim, cfg.get("dropout", 0.1))


class QueryTower(nn.Module):
    """Encode a session into a query embedding, a unit vector unless ``cosine`` is off."""

    def __init__(self, embedding: ItemEmbedding, cfg):
        super().__init__()
        self.embedding = embedding
        self.cosine = cfg.get("cosine", True)
        self.input_dropout = nn.Dropout(cfg.get("input_dropout", 0.0))
        self.encoder = build_encoder(cfg, embedding.output_dim)
        # with ``last_item_skip`` the head also sees the last item itself, not only its encoding
        self.last_item_skip = cfg.get("last_item_skip", False)
        in_dim = self.encoder.output_dim + self.last_item_skip * embedding.output_dim
        self.head = build_head(cfg.get("head", "mlp"), in_dim, cfg)

    def forward(
        self, item_seq: torch.Tensor, cat_seq: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.input_dropout(self.embedding(item_seq, cat_seq))  # [B, L, D_in]
        pooled = self.encoder(x, mask)  # [B, enc_out]
        if self.last_item_skip:
            last = mask.sum(dim=1).clamp(min=1) - 1
            pooled = torch.cat([pooled, x[torch.arange(len(x), device=x.device), last]], dim=-1)
        out = self.head(pooled)
        return F.normalize(out, dim=-1) if self.cosine else out


class ItemTower(nn.Module):
    """Encode one candidate item into an embedding, a unit vector unless ``cosine`` is off."""

    def __init__(self, embedding: ItemEmbedding, cfg):
        super().__init__()
        self.embedding = embedding
        self.cosine = cfg.get("cosine", True)
        self.input_dropout = nn.Dropout(cfg.get("input_dropout", 0.0))
        self.head = build_head(cfg.get("head", "mlp"), embedding.output_dim, cfg)

    def forward(self, item_idx: torch.Tensor, cat_idx: torch.Tensor) -> torch.Tensor:
        x = self.input_dropout(self.embedding(item_idx, cat_idx))  # [B, D_in]
        out = self.head(x)
        return F.normalize(out, dim=-1) if self.cosine else out
