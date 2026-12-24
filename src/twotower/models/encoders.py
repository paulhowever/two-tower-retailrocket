"""Swappable session encoders.

Every encoder maps a padded sequence of per-item embeddings ``[B, L, D_in]`` plus a boolean
``mask`` ``[B, L]`` (True = real item) to a single session vector ``[B, output_dim]``. Padding
is masked everywhere — pooling over padded zeros is a classic silent bug.

The encoder is a single config knob (``model.encoder``): ``mean`` (order-agnostic baseline),
``attention`` (learned weights), ``gru`` (GRU4Rec-style), ``sasrec`` (transformer, best quality).
"""

from __future__ import annotations

import torch
from torch import nn


class MeanPooling(nn.Module):
    """Masked mean over the session — the order-agnostic baseline encoder."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.output_dim = input_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        summed = (x * m).sum(dim=1)
        counts = m.sum(dim=1).clamp(min=1.0)
        return summed / counts


class AttentionPooling(nn.Module):
    """Additive-attention pooling with masked softmax weights."""

    def __init__(self, input_dim: int, attention_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(input_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)
        self.output_dim = input_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(torch.tanh(self.proj(x))).squeeze(-1)  # [B, L]
        logits = logits.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)  # [B, L, 1]
        return (x * weights).sum(dim=1)


class GRUEncoder(nn.Module):
    """GRU4Rec-style encoder; returns the hidden state at the last real position."""

    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.output_dim = hidden

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        last_idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(-1))
        return out.gather(1, last_idx).squeeze(1)


class SASRecEncoder(nn.Module):
    """SASRec-style causal transformer; returns the representation at the last real position."""

    def __init__(
        self,
        input_dim: int,
        n_heads: int = 2,
        n_blocks: int = 2,
        ff_dim: int = 256,
        max_len: int = 50,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len + 1, input_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        # enable_nested_tensor triggers a fused padding path that is unimplemented on MPS and
        # offers no benefit at our sequence lengths — disable it for portability.
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks, enable_nested_tensor=False)
        self.max_len = max_len
        self.output_dim = input_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        pos = torch.arange(1, length + 1, device=x.device).clamp(max=self.max_len)
        h = x + self.pos_emb(pos).unsqueeze(0)
        causal = torch.triu(
            torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.encoder(h, mask=causal, src_key_padding_mask=~mask)
        lengths = mask.sum(dim=1).clamp(min=1)
        last_idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        out = h.gather(1, last_idx).squeeze(1)
        return torch.nan_to_num(out)  # empty rows are impossible, but guard the transformer


def build_encoder(cfg, input_dim: int) -> nn.Module:
    """Instantiate a session encoder from the model config."""
    name = cfg.encoder
    if name == "mean":
        return MeanPooling(input_dim)
    if name == "attention":
        return AttentionPooling(input_dim, attention_dim=cfg.get("attention_dim", 128))
    if name == "gru":
        return GRUEncoder(
            input_dim,
            hidden=cfg.get("gru_hidden", 128),
            layers=cfg.get("gru_layers", 1),
            dropout=cfg.get("dropout", 0.1),
        )
    if name == "sasrec":
        return SASRecEncoder(
            input_dim,
            n_heads=cfg.get("n_heads", 2),
            n_blocks=cfg.get("n_blocks", 2),
            ff_dim=cfg.get("ff_dim", 256),
            max_len=cfg.get("max_len", 50),
            dropout=cfg.get("dropout", 0.2),
        )
    raise ValueError(f"unknown encoder: {name}")
