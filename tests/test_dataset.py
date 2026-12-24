"""Padding + masking correctness for collation and encoders."""

import torch

from twotower.data.dataset import collate_sessions
from twotower.data.vocab import PAD_IDX
from twotower.models.encoders import AttentionPooling, MeanPooling


def test_collate_pads_and_masks():
    batch = [
        {"item_seq": [1, 2, 3], "cat_seq": [1, 1, 2], "target": 4, "target_cat": 2, "user_id": 0},
        {"item_seq": [5], "cat_seq": [3], "target": 6, "target_cat": 3, "user_id": 1},
    ]
    out = collate_sessions(batch)
    assert out["item_seq"].shape == (2, 3)
    assert out["item_seq"][1, 1] == PAD_IDX and out["item_seq"][1, 2] == PAD_IDX
    assert out["mask"][1].tolist() == [True, False, False]
    assert out["lengths"].tolist() == [3, 1]


def test_mean_pooling_ignores_padding():
    enc = MeanPooling(input_dim=4)
    x = torch.randn(1, 2, 4)
    mask = torch.tensor([[True, True]])
    base = enc(x, mask)
    # append a padded position with arbitrary (non-zero) content -> output must not change
    x_pad = torch.cat([x, torch.randn(1, 1, 4)], dim=1)
    mask_pad = torch.tensor([[True, True, False]])
    padded = enc(x_pad, mask_pad)
    assert torch.allclose(base, padded, atol=1e-6)


def test_attention_pooling_ignores_padding():
    torch.manual_seed(0)
    enc = AttentionPooling(input_dim=4)
    x = torch.randn(1, 2, 4)
    mask = torch.tensor([[True, True]])
    base = enc(x, mask)
    x_pad = torch.cat([x, torch.randn(1, 1, 4)], dim=1)
    mask_pad = torch.tensor([[True, True, False]])
    padded = enc(x_pad, mask_pad)
    assert torch.allclose(base, padded, atol=1e-6)
