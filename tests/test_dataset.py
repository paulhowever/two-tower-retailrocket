"""Next-item pairs, padding and masking."""

import numpy as np
import pandas as pd
import torch

from twotower.data.dataset import NextItemPairs, pad_sequences, to_model_input
from twotower.models.encoders import AttentionPooling, MeanPooling


def test_pairs_only_predict_items_new_to_the_session():
    pairs = NextItemPairs.from_sessions(pd.DataFrame({"item_seq": [[5, 5, 7, 5, 9]]}), max_len=3)
    assert pairs.target.tolist() == [7, 9]
    assert pairs.context.tolist() == [[5, 5, 0], [5, 7, 5]]  # the last 3 items before the target


def test_pad_and_mask():
    context, lengths = pad_sequences([[1, 2, 3], [5], [1, 2, 3, 4, 5]], max_len=4)
    assert context.tolist() == [[1, 2, 3, 0], [5, 0, 0, 0], [2, 3, 4, 5]]
    batch = to_model_input(context[:2], lengths[:2])
    assert batch["item_seq"].shape == (2, 3)  # trimmed to the longest row
    assert batch["mask"].tolist() == [[True, True, True], [True, False, False]]


def test_batches_cover_each_pair_at_most_once():
    pairs = NextItemPairs.from_sessions(
        pd.DataFrame({"item_seq": [[i, i + 100] for i in range(1, 11)]}), max_len=2
    )
    seen = [t for b in pairs.batches(4, np.random.default_rng(0)) for t in b["target"].tolist()]
    assert len(seen) == len(set(seen)) == 8  # two full batches of 4, the remainder is dropped


def test_pooling_ignores_padding():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 4)
    x_pad = torch.cat([x, torch.randn(1, 1, 4)], dim=1)
    mask, mask_pad = torch.tensor([[True, True]]), torch.tensor([[True, True, False]])
    for enc in (MeanPooling(input_dim=4), AttentionPooling(input_dim=4)):
        assert torch.allclose(enc(x, mask), enc(x_pad, mask_pad), atol=1e-6)
