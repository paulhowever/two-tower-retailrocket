"""Session encoders inside the model: shapes, normalization, padding, causality."""

import pytest
import torch
from omegaconf import OmegaConf

from twotower.models.two_tower import TwoTowerModel

ENCODERS = ["mean", "attention", "gru", "sasrec"]


@pytest.fixture()
def build(mini_splits):
    def _build(encoder: str) -> TwoTowerModel:
        cfg = {"encoder": encoder, "embedding_dim": 16, "category_dim": 8, "mlp_hidden": [16]}
        torch.manual_seed(0)
        return TwoTowerModel(OmegaConf.create({**cfg, "max_len": 8}), mini_splits.vocab).eval()

    return _build


@pytest.mark.parametrize("encoder", ENCODERS)
def test_embeddings_are_normalized(build, encoder):
    model = build(encoder)
    items = torch.randint(1, 50, (4, 5))
    query = model.encode_query(items, torch.ones_like(items, dtype=torch.bool))
    assert query.shape == (4, 16)
    for vectors in (query, model.encode_item(items[:, 0])):
        assert torch.allclose(vectors.norm(dim=-1), torch.ones(4), atol=1e-5)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_padding_does_not_change_the_query(build, encoder):
    model = build(encoder)
    items = torch.tensor([[3, 7, 9]])
    padded = torch.tensor([[3, 7, 9, 0, 0]])
    short = model.encode_query(items, items > 0)
    assert torch.allclose(short, model.encode_query(padded, padded > 0), atol=1e-5)


def test_both_towers_share_one_embedding_table(build):
    model = build("mean")
    assert model.query_tower.embedding is model.item_tower.embedding
