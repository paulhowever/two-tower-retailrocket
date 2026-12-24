"""Session encoders: output shapes and normalized-tower properties."""

import torch
from omegaconf import OmegaConf

from twotower.models.two_tower import TwoTowerModel

BASE = {
    "embedding_dim": 16,
    "category_dim": 8,
    "use_category": True,
    "mlp_hidden": [16],
    "dropout": 0.0,
}


def _cfg(encoder: str, **extra):
    return OmegaConf.create({**BASE, "name": encoder, "encoder": encoder, **extra})


def _batch(b=4, length=5, n_items=50, n_cats=10):
    return {
        "item_seq": torch.randint(1, n_items, (b, length)),
        "cat_seq": torch.randint(1, n_cats, (b, length)),
        "mask": torch.ones(b, length, dtype=torch.bool),
        "target": torch.randint(1, n_items, (b,)),
        "target_cat": torch.randint(1, n_cats, (b,)),
    }


def test_all_encoders_produce_normalized_query_embeddings():
    for enc in ["mean", "attention", "gru", "sasrec"]:
        model = TwoTowerModel(_cfg(enc, max_len=8), n_items=50, n_categories=10)
        model.eval()
        with torch.no_grad():
            q, item = model(_batch())
        assert q.shape == (4, 16)
        assert item.shape == (4, 16)
        norms = q.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_shared_item_embedding_table():
    model = TwoTowerModel(_cfg("mean"), n_items=50, n_categories=10)
    # the session encoder and the item tower must reference the same embedding object
    assert model.query_tower.embedding is model.item_tower.embedding
