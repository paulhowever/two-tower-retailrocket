"""Serving API contract: build a tiny bundle from an untrained model and hit the endpoints."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf


@pytest.fixture(params=["version 1", "version 2"])
def client(request, mini_splits, tmp_path, monkeypatch):
    from twotower.data.features import ItemFeatures
    from twotower.index.build import build_item_index
    from twotower.models.two_tower import TwoTowerModel
    from twotower.serving.export import export_bundle

    model_cfg = OmegaConf.create(
        {
            "name": "mean",
            "encoder": "mean",
            "embedding_dim": 16,
            "category_dim": 8,
            "use_category": True,
            "mlp_hidden": [16],
            "dropout": 0.0,
            "max_len": 20,
        }
    )
    features = None
    if request.param == "version 2":  # the bundle has to carry the item content
        model_cfg = OmegaConf.merge(model_cfg, {"content_dim": 8, "head": "linear"})
        n_items = mini_splits.vocab.n_items
        content = np.random.default_rng(0).normal(size=(n_items, 4)).astype(np.float32)
        features = ItemFeatures(np.ones((n_items, 2), dtype=np.int64), 2, content)
    model = TwoTowerModel(model_cfg, mini_splits.vocab, features)
    index = build_item_index(model)
    bundle = tmp_path / "serving"
    export_bundle(model, model_cfg, mini_splits.vocab, index, bundle)
    monkeypatch.setenv("TWOTOWER_BUNDLE", str(bundle))

    from twotower.serving.app import app

    with TestClient(app) as c:
        yield c, mini_splits


def test_health_ok(client):
    c, _ = client
    body = c.get("/health").json()
    assert body["status"] == "ok"
    assert body["catalog_size"] > 0


def test_recommend_returns_k_items(client):
    c, splits = client
    known_items = list(splits.vocab.item2idx.keys())[:5]
    resp = c.post("/recommend", json={"session_item_ids": known_items, "k": 8})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) == 8
    # recommendations never include the session items themselves
    assert not (set(known_items) & {i["item_id"] for i in body["items"]})
    assert body["n_out_of_vocab"] == 0


def test_out_of_vocab_items_counted(client):
    c, _ = client
    resp = c.post("/recommend", json={"session_item_ids": [10**9, 10**9 + 1], "k": 5})
    assert resp.json()["n_out_of_vocab"] == 2
