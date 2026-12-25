"""FAISS index correctness: Flat == exact brute force; IVF recovers most of the exact top-K."""

import numpy as np

from twotower.index.faiss_index import FaissIndex


def _data(n=500, d=32, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, d)).astype(np.float32)
    item_ids = np.arange(1, n + 1)
    queries = rng.standard_normal((20, d)).astype(np.float32)
    return emb, item_ids, queries


def _brute_force_topk(emb, item_ids, queries, k):
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    scores = q @ e.T
    top = np.argsort(-scores, axis=1)[:, :k]
    return item_ids[top]


def test_flat_index_matches_brute_force():
    emb, item_ids, queries = _data()
    index = FaissIndex.build(emb, item_ids, factory="Flat")
    _, items = index.search(queries, k=10)
    expected = _brute_force_topk(emb, item_ids, queries, k=10)
    assert np.array_equal(items, expected)


def test_ivf_high_recall_vs_exact():
    emb, item_ids, queries = _data(n=2000)
    exact = FaissIndex.build(emb, item_ids, factory="Flat")
    ivf = FaissIndex.build(emb, item_ids, factory="IVF32,Flat", nprobe=24)
    _, exact_items = exact.search(queries, k=10)
    _, ivf_items = ivf.search(queries, k=10)
    overlap = [len(set(a) & set(b)) / 10 for a, b in zip(exact_items, ivf_items, strict=True)]
    assert np.mean(overlap) >= 0.8


def test_missing_rows_become_pad():
    # one probed cell holds fewer than k items: faiss pads with row -1
    emb, item_ids, queries = _data(n=200)
    ivf = FaissIndex.build(emb, item_ids, factory="IVF32,Flat", nprobe=1)
    scores, items = ivf.search(queries, k=100)
    assert (items[scores < -1] == 0).all() and (items == 0).any()


def test_inner_product_index_keeps_vector_lengths(tmp_path):
    vectors = np.array([[1.0, 0.0], [3.0, 3.0]], dtype=np.float32)
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    for normalize, first in ((True, 1), (False, 2)):
        index = FaissIndex.build(vectors, np.array([1, 2]), normalize=normalize)
        index.save(tmp_path / "item.index")
        assert FaissIndex.load(tmp_path / "item.index").search(query, 1)[1].item() == first
