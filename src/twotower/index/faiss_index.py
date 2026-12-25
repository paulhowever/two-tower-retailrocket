"""Thin FAISS wrapper: inner product search, configurable via index factory.

The single most common FAISS bug is mixing normalized/unnormalized vectors or using L2 distance
when the model was trained for cosine — so normalization is enforced here at both build and query
time, and the metric is always inner product. A model trained on plain inner products says so once,
at build time (``normalize=False``), and the index remembers it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import numpy as np

from twotower.data.vocab import PAD_IDX

# On macOS, faiss and torch each vendor libomp; letting faiss spin up its own OpenMP pool
# alongside torch's segfaults the process. Capping faiss to a single OpenMP thread avoids the
# clash. Override with FAISS_NUM_THREADS. OpenMP keeps this setting per calling thread, and a web
# server answers from worker threads, so it is applied again before every search.
FAISS_THREADS = max(int(os.environ.get("FAISS_NUM_THREADS", "1")), 1)
faiss.omp_set_num_threads(FAISS_THREADS)


class FaissIndex:
    """Item retrieval index mapping FAISS rows to item indices."""

    def __init__(self, index: faiss.Index, item_ids: np.ndarray, normalize: bool = True):
        self.normalize = normalize
        self.index = index
        self.item_ids = item_ids  # item_ids[row] = catalog item index for that FAISS row

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        item_ids: np.ndarray,
        factory: str = "Flat",
        nprobe: int | None = None,
        ef_search: int | None = None,
        normalize: bool = True,
    ) -> FaissIndex:
        """Build an index from item embeddings (rows aligned with ``item_ids``)."""
        emb = np.ascontiguousarray(embeddings.astype(np.float32))
        if normalize:
            faiss.normalize_L2(emb)
        dim = emb.shape[1]
        index = faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)
        if not index.is_trained:
            index.train(emb)
        index.add(emb)
        if nprobe is not None:
            faiss.extract_index_ivf(index).nprobe = nprobe
        if ef_search is not None:
            faiss.downcast_index(index).hnsw.efSearch = ef_search
        return cls(index, item_ids.astype(np.int64), normalize)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, item_indices) for the top-k of each query row."""
        faiss.omp_set_num_threads(FAISS_THREADS)
        q = np.ascontiguousarray(queries.astype(np.float32))
        if self.normalize:
            faiss.normalize_L2(q)
        scores, rows = self.index.search(q, k)
        # an approximate index returns row -1 when it finds fewer than k items
        items = np.where(rows >= 0, self.item_ids[rows], PAD_IDX)
        return scores, items

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        np.save(path.with_suffix(".item_ids.npy"), self.item_ids)
        path.with_suffix(".json").write_text(json.dumps({"normalize": self.normalize}))

    @classmethod
    def load(cls, path: str | Path) -> FaissIndex:
        path = Path(path)
        index = faiss.read_index(str(path))
        item_ids = np.load(path.with_suffix(".item_ids.npy"))
        meta = path.with_suffix(".json")  # absent for an index of version 1
        normalize = json.loads(meta.read_text())["normalize"] if meta.exists() else True
        return cls(index, item_ids, normalize)
