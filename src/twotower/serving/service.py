"""Retrieval service: load a serving bundle and answer session -> top-K queries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from twotower.data.vocab import PAD_IDX, Vocab
from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


class RetrievalService:
    """Online query path: encode a session with the query tower, search the item index."""

    def __init__(self, bundle_dir: str | Path, device: str = "cpu"):
        bundle_dir = Path(bundle_dir)
        payload = json.loads((bundle_dir / "model_cfg.json").read_text())
        model_cfg = OmegaConf.create(payload["model"])
        self.vocab = Vocab.load(bundle_dir / "vocab")
        self.model = TwoTowerModel(
            model_cfg, self.vocab.n_items, self.vocab.n_categories, payload["temperature"]
        ).to(device)
        self.model.load_state_dict(torch.load(bundle_dir / "model_state.pt", map_location=device))
        self.model.eval()
        self.index = FaissIndex.load(bundle_dir / "item.index")
        self.device = device
        self.max_len = int(model_cfg.get("max_len", 50))
        self.idx2item = {idx: raw for raw, idx in self.vocab.item2idx.items()}

    @torch.no_grad()
    def recommend(self, session_item_ids: list[int], k: int = 20) -> dict:
        encoded = [self.vocab.encode(i) for i in session_item_ids]
        n_oov = sum(1 for e in encoded if e == PAD_IDX)
        encoded = [e for e in encoded if e != PAD_IDX][-self.max_len :]
        if not encoded:
            return {"items": [], "n_context_items": 0, "n_out_of_vocab": n_oov}

        cats = [int(self.vocab.idx2category[e]) for e in encoded]
        it = torch.tensor([encoded], dtype=torch.long, device=self.device)
        ct = torch.tensor([cats], dtype=torch.long, device=self.device)
        mask = torch.ones_like(it, dtype=torch.bool)
        query = self.model.encode_query(it, ct, mask).cpu().numpy().astype(np.float32)

        seen = set(encoded)
        search_k = min(k + len(seen) + 16, self.index.item_ids.size)
        scores, items = self.index.search(query, search_k)
        out = []
        for score, idx in zip(scores[0], items[0], strict=True):
            if idx == PAD_IDX or idx in seen:
                continue
            out.append({"item_id": int(self.idx2item.get(int(idx), -1)), "score": float(score)})
            if len(out) >= k:
                break
        return {"items": out, "n_context_items": len(encoded), "n_out_of_vocab": n_oov}
