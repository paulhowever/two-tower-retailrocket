"""Export a self-contained serving bundle: model weights, config, vocab, and FAISS index."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from twotower.data.vocab import Vocab
from twotower.index.faiss_index import FaissIndex
from twotower.models.two_tower import TwoTowerModel


def export_bundle(
    model: TwoTowerModel,
    model_cfg,
    vocab: Vocab,
    index: FaissIndex,
    out_dir: str | Path,
    temperature: float,
) -> Path:
    """Write everything the serving app needs to reconstruct the query path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model_state.pt")
    cfg_dict = OmegaConf.to_container(model_cfg, resolve=True)
    (out_dir / "model_cfg.json").write_text(
        json.dumps({"model": cfg_dict, "temperature": temperature})
    )
    vocab.save(out_dir / "vocab")
    index.save(out_dir / "item.index")
    return out_dir
