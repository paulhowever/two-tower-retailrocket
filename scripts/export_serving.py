"""Export a self-contained serving bundle (weights + config + vocab + FAISS index)."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from twotower.data.splits import UnifiedSplits
from twotower.index.build import build_item_index
from twotower.pipeline import _processed_dir, load_trained_model
from twotower.serving.export import export_bundle
from twotower.training.seed import resolve_device


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    device = resolve_device(cfg.device)
    splits = UnifiedSplits.load(_processed_dir(cfg))
    model = load_trained_model(cfg, splits, device)
    index, _ = build_item_index(model, splits.vocab, factory=cfg.index.factory, device=device)
    out = Path(cfg.paths.artifacts_dir) / "serving"
    export_bundle(model, cfg.model, splits.vocab, index, out, temperature=cfg.loss.temperature)
    print(f"[export] serving bundle -> {out}")


if __name__ == "__main__":
    main()
