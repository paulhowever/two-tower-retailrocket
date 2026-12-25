"""Export a serving bundle (weights, config, vocabulary, FAISS index) of the first seed."""

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from twotower.data.splits import UnifiedSplits
from twotower.pipeline import fold_dir, load_index, load_trained_model, model_dir
from twotower.serving.export import export_bundle


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed = cfg.final_seeds[0]
    splits = UnifiedSplits.load(fold_dir(cfg, "final"), with_holdout=False)
    model = load_trained_model(cfg, splits, seed, "cpu", cfg.serve_version)
    model_cfg = OmegaConf.load(model_dir(cfg, seed, cfg.serve_version) / "model_cfg.yaml")
    out = Path(cfg.paths.artifacts_dir) / "serving"
    export_bundle(model, model_cfg, splits.vocab, load_index(cfg, seed, cfg.serve_version), out)
    print(f"[export] serving bundle -> {out}")


if __name__ == "__main__":
    main()
