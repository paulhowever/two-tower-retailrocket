"""Build a FAISS index from each trained item tower."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import build_indexes


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    build_indexes(cfg)


if __name__ == "__main__":
    main()
