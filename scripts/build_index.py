"""Build the FAISS retrieval index from the trained item tower."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import build_index


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    build_index(cfg)


if __name__ == "__main__":
    main()
