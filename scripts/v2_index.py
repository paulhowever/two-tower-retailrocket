"""Build a FAISS index from each version 2 item tower."""

import hydra
from omegaconf import DictConfig

from twotower import version2


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    version2.build(cfg)


if __name__ == "__main__":
    main()
