"""Download or generate events, cut sessions, build the tuning and final folds."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import prepare


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    prepare(cfg)


if __name__ == "__main__":
    main()
