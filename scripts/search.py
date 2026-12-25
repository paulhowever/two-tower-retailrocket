"""Run the version 2 search on the tuning fold; finished runs are skipped."""

import hydra
from omegaconf import DictConfig

from twotower.search import search


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    search(cfg)


if __name__ == "__main__":
    main()
