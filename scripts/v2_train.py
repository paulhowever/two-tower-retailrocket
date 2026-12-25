"""Refit the chosen version 2 configuration on train + val, once per seed."""

import hydra
from omegaconf import DictConfig

from twotower import version2


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    version2.train(cfg)


if __name__ == "__main__":
    main()
