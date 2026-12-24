"""Refit the chosen two-tower configuration on train + val, once per seed."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import train_final


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    train_final(cfg)


if __name__ == "__main__":
    main()
