"""Choose the two-tower configuration on the tuning fold."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import tune_two_tower


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    tune_two_tower(cfg)


if __name__ == "__main__":
    main()
