"""Choose the baselines' parameters on the tuning fold."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import tune_baselines


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    tune_baselines(cfg)


if __name__ == "__main__":
    main()
