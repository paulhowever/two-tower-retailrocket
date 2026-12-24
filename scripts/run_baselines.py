"""Fit and evaluate the popularity + co-visitation baselines."""

import hydra
from omegaconf import DictConfig

from twotower.pipeline import run_baselines


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_baselines(cfg)


if __name__ == "__main__":
    main()
